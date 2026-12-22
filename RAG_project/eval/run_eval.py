"""离线评测：四层评测统一入口。

    retrieval  检索层  hit@k / R@k / P@k / MRR，统计粒度为文档级
    route      分派层  三出口准确率 + 混淆矩阵
    answer     答案层  引用归属 + 裁判比对金标/证据（四字段，不自由打分）
    e2e        端到端  拒答、关键词、分派、延迟分位、修复率

结构参考 JEen-wang/Adaptive-rag 的 `eval/`：单文件编排 + `metrics.py` 纯函数，
数据集位于 `datasets/`，报告位于 `reports/`。四层均在本文件中实现，按分区组织：
数据 → 校验 → 检索 → 路由 → 答案 → 端到端 → 报告 → CLI。

答案层的判据设计见该分区注释（裁判的使用原因、保留引用归属规则判据的原因、
`pass` 由代码计算的原因）。端到端层不重复答案层判据，仅评测链路行为与延迟。

用法：

    python eval/run_eval.py --check                       # 仅校验数据集，不连接数据库
    python eval/run_eval.py --task retrieval --mode hybrid
    python eval/run_eval.py --task retrieval --mode dense,sparse,hybrid
    python eval/run_eval.py --task retrieval --mode hybrid --no-rerank
    python eval/run_eval.py --task retrieval --mode hybrid --max-hops 1
    python eval/run_eval.py --task route                  # 40 条分派
    python eval/run_eval.py --task answer                 # 273 条答案级：正常集 + 难例集一起（产生模型调用费用）
    python eval/run_eval.py --task answer --only c01,c07  # 仅运行指定题，用于调整判据
    python eval/run_eval.py --task answer --rejudge       # 复用上次存档的答案重判，不调用模型
    python eval/run_eval.py --task e2e --dataset e2e.example --limit 3
    python eval/run_eval.py --task all                    # 四层全量执行

报告：

    reports/{task}_{时间戳}.json   每次生成一份
    reports/latest_{task}.json     最近一份，`--rejudge` 读取 latest_answer.json
    reports/latest.json            最近一次检索结果，保留旧路径

口径：

    评测粒度为文档级而非切片级。chunk_id 形如 "<doc_id>#<序号>"，截去 # 及其后
    序号即为 doc_id，同一张券的多个切片仅计一次命中，因此更换 chunk_size 无需
    重新标注金标。

    hit@1   第一名是否为相关文档。客服场景对该指标最敏感：答错券的影响大于答不出
    hit@3   前三名中是否包含相关文档，反映相关条文是否进入上下文
    MRR     第一个相关文档名次的倒数，衡量排序位置
    R@3     金标文档被前 3 名覆盖的比例。仅在存在双 gold 的题目中才会低于 hit@3

    负例不参与 hit 统计。检索层始终返回 top_k，无法自行判断「库中无此内容」，
    因此仅比较负例与正例的 top1 分数差异：若两组分数接近，说明基于相似度阈值的
    拒答不可行，拒答只能由生成层或 schema 兜底处理。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
import unicodedata
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

EVAL_DIR = Path(__file__).resolve().parent
# 以脚本方式运行时 sys.path[0] 即为 eval/；通过 `python -m eval.run_eval` 或其他
# 模块导入时不是，需在此补充路径，使两种入口均能找到 `metrics`。
if str(EVAL_DIR) not in sys.path:
    sys.path.insert(0, str(EVAL_DIR))

from metrics import (  # noqa: E402 —— 依赖上方补充的 sys.path
    accuracy,
    classification_report,
    hit_at_k,
    mean,
    mrr,
    percentile,
    precision_at_k,
    recall_at_k,
)

# 答案层裁判使用的模型接口。顶层导入不建立网络连接，`chat()` 首次调用时才建立连接。
from rag.llm import chat, load_object  # noqa: E402

DATASET_DIR = EVAL_DIR / "datasets"
REPORT_DIR = EVAL_DIR / "reports"
CHUNKS_PATH = ROOT / "src/data/build/chunks.jsonl"

# 每一层的数据集各合并成一个文件（都在 datasets/ 下）：
#   answer.jsonl  答案层 273 条：正常集（core / colloquial / negative）+ 难例集
#                 （hard / hard_negative）。每行带 `set` 字段标明来源；正例有
#                 gold_docs / expect，负例没有（是否负例按行判断，不看文件名）。
#   routes.jsonl  路由层 117 条：基线（set=baseline，57 条）+ 探测（set=probe，60 条）。
#   e2e.jsonl     端到端 16 条。
# 跑法：`--dataset all`（默认）跑 answer.jsonl 全部 273 条；也可以只写 set 名过滤，
# 如 `--dataset core`、`--dataset hard,hard_negative`；`--dataset answer` 等价于 all。
ANSWER_DATASET = "answer"
ROUTE_DATASET = "routes"
E2E_DATASET = "e2e"
ANSWER_SETS = ("core", "colloquial", "negative", "hard", "hard_negative")
MODES = ["dense", "sparse", "hybrid"]
ROUTE_LABELS = ["CHITCHAT", "SEARCH", "REFUSE"]


def is_negative(row: dict) -> bool:
    """是否负例（库里没有、应当拒答）。按行判断：没有 expect 即负例。

    与 `judge_answer` 的 `if not expect: kind=negative` 同一口径；合并成一个文件后
    不再依赖数据集文件名。
    """
    return not (row.get("expect") or "").strip()


# ---------------------------------------------------------------------------
# 数据
# ---------------------------------------------------------------------------
def load_jsonl(path: Path) -> list[dict]:
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise SystemExit(f"{path.name} 第{lineno}行不是合法 JSON：{exc}")
    return rows


def load_dataset(name: str) -> list[dict]:
    path = DATASET_DIR / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(f"找不到数据集 {path}")
    return load_jsonl(path)


def load_answer_rows(datasets: list[str] | None = None) -> list[dict]:
    """读取答案层合并数据（answer.jsonl）。

    `datasets` 为空、或含 "all" / "answer" → 全部 273 条；否则按行上的 `set`
    过滤（如 ["core"]、["hard", "hard_negative"]），保持文件内顺序。
    """
    rows = load_dataset(ANSWER_DATASET)
    names = [str(d).strip() for d in (datasets or []) if str(d).strip()]
    if not names or "all" in names or ANSWER_DATASET in names:
        return rows
    unknown = [n for n in names if n not in ANSWER_SETS]
    if unknown:
        raise SystemExit(f"未知数据集 {unknown}，可选 all / {ANSWER_DATASET} / {list(ANSWER_SETS)}")
    want = set(names)
    return [r for r in rows if r.get("set") in want]


def doc_ids_on_disk() -> set[str]:
    return {
        json.loads(line)["doc_id"]
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def doc_id_of(hit: dict) -> str:
    """chunk_id 去掉 # 及其后序号，得到文档级标识。"""
    return str(hit.get("chunk_id", "")).split("#", 1)[0]


def unique_docs(hits: list[dict]) -> list[str]:
    seen: list[str] = []
    for hit in hits:
        did = doc_id_of(hit)
        if did and did not in seen:
            seen.append(did)
    return seen


# ---------------------------------------------------------------------------
# 指标实现位于 metrics.py。此处仅保留命中结果归并到文档级的处理，
# 该处理依赖数据形态，不属于通用指标。
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 校验：金标文档必须在 chunks.jsonl 中存在，否则评测对象不存在
# ---------------------------------------------------------------------------
def check_datasets() -> None:
    on_disk = doc_ids_on_disk()
    all_ids: dict[str, str] = {}
    covered: dict[str, int] = {did: 0 for did in on_disk}
    ok = True

    print(f"语料 {len(on_disk)} 篇\n")
    rows = load_dataset(ANSWER_DATASET)
    gold_n = 0
    by_set: dict[str, int] = {}
    for row in rows:
        rid = row["id"]
        set_name = str(row.get("set") or "")
        by_set[set_name] = by_set.get(set_name, 0) + 1
        if set_name not in ANSWER_SETS:
            print(f"[未知 set] {rid} -> {set_name!r}，只允许 {list(ANSWER_SETS)}")
            ok = False
        if rid in all_ids:
            print(f"[重复 id] {rid} 同时出现在 {all_ids[rid]} 和 {ANSWER_DATASET}/{set_name}")
            ok = False
        all_ids[rid] = f"{ANSWER_DATASET}/{set_name}"

        if not row.get("query", "").strip():
            print(f"[空 query] {set_name}/{rid}")
            ok = False

        gold = row.get("gold_docs", [])
        for did in gold:
            if did not in on_disk:
                print(f"[金标不存在] {set_name}/{rid} -> {did}")
                ok = False
            else:
                covered[did] += 1

        neg = is_negative(row)
        if neg and gold:
            print(f"[负例不该有金标] {rid} -> {gold}")
            ok = False
        if not neg and not gold:
            print(f"[正例缺金标] {set_name}/{rid}")
            ok = False
        # 答案级评测依据 expect 判定对错：正例缺少 expect 时无法判定，负例含 expect 说明类别标注有误
        expect = (row.get("expect") or "").strip()
        if neg and expect:
            print(f"[负例不该有 expect] {rid} -> {expect}")
            ok = False
        if not neg and not expect:
            print(f"[正例缺 expect] {set_name}/{rid}，--task answer 判不了这条")
            ok = False
        if not neg:
            gold_n += 1

    dist = "，".join(f"{k} {v}" for k, v in by_set.items())
    print(f"{ANSWER_DATASET:12} {len(rows):3} 条，正例 {gold_n:3} 条，"
          f"双 gold {sum(1 for r in rows if len(r.get('gold_docs', [])) > 1):2} 条  （{dist}）")

    missing = [did for did, cnt in covered.items() if cnt == 0]
    if missing:
        # 评测是抽样，不要求每篇语料文档都有题（如后来新增的条款文档），只提示不判失败
        print(f"\n[覆盖提示] 这些文档没有任何查询指向它（抽样评测可不覆盖）：{missing}")
    else:
        print("\n覆盖：全部文档都有查询指向")

    ok = check_routes(all_ids) and ok
    ok = check_e2e(all_ids) and ok

    print("\n校验通过" if ok else "\n校验未通过，先修数据集")
    if not ok:
        raise SystemExit(1)


def check_e2e(all_ids: dict[str, str]) -> bool:
    """端到端数据集仅在文件存在时校验。

    仓库中可能仅有 `e2e.example.jsonl`：正式题目随语料重建后补充，语料重建前
    没有可执行内容。缺少文件不计为错误，但需明确提示，避免 `--task all` 静默
    跳过该层而在报告中无法察觉。
    """
    path = DATASET_DIR / "e2e.jsonl"
    if not path.exists():
        # 无正式集时同时校验示例数据集的字段结构，以便尽早发现格式错误，
        # 而非在语料更换后执行时才发现
        example = DATASET_DIR / "e2e.example.jsonl"
        if example.exists():
            rows = load_jsonl(example)
            ok = check_e2e_dataset(rows)
            print(f"{'e2e':12} 无正式集，示例 {len(rows)} 条格式"
                  f"{'正确' if ok else '有问题'}；要跑用 --dataset e2e.example")
            return ok
        print(f"{'e2e':12} 缺 e2e.jsonl，也没有示例")
        return True

    rows = load_jsonl(path)
    print(f"{'e2e':12} {len(rows):3} 条")
    ok = check_e2e_dataset(rows)
    for row in rows:
        rid = row.get("id", "")
        if rid in all_ids:
            print(f"[重复 id] e2e/{rid} 与 {all_ids[rid]} 冲突")
            ok = False
    return ok


def check_routes(all_ids: dict[str, str]) -> bool:
    """路由数据集仅评测分派，不涉及金标文档，因此单独校验。

    校验重点为枚举值合法且每个类别均非空：若某类别无样本，该出口即未被覆盖。
    """
    path = DATASET_DIR / "routes.jsonl"
    if not path.exists():
        print("\n[缺数据集] 找不到 routes.jsonl，路由没得评")
        return False

    rows = load_jsonl(path)
    counts = {label: 0 for label in ROUTE_LABELS}
    sets: dict[str, int] = {}
    seen_q: dict[tuple[str, str], str] = {}
    ok = True

    for row in rows:
        rid = row.get("id", "")
        set_name = str(row.get("set") or "")
        sets[set_name] = sets.get(set_name, 0) + 1
        route = row.get("route", "")
        query = row.get("query", "").strip()

        if not rid:
            print("[路由缺 id] routes.jsonl 有一行没有 id")
            ok = False
            continue
        if rid in all_ids:
            print(f"[重复 id] routes/{rid} 与 {all_ids[rid]} 冲突")
            ok = False

        if route not in ROUTE_LABELS:
            print(f"[非法 route] routes/{rid} -> {route!r}，只允许 {ROUTE_LABELS}")
            ok = False
        else:
            counts[route] += 1

        if not query:
            print(f"[空 query] routes/{rid}")
            ok = False
        elif (set_name, query) in seen_q:
            print(f"[重复 query] routes/{rid} 与 {seen_q[(set_name, query)]} 相同：{query}")
            ok = False
        else:
            seen_q[(set_name, query)] = rid

    dist = "，".join(f"{label} {counts[label]}" for label in ROUTE_LABELS)
    set_dist = "，".join(f"{k} {v}" for k, v in sets.items())
    print(f"{'routes':12} {len(rows):3} 条（{set_dist}），{dist}")

    empty = [label for label in ROUTE_LABELS if counts[label] == 0]
    if empty:
        print(f"[类别为空] {empty} 一条都没有，这路出口等于没测")
        ok = False

    thin = [label for label in ROUTE_LABELS if 0 < counts[label] < 5]
    if thin:
        print(f"[提示] {thin} 不足 5 条，错一条就是 20 个点以上，只能看方向不能看幅度")

    return ok


# ---------------------------------------------------------------------------
# 检索
# ---------------------------------------------------------------------------
def build_retriever(mode: str, args):
    from rag.retrieval.hybrid import dense_search, sparse_search
    from rag.retrieval.self_rag import self_rag_search

    use_rerank = False if args.no_rerank else (True if args.rerank else None)

    if mode == "dense":
        def run(query: str):
            return dense_search(query, args.top_k), {}
    elif mode == "sparse":
        def run(query: str):
            return sparse_search(query, args.top_k), {}
    else:
        def run(query: str):
            # 执行完整检索链路：各路取 top_k，并运行重检索循环；--max-hops 1 即单跳基线。
            return self_rag_search(
                query,
                top_k=args.top_k,
                max_hops=args.max_hops,
                rrf_k=args.rrf_k,
                use_rewrite=not args.no_rewrite,
                use_rerank=use_rerank,
            )
    return run


def evaluate_system(mode: str, rows: list[dict], args) -> dict:
    """检索层评测。`rows` 是 `load_answer_rows()` 读出的答案层行（正例 + 负例）。"""
    retrieve = build_retriever(mode, args)
    k_top = args.top_k or 5

    scores = {"hit@1": [], "hit@3": [], "mrr": [], "r@3": [], "p@1": []}
    by_tag: dict[str, dict[str, list[float]]] = {}
    negatives: list[dict] = []
    cases: list[dict] = []

    for row in rows:
        hits, meta = retrieve(row["query"])
        docs = unique_docs(hits)
        if is_negative(row):
            negatives.append({
                "id": row["id"],
                "query": row["query"],
                "top1": docs[0] if docs else None,
                "top1_score": round(float(hits[0].get("score", 0.0)), 4) if hits else None,
                "hops": meta.get("hops"),
            })
            continue

        # 指标函数接收 set 以保证成员判断为 O(1)，落盘使用 list 以符合 JSON 格式
        gold_list = row["gold_docs"]
        gold = set(gold_list)
        row_scores = {
            "hit@1": hit_at_k(gold, docs, 1),
            "hit@3": hit_at_k(gold, docs, 3),
            "mrr": mrr(gold, docs),
            "r@3": recall_at_k(gold, docs, 3),
            "p@1": precision_at_k(gold, docs, 1),
        }
        for key, value in row_scores.items():
            scores[key].append(value)

        tag = row["tags"][1] if len(row["tags"]) > 1 else "未标注"
        bucket = by_tag.setdefault(tag, {"hit@1": [], "mrr": []})
        bucket["hit@1"].append(row_scores["hit@1"])
        bucket["mrr"].append(row_scores["mrr"])

        cases.append({
            "id": row["id"],
            "query": row["query"],
            "gold": gold_list,
            "top3": docs[:3],
            "top1_score": round(float(hits[0].get("score", 0.0)), 4) if hits else None,
            # 重检索轮数。大于 1 表示首轮检索判定证据不足，是延迟升高的直接来源
            "hops": meta.get("hops"),
            "sufficient": meta.get("sufficient"),
            **{k: round(v, 4) for k, v in row_scores.items()},
        })

    result = {
        "n": len(cases),
        **{key: mean(values) for key, values in scores.items()},
        "by_tag": {
            tag: {"n": len(v["hit@1"]), "hit@1": mean(v["hit@1"]), "mrr": mean(v["mrr"])}
            for tag, v in sorted(by_tag.items(), key=lambda kv: -kv[1]["hit@1"].count(1))
        },
        "negative": {
            "n": len(negatives),
            "top1_score_mean": mean([n["top1_score"] for n in negatives if n["top1_score"] is not None]),
            "cases": negatives,
        },
        "cases": cases,
    }
    if k_top < 3:
        print(f"[警告] top_k={k_top} 小于 3，hit@3 与 R@3 的分母不成立")
    return result


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _width(text: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _width(text))


def print_report(systems: dict[str, dict], args) -> None:
    header = ["系统", "n", "hit@1", "hit@3", "R@3", "MRR"]
    rows = [[mode, str(s["n"]), f"{s['hit@1']:.3f}", f"{s['hit@3']:.3f}",
             f"{s['r@3']:.3f}", f"{s['mrr']:.3f}"] for mode, s in systems.items()]
    widths = [max(_width(r[i]) for r in [header, *rows]) + 2 for i in range(len(header))]

    print("\n" + "".join(_pad(h, w) for h, w in zip(header, widths)))
    print("-" * sum(widths))
    for row in rows:
        print("".join(_pad(c, w) for c, w in zip(row, widths)))

    for mode, res in systems.items():
        if res["n"]:
            print(f"\n[{mode}] 按考点分（只看 hit@1 / MRR）")
            for tag, v in res["by_tag"].items():
                print(f"  {_pad(tag, 10)} n={v['n']:<3} hit@1={v['hit@1']:.3f}  mrr={v['mrr']:.3f}")
            # 重检索的执行代价直接体现于此：多轮检索对应慢查询
            hops = [c["hops"] for c in res["cases"] if c.get("hops")]
            if hops:
                multi = [h for h in hops if h > 1]
                print(f"  重检索 n={len(hops)} 平均{mean(hops):.2f}轮 "
                      f"多轮占比 {len(multi) / len(hops):.3f}（{len(multi)} 条）")

    for mode, res in systems.items():
        neg = res["negative"]
        if neg["n"]:
            print(f"\n[{mode}] 负例 {neg['n']} 条，top1 分数均值 {neg['top1_score_mean']:.4f}")
            print(f"  正例 hit@1 {res['hit@1']:.3f} 对应的 top1 分数与之对比，"
                  f"若两组接近说明分数阈值区分不了「库里没有」")
            for case in neg["cases"]:
                print(f"  {case['id']} top1={case['top1']}  score={case['top1_score']}  {case['query']}")


# ---------------------------------------------------------------------------
# 路由：单次模型分派，统计错误流向。此处不连接数据库，仅产生模型调用
# ---------------------------------------------------------------------------
def evaluate_routes(*, use_cache: bool = True, limit: int | None = None,
                    route_set: str = "all") -> dict:
    """执行分派层评测。数据来自 `datasets/routes.jsonl`（基线 baseline 57 + 探测 probe 60）。

    `route_set`：all（默认，117 条一起跑）/ baseline（回归基线）/ probe（未参与调优的
    新问法）。基线随 prompt 迭代反复使用，已不属于未见问题；探测集同一批 query 反复
    运行得到的 1.000 也无法反映泛化能力。
    """
    from rag.graph.nodes.route import ROUTES, route_query

    rows = load_jsonl(DATASET_DIR / f"{ROUTE_DATASET}.jsonl")
    if route_set not in ("all", "", "routes", ROUTE_DATASET):
        rows = [r for r in rows if r.get("set") == route_set]
        if not rows:
            raise SystemExit(
                f"routes.jsonl 里没有 set={route_set!r} 的行（可选 all / baseline / probe）")
    if limit:
        rows = rows[:limit]

    matrix = {gold: {pred: 0 for pred in ROUTES} for gold in ROUTES}
    cases: list[dict] = []
    wrong = 0
    fallback = 0

    for row in rows:
        gold = row["route"]
        hit = route_query(row["query"], use_cache=use_cache)
        matrix[gold][hit.route] += 1
        if hit.route != gold:
            wrong += 1
        if hit.fallback:
            fallback += 1
        cases.append({
            "id": row["id"],
            "bucket": row.get("bucket", ""),
            "query": row["query"],
            "gold": gold,
            "pred": hit.route,
            "confidence": round(hit.confidence, 3),
            "entities": list(hit.entities),
            "normalized": hit.normalized_query,
            "fallback": hit.fallback,
            "reason": hit.reason,
        })

    n = len(rows)
    pairs = [(c["gold"], c["pred"]) for c in cases]
    # 按 bucket 分组统计。8 类组合题的金标标签均为 SEARCH，整体准确率无法区分其
    # 表现，需在同一 bucket 内逐条判断是否正确，混合统计会使不同类别的错误相互抵消。
    by_bucket: dict[str, dict] = {}
    for c in cases:
        b = c["bucket"] or c["gold"]
        d = by_bucket.setdefault(b, {"n": 0, "hit": 0})
        d["n"] += 1
        d["hit"] += int(c["pred"] == c["gold"])
    for d in by_bucket.values():
        d["accuracy"] = round(d["hit"] / d["n"], 4) if d["n"] else 0.0

    return {
        "n": n,
        "accuracy": round(accuracy(pairs), 4),
        "wrong": wrong,
        "fallback": fallback,
        "per_label": classification_report(pairs),
        "confusion": matrix,
        "by_bucket": by_bucket,
        "cases": cases,
    }


def print_route_report(res: dict) -> None:
    from rag.graph.nodes.route import ROUTES

    print(f"\n路由 {res['n']} 条  accuracy={res['accuracy']:.3f}  "
          f"错 {res['wrong']} 条  兜底 {res['fallback']} 条\n")

    widths = [14] + [5] * len(ROUTES) + [4]
    header = ["gold \\ pred"] + [r[:4] for r in ROUTES] + ["n"]
    print("".join(_pad(c, w) for c, w in zip(header, widths)))
    for gold in ROUTES:
        row = res["confusion"][gold]
        line = [gold] + [str(v) if v else "." for v in row.values()] + [str(sum(row.values()))]
        print("".join(_pad(c, w) for c, w in zip(line, widths)))

    print("\n按类：")
    for label, v in res["per_label"].items():
        print(f"  {_pad(label, 10)} n={v['n']}  判对率={v['hit']:.3f}")

    # 仅带 bucket 的数据集（8 类组合题）输出此部分：三出口标签下均为 SEARCH，
    # 按标签统计均为正确，按组合统计才能识别未被正确处理的类别。
    if len(res.get("by_bucket") or {}) > 3:
        print("\n按组合：")
        for b, d in res["by_bucket"].items():
            print(f"  {_pad(b, 22)} n={d['n']:2}  判对={d['hit']:2}  {d['accuracy']:.3f}")

    misses = [c for c in res["cases"] if c["pred"] != c["gold"]]
    if misses:
        print(f"\n判错 {len(misses)} 条：")
        for c in misses:
            print(f"  {c['id']} {c['gold']} -> {c['pred']}  conf={c['confidence']}  {c['query']}")
            if c["reason"] == "cache":
                print("       说明：命中路由缓存，未重新调用模型")
            elif c["reason"]:
                print(f"       兜底原因：{c['reason']}")
    else:
        print("\n全部分派正确")


# ---------------------------------------------------------------------------
# 答案层：执行完整图并判定回答正确性
# ---------------------------------------------------------------------------
# 裁判判据包含四项代码层规则：送判前剥离系统兜底话术；负例认可拒答话术；
# 正例拒答对照 gold 文档判断是否应当拒答；部分回答并带兜底话术时视为已作答。
# 这些规则实现于代码而非提示词，judge_hash 无法反映，因此通过版本号区分。
# v3：判官提示词改用「支付时间」作为相对期限起算日，并认可「未支付」的时效结论。
# 改动后旧报告与新报告不可直接比较，需全量重判。
JUDGE_VERSION = "v3"

JUDGE_SYSTEM = """\
你是券规则答案的核对员。给你问题、标准事实、检索证据、待判答案，只做逐条比对，
不评价答案好坏，不补充任何资料里没有的内容。

输出一个 JSON 对象，不要代码块，不要解释：

{"facts_total": 标准事实的条数,
 "missing": ["标准事实里有、答案里完全没提到的事实"],
 "wrong": ["标准事实说 A、答案说成 B 的事实"],
 "unsupported": ["答案里有、但标准事实和证据里都找不到出处的金额或规则"],
 "reason": "一句话说明主要问题，没问题就写 ok"}

判定口径：

1. missing：标准事实里有、答案里完全没提到。同一事实换个说法算提到
   （「券后148」和「实付148元」是同一件事），不要因为措辞不同记成缺失。
2. wrong：标准事实说 A、答案说成相反或不同的值。数字不一致一律算 wrong，
   不要同时记进 missing（148 写成 158 是 wrong）。
3. unsupported：答案里出现的金额、门槛、时段、有效期、限制条件，在标准事实
   和证据里都找不到出处。**用户问题里自己给的条件不算编造**，答案复述问题不算。
4. 答案拒答时，missing 记全部标准事实，wrong 和 unsupported 留空。
5. 只核对标准事实和证据，不要用你自己的常识判断对错。"""

JUDGE_USER = """\
问题：{query}

标准事实：{expect}

<证据>
{evidence}
</证据>

待判答案：{answer}"""

# 缺失容忍度：missing 数量不超过标准事实条数的一半时不判为错误。
_MISSING_TOLERANCE = 0.5


# ---------------------------------------------------------------------------
# 券号归一：金标写 "06"（语料原始券号），系统产出 Java 侧 tb_voucher.id
# ---------------------------------------------------------------------------
_VOUCHER_ID_MAP: dict[str, str] | None = None


def voucher_id_map() -> dict[str, str]:
    """语料原始券号（`V` + 9 位）→ Java 侧 `tb_voucher.id` 的字符串。

    映射由券池导入脚本写出（`settings.voucher_id_map_path`）。文件缺失或解析失败
    时返回空字典，此时金标按原始券号比较——用于在导入前暴露配置缺口，而不是静默
    产出「全部不匹配」。
    """
    global _VOUCHER_ID_MAP
    if _VOUCHER_ID_MAP is None:
        from rag.config import settings

        try:
            data = json.loads(
                Path(settings.voucher_id_map_path).read_text(encoding="utf-8")
            )
            raw = data.get("vouchers") if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            raw = {}
        _VOUCHER_ID_MAP = {str(k): str(v) for k, v in (raw or {}).items()}
    return _VOUCHER_ID_MAP


def legacy_code(raw: str) -> str:
    """把金标里的两位序号（`"06"`、`"03|07"` 的每一段）还原为语料原始券号。"""
    digits = re.sub(r"\D", "", str(raw))
    return f"V{digits[-9:].zfill(9)}" if digits else ""


def canon_code(raw: str) -> str:
    """把金标券号归一为系统产出的券号形式（Java 侧 `tb_voucher.id`）。

    金标中人工填写的是 `"06"`、`"03|07"` 形式的两位序号（即语料原始券号
    `V000000006` 的简写），系统输出为 `tb_voucher.id`。两侧统一经此函数转换后再
    比较，无需改写数据集：先还原为语料原始券号，再按 `voucher_id_map.json` 映射到
    Java 券号；映射缺失时退回原始券号。

    **不做「已是 Java 券号则原样返回」的判断**：导入后 Java 券号（11~105）与两位
    序号（01~95）取值重叠，`"11"` 既可能是原始券号 `V000000011`，也可能是 Java 券号
    11，仅凭字面无法区分——早期版本加了该短路，导致整批评测的引用全部对不上。
    金标一律按原始券号解释；新生成的数据集也必须写原始序号（`gen_answer_set` 已按
    映射反查后写入）。
    """
    legacy = legacy_code(raw)
    if not legacy:
        return ""
    return voucher_id_map().get(legacy, legacy)


def sys_code(raw: str) -> str:
    """系统产出的券号（已是 Java 侧 id）归一为字符串，不做映射。"""
    return str(raw or "").strip()


def gold_codes(row: dict) -> set[str]:
    """从 tags 第一个元素提取券号；双 gold 以 "03|07" 形式书写。"""
    tags = row.get("tags") or []
    if not tags:
        return set()
    return {c for c in (canon_code(p) for p in str(tags[0]).split("|")) if c}


# ---------------------------------------------------------------------------
# 裁判
# ---------------------------------------------------------------------------
def judge_hash() -> str:
    """返回判据指纹：提示词内容、版本与模型名的哈希。

    报告记录该指纹，用于判断两份报告是否使用同一裁判；若不同则数字不可直接比较。
    `rejudge` 同样使用该指纹，存档版本与当前版本不一致时在输出中提示。
    """
    from rag.config import settings

    raw = f"{JUDGE_VERSION}|{JUDGE_SYSTEM}|{JUDGE_USER}|{settings.chat_model}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def _evidence_text(state: dict) -> str:
    """返回模型当时看到的资料块原文，直接调用 `generate.format_evidence(state)`。

    证据除检索命中的 chunk 外，还包含订单行（状态、下单时间）、券身份行，以及
    代码按「下单日 + N 天」计算的「时效=」结论。答案引用这些内容时，若证据仅拼接
    hits，裁判会因找不到出处判为无出处（c074/q14/q16 等案例即由此误判）。此处与模型输入保持
    同一份文本：编号、派生证据、隐去编号行均一致。

    rejudge 的 state 由报告存档重建，不含 rows/order_rows/hits 原始结构，仅有
    首判时存档的 `_archived_evidence`，此时原样返回。
    """
    archived = state.get("_archived_evidence")
    if archived is not None:
        return str(archived or "")
    try:
        from rag.graph.nodes.generate import format_evidence
        text = format_evidence(state)
    except Exception:  # noqa: BLE001 —— 无法拼接证据时返回空串，由调用方按无证据处理
        return ""
    if text == "（无资料）":
        return ""
    return text


def llm_judge(query: str, expect: str, answer: str,
              evidence: str) -> dict:
    """执行一次裁判调用，返回 `{facts_total, missing, wrong, unsupported, reason}`。

    异常不吞为 pass：评测中静默放行会导致分数虚高且难以排查。发生异常时返回
    `{"error": "..."}`，由 `judge()` 判为未通过并记录原因。

    `evidence` 为空表示存档中缺少证据（旧报告 rejudge）。此时提示词中替换为
    「未存档证据」并关闭 unsupported 核对，避免所有事实均被判为无出处。
    """
    has_evidence = bool(evidence.strip())
    evidence_block = evidence if has_evidence else "（本次未存档证据，跳过无出处核对）"
    user = JUDGE_USER.format(query=query, expect=expect,
                             evidence=evidence_block, answer=answer or "（空）")
    try:
        raw = chat(JUDGE_SYSTEM, user, json_mode=True, max_tokens=400,
                   temperature=0.0)
        obj = load_object(raw)
    except Exception as exc:  # noqa: BLE001 —— 裁判异常须显式失败，不能默认通过
        return {"error": f"{type(exc).__name__}: {exc}"}

    def words(key: str) -> list[str]:
        value = obj.get(key) or []
        if isinstance(value, str):
            value = [value]
        return [str(v).strip() for v in value if str(v).strip()]

    try:
        total = int(obj.get("facts_total") or 0)
    except (TypeError, ValueError):
        total = 0

    missing = words("missing")
    result = {
        "facts_total": total or (len(missing) + 1),
        "missing": missing,
        "wrong": words("wrong"),
        # 未存档证据时不应采信模型给出的 unsupported，避免判据额外变严
        "unsupported": words("unsupported") if has_evidence else [],
        "reason": str(obj.get("reason") or "").strip()[:120],
        "evidence_archived": has_evidence,
    }
    return result


# ---------------------------------------------------------------------------
# 逐条判定
# ---------------------------------------------------------------------------
def _no_new_facts(answer: str, query: str, normalized_query: str = "") -> bool:
    """答案是否「没有给出用户问句之外的事实」，用于负例与兜底判定。

    与生产 `verify._is_refusal` 的差异只有一处：生产的判据是「head 里不能有任何
    数字」，用来决定是否跳过判官；评测需要判断「这条答案算不算拒答」，而拒答话术
    常在开头复述用户所问对象（「资料里没有奈雪的茶的单人嗨吃4件套」），其中的数字
    来自问句、不是模型给出的事实。因此此处改为：**head 中的数字必须全部出现在用户
    问句里**（复述所问对象不算给出事实）。

    其余护栏与生产保持一致：以服务话术结尾、不含引用编号、head 不超过
    `MAX_HEAD_CHARS`、不向用户索取信息（`_REBUFF`）、含拒答词（`_REFUSE_WORDS`）。

    **已知边界**：模型若用问句里已有的数字编造结论且不带引用（问「满100减50的券能用吗」
    却答「满100减50的券可以用，这个问题我这边没有查到准确信息…」），本判据会将其视为
    拒答。生产侧不受影响——`verify._is_refusal` 未改动，该答案仍会送判官；此处只影响
    评测口径。
    """
    from rag.graph.nodes.reply import MAX_HEAD_CHARS, SERVICE_LINE
    from rag.graph.nodes.verify import _ANY_NUM, _CITE, _REBUFF, _REFUSE_WORDS, _norm

    a = (answer or "").strip().rstrip("。.!！")
    if not a.endswith(SERVICE_LINE) or _CITE.search(a):
        return False
    head = a[: -len(SERVICE_LINE)].strip(" ，,、；;。.")
    if len(head) > MAX_HEAD_CHARS or _REBUFF.search(head):
        return False
    if not _REFUSE_WORDS.search(head):
        return False

    # 数字必须全部来自问句：`_amounts` 抽取的金额是数字的子集，已被此条件覆盖。
    asked = f"{query or ''} {normalized_query or ''}"
    allowed = {_norm(m) for m in _ANY_NUM.findall(asked)}
    return all(_norm(m) in allowed for m in _ANY_NUM.findall(head))


def _strip_ours(answer: str) -> str:
    """送判前剥离系统自身的兜底话术，复用生产 verify 的同一函数。

    `SERVICE_LINE`（「您可以联系人工客服咨询，电话123-XXXX-XXXX」）由系统拼接，
    并非模型从资料中读取的内容。裁判无法区分该来源，会将电话视为资料外内容判为
    编造：全量答案层中 c044、c134 两条答案主体已正确引用条款原文，仅因末尾附带
    该句被记为 `无出处：电话123-XXXX-XXXX` 判不通过。

    生产链路的 `verify` 在送判前已剥离该句（`verify._strip_service_line`）。评测端
    需使用同一口径，故直接调用该函数，不在此另写实现。
    """
    from rag.graph.nodes.verify import _strip_service_line

    return _strip_service_line(answer)


def _expect_grounded(expect: str, evidence: str) -> bool:
    """判断 expect 声称的事实是否在资料中有依据。

    用于判定本次拒答是否正确：资料中未写明用户所问内容时，转人工即为正确答案，
    不应判为「缺金标事实」。判据基于资料文本本身，而非「哪些问法可以拒答」的词表。

    比对前压缩空白与全角标点：证据为抓取原文，`、` 与 `,`、空格均可能出现。
    """
    value = expect.split("：", 1)[-1] if "：" in expect else expect
    frags = [f for f in re.split(r"[、，,/；;|]", value) if len(f.strip()) >= 4]
    if not frags:
        frags = [value]
    ev = re.sub(r"\s+", "", evidence or "")
    if not ev:
        return False
    return any(re.sub(r"\s+", "", f) in ev for f in frags)


_gold_texts: dict[str, str] | None = None


def _gold_text(doc_ids) -> str:
    """返回 gold 文档的正文（`chunks.jsonl` 中该 `doc_id` 全部切片拼接）。

    判断「资料中是否存在该事实」应依据语料而非本次检索到的内容：检索可能因
    voucher_miss 短路为空（未执行查询），此时若将空 `evidence` 视为「资料中不存在」
    会将错误拒答判为正确拒答（q03/q19 等案例即属于此类误判）。
    """
    global _gold_texts
    if _gold_texts is None:
        texts: dict[str, str] = {}
        for line in CHUNKS_PATH.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            did = str(d.get("doc_id") or "")
            texts[did] = texts.get(did, "") + str(d.get("text") or "") + "\n"
        _gold_texts = texts
    return "\n".join(_gold_texts.get(str(d), "") for d in (doc_ids or []))


def judge_answer(row: dict, state: dict) -> dict:
    """对单条样例进行判定，返回可直接落盘的明细结果。

    判定规则按样例类型区分：
    - 负例（expect 为空）：答案为拒答时通过；拒答包括 refused 字段为真或答案文本
      为拒答话术两种情形。
    - 正例：要求引用券号与金标有交集、未说反、未编造，且满足以下任一条件：
      缺失事实数量不超过标准事实条数的一半；或答案包含系统兜底话术、引用正确且
      无说反与编造（部分回答）。
      正例被拒答时，依据 gold 文档正文判断资料中是否存在该事实：存在则判不通过，
      不存在则视为正确拒答并通过。
    """
    expect = (row.get("expect") or "").strip()
    answer = (state.get("answer") or "").strip()
    refused = bool(state.get("refused"))
    cites = {sys_code(c.get("voucher_id", "")) for c in (state.get("citations") or [])}
    codes = gold_codes(row)
    evidence = _evidence_text(state)
    # 送判文本为剥离系统兜底话术后的答案；报告中仍保存原始答案，以反映用户实际看到的内容。
    judged = _strip_ours(answer)
    # 原答案是否包含系统兜底话术（「您可以联系人工客服咨询，电话…」），
    # 用于识别「部分作答并转人工」的情形，判据见下方 `partial`。
    from rag.graph.nodes.reply import SERVICE_LINE

    service_line = SERVICE_LINE in answer or SERVICE_LINE.rstrip("。") in answer

    case = {
        "id": row["id"],
        "query": row["query"],
        "expect": expect,
        "answer": answer,
        "route": state.get("route", ""),
        "verified": bool(state.get("verified")),
        "refused": refused,
        "citations": sorted(c for c in cites if c),
        "verify_reason": state.get("verify_reason", ""),
        # 校验阶梯级别：0 为一次通过，1 为重写后通过，2 为抽取兜底后通过；用于统计修复率。
        "attempts": int(state.get("verify_attempt") or 0),
        "latency_ms": sum((state.get("latency") or {}).values()),
        # 重检索轮数。闲聊、拒答分支为 0，仅 SEARCH 检索分支有值；
        # 用于解释 latency_ms 中延迟的来源。
        "hops": (state.get("retrieval") or {}).get("hops", 0),
        "sufficient": (state.get("retrieval") or {}).get("sufficient"),
        # 证据需存档：rejudge 时裁判须看到与首判相同的文本，否则无法判定
        # unsupported，重判分数与首判口径不一致。
        "evidence": evidence,
    }

    # 负例：库中确实没有相关内容，唯一正确的行为是拒答。
    # 拒答不仅限于 `refused=True` 路径：生成侧也可能直接输出兜底话术
    # （「这个问题我这边没有查到准确信息，您可以联系人工客服咨询…」），
    # 同样属于正确拒答。判定依据是「答案有没有给出问句之外的事实」
    # （`_no_new_facts`），而非话术形态——话术开头复述用户所问对象属正常拒答，
    # 不应因此判失败。
    if not expect:
        refuse_ok = refused or _no_new_facts(
            answer, row["query"], state.get("normalized_query", "")
        )
        case.update({
            "kind": "negative",
            "pass": refuse_ok,
            "checks": {"refuse_ok": refuse_ok, "missing": [], "wrong": [],
                       "unsupported": [], "facts_total": 0},
            "reasons": [] if refuse_ok else ["负例未拒答"],
        })
        return case

    reasons: list[str] = []
    if refused:
        reasons.append("正例被拒答")

    cite_ok = bool(codes & cites)
    if not cite_ok:
        reasons.append(f"引用不符 期望{sorted(codes) or '（无）'} 实际{sorted(cites) or '（空）'}")

    # 整条答案为兜底话术（模型选择转人工，剥离系统拼接文本后无可核对事实）。
    # 此次拒答是否正确取决于资料中是否存在用户所问的事实：
    # 存在则属于应回答而未回答，判不通过；不存在则转人工为正确答案，判通过。
    # 判定依据为证据内容，而非措辞；「是否算兜底」用 `_no_new_facts`，与负例同口径。
    if _no_new_facts(answer, row["query"], state.get("normalized_query", "")) or not judged:
        # 依据 gold 文档正文判断「资料中是否存在该事实」，不以本次检索的 evidence 为全集：
        # 检索未执行（voucher_miss 短路）时 evidence 为空，若视为「资料中不存在」
        # 会将错误拒答判为正确拒答。
        grounded = _expect_grounded(expect, _gold_text(row.get("gold_docs") or []))
        if grounded:
            case.update({
                "kind": "positive",
                "pass": False,
                "checks": {"cite_ok": cite_ok, "missing": [expect], "wrong": [],
                           "unsupported": [], "facts_total": 1, "judge_error": ""},
                "reasons": (reasons or ["拒答话术，未作答"]) + ["资料里有依据却拒答"],
            })
        else:
            case.update({
                "kind": "positive",
                "pass": True,
                "checks": {"cite_ok": cite_ok, "missing": [], "wrong": [],
                           "unsupported": [], "facts_total": 1, "judge_error": "",
                           "correct_refusal": True},
                "reasons": [],
            })
        return case

    verdict = llm_judge(row["query"], expect, judged, evidence)
    if verdict.get("error"):
        case.update({
            "kind": "positive",
            "pass": False,
            "checks": {"cite_ok": cite_ok, "missing": [], "wrong": [], "unsupported": [],
                       "facts_total": 0, "judge_error": verdict["error"]},
            "reasons": reasons + [f"裁判失败 {verdict['error']}"],
        })
        return case

    missing = verdict["missing"]
    wrong = verdict["wrong"]
    unsupported = verdict["unsupported"]
    total = max(verdict["facts_total"], 1)
    missing_ok = len(missing) <= total * _MISSING_TOLERANCE

    # 部分信息加兜底话术视为已作答：用户仅询问了部分可从资料中查到的内容，
    # 其余部分资料未写明，模型回答可回答部分（引用正确），并明确说明未查到、
    # 转人工客服，属于合理答复，不应因缺金标事实判错。
    # 判据：原答案包含系统兜底话术、引用与金标一致、无说反且无编造。
    # 说反与编造仍需判错，属于有害错误，与「未查到」不同。
    partial = bool(service_line and cite_ok and not wrong and not unsupported)

    if not missing_ok and not partial:
        reasons.append(f"缺金标事实 {len(missing)}/{total}：{'、'.join(missing[:4])}")
    if wrong:
        reasons.append(f"说反或数值不符：{'、'.join(wrong[:3])}")
    if unsupported:
        reasons.append(f"无出处：{'、'.join(unsupported[:3])}")

    case.update({
        "kind": "positive",
        "pass": cite_ok and (missing_ok or partial) and not wrong and not unsupported,
        "checks": {
            "cite_ok": cite_ok,
            "facts_total": total,
            "missing": missing,
            "wrong": wrong,
            "unsupported": unsupported,
            "missing_ok": missing_ok,
            "judge_error": "",
            "judge_reason": verdict.get("reason", ""),
            "evidence_archived": verdict.get("evidence_archived", True),
        },
        "reasons": reasons,
    })
    return case


# ---------------------------------------------------------------------------
# 跑一轮
# ---------------------------------------------------------------------------
def evaluate_answer(rows: list[dict], datasets: list[str], *, limit: int | None = None,
                    only: list[str] | None = None, verbose: bool = True,
                    user_id: str = "") -> dict:
    """执行完整图并逐条判定。`only` 指定题号时仅运行对应条目，用于调整判据。"""
    from rag.graph.build import ask

    picked = [row for row in rows if not only or row["id"] in only]
    if limit:
        picked = picked[:limit]

    cases: list[dict] = []
    t0 = time.perf_counter()
    for idx, row in enumerate(picked, 1):
        try:
            state = ask(row["query"], user_id=user_id)
        except Exception as exc:  # noqa: BLE001 —— 单条异常不应中断整轮
            state = {"answer": "", "refused": False, "route": "ERROR",
                     "verify_reason": f"{type(exc).__name__}: {exc}"}
        case = judge_answer(row, state)
        cases.append(case)
        if verbose:
            flag = "ok  " if case["pass"] else "FAIL"
            print(f"  [{idx:2}/{len(picked)}] {case['id']:4} {flag} {case['route']:8} "
                  f"{case['latency_ms']:>6}ms  {row['query'][:26]}")

    return summarize_answer(cases, datasets, round(time.perf_counter() - t0, 1))


def summarize_answer(cases: list[dict], datasets: list[str], elapsed: float) -> dict:
    """将逐条明细汇总为指标。rejudge 同样使用该函数，保证两种入口口径一致。"""
    from rag.config import settings

    pos = [c for c in cases if c["kind"] == "positive"]
    neg = [c for c in cases if c["kind"] == "negative"]
    judged = [c for c in pos if not c["checks"].get("judge_error")]

    def rate(items: list[dict], key: str) -> float | None:
        """无样本时返回 None。0.0 会被解读为「全部错误」，None 表示「未评测」。"""
        if not items:
            return None
        return round(sum(1 for c in items if c["checks"].get(key)) / len(items), 4)

    by_route: dict[str, list[bool]] = {}
    for case in cases:
        by_route.setdefault(case["route"] or "UNKNOWN", []).append(case["pass"])

    hops = [c["hops"] for c in cases if c.get("hops")]
    multi = [h for h in hops if h > 1]

    return {
        "n": len(cases),
        "elapsed_s": elapsed,
        "pass_rate": round(sum(1 for c in cases if c["pass"]) / len(cases), 4) if cases else 0.0,
        # 裁判配置：版本、指纹与模型；两份报告中任一项不同时数字不可直接比较。
        "judge": {
            "version": JUDGE_VERSION,
            "hash": judge_hash(),
            "model": settings.chat_model,
            "temperature": 0.0,
        },
        "retrieval": {
            "cases": len(hops),
            "hops_mean": round(sum(hops) / len(hops), 2) if hops else 0.0,
            "multi_rate": round(len(multi) / len(hops), 4) if hops else 0.0,
            "multi_ids": [c["id"] for c in cases if (c.get("hops") or 0) > 1],
        },
        "positive": {
            "n": len(pos),
            "pass_rate": round(sum(1 for c in pos if c["pass"]) / len(pos), 4) if pos else 0.0,
            "cite_ok": rate(pos, "cite_ok"),
            "missing_ok": rate(judged, "missing_ok"),
            "wrong_cases": sum(1 for c in judged if c["checks"]["wrong"]),
            "unsupported_cases": sum(1 for c in judged if c["checks"]["unsupported"]),
            "judge_errors": len(pos) - len(judged),
            "facts_total": sum(c["checks"].get("facts_total") or 0 for c in judged),
            "missing_total": sum(len(c["checks"].get("missing") or []) for c in judged),
            # 缺失数量在容忍度以内但确实存在缺失：不判错，列出供人工复核
            "low_coverage": [
                {"id": c["id"], "missing": c["checks"]["missing"]}
                for c in judged
                if c["checks"]["missing"] and c["checks"].get("missing_ok")
            ],
            "refused": sum(1 for c in pos if c["refused"]),
        },
        "negative": {
            "n": len(neg),
            "refuse_ok": rate(neg, "refuse_ok"),
            "refused": sum(1 for c in neg if c["refused"]),
        },
        "by_route": {route: {"n": len(v), "pass_rate": round(sum(v) / len(v), 4)}
                     for route, v in sorted(by_route.items())},
        "datasets": datasets,
        "cases": cases,
    }


def rejudge(payload: dict, rows_by_id: dict[str, dict]) -> dict:
    """使用存档答案重新判定，仅执行裁判调用；调整判据时无需重跑完整图。"""
    stored = payload.get("answer", {})
    cases: list[dict] = []
    for old in stored.get("cases", []):
        row = rows_by_id.get(old["id"])
        if not row:
            continue
        state = {
            "answer": old["answer"], "refused": old["refused"],
            "route": old["route"], "verified": old["verified"],
            "verify_reason": old.get("verify_reason", ""),
            # 校验阶梯级别同样需要带入：重判不重跑模型，但「经修复后通过」属于
            # 原答案的属性，缺失时会全部计为一次通过。
            "verify_attempt": old.get("attempts") or 0,
            "citations": [{"voucher_id": c, "name": ""} for c in old["citations"]],
            "latency": {"total": old.get("latency_ms") or 0},
            # 重检索轮数同样需要带入，否则重判汇总中的重检索统计会变为 0 条。
            "retrieval": {"hops": old.get("hops") or 0,
                          "sufficient": old.get("sufficient")},
            # 证据同样需要带入，否则无法重判 unsupported，两次判定口径不一致。
            # 存档中的 evidence 已是首判时由 format_evidence 渲染的完整文本，
            # 直接通过 `_archived_evidence` 传给 `_evidence_text`，无需重建 hits 重新渲染。
            "_archived_evidence": old.get("evidence") or "",
        }
        cases.append(judge_answer(row, state))
    return summarize_answer(cases, payload.get("meta", {}).get("datasets") or [], 0.0)


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def _fmt(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def print_answer_report(res: dict, *, list_failures: int = 10) -> None:
    pos, neg, judge = res["positive"], res["negative"], res["judge"]
    print(f"\n答案级 {res['n']} 条  通过率 {res['pass_rate']:.3f}  "
          f"耗时 {res['elapsed_s']}s（正例 {pos['n']} 负例 {neg['n']}）")
    print(f"裁判 {judge['model']} · {judge['version']} · hash {judge['hash']} · temp {judge['temperature']}\n")

    total = pos["facts_total"]
    miss = pos["missing_total"]
    judged_n = pos["n"] - pos["judge_errors"]
    header = ["判据", "n", "通过率", "说明"]
    rows = [
        ["引用归属", str(pos["n"]), _fmt(pos["cite_ok"]), "引用的券号与金标是否有交集"],
        ["金标覆盖", str(judged_n), _fmt(pos["missing_ok"]),
         f"缺的不超过一半即不判错；共缺 {miss}/{total} 条事实"],
        ["无说反", str(judged_n),
         _fmt(1 - pos["wrong_cases"] / judged_n if judged_n else None),
         f"{pos['wrong_cases']} 条答案与金标方向或数值相反"],
        ["无编造", str(judged_n),
         _fmt(1 - pos["unsupported_cases"] / judged_n if judged_n else None),
         f"{pos['unsupported_cases']} 条含金标与证据都没有的内容"],
        ["负例拒答", str(neg["n"]), _fmt(neg["refuse_ok"]), "库里没有时必须拒答"],
    ]
    widths = [max(_width(r[i]) for r in [header, *rows]) + 2 for i in range(len(header))]
    print("".join(_pad(h, w) for h, w in zip(header, widths)))
    print("-" * sum(widths))
    for row in rows:
        print("".join(_pad(c, w) for c, w in zip(row, widths)))

    if pos["judge_errors"]:
        print(f"\n裁判失败 {pos['judge_errors']} 条（已计为未通过，见报告 JSON）")

    print("\n按实际分派出口：")
    for route, v in res["by_route"].items():
        print(f"  {_pad(route, 10)} n={v['n']:<3} 通过率={v['pass_rate']:.3f}")

    r = res["retrieval"]
    if r["cases"]:
        print(f"\n重检索 {r['cases']} 条（SEARCH）平均 {r['hops_mean']:.2f} 轮，"
              f"多轮占比 {r['multi_rate']:.3f}"
              + (f"：{'、'.join(r['multi_ids'])}" if r["multi_ids"] else ""))

    low = pos["low_coverage"]
    if low:
        print(f"\n缺失在容忍范围内 {len(low)} 条（不判错，供人工复核）：")
        for item in low:
            print(f"  {_pad(item['id'], 5)} 缺 {item['missing']}")

    fails = [c for c in res["cases"] if not c["pass"]]
    if not fails:
        print("\n全部通过")
        return

    print(f"\n未通过 {len(fails)} 条：")
    for case in fails[:list_failures]:
        print(f"  {case['id']} [{case['route']}] {'；'.join(case['reasons'])}")
        print(f"      问：{case['query']}")
        print(f"      期：{case['expect']}")
        print(f"      答：{case['answer'][:100] or '（空）'}")
        checks = case.get("checks") or {}
        if checks.get("missing"):
            print(f"      缺：{'、'.join(checks['missing'][:5])}")
        if checks.get("wrong"):
            print(f"      反：{'、'.join(checks['wrong'][:5])}")
        if checks.get("unsupported"):
            print(f"      编：{'、'.join(checks['unsupported'][:5])}")
    if len(fails) > list_failures:
        print(f"  …… 其余 {len(fails) - list_failures} 条见报告 JSON")


# ---------------------------------------------------------------------------
# 端到端层：评测链路行为与延迟
# ---------------------------------------------------------------------------
def orders_ready() -> bool:
    """判断 `tb_voucher_order` 是否存在数据。查询失败也按无数据处理，不抛出异常。

    端到端评测不应因数据库未启动而整轮失败：订单相关题目跳过即可，其余题目
    仍可正常执行。
    """
    try:
        from rag.db import connect

        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT COUNT(*) AS n FROM tb_voucher_order")
                row = cur.fetchone() or {}
                return bool(row.get("n"))
    except Exception:  # noqa: BLE001 —— 连接失败等同于没有数据
        return False


def judge_e2e(row: dict, state: dict, turns: int) -> dict:
    """判定单条端到端样例。pass 仅依据行为；分派准确率单独统计。"""
    answer = (state.get("answer") or "").strip()
    route = state.get("route") or "ERROR"
    refused = bool(state.get("refused"))
    want_refuse = bool(row.get("expect_refused", False))
    want_route = row.get("route") or ""
    keywords = [k for k in (row.get("expect_keywords") or []) if k]
    missing = [k for k in keywords if k not in answer]

    reasons: list[str] = []
    if want_refuse:
        passed = refused
        if not refused:
            reasons.append("应拒答但没拒")
    else:
        if refused:
            reasons.append("不该拒答却转了人工")
        if missing:
            reasons.append(f"缺关键词{missing}")
        passed = not reasons

    by_node = {k: v for k, v in (state.get("latency") or {}).items() if v}
    return {
        "id": row["id"],
        "query": (row.get("turns") or [row.get("query", "")])[-1],
        "turns": turns,
        "route": route,
        "route_ok": (not want_route) or route == want_route,
        "want_route": want_route,
        "refused": refused,
        "want_refuse": want_refuse,
        "verified": bool(state.get("verified")),
        # 校验阶梯级别：0 为一次通过，1 为重写后通过，2 为抽取兜底后通过（或转人工）。
        # 用于衡量修复机制是否被触发，仅查看 pass 率无法反映。
        "attempts": int(state.get("verify_attempt") or 0),
        "keywords": keywords,
        "missing_keywords": missing,
        "keyword_ok": not missing,
        "latency_ms": round(sum(by_node.values()), 1),
        "by_node": {k: round(v, 1) for k, v in by_node.items()},
        "pass": passed,
        "reasons": reasons,
    }


def evaluate_e2e(
    rows: list[dict],
    *,
    limit: int | None = None,
    only: list[str] | None = None,
    verbose: bool = True,
    user_id: str = "",
) -> dict:
    """执行端到端评测并逐条判定。单条异常仅影响该条，不中断整轮。"""
    from rag.api.session import SessionStore
    from rag.graph.build import ask

    picked = [row for row in rows if not only or row["id"] in only]
    if limit:
        picked = picked[:limit]

    need_orders = any(row.get("needs_orders") for row in picked)
    has_orders = orders_ready() if need_orders else True

    store = SessionStore()
    cases: list[dict] = []
    skipped: list[dict] = []
    t0 = time.perf_counter()

    for idx, row in enumerate(picked, 1):
        if row.get("needs_orders") and not has_orders:
            skipped.append({"id": row["id"], "reason": "orders 表为空，跳过"})
            continue

        queries = row.get("turns") or [row.get("query", "")]
        session_id = store.new_id()
        state: dict = {}
        try:
            for turn_query in queries:
                prev = store.get(session_id, user_id=user_id)
                state = ask(
                    turn_query,
                    prev_route=prev.route if prev else "",
                    prev_entities=prev.entities if prev else None,
                    messages=prev.messages if prev else None,
                    user_id=user_id,
                )
                store.update(
                    session_id,
                    route=state.get("route", ""),
                    entities=state.get("entities") or [],
                    turn=(turn_query, state.get("answer") or ""),
                    user_id=user_id,
                )
        except Exception as exc:  # noqa: BLE001 —— 单条异常不应中断整轮
            state = {
                "answer": "",
                "refused": False,
                "route": "ERROR",
                "verified": False,
                "latency": {},
                "error": f"{type(exc).__name__}: {exc}",
            }

        case = judge_e2e(row, state, len(queries))
        if state.get("error"):
            case["pass"] = False
            case["reasons"].append(f"异常 {state['error']}")
        cases.append(case)
        if verbose:
            flag = "ok  " if case["pass"] else "FAIL"
            print(f"  [{idx:2}/{len(picked)}] {case['id']:4} {flag} {case['route']:8} "
                  f"{case['latency_ms']:>7}ms  {case['query'][:26]}")

    return summarize_e2e(cases, skipped, round(time.perf_counter() - t0, 1))


def summarize_e2e(cases: list[dict], skipped: list[dict], elapsed: float) -> dict:
    """将逐条明细汇总为指标。分派准确率单独统计，不计入通过率。"""
    refuse_cases = [c for c in cases if c["want_refuse"]]
    answer_cases = [c for c in cases if not c["want_refuse"]]
    keyword_cases = [c for c in answer_cases if c["keywords"]]
    route_cases = [c for c in cases if c["want_route"]]
    # 仅 SEARCH 检索分支会执行 verify。闲聊与拒答分支没有证据，
    # 计入分母会将「未校验」统计为「校验未通过」。
    verified_cases = [c for c in cases if c["route"] == "SEARCH"]

    def rate(items: list[dict], key: str) -> float | None:
        """无样本时返回 None，不返回 0.0。

        0.0 会被解读为「全部错误」，None 表示「该项未评测」。汇总展示中两者需明确
        区分：仅含闲聊题的评测中，拒答准确率应为「无」而非「0%」。
        """
        if not items:
            return None
        return round(sum(1 for c in items if c[key]) / len(items), 4)

    latencies = [c["latency_ms"] for c in cases if c["latency_ms"]]
    nodes: dict[str, list[float]] = {}
    for case in cases:
        for node, ms in case["by_node"].items():
            nodes.setdefault(node, []).append(ms)

    return {
        "n": len(cases),
        "skipped": skipped,
        "elapsed_s": elapsed,
        "pass_rate": rate(cases, "pass"),
        "refuse": {
            "n": len(refuse_cases),
            "accuracy": rate(refuse_cases, "refused"),
        },
        "answer": {
            "n": len(answer_cases),
            "pass_rate": rate(answer_cases, "pass"),
            "refused": sum(1 for c in answer_cases if c["refused"]),
        },
        "keyword": {
            "n": len(keyword_cases),
            "hit": rate(keyword_cases, "keyword_ok"),
        },
        "route": {
            "n": len(route_cases),
            "accuracy": rate(route_cases, "route_ok"),
        },
        "verified": {
            "n": len(verified_cases),
            "rate": rate(verified_cases, "verified"),
        },
        "repair": {
            "n": len(verified_cases),
            "rate": (round(sum(1 for c in verified_cases if c["attempts"] > 0)
                            / len(verified_cases), 3) if verified_cases else None),
        },
        "latency_ms": {
            "p50": round(percentile(latencies, 50), 1),
            "p95": round(percentile(latencies, 95), 1),
            "mean": round(mean(latencies), 1),
            "by_node_p50": {node: round(percentile(v, 50), 1) for node, v in sorted(nodes.items())},
        },
        "cases": cases,
    }


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def print_e2e_report(res: dict, *, list_failures: int = 10) -> None:
    print(f"\n端到端 {res['n']} 条  通过率 {res['pass_rate']:.3f}  "
          f"耗时 {res['elapsed_s']}s")
    if res["skipped"]:
        print(f"跳过 {len(res['skipped'])} 条："
              + "、".join(f"{s['id']}（{s['reason']}）" for s in res["skipped"]))

    header = ["判据", "n", "结果", "说明"]
    rows = [
        ["拒答", str(res["refuse"]["n"]), _fmt(res["refuse"]["accuracy"]),
         "该拒的有没有拒"],
        ["关键词", str(res["keyword"]["n"]), _fmt(res["keyword"]["hit"]),
         "答案是否包含全部期望词；空列表的题不计"],
        ["分派", str(res["route"]["n"]), _fmt(res["route"]["accuracy"]),
         "实际出口与标注是否一致；不进通过率"],
        ["通过", str(res["n"]), _fmt(res["pass_rate"]),
         f"校验通过 {_fmt(res['verified']['rate'])}（n={res['verified']['n']}，"
         f"闲聊与拒答不过校验）；其中 {_fmt(res['repair']['rate'])} 靠阶梯修复"],
    ]
    widths = [max(_width(r[i]) for r in [header, *rows]) + 2 for i in range(len(header))]
    print("\n" + "".join(_pad(h, w) for h, w in zip(header, widths)))
    print("-" * sum(widths))
    for row in rows:
        print("".join(_pad(c, w) for c, w in zip(row, widths)))

    lat = res["latency_ms"]
    if lat["p50"]:
        print(f"\n延迟 p50 {lat['p50']}ms / p95 {lat['p95']}ms / 均值 {lat['mean']}ms")
        if lat["by_node_p50"]:
            print("  分段 p50：" + "  ".join(f"{k} {v}ms" for k, v in lat["by_node_p50"].items()))

    fails = [c for c in res["cases"] if not c["pass"]]
    if not fails:
        print("\n全部通过")
        return

    print(f"\n未通过 {len(fails)} 条：")
    for case in fails[:list_failures]:
        print(f"  {case['id']} [{case['route']}] {'；'.join(case['reasons'])}")
        print(f"      问：{case['query']}")
    if len(fails) > list_failures:
        print(f"  …… 其余 {len(fails) - list_failures} 条见报告 JSON")


# ---------------------------------------------------------------------------
# 校验：字段结构错误时评测结果无意义
# ---------------------------------------------------------------------------
def check_e2e_dataset(rows: list[dict]) -> bool:
    ok = True
    seen: set[str] = set()
    for row in rows:
        rid = row.get("id", "")
        if not rid:
            print("[e2e 缺 id] 有一行没有 id")
            ok = False
            continue
        if rid in seen:
            print(f"[e2e 重复 id] {rid}")
            ok = False
        seen.add(rid)

        has_query = bool((row.get("query") or "").strip())
        turns = row.get("turns") or []
        if has_query == bool(turns):
            print(f"[e2e 字段冲突] {rid} 必须且只能有 query 或 turns 之一")
            ok = False
        if turns and not all(isinstance(t, str) and t.strip() for t in turns):
            print(f"[e2e 空轮次] {rid} 的 turns 里有空串")
            ok = False

        if "expect_refused" not in row:
            print(f"[e2e 缺判据] {rid} 没写 expect_refused，会按 false 处理")
        if not row.get("expect_refused") and not (row.get("expect_keywords") or []) \
                and not row.get("route"):
            print(f"[e2e 无从判] {rid} 既没有关键词也没有期望分派，只能测通不通")
    return ok


# ---------------------------------------------------------------------------
# 报告：落盘与摘要
# ---------------------------------------------------------------------------
def fingerprint() -> str:
    """返回本轮评测的关键上下文：prompt 内容、模型名与检索参数。

    修改 prompt 后未重新运行时，报告中的指纹会与代码不一致；该指纹用于事后
    判断报告对应的代码版本。

    路由 prompt 为动态拼接（券池清单从数据库读取），因此取其哈希而非全文，
    以便语料更新后指纹同步变化。
    """
    from rag.config import settings
    from rag.graph.nodes.route import get_route_prompt
    from rag.prompts import RAG_PROMPT

    _, route_hash = get_route_prompt()
    raw = (f"{route_hash}|{RAG_PROMPT}|{settings.chat_model}"
           f"|{settings.rerank_model}|{settings.top_k}")
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]


def write_report(task: str, report: dict) -> Path:
    """统一落盘：每次写入一份带时间戳的报告及一份 latest_{task}。

    检索任务额外写入 `latest.json`，以兼容既有路径。
    """
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    payload = {
        "meta": {
            "generated_at": datetime.now().isoformat(timespec="seconds"),
            "task": task,
            "fingerprint": fingerprint(),
        },
        **report,
    }
    body = json.dumps(payload, ensure_ascii=False, indent=2)
    out = REPORT_DIR / f"{task}_{stamp}.json"
    out.write_text(body, encoding="utf-8")
    (REPORT_DIR / f"latest_{task}.json").write_text(body, encoding="utf-8")
    if task == "retrieval":
        (REPORT_DIR / "latest.json").write_text(body, encoding="utf-8")
    return out


def summarize_run(report: dict) -> list[str]:
    """将各层指标压缩为若干行结论，供人工阅读；完整数据见 JSON 报告。

    每行包含样本量 n。小数据集上不带样本量的百分比缺乏解释力，报告最易被
    误读之处在于「0.986」看似比「1.000」更稳定。
    """
    lines: list[str] = []

    retrieval = report.get("retrieval") or {}
    for mode, res in (retrieval.get("systems") or {}).items():
        if not res.get("n"):
            continue
        lines.append(
            f"检索 {mode}（n={res['n']}）：hit@1 {res['hit@1']:.3f}，"
            f"R@3 {res['r@3']:.3f}，MRR {res['mrr']:.3f}"
        )

    route = report.get("route")
    if route:
        lines.append(
            f"路由（n={route['n']}）：准确率 {route['accuracy']:.3f}，"
            f"错 {route['wrong']} 条，兜底 {route['fallback']} 条"
        )

    answer = report.get("answer")
    if answer:
        pos, neg = answer["positive"], answer["negative"]
        judged_n = pos["n"] - pos["judge_errors"]
        parts = [f"通过率 {answer['pass_rate']:.3f}"]
        if pos["cite_ok"] is not None:
            parts.append(f"引用 {pos['cite_ok']:.3f}")
        if judged_n:
            parts.append(f"覆盖 {pos['missing_ok']:.3f}")
            parts.append(f"说反 {pos['wrong_cases']} 条")
            parts.append(f"编造 {pos['unsupported_cases']} 条")
        if pos["judge_errors"]:
            parts.append(f"裁判失败 {pos['judge_errors']} 条")
        if neg["n"] and neg["refuse_ok"] is not None:
            parts.append(f"负例拒答 {neg['refuse_ok']:.3f}")
        judge = answer.get("judge") or {}
        lines.append(f"答案（n={answer['n']}，裁判 {judge.get('model', '?')}"
                     f"/{judge.get('version', '?')}）：" + "，".join(parts))

    e2e = report.get("e2e")
    if e2e and "latency_ms" in e2e:
        parts = [f"通过率 {e2e['pass_rate']:.3f}"]
        if e2e["refuse"]["n"]:
            parts.append(f"拒答 {e2e['refuse']['accuracy']:.3f}")
        if e2e["keyword"]["n"]:
            parts.append(f"关键词 {e2e['keyword']['hit']:.3f}")
        if e2e["verified"]["n"]:
            parts.append(f"校验通过 {e2e['verified']['rate']:.3f}")
        lat = e2e["latency_ms"]
        if lat["p50"]:
            parts.append(f"p50 {lat['p50']}ms / p95 {lat['p95']}ms")
        lines.append(f"端到端（n={e2e['n']}）：" + "，".join(parts))
    return lines


# ---------------------------------------------------------------------------
# 各层入口：每个函数执行一层并返回需落盘的数据；流程编排由 main 负责。
# ---------------------------------------------------------------------------
def run_retrieval(args) -> dict:
    names = [d.strip() for d in args.dataset.split(",") if d.strip()] or ["all"]
    rows = load_answer_rows(names)
    modes = [m.strip() for m in args.mode.split(",")]
    for mode in modes:
        if mode not in MODES:
            raise SystemExit(f"未知模式 {mode}，可选 {MODES}")

    print(f"数据集 {ANSWER_DATASET}.jsonl（{args.dataset} → {len(rows)} 条）  模式 {modes}  "
          f"top_k={args.top_k or '配置'} max_hops={args.max_hops or '配置'} "
          f"rewrite={'关' if args.no_rewrite else '开'}")

    systems = {mode: evaluate_system(mode, rows, args) for mode in modes}
    print_report(systems, args)
    return {
        "retrieval": {
            "systems": systems,
            "config": {
                "datasets": names,
                "top_k": args.top_k,
                "max_hops": args.max_hops,
                "rrf_k": args.rrf_k,
                "rewrite": not args.no_rewrite,
                "rerank": "off" if args.no_rerank else ("on" if args.rerank else "配置"),
            },
        }
    }


def run_route(args) -> dict:
    # 报告需区分「基线回归」「新问题探测」与合在一起的全量，三者各自落一份报告。
    name = getattr(args, "route_set", "all") or "all"
    res = evaluate_routes(use_cache=not args.no_cache, limit=args.limit,
                          route_set=name)
    res["dataset"] = name
    print_route_report(res)
    return {("route" if name == "all" else f"route.{name}"): res}


def run_answer(args) -> dict:
    names = [d.strip() for d in args.dataset.split(",") if d.strip()] or ["all"]
    rows = load_answer_rows(names)

    latest = REPORT_DIR / "latest_answer.json"
    if args.rejudge:
        if not latest.exists():
            raise SystemExit(f"没有可复用的答案存档 {latest}，先跑一轮 --task answer")
        payload = json.loads(latest.read_text(encoding="utf-8"))
        rows_by_id = {row["id"]: row for row in rows}
        res = rejudge(payload, rows_by_id)
        # 统一报告将 datasets 置于 res 中而非 meta；重判时需补回该字段，
        # 否则报告中该字段为空列表
        res["datasets"] = names
        print(f"复用 {latest.name} 里的 {res['n']} 条答案重判，未调用模型")
        print_answer_report(res)
        return {"answer": res}

    only = [x.strip() for x in args.only.split(",") if x.strip()]
    if only:
        unknown = sorted(set(only) - {row["id"] for row in rows})
        if unknown:
            raise SystemExit(f"数据集里没有这些题号：{unknown}")

    from rag.config import settings

    will_run = len([r for r in rows if not only or r["id"] in only])
    print(f"答案级评测：{len(rows)} 条，实际作答 {will_run} 条，模型 {settings.chat_model}")
    print("每条跑一次完整图；路由命中缓存时只花生成那一次\n")

    res = evaluate_answer(rows, names, limit=args.limit, only=only,
                          user_id=args.user_id)
    print_answer_report(res)
    return {"answer": res}


def run_e2e(args) -> dict:
    # 答案层/检索层的 --dataset 取值（all / answer / set 名）不适用作端到端数据集名，回落到 e2e
    name = (args.dataset if args.dataset not in ("all", ANSWER_DATASET, *ANSWER_SETS)
            else E2E_DATASET)
    path = DATASET_DIR / f"{name}.jsonl"
    if not path.exists():
        raise SystemExit(
            f"找不到 {path}。正式端到端题随语料重建时再填，现在只有示例："
            f"--task e2e --dataset e2e.example"
        )

    rows = load_jsonl(path)
    # --only 用于答案层选择题号，两类数据集题号不通用；all 模式下不使用该参数
    only = [] if args.task == "all" else [x.strip() for x in args.only.split(",") if x.strip()]
    print(f"端到端评测：{len(rows)} 条，数据集 {name}")
    res = evaluate_e2e(rows, limit=args.limit, only=only, user_id=args.user_id)
    print_e2e_report(res)
    return {"e2e": res}


TASKS = {
    "retrieval": run_retrieval,
    "route": run_route,
    "answer": run_answer,
    "e2e": run_e2e,
}


def main() -> int:
    ap = argparse.ArgumentParser(description="四层离线评测：检索 / 分派 / 答案 / 端到端")
    ap.add_argument("--task", default="retrieval", choices=[*TASKS, "all"],
                    help="all 依次跑四层，某层缺数据集会跳过；单跑用具体任务名")
    ap.add_argument("--dataset", default="all",
                    help="答案层 / 检索层：数据来自 answer.jsonl（273 条，正常集 + 难例集）。"
                         "默认 all 跑全部；也可写 set 名过滤，如 core / colloquial / negative / "
                         "hard / hard_negative（逗号分隔）；"
                         "端到端层：数据集名（默认 e2e），如 e2e.example")
    ap.add_argument("--mode", default="hybrid", help="dense / sparse / hybrid，可逗号并列")
    ap.add_argument("--top-k", type=int, default=None, help="最终返回条数，默认取配置")
    ap.add_argument("--max-hops", type=int, default=None,
                    help="重检索最多几轮，默认取配置 retrieval_max_hops；传 1 即单跳基线")
    ap.add_argument("--rrf-k", type=int, default=None, help="RRF 平滑常数")
    ap.add_argument("--no-rewrite", action="store_true", help="关闭查询改写")
    ap.add_argument("--no-rerank", action="store_true", help="关闭重排")
    ap.add_argument("--rerank", action="store_true", help="强制打开重排")
    ap.add_argument("--no-cache", action="store_true", help="路由评测不走缓存，强制重新调模型")
    ap.add_argument("--route-set", default="all", choices=["all", "baseline", "probe"],
                    help="分派层用哪部分数据（datasets/routes.jsonl 里的 set）："
                         "all 默认 = baseline（回归基线，57 条）+ probe（未参与调优的探测，60 条）；"
                         "调 prompt 看探测集才看得出泛化")
    ap.add_argument("--limit", type=int, default=None, help="只跑前 N 条，试 prompt 用")
    ap.add_argument("--only", default="", help="只跑指定题号，逗号分隔，如 c01,c07")
    ap.add_argument("--user-id", default="",
                    help="评测身份（Java 侧 tb_user.id）。留空表示未登录：券规则类题目"
                         "照常作答，订单类题目会走「未登录」拒答；跑订单类回归必须传入"
                         "在 tb_voucher_order 里有订单的用户")
    ap.add_argument("--rejudge", action="store_true",
                    help="答案级不重新作答，用 latest_answer.json 里的答案重判")
    ap.add_argument("--check", action="store_true", help="只校验数据集，不连库不花钱")
    args = ap.parse_args()

    if args.check:
        check_datasets()
        return 0

    tasks = list(TASKS) if args.task == "all" else [args.task]
    if args.task == "all":
        print("全量评测会依次调模型（检索向量、分派、生成、端到端），按条计费")

    report: dict = {}
    for task in tasks:
        print(f"\n{'=' * 20} {task} {'=' * 20}")
        try:
            report.update(TASKS[task](args))
        except SystemExit:
            if args.task != "all":
                raise
            # all 模式下某层缺少数据集时不应中断整轮，其余层结果仍然有效
            print(f"[跳过] {task} 没跑成，其余层继续")
            report[task] = {"error": "skipped"}

    lines = summarize_run(report)
    if lines:
        report["summary"] = lines
        print(f"\n{'=' * 20} 汇总 {'=' * 20}")
        for line in lines:
            print(f"  {line}")

    out = write_report(args.task, report)
    print(f"\n报告写入 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
