"""重检索模块：检索 → 精排 → 评分 → 改写 → 再检索，最多 N 轮（默认 3）。

## 设计目的

单轮检索的召回宽度由每路 limit 决定。单纯增大 limit 只能在同一批近邻中获取得分
靠后的结果；对于口语表述与券面条款差异较大的场景（如「打烊前是不是更便宜」对应
券面「19:30 后清仓价」），更换表述重新检索更易召回原查询未覆盖的段落。

因此召回宽度不依赖额外的召回参数，而由多轮检索累积实现。每轮候选写入同一候选池，
按 chunk_id 去重并保留最好名次，最终统一重排。

## 评分依据

RRF 分数为 1/(k+rank)，仅有名次含义；重排分数集中在 0.7~0.99 且头部区分度较低。
负例中，「领到的券能转让吗」在无匹配语料时最高分为 0.38，高于部分真实问题。
两类分数均不具备「低于某阈值即不达标」的绝对语义，固定阈值判定不可靠。因此采用
让模型阅读资料并判断充分性与缺失信息的方式。

## 单轮流程

```
1 检索   用本轮 queries 各查一次，候选并入累积池
2 精排   用**用户原话**重排累积池（语义模型不需要数字归一化后的串）
3 评分   grade：够不够、缺什么、下一轮查什么
4 改写   不够就把 grade 给的 queries 过一遍 rewrite_query，进入下一轮
```

流程顺序参照 Adaptive-rag 的 `SelfRAGLoop.retrieve`。每轮均执行评分，包括最后一轮：
最后一轮的 `sufficient` 不再触发检索，但它是 `meta` 中唯一能说明「N 轮查完是否足够」
的字段，上层据此决定是否降级回答。

`max_hops=1` 为单跳基线模式，同时关闭评分环节，避免为不使用的判定增加模型调用。

## 单次调用同时完成评分与改写

grade 与 rewrite 合并为一次模型调用，输出 `sufficient / missing / queries` 三个字段，
每轮仅消耗一次调用。与路由节点通过单次模型调用同时产出多个字段的设计一致，可避免
两次调用看到不同上下文而导致「判定不足」与「下一步查询」脱节。

## 失败降级策略

模型超时、JSON 不合法、字段缺失均按「资料已足够」处理，终止循环并记录原因。
判定失败不应额外消耗两轮检索；漏召回由 verify 环节校验，避免流程卡死。

## 与 Adaptive-rag 实现的差异

1. 不重查原问题。参考实现每轮查询 `[原问题, *改写][:2]`，本实现仅查询改写后的语句。
   `hybrid_search` 具有确定性，同一 query 与 top_k 返回相同结果，重查只会重复插入
   相同候选；原问题已在第一轮查询过。
2. 评分与改写合并为一次调用（见上）。参考实现分别调用 grade 与 rewrite，本实现
   改写自由度略低（无法为改写单独设置更细的 prompt），但每轮节省一次调用。

参考实现 grade 输出中的 `relevant` 字段未予解析：其代码从未读取该字段，实际参与
决策的仅有 `sufficient` 与 `missing_aspect`。

## 缓存

缓存键为 `sha1(GRADE_HASH + query + 本轮候选的 chunk_id 序列)`。候选变化时需重新
判定，因此 chunk_id 必须纳入键中；prompt 内容变化时键自动失效，无需手动维护版本号。
评测重跑及相同问句重复出现时可通过缓存减少模型调用。
"""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag.config import BUILD_DIR, settings
from rag.llm import as_bool, chat, load_object, rerank_hits
from rag.retrieval.hybrid import hybrid_search
from rag.retrieval.rewrite import rewrite_query

GRADE_PROMPT = """你在判断「已检索到的资料」够不够回答用户的问题。只判断资料，不要回答问题本身。

判断标准：
1. 问题要的每个事实（金额、门槛、时段、有效期、限制、适用条件）是否都能在资料里直接读到？缺一项就不够。
2. 问的是多张券的对比或罗列时，资料是否覆盖了被问到的每一张？
3. 同一段内容换个措辞重复出现不算覆盖了新方面。
4. 能回答就判够。不要因为资料里没有问题的扩充信息（没被问到的优惠、别的券的价格）判不够，也不要要求资料里出现和问题一模一样的措辞。
5. **资料给出的是规则就算够。** 资料写「领取后 30 个自然日内有效」「周五 20:00 开抢」，就是够——「现在是否还在有效期」「开抢时间过没过」要看今天的日期和用户的领取记录，这两样不在资料里，检索再查几遍也查不到。这一类一律判够，不要设为 missing。

输出 JSON，不要输出任何解释文字：
{"sufficient": true, "missing": "", "queries": []}

字段约束：
- sufficient：布尔值，资料足以回答为 true，否则 false。
- missing：为 false 时写清缺哪个事实，一句话，不超过 30 字；为 true 时留空串。
- queries：为 false 时给出下一轮检索语句，最多 2 条，每条不超过 30 字。
  必须是券面条款里可能原样出现的具体表述（券名、店铺名、金额、时段、限制词），
  不要复述原问题，不要写成疑问句，不要给解释。
"""

GRADE_HASH = hashlib.sha1(GRADE_PROMPT.encode("utf-8")).hexdigest()[:10]
CACHE_PATH = BUILD_DIR / "grade_cache.json"

GRADE_TOP_DOCS = 3      # 交给模型判断的文档条数；增加条数仅增加 token 消耗，不提升判定效果
# 单条资料截断上限。券面条款的关键事实常位于末尾（如清仓券的「叠加规则：不与任何
# 优惠叠加」位于第 180 字之后），上限过小会导致模型缺少关键信息并误判为不足。
# 当前单块最长约 260 字，该上限仅用于防止切分策略调整后请求过长，正常不会触发。
SNIPPET_CHARS = 600
MAX_QUERIES = 2         # 每轮最多两条新查询；再多等同于放大 k，而非更换检索角度

_cache_lock = threading.Lock()


@dataclass
class Verdict:
    """一次充分性判断的结果。"""

    sufficient: bool
    missing: str = ""
    queries: list[str] = field(default_factory=list)
    reason: str = ""      # 降级原因，正常为空
    cached: bool = False

    def as_dict(self) -> dict:
        return {"sufficient": self.sufficient, "missing": self.missing,
                "queries": list(self.queries), "reason": self.reason}


# ---------------------------------------------------------------------------
# 缓存
# ---------------------------------------------------------------------------
def _cache_key(query: str, chunk_ids: list[str]) -> str:
    raw = f"{GRADE_HASH}|{query}|{'|'.join(chunk_ids)}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _cache_get(key: str) -> Verdict | None:
    if not CACHE_PATH.exists():
        return None
    try:
        with _cache_lock:
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        item = data.get(key)
    except Exception:  # noqa: BLE001 —— 缓存读取失败时视为未命中，不影响主流程
        return None
    if not isinstance(item, dict) or "sufficient" not in item:
        return None
    return Verdict(sufficient=bool(item["sufficient"]),
                   missing=str(item.get("missing") or ""),
                   queries=[str(x) for x in (item.get("queries") or [])][:MAX_QUERIES],
                   cached=True)


def _cache_put(key: str, verdict: Verdict) -> None:
    try:
        with _cache_lock:
            data = {}
            if CACHE_PATH.exists():
                data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
            data[key] = {"sufficient": verdict.sufficient,
                         "missing": verdict.missing,
                         "queries": list(verdict.queries)}
            CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            CACHE_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    except Exception as exc:  # noqa: BLE001 —— 写缓存失败不影响检索主流程
        print(f"[self_rag] 缓存写入失败：{type(exc).__name__}: {exc}", file=sys.stderr)


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
# 去围栏与宽容布尔解析统一放在 `rag/llm/parse.py`，供 judge 节点共用，避免多份实现。
def _parse(raw: str, query: str) -> Verdict:
    obj = load_object(raw)
    sufficient = as_bool(obj.get("sufficient"))
    missing = str(obj.get("missing") or "").strip()[:60]
    queries: list[str] = []
    for item in (obj.get("queries") or []):
        q = str(item or "").strip()
        if not q or q == query or q in queries:
            continue
        queries.append(q[:60])
        if len(queries) >= MAX_QUERIES:
            break
    # 判定足够时清空查询列表，避免上层误用。
    return Verdict(sufficient=sufficient,
                   missing="" if sufficient else missing,
                   queries=[] if sufficient else queries)


def _build_user(query: str, hits: list[dict]) -> str:
    lines = [f"用户问题：{query}", "", "已检索到的资料："]
    if not hits:
        lines.append("（没有检索到任何资料）")
    for i, h in enumerate(hits, 1):
        head = " / ".join(str(x) for x in (h.get("shop"), h.get("voucher_name"), h.get("section")) if x)
        text = (h.get("text") or "").replace("\n", " ")[:SNIPPET_CHARS]
        lines.append(f"[{i}] {head}")
        lines.append(f"    {text}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 判定
# ---------------------------------------------------------------------------
def grade(query: str, hits: list[dict], *, use_cache: bool = True) -> Verdict:
    """根据已检索资料判断其是否足以回答问题；不足时给出下一轮查询建议。

    任何异常均返回 `sufficient=True`（停止循环）并在 `reason` 中记录原因：
    判定失败不应额外消耗两轮检索，漏召回由 verify 环节校验。
    """
    ids = [str(h.get("chunk_id") or (h.get("text") or "")[:40]) for h in hits]
    key = _cache_key(query, ids)
    if use_cache:
        cached = _cache_get(key)
        if cached is not None:
            return cached

    try:
        raw = chat(GRADE_PROMPT, _build_user(query, hits), json_mode=True,
                   max_tokens=300, temperature=0.0)
        verdict = _parse(raw, query)
    except Exception as exc:  # noqa: BLE001 —— 失败降级策略见函数说明
        verdict = Verdict(sufficient=True,
                          reason=f"grade: {type(exc).__name__}: {exc}")

    if use_cache and not verdict.reason:
        _cache_put(key, verdict)
    return verdict


# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------
def _rank(query: str, cands: list[dict], rerank_on: bool) -> list[dict]:
    """对累积候选池排序。重排使用用户原话而非归一化文本，语义模型不依赖数字转换。

    候选数超过 `rerank_max_candidates` 时超出的部分不送入模型，该限制为成本上限。
    """
    if not cands:
        return []
    if not rerank_on:
        return cands
    return rerank_hits(query, cands, top_n=None)


def self_rag_search(query: str, top_k: int | None = None,
                    max_hops: int | None = None, expr: str = "",
                    rrf_k: int | None = None,
                    use_rewrite: bool = True, use_rerank: bool | None = None,
                    use_cache: bool = True) -> tuple[list[dict], dict]:
    """多轮检索，返回 (最终命中, 过程信息)。

    每轮依次执行检索、精排、评分、改写，最多 `max_hops` 轮（默认取配置，3）。

    `max_hops=1` 对应单跳基线：仅执行一轮并直接返回，不评分、不增加模型调用。
    `use_rerank` 为 None 时取配置值；关闭重排时按累积池名次顺序截断。
    """
    n_final = settings.top_k if top_k is None else top_k
    hops_cap = max(1, settings.retrieval_max_hops if max_hops is None else max_hops)
    rerank_on = settings.rerank_enabled if use_rerank is None else use_rerank

    base = rewrite_query(query).query if use_rewrite else query
    queries = [base]
    pool: dict[str, dict] = {}     # chunk_id -> {"hit": ..., "rank": 最好名次}
    ranked: list[dict] = []
    traced: list[dict] = []
    verdict: Verdict | None = None
    hop_used = 0
    single_hop = hops_cap == 1

    for hop in range(1, hops_cap + 1):
        hop_used = hop

        # --- 1 检索：本轮每条查询各检索一次，候选并入累积池 ---
        added = 0
        for q in queries:
            try:
                found = hybrid_search(q, top_k=n_final, expr=expr, rrf_k=rrf_k,
                                      use_rewrite=False, use_rerank=False)
            except Exception as exc:  # noqa: BLE001 —— 单条查询失败不影响本轮其他查询
                traced.append({"hop": hop, "query": q,
                               "error": f"{type(exc).__name__}: {exc}"})
                found = []
            for rank, h in enumerate(found, 1):
                cid = str(h.get("chunk_id") or (h.get("text") or "")[:40])
                old = pool.get(cid)
                if old is None:
                    pool[cid] = {"hit": h, "rank": rank}
                    added += 1
                elif rank < old["rank"]:
                    old["rank"] = rank

        # --- 2 精排：使用用户原话，不使用归一化后的文本 ---
        cands = [v["hit"] for v in sorted(pool.values(), key=lambda v: v["rank"])]
        ranked = _rank(query, cands, rerank_on)

        # 单跳基线模式下同时关闭评分，避免产生无用的模型调用。
        if single_hop:
            break

        # --- 3 评分：够不够、缺什么、下一轮查什么 ---
        verdict = grade(query, ranked[:GRADE_TOP_DOCS], use_cache=use_cache)

        # --- 4 改写：对 grade 给出的查询做归一化，作为下一轮输入 ---
        nxt = ([rewrite_query(q).query for q in verdict.queries] if use_rewrite
               else list(verdict.queries))

        traced.append({"hop": hop, "queries": list(queries), "added": added,
                       "pool": len(pool), "sufficient": verdict.sufficient,
                       "missing": verdict.missing, "rewritten": nxt,
                       "cached": verdict.cached, "reason": verdict.reason})

        if verdict.sufficient or not nxt or hop >= hops_cap:
            break
        if set(nxt) == set(queries):
            # 本轮改写与上一轮完全一致，说明模型未给出新的检索角度，继续检索只会
            # 返回相同候选（在「能开发票吗」样例中，第 2、3 轮改写相同且新增 0 条），
            # 因此提前终止，不影响「最多 N 轮」的上限。
            traced[-1]["stopped"] = "改写未变"
            break
        queries = nxt

    meta = {
        "hops": hop_used,
        "sufficient": verdict.sufficient if verdict else True,
        "missing": verdict.missing if verdict else "",
        "reason": verdict.reason if verdict else "",
        "trace": traced,
    }
    return ranked[:n_final], meta


# ---------------------------------------------------------------------------
# CLI：逐跳打印判定与命中，用于观察多轮检索行为
# ---------------------------------------------------------------------------
def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="重检索调试：逐跳打印判定与命中")
    ap.add_argument("query")
    ap.add_argument("-k", "--top-k", type=int, default=None,
                    help=f"最终返回条数，也是每路召回条数，默认取配置 {settings.top_k}")
    ap.add_argument("--hops", type=int, default=None,
                    help=f"最多几轮，默认取配置 {settings.retrieval_max_hops}")
    ap.add_argument("--no-rerank", action="store_true", help="关闭重排")
    ap.add_argument("--no-cache", action="store_true", help="不走 grade 缓存")
    args = ap.parse_args()

    hits, meta = self_rag_search(args.query, top_k=args.top_k, max_hops=args.hops,
                                 use_rerank=None if not args.no_rerank else False,
                                 use_cache=not args.no_cache)

    print(f"轮数={meta['hops']} 足够={meta['sufficient']} 缺={meta['missing'] or '-'}"
          + (f" 兜底={meta['reason']}" if meta["reason"] else ""))
    for t in meta["trace"]:
        if "error" in t:
            print(f"  [第{t['hop']}轮] {t['query']} 失败 {t['error']}")
            continue
        print(f"  [第{t['hop']}轮] 新增{t['added']} 池{t['pool']} 足够={t['sufficient']} "
              f"缺={t['missing'] or '-'}{'' if not t['cached'] else ' (缓存)'}")
        print(f"           查过：{t['queries']}")
        if t.get("rewritten"):
            print(f"           改写：{t['rewritten']}")

    print(f"\n最终 {len(hits)} 条：")
    for i, h in enumerate(hits, 1):
        rr = f"  rerank={h['rerank_score']:.3f}" if "rerank_score" in h else ""
        print(f"  {i}. {h['score']:.4f}{rr}  {h['shop']} / {h['voucher_name']} / {h['section']}")
        print(f"     {h['text'][:64].replace(chr(10), ' ')}...")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
