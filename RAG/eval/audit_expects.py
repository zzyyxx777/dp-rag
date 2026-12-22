"""在运行全量答案层评测之前，逐条核查 expect 的合理性。

核查分为两层：
1. 确定性核查（直接查询数据库与 Milvus 知识库，不调用模型）：
   - 券号在数据库中存在，且数据库中该券的店铺名、券名与知识库记录一致；
   - expect 的每个事实片段均可在该券的知识库条款原文中找到（去除空白并还原 markdown 转义后比对）；
   - expect 不含换行、竖线等不规范内容，字段标签不存在重复嵌套。
2. 语义核查（独立裁判，先调用数据库工具与 search_kb 工具，再给出结论）：
   - expect 是否恰好回答 query 所询问的方面；
   - 是否遗漏关键限定，导致结论反转或产生歧义；
   - 是否给出可核对的明确答案，而非模糊的半句；
   - 口语化问题是否唯一指向 gold 券（同店是否存在同样符合描述的券）。
   输出 keep / fix / drop；fix 需给出从条款原文摘取的修正 expect_fact，并通过逐段校验后方可采纳。

用法：
    PYTHONPATH=src python eval/audit_expects.py                # 仅执行确定性核查
    PYTHONPATH=src python eval/audit_expects.py --llm          # 同时执行语义核查
    PYTHONPATH=src python eval/audit_expects.py --llm --apply  # 采纳通过校验的修正并备份原数据集
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

DATASET_DIR = ROOT / "eval" / "datasets"
REPORT_DIR = ROOT / "eval" / "reports"
AUDIT_VERSION = "audit-v1"

from rag import db  # noqa: E402
from rag.config import settings  # noqa: E402
from rag.llm import chat_tools, load_object  # noqa: E402
from rag.retrieval.hybrid import get_client  # noqa: E402

import gen_answer_set as gen  # noqa: E402  # 复用工具实现与原文比对口径


# ---------------------------------------------------------------------------
# 规范化与确定性核查
# ---------------------------------------------------------------------------
def norm(s: str) -> str:
    t = str(s or "")
    t = t.replace("\\-", "-").replace("\\_", "_").replace("`", "")
    t = t.replace("—", "-").replace("–", "-")
    t = t.replace("，", ",").replace("；", ";").replace("：", ":").replace("（", "(").replace("）", ")")
    return re.sub(r"[\s\u3000]+", "", t)


_LIVE_CHUNKS: dict[str, list[dict]] = {}
_VOUCHER_ID_MAP: dict[str, str] | None = None


def voucher_id_map() -> dict[str, str]:
    """语料原始券号（`V` + 9 位）→ Java 侧 `tb_voucher.id` 的字符串。

    映射由券池导入脚本写出；文件缺失或解析失败时返回空字典，此时按原始券号核查，
    用于在导入前暴露配置缺口。
    """
    global _VOUCHER_ID_MAP
    if _VOUCHER_ID_MAP is None:
        try:
            data = json.loads(
                Path(settings.voucher_id_map_path).read_text(encoding="utf-8")
            )
            raw = data.get("vouchers") if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            raw = {}
        _VOUCHER_ID_MAP = {str(k): str(v) for k, v in (raw or {}).items()}
    return _VOUCHER_ID_MAP


def tag_to_serial(tag: str) -> str:
    """金标两位序号 → 系统券号（Java 侧 `tb_voucher.id` 的字符串）。

    一律按语料原始券号解释再查映射：导入后 Java 券号（11~105）与两位序号（01~95）
    取值重叠，仅凭字面无法区分（与 `run_eval.canon_code` 同一约定）。映射缺失时
    退回语料原始券号，用于在导入前暴露缺口。
    """
    digits = re.sub(r"\D", "", str(tag or ""))
    if not digits:
        return ""
    legacy = f"V{digits[-9:].zfill(9)}"
    return voucher_id_map().get(legacy, legacy)


def live_chunks(serial: str) -> list[dict]:
    """按券号查询 Milvus 中的条款切片，并按券号缓存查询结果。"""
    if serial not in _LIVE_CHUNKS:
        client = get_client()
        rows = client.query(
            collection_name=settings.milvus_collection,
            filter=f'serial == "{serial}"',
            output_fields=["chunk_id", "text", "shop", "voucher_name", "section", "serial"],
            limit=50,
        )
        _LIVE_CHUNKS[serial] = list(rows or [])
    return _LIVE_CHUNKS[serial]


def deterministic_check(row: dict, vmap: dict[str, dict]) -> dict:
    """执行确定性核查，返回字段包括 serial、db_ok、kb_ok、identity_ok、ground_ok、artifacts 与 kb_text。

    校验内容包括：券号是否存在于数据库与知识库、两边的店铺名与券名是否一致、
    expect 的事实片段是否能在条款原文中找到、以及 expect 是否含换行、竖线、
    markdown 残留或重复字段标签。
    """
    serial = tag_to_serial(row["tags"][0])
    v = vmap.get(serial)
    chunks = live_chunks(serial)
    out = {
        "serial": serial,
        "db_ok": bool(v),
        "kb_ok": bool(chunks),
        "identity_ok": True,
        "ground_ok": True,
        "artifacts": [],
        "missing_parts": [],
        "kb_text": "\n".join(str(c.get("text") or "") for c in chunks),
        "db_shop": (v or {}).get("shop_name", ""),
        "db_name": (v or {}).get("name", ""),
    }
    if not v or not chunks:
        return out
    kb_shop = str(chunks[0].get("shop") or "")
    kb_name = str(chunks[0].get("voucher_name") or "")
    # 店名与券名允许标点及别名差异，此处仅做宽松归一化后比对
    if norm(v.get("shop_name")) != norm(kb_shop) or norm(v.get("name")) != norm(kb_name):
        out["identity_ok"] = False
        out["identity_detail"] = f"DB={v.get('shop_name')}/{v.get('name')} KB={kb_shop}/{kb_name}"
    fact = row["expect"].split("：", 1)[-1] if "：" in row["expect"] else row["expect"]
    parts = [p.strip(" -·•\t\n") for p in re.split(r"[；;]", fact) if p.strip(" -·•\t\n")]
    kb_norm = norm(out["kb_text"])
    for p in parts:
        if norm(p) not in kb_norm:
            # 去除标点后再比对一次，以兼容标点写法差异
            bare = re.sub(r"[,;:()\[\]【】\"'“”‘’]", "", norm(p))
            bare_kb = re.sub(r"[,;:()\[\]【】\"'“”‘’]", "", kb_norm)
            if bare and bare in bare_kb:
                continue
            out["ground_ok"] = False
            out["missing_parts"].append(p[:60])
    exp = row["expect"]
    if "\n" in exp or "\r" in exp:
        out["artifacts"].append("换行")
    if "|" in exp or "｜" in exp:
        out["artifacts"].append("竖线")
    if "\\" in exp or "**" in exp or "##" in exp:
        out["artifacts"].append("markdown残留")
    # 重复标签检测：expect 形如 A：B：C 且 A、B 均为字段标签
    labels = [x for x in exp.split("：")[:-1]]
    known_labels = {"使用时间", "兑换时间", "适用范围", "可用门店", "使用日期", "预约方式",
                    "预约信息", "有效期", "价格", "适用门店", "套餐明细含", "限购", "退款", "说明"}
    if len(labels) >= 2 and labels[1] in known_labels:
        out["artifacts"].append(f"标签重复:{labels[0]}：{labels[1]}：")
    return out


# ---------------------------------------------------------------------------
# 语义审核（裁判先查询数据库与知识库）
# ---------------------------------------------------------------------------
AUDIT_SYSTEM = """你是电商团购券评测集的质量审核员。你的任务不是回答用户，而是检查一条已有标题（expect）是否合理。

背景：每条评测样例给出「用户问题 query」「金标券 gold_docs」和「标准事实 expect」。expect 来自此前标注，可能写错方面、漏关键限定、含无关内容，或问题本身有歧义。你必须先查数据库和知识库，再判断 expect 是否合理。

可用工具：
- get_vouchers：数据库券目录（确认券存在、同店有哪些券、券名/券号）
- get_orders：数据库当前用户订单（仅在问题涉及“我的/订单/核销/退款”时查）
- search_kb：知识库条款原文（已知券号放 voucher_ids；也可以不带券号搜）

硬性流程：
1. 必须至少调用一次数据库工具（get_vouchers 或 get_orders）和一次 search_kb，才能输出最终 JSON。
2. 先用 get_vouchers 核对金标券是否在库、同店还有哪些券；再用 search_kb（voucher_ids 包含该券号）取回该券全部相关条款原文。
3. 若问题是口语化描述（没有完整券名），要对照同店全部券名判断：是否只有金标那张券符合描述。如果同店有第二张券也能对上，判 ambiguous。

审核标准（逐条对照 query 与 expect）：
A. 方面对得上：query 问什么，expect 就答什么。
   - 问“几点/营业时间/周末或节假日能否用/哪些日期不能用”→ expect 必须给出使用时间或不可用日期；
   - 问“包含什么/选哪几样/套餐明细”→ expect 必须是套餐明细；
   - 问“哪些店能用/在哪家店/地址/哪些城市不能用”→ expect 必须是适用门店；
   - 问“多少钱/售价/价值/打几折”→ expect 必须是价格或折扣；
   - 问“有效期/用到什么时候”→ expect 必须是有效期；
   - 问“预约/提前多久/保留多久”→ expect 必须是预约信息；
   - 问“能退吗/过期退不退”→ expect 必须是退款规则；
   - 问“叠加/包间/外带/渠道/发票/买什么/怎么用”等 → expect 必须是相应使用规则。
   方面错位（如问退款却给有效期）判 fix。
B. 结论完整且不反转：关键限定不能漏（不可用日期、除外门店、是否含某物、限几张、是否节假日通用）。漏掉会让答案对错反转的限定，判 fix。
C. 无歧义：expect 不能只给一串数字/日期而不说明它是价格还是不可用日期、不能把两个价格并列不标原价售价；不能把无关字段塞进 expect（如问使用时间却带限购）。判 fix。
D. 原文一致：expect 的事实必须能在检索到的条款原文逐字找到；不得改写数字或日期。
E. 问题本身无法由资料回答、或问题有歧义（同店多张券都符合口语描述），判 drop 或 ambiguous。

输出 JSON（只输出 JSON）：
- 合理：{"verdict":"keep","reason":"..."}
- 可修正：{"verdict":"fix","reason":"...","aspect":"<方面>","expect_fact":"<从条款原文摘取的事实，不要带字段标签；多个并列用；>","gold_chunk_ids":["..."],"query_fix":"<仅当问题本身不够明确需要微调时填写，否则空>"}
- 不合理且无法修正（资料没写/问题歧义）：{"verdict":"drop","reason":"..."}
expect_fact 必须来自 search_kb 返回的 chunks 原文；不要带“有效期：”这类外层标签，程序会按 aspect 加标签。
aspect 允许值：有效期、使用时间、套餐明细、价格、适用门店、预约信息、退款规则、使用规则、限购、其他。
"""


def audit_one(row: dict, det: dict) -> dict:
    """对单条样例执行语义核查，返回裁判结论、工具调用轨迹与校验结果。

    裁判须先调用数据库工具与知识库工具，再输出 keep / fix / drop 结论。
    """
    serial = det["serial"]
    user = (
        f"用户问题 query：{row['query']}\n"
        f"金标券 gold_docs：{row['gold_docs']}\n"
        f"券号：{serial}（数据库店名={det.get('db_shop')}，券名={det.get('db_name')}）\n"
        f"当前 expect：{row.get('expect', '')}\n"
        f"当前标签 aspect：{row['tags'][1] if len(row['tags']) > 1 else ''}\n"
        f"该金标券条款原文（直接从知识库读出，供比对）：\n{det['kb_text'][:4000]}\n"
        "请按流程调用数据库与知识库工具，再判断 expect 是否合理。"
    )
    messages: list[dict] = [
        {"role": "system", "content": AUDIT_SYSTEM},
        {"role": "user", "content": user},
    ]
    trace: list[dict] = []
    chunks_seen: dict[str, dict] = {}
    db_called = kb_called = False
    final = ""
    error = ""
    nudges = 0
    for step in range(1, 8):
        try:
            msg = chat_tools(messages, gen.TOOL_SCHEMAS, max_tokens=700, temperature=0)
        except Exception as exc:  # noqa: BLE001
            error = f"model: {type(exc).__name__}: {exc}"
            break
        calls = msg.get("tool_calls") or []
        if calls:
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                             "tool_calls": calls})
            for call in calls:
                fn = call.get("function") or {}
                name = str(fn.get("name") or "")
                raw_args = fn.get("arguments")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args or {})
                    if not isinstance(args, dict):
                        args = {}
                except Exception:
                    args = {}
                try:
                    out = gen.TOOL_FUNCS[name](args) if name in gen.TOOL_FUNCS else {"error": f"未知工具 {name}"}
                except Exception as exc:  # noqa: BLE001
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                if name == "search_kb":
                    kb_called = True
                    for ch in out.get("chunks") or []:
                        if ch.get("chunk_id"):
                            chunks_seen[str(ch["chunk_id"])] = ch
                    brief = {"count": out.get("count", 0),
                             "ids": [c.get("chunk_id") for c in (out.get("chunks") or [])][:10]}
                elif name == "get_vouchers":
                    db_called = True
                    brief = {"count": out.get("count", 0),
                             "names": [f"{v.get('shop_name')}·{v.get('name')}·{v.get('voucher_id')}"
                                       for v in (out.get("vouchers") or [])][:12]}
                elif name == "get_orders":
                    db_called = True
                    brief = {"count": out.get("count", 0)}
                else:
                    brief = {"error": out.get("error")}
                trace.append({"step": step, "tool": name, "args": args, "brief": brief})
                content = json.dumps(out, ensure_ascii=False)
                if len(content) > 8000:
                    content = content[:8000] + "...(截断)"
                messages.append({"role": "tool", "tool_call_id": call.get("id") or "", "content": content})
            continue
        content = str(msg.get("content") or "").strip()
        if not (db_called and kb_called):
            nudges += 1
            if nudges > 2:
                error = "未按要求调用数据库与知识库工具"
                break
            miss = []
            if not db_called:
                miss.append("数据库工具 get_vouchers（或 get_orders）")
            if not kb_called:
                miss.append("知识库工具 search_kb")
            messages.append({"role": "user", "content": f"你还没有调用{'、'.join(miss)}，请先调用工具再输出 JSON。"})
            trace.append({"step": step, "nudge": miss})
            continue
        final = content
        break
    if not final and not error:
        error = "工具循环达到上限仍无输出"
    obj: dict = {}
    if final:
        try:
            obj = load_object(final)
        except Exception as exc:  # noqa: BLE001
            error = f"JSON 解析失败: {exc}; 原文={final[:160]}"

    res = {
        "id": row["id"],
        "query": row["query"],
        "expect": row.get("expect", ""),
        "verdict": str(obj.get("verdict") or "").strip().lower(),
        "reason": str(obj.get("reason") or "").strip(),
        "aspect": str(obj.get("aspect") or "").strip(),
        "expect_fact": str(obj.get("expect_fact") or "").strip(),
        "gold_chunk_ids": obj.get("gold_chunk_ids") or [],
        "query_fix": str(obj.get("query_fix") or "").strip(),
        "error": error,
        "db_called": db_called,
        "kb_called": kb_called,
        "tool_calls": trace,
        "chunks_seen": chunks_seen,
        "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
        "audit_version": AUDIT_VERSION,
    }
    # 校验 fix 的 expect_fact；校验不通过时不采纳，记录 fix_error 供人工复核
    if res["verdict"] == "fix":
        ok, why = validate_fix(res, det, chunks_seen)
        res["fix_valid"] = ok
        if not ok:
            res["fix_error"] = why
    else:
        res["fix_valid"] = None
    return res


def validate_fix(res: dict, det: dict, chunks_seen: dict) -> tuple[bool, str]:
    """校验 fix 结果是否可采纳。

    判定口径：aspect 属于允许集合、expect_fact 非空、gold_chunk_ids 均来自本次
    检索返回，且去除字段标签后的 expect_fact 可在对应 chunk 原文中逐段找到。
    校验通过时同步规范化 res 中的 expect_fact 字段。
    """
    if res["aspect"] not in gen.ASPECT_MAP:
        return False, f"aspect 非法: {res['aspect']}"
    fact = res["expect_fact"]
    if not fact:
        return False, "expect_fact 为空"
    fact = gen._strip_leading_label(fact, gen.ASPECT_MAP[res["aspect"]][0])
    fact = re.sub(r"(?m)^\s*[-·•]\s*", "", fact).strip()
    res["expect_fact"] = fact
    gids = [str(g).strip() for g in res["gold_chunk_ids"] if str(g).strip()]
    if not gids:
        return False, "缺 gold_chunk_ids"
    seen = set(chunks_seen)
    if any(g not in seen for g in gids):
        return False, f"gold_chunk_ids 不在本次检索返回中: {[g for g in gids if g not in seen]}"
    gold_text = "\n".join(str(chunks_seen[g].get("text") or "") for g in gids)
    ok, why = gen._ground_fact(fact, gold_text)
    if not ok:
        return False, why
    return True, ""


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def load_positive() -> list[dict]:
    """读取 answer.jsonl 中 set 为 core / colloquial 的正例，并为每行附加 _ds 标记来源。"""
    rows: list[dict] = []
    path = DATASET_DIR / "answer.jsonl"
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("set") in ("core", "colloquial"):
                r["_ds"] = r.get("set")
                rows.append(r)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", action="store_true", help="做语义核查（会调用模型与工具）")
    ap.add_argument("--apply", action="store_true", help="采纳通过校验的 fix，写回数据集并备份")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--only", default="", help="只审核指定 id，逗号分隔")
    ap.add_argument("--report", default=str(REPORT_DIR / "expect_audit_20261214.jsonl"))
    args = ap.parse_args()

    rows = load_positive()
    only = {x.strip() for x in args.only.split(",") if x.strip()}
    if only:
        rows = [r for r in rows if r["id"] in only]
    vmap = {v["voucher_id"]: v for v in db.query_vouchers(None)}
    print(f"待核查 {len(rows)} 条（DB 券 {len(vmap)}）", flush=True)

    # 1. 确定性核查
    dets: dict[str, dict] = {}
    problems = 0
    for r in rows:
        d = deterministic_check(r, vmap)
        dets[r["id"]] = d
        if not d["db_ok"] or not d["kb_ok"] or not d["identity_ok"] or not d["ground_ok"] or d["artifacts"]:
            problems += 1
            if not args.llm:
                print(f"  [deterministic] {r['id']} db={d['db_ok']} kb={d['kb_ok']} "
                      f"identity={d['identity_ok']} ground={d['ground_ok']} artifacts={d['artifacts']} "
                      f"missing={d['missing_parts']}", flush=True)
    print(f"确定性核查：{problems} 条有提示项", flush=True)
    if not args.llm:
        return 0

    # 2. 语义核查
    print("语义核查（先查库/知识库）...", flush=True)
    results: list[dict] = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(audit_one, r, dets[r["id"]]): r for r in rows}
        for i, fut in enumerate(as_completed(futs), 1):
            r = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"id": r["id"], "query": r["query"], "error": f"{type(exc).__name__}: {exc}",
                       "verdict": "", "reason": ""}
            res["ds"] = r["_ds"]
            results.append(res)
            if i % 20 == 0 or i == len(rows):
                print(f"  [{i}/{len(rows)}] {time.perf_counter()-t0:.0f}s", flush=True)

    results.sort(key=lambda x: x["id"])
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    with report.open("w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    bad = [r for r in results if r.get("error") or r.get("verdict") not in ("keep",)]
    print(f"\n语义核查结果：keep {sum(1 for r in results if r.get('verdict')=='keep')}，"
          f"fix {sum(1 for r in results if r.get('verdict')=='fix')}，"
          f"drop {sum(1 for r in results if r.get('verdict')=='drop')}，"
          f"异常 {sum(1 for r in results if r.get('error'))}")
    for r in bad:
        print(f"  {r['id']:4} [{r.get('verdict','?')}] {r['query'][:32]} || {r.get('expect','')[:60]}")
        print(f"       reason: {r.get('reason','')[:160]} err={r.get('error','')}")
        if r.get("verdict") == "fix":
            print(f"       fix_valid={r.get('fix_valid')} aspect={r.get('aspect')} fact={r.get('expect_fact','')[:100]} "
                  f"err={r.get('fix_error','')} query_fix={r.get('query_fix','')[:60]}")
    print(f"\n报告：{report}")

    if args.apply:
        # 仅采纳 verdict 为 fix 且校验通过的条目；drop 与校验失败的条目留待人工处理
        applied = 0
        by_id = {r["id"]: r for r in rows}
        for r in results:
            if r.get("verdict") != "fix" or not r.get("fix_valid"):
                continue
            row = by_id[r["id"]]
            label, tag = gen.ASPECT_MAP[r["aspect"]]
            row["expect"] = f"{label}：{r['expect_fact']}"
            row["tags"] = [row["tags"][0], tag]
            if r.get("query_fix"):
                row["query"] = r["query_fix"]
            applied += 1
        if applied:
            # 数据集已合并为 answer.jsonl：按 id 替换其中 core / colloquial 的行，其余行原样保留
            path = DATASET_DIR / "answer.jsonl"
            bak = DATASET_DIR / "answer.before-audit-20261214.jsonl"
            if not bak.exists():
                bak.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
            fixed = {r["id"]: r for r in rows}
            out: list[dict] = []
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("id") in fixed:
                    new = dict(fixed[r["id"]])
                    new.pop("_ds", None)
                    out.append(new)
                else:
                    out.append(r)
            path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out) + "\n",
                            encoding="utf-8")
            print(f"已写回 {applied} 条修正到 answer.jsonl（备份 answer.before-audit-20261214.jsonl）")
        else:
            print("没有可采纳的修正")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
