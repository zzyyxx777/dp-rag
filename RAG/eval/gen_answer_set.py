"""重新生成答案层评测集，流程为：出题 → 裁判查询数据库与知识库 → 产出 expect。

与既有数据集的生成方式保持分离：
- 出题仅依据券资料，不参照线上系统答案；
- 标注（expect / gold_docs）由独立裁判完成，裁判必须先调用数据库工具
  （get_vouchers / get_orders）与知识库工具（search_kb），只能引用工具返回的原文，
  再由脚本对引用内容做逐段校验。由此得到的 expect 为资料中的事实，而非对照系统
  答案修改得到的结果。

用法：
    PYTHONPATH=src python eval/gen_answer_set.py --stage all
    PYTHONPATH=src python eval/gen_answer_set.py --stage core --limit-docs 2 --out-dir .tmpgen
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from rag import db
from rag.config import settings
from rag.llm import chat, chat_tools, load_object, strip_fence
from rag.retrieval.hybrid import expr_by_serials, expr_by_shops, hybrid_search

ROOT = Path(__file__).resolve().parents[1]
CHUNKS_PATH = ROOT / "src" / "data" / "build" / "chunks.jsonl"
DATASET_DIR = ROOT / "eval" / "datasets"
DEFAULT_OUT = ROOT / "eval" / "generated"
TRACE_PATH = ROOT / "eval" / "reports" / "gen_answer_trace.jsonl"
JUDGE_VERSION = "gen-judge-v1"

_REVERSE_MAP: dict[str, str] | None = None


def _legacy_tag(serial: str) -> str:
    """Java 券号 → 语料原始券号的数字部分（去掉前导零），用于写数据集的 tags。

    数据集的金标一律按原始券号解释（见 `run_eval.canon_code`），因此生成侧必须写
    原始序号而非 Java 券号。映射缺失或该券是原生券（没有原始券号）时返回空串——
    这类券不应进入以 tags 定位金标的评测集。
    """
    global _REVERSE_MAP
    if _REVERSE_MAP is None:
        try:
            data = json.loads(
                Path(settings.voucher_id_map_path).read_text(encoding="utf-8")
            )
            raw = data.get("vouchers") if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            raw = {}
        _REVERSE_MAP = {str(v): str(k) for k, v in (raw or {}).items()}
    legacy = _REVERSE_MAP.get(str(serial or "").strip(), "")
    digits = re.sub(r"\D", "", legacy)
    return str(int(digits)) if digits else ""

# ---------------------------------------------------------------------------
# 语料索引
# ---------------------------------------------------------------------------
def load_chunks() -> tuple[list[dict], dict[str, dict], dict[str, dict]]:
    """读取 chunks.jsonl，返回切片列表、按 chunk_id 的索引以及按 doc_id 聚合的文档字典。"""
    rows = [json.loads(l) for l in CHUNKS_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_id = {r["chunk_id"]: r for r in rows}
    docs: dict[str, dict] = {}
    for r in rows:
        did = r["doc_id"]
        d = docs.setdefault(did, {
            "doc_id": did,
            "shop": r["shop"],
            "voucher_name": r["voucher_name"],
            "serial": r["serial"],
            "voucher_type": r.get("voucher_type", ""),
            "form": r.get("form", ""),
            "chunks": [],
        })
        d["chunks"].append(r)
    return rows, by_id, docs


def load_old_queries() -> tuple[set[str], dict[str, list[str]]]:
    """加载既有数据集的提问，仅作为避免重复的黑名单，不参与出题或标注。"""
    old_norm: set[str] = set()
    by_doc: dict[str, list[str]] = {}
    # 数据集已合并为 answer.jsonl（每行带 set 字段）；全部既有题目都进黑名单
    p = DATASET_DIR / "answer.jsonl"
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            q = str(r.get("query") or "").strip()
            old_norm.add(norm_text(q))
            for d in r.get("gold_docs") or []:
                by_doc.setdefault(str(d), []).append(q)
    return old_norm, by_doc


def norm_text(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).strip().lower()


# ---------------------------------------------------------------------------
# 裁判工具：数据库 + 知识库
# ---------------------------------------------------------------------------
_VOUCHERS: list[dict] | None = None


def _all_vouchers() -> list[dict]:
    global _VOUCHERS
    if _VOUCHERS is None:
        _VOUCHERS = db.query_vouchers(None)
    return _VOUCHERS


def tool_get_vouchers(args: dict) -> dict:
    """数据库工具：按关键词与店铺名检索券目录，最多返回 40 条。

        无命中时返回空列表，不回退为全表返回，以便裁判区分「查无此券」与「未查询」。
    """
    terms = [str(t).strip() for t in (args.get("queries") or []) if str(t).strip()]
    shop = str(args.get("shop") or "").strip()
    rows = list(_all_vouchers())
    if shop:
        rows = [r for r in rows if shop in str(r.get("shop_name") or "")]
    if terms:
        # 分离店名关键词与券名关键词：前者用于收窄范围，后者按券名匹配（任一命中）。
        shop_terms = [t for t in terms if any(t in str(s.get("name") or "") for s in db.query_shops())]
        rest = [t for t in terms if t not in shop_terms]
        if shop_terms:
            rows = [r for r in rows
                    if any(t in str(r.get("shop_name") or "") for t in shop_terms)]
        if rest:
            rows = [r for r in rows
                    if any(t in str(r.get("name") or "") for t in rest)]
    clean = [{k: r.get(k) for k in ("voucher_id", "shop_id", "shop_name", "name",
                                    "voucher_type", "form")} for r in rows[:40]]
    return {"count": len(rows), "truncated": len(rows) > 40, "vouchers": clean}


def tool_get_orders(args: dict) -> dict:
    """数据库工具：检索订单。身份取环境变量 `EVAL_USER_ID`（Java 侧 tb_user.id）。

    本项目不再有默认用户：未设置该变量时订单工具不可用，裁判只能依据券目录与
    条款标注，订单类题目不应在未设置时生成。
    """
    oid = str(args.get("order_id") or "").strip()
    uid = str(os.environ.get("EVAL_USER_ID") or "").strip()
    if not uid:
        raise RuntimeError("未设置 EVAL_USER_ID：订单工具需要可信身份，不使用默认用户")
    rows = db.query_orders(oid, user_id=uid) if oid else db.list_user_orders(uid, limit=20)
    clean = [{k: r.get(k) for k in ("order_id", "voucher_id", "name", "shop_name",
                                    "status", "createtime", "paytime", "usetime")}
             for r in rows]
    return {"count": len(clean), "scope": "one" if oid else "mine", "orders": clean}


def tool_search_kb(args: dict) -> dict:
    """知识库工具：按问句检索条款原文。已知券号时须传入 voucher_ids。

    不启用 self_rag 与 rerank，标注阶段只关注原文是否可检索到，不评估线上检索链路
    的表现。
    """
    q = str(args.get("query") or "").strip()
    if not q:
        return {"error": "query 不能为空", "chunks": []}
    ids = [str(x).strip() for x in (args.get("voucher_ids") or []) if str(x).strip()]
    shop = str(args.get("shop") or "").strip()
    expr = expr_by_serials(ids) or (expr_by_shops([shop]) if shop else "")
    try:
        hits = hybrid_search(q, top_k=10, expr=expr,
                             use_rewrite=False, use_rerank=False)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}", "chunks": []}
    chunks = [{
        "chunk_id": h.get("chunk_id"),
        "serial": h.get("serial"),
        "shop": h.get("shop"),
        "voucher_name": h.get("voucher_name"),
        "section": h.get("section"),
        "text": h.get("text"),
    } for h in hits]
    return {"expr": expr, "count": len(chunks), "chunks": chunks}


TOOL_FUNCS = {
    "get_vouchers": tool_get_vouchers,
    "get_orders": tool_get_orders,
    "search_kb": tool_search_kb,
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_vouchers",
            "description": "查询数据库中的券目录（券号 voucher_id、店铺、券名、类型/形式）。"
                           "用于确认券池里有没有这张券、拿到券号。只读；不含金额和规则。"
                           "queries 传券名/店名关键词（如 [\"小龙坎\",\"2人餐\"]），无命中返回空。",
            "parameters": {
                "type": "object",
                "properties": {
                    "queries": {"type": "array", "items": {"type": "string"},
                                "description": "券名或店名关键词，如 [\"西贝\",\"80团100元代金券\"]"},
                    "shop": {"type": "string", "description": "店名关键词，可空"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_orders",
            "description": "查询数据库中当前用户的订单（订单号、券号、券名、店铺、状态、下单时间）。"
                           "问题涉及『我的/买过/订单/核销/退款/名下』时查；不带 order_id 返回当前用户全部订单。",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "description": "仅在用户明确给出订单号时填，否则留空"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_kb",
            "description": "检索知识库中的券条款原文（chunk_id、券号、店名、券名、小节、正文）。"
                           "问规则/金额/有效期/时段/门店/预约/退款时用；已知券号时必须在 voucher_ids 里传入，"
                           "否则会串到同店相似券。",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "检索问句"},
                    "voucher_ids": {"type": "array", "items": {"type": "string"},
                                    "description": "已知券号列表，如 [\"V000000001\"]，来自 get_vouchers/get_orders"},
                    "shop": {"type": "string", "description": "店名限定，可选"},
                },
                "required": ["query"],
            },
        },
    },
]

# ---------------------------------------------------------------------------
# 裁判提示词
# ---------------------------------------------------------------------------
JUDGE_SYSTEM = """你是电商团购券评测集的事实标注裁判。你要对一条用户问题先查数据库、再查知识库，只能根据工具返回的原文给出标准事实。

可用工具：
- get_vouchers：数据库券目录（确认券池里有没有这张券、拿券号）
- get_orders：数据库当前用户订单（问题涉及“我的/买过/订单/核销/退款/名下”时查）
- search_kb：知识库条款原文（已知券号必须放进 voucher_ids）

必须遵守的流程：
1. 先调工具，再下结论。输出最终 JSON 之前，必须至少调用过一次数据库工具（get_vouchers 或 get_orders）和至少一次 search_kb；没有调用过工具就下结论是无效的。
2. 问题提到店铺或券名时，先用 get_vouchers 核对券名、券号；再用 voucher_ids 限定范围调 search_kb，不能用同店别的券或相似券的条款代替。
3. 只能使用工具返回的内容，不得凭常识补充，不得推断资料没写的规则。
4. 判断问题能否由资料直接回答：
   - 数据库查无此券，或知识库条款没有写明用户问的这件事（包括门店服务、平台功能等池外问题）：answerable=false，不要硬答。
   - 资料有明确事实：answerable=true。
5. answerable=true 时：
   - expect_fact 必须是 gold chunk 原文中的连续片段组合（只可去掉行首 "- "、markdown 转义 "\\-" 和多余空白），不得改写、概括、补全，不得添加原文没有的字；多个并列要点用 "；" 连接。不要带“有效期：”这类字段标签，标签由程序加。
   - gold_chunk_ids 填支持该事实的 chunk_id，必须来自 search_kb 返回的 chunks。
   - aspect 从以下选一个：有效期、使用时间、套餐明细、价格、适用门店、预约信息、退款规则、使用规则、限购、其他。
   - 只标用户问题问到的事实；如果问题是宽泛的“包含什么/怎么用”，摘录原文中能代表该问题的关键片段即可，但必须与原文一致。
6. answerable=false 时：expect_fact 为空字符串，gold_chunk_ids 为空数组，reason 说明查了什么、为什么没有答案。
7. 最终只输出一个 JSON 对象，不要任何解释文字：
{"answerable":true,"expect_fact":"...","aspect":"有效期","gold_chunk_ids":["..."],"reason":"..."}
"""

ASPECT_MAP = {
    "有效期": ("有效期", "有效期"),
    "使用时间": ("使用时间", "使用时间"),
    "套餐明细": ("套餐明细含", "明细"),
    "价格": ("价格", "价格"),
    "适用门店": ("适用门店", "门店"),
    "预约信息": ("预约信息", "预约"),
    "退款规则": ("退款", "退款"),
    "使用规则": ("使用规则", "使用规则"),
    "限购": ("限购", "限购"),
    "其他": ("说明", "其他"),
}


def _norm_cmp(s: str) -> str:
    """比对用归一化：去除空白、还原 markdown 转义、统一全半角标点。"""
    t = str(s or "")
    t = t.replace("\\-", "-").replace("\\_", "_").replace("`", "")
    t = t.replace("—", "-").replace("–", "-")
    t = t.replace("，", ",").replace("；", ";").replace("：", ":").replace("（", "(").replace("）", ")")
    t = t.replace("、", "、")  # 保留顿号原样
    t = re.sub(r"[\s\u3000]+", "", t)
    return t


def _strip_leading_label(fact: str, label: str) -> str:
    """若事实以字段标签加冒号开头，则去除该前缀并返回剩余内容。"""
    f = str(fact or "").strip()
    for sep in ("：", ":"):
        if f.startswith(label + sep):
            return f[len(label) + 1:].strip()
    return f


def _ground_fact(fact: str, gold_text: str) -> tuple[bool, str]:
    """校验 expect_fact 的每一段均出现在选中的 gold chunk 原文中，并校验其中数字可溯源。

    分段以分号切分，比对前进行归一化；存在标点差异时退化为去除标点后比对；最后
    逐个校验数字（含小数）是否在原文中出现，防止金额或日期被改写。
    """
    gold = _norm_cmp(gold_text)
    if not gold:
        return False, "gold chunk 原文为空"
    if not str(fact or "").strip():
        return False, "expect_fact 为空"
    # 去除行首项目符号（原文要点行首为 "- "）
    cleaned = re.sub(r"(?m)^\s*[-·•]\s*", "", str(fact))
    parts = [p.strip(" -·•\t\n") for p in re.split(r"[；;]", cleaned) if p.strip(" -·•\t\n")]
    if not parts:
        return False, "expect_fact 无有效片段"
    for p in parts:
        pn = _norm_cmp(p)
        # 处理可能残留的标点差异
        if pn and pn in gold:
            continue
        # 原文与标注的分号、逗号写法可能不同，退化为去除标点后比对
        bare = re.sub(r"[,;:()\[\]【】\"'“”‘’]", "", pn)
        bare_gold = re.sub(r"[,;:()\[\]【】\"'“”‘’]", "", gold)
        if bare and bare in bare_gold:
            continue
        return False, f"expect_fact 片段未在 gold chunk 原文找到：{p[:60]}"
    # 校验数字均可在原文中找到，防止金额或日期被改写
    for num in re.findall(r"\d+(?:\.\d+)?", cleaned):
        if num not in gold:
            return False, f"数字 {num} 未在 gold chunk 原文找到"
    return True, ""


def _run_judge_once(query: str, extra: str = "") -> dict:
    """执行一次带工具调用循环的标注，返回最终 JSON 对象、工具调用轨迹与检索到的切片。"""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": query if not extra else f"{query}\n\n{extra}"},
    ]
    trace: list[dict[str, Any]] = []
    chunks_seen: dict[str, dict] = {}
    texts: list[str] = []
    db_called = False
    kb_called = False
    nudges = 0
    final = ""
    error = ""
    for step in range(1, 9):
        try:
            msg = chat_tools(messages, TOOL_SCHEMAS, max_tokens=800, temperature=0)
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
                    out = TOOL_FUNCS[name](args) if name in TOOL_FUNCS else {"error": f"未知工具 {name}"}
                except Exception as exc:  # noqa: BLE001
                    out = {"error": f"{type(exc).__name__}: {exc}"}
                if name == "search_kb":
                    kb_called = True
                    for ch in out.get("chunks") or []:
                        if ch.get("chunk_id"):
                            chunks_seen[str(ch["chunk_id"])] = ch
                    brief = {"count": out.get("count", 0),
                             "chunk_ids": [c.get("chunk_id") for c in (out.get("chunks") or [])][:12],
                             "error": out.get("error")}
                elif name == "get_vouchers":
                    db_called = True
                    brief = {"count": out.get("count", 0),
                             "names": [f"{v.get('shop_name')}·{v.get('name')}·{v.get('voucher_id')}"
                                       for v in (out.get("vouchers") or [])][:10],
                             "error": out.get("error")}
                elif name == "get_orders":
                    db_called = True
                    brief = {"count": out.get("count", 0),
                             "orders": [f"{o.get('order_id')}·{o.get('name')}·{o.get('status')}"
                                        for o in (out.get("orders") or [])][:10],
                             "error": out.get("error")}
                else:
                    brief = {"error": out.get("error")}
                trace.append({"step": step, "tool": name, "args": args, "brief": brief})
                content = json.dumps(out, ensure_ascii=False)
                texts.append(content)
                if len(content) > 12000:
                    content = content[:12000] + "...(截断)"
                messages.append({"role": "tool", "tool_call_id": call.get("id") or "",
                                 "content": content})
            continue

        content = str(msg.get("content") or "").strip()
        if not kb_called or not db_called:
            missing = []
            if not db_called:
                missing.append("数据库工具（get_vouchers / get_orders）")
            if not kb_called:
                missing.append("知识库工具（search_kb）")
            nudges += 1
            if nudges > 2:
                error = "未按要求先查数据库与知识库"
                break
            messages.append({"role": "user", "content":
                             f"你还没有调用{'、'.join(missing)}。必须先用工具查询数据库和知识库，再输出最终 JSON。"})
            trace.append({"step": step, "nudge": missing})
            continue
        final = content
        break
    if not final and not error:
        error = "工具循环达到上限仍无最终 JSON"

    obj: dict[str, Any] = {}
    if final:
        try:
            obj = load_object(final)
        except Exception as exc:  # noqa: BLE001
            error = f"JSON 解析失败: {exc}; 原文={final[:160]}"
    return {
        "obj": obj,
        "final_raw": final,
        "trace": trace,
        "chunks_seen": chunks_seen,
        "db_called": db_called,
        "kb_called": kb_called,
        "error": error,
    }


def _validate_judge(query: str, res: dict, docs_by_id: dict, chunks_by_id: dict) -> dict:
    """将裁判原始输出校验为可入库的标注；校验失败时返回原因供重试。

    判定口径：answerable=true 时要求 aspect 合法、expect_fact 非空、
    gold_chunk_ids 均来自本次 search_kb 返回且存在于语料库、仅涉及同一张券，
    且事实可溯源至原文；answerable=false 时要求 expect_fact 为空并提供 reason。
    """
    if res.get("error"):
        return {"ok": False, "error": res["error"]}
    if not res.get("db_called") or not res.get("kb_called"):
        return {"ok": False, "error": "裁判未同时查询数据库和知识库"}
    obj = res.get("obj") or {}
    ans = obj.get("answerable")
    if isinstance(ans, str):
        ans = ans.strip().lower() in ("true", "1", "yes", "是")
    ans = bool(ans)
    reason = str(obj.get("reason") or "").strip()
    if not ans:
        fact = str(obj.get("expect_fact") or "").strip()
        if fact:
            return {"ok": False, "error": f"answerable=false 却有 expect_fact：{fact[:40]}"}
        if not reason:
            return {"ok": False, "error": "answerable=false 缺少 reason"}
        return {"ok": True, "answerable": False, "expect": "", "gold_docs": [], "aspect": "",
                "expect_fact": "", "reason": reason}

    aspect_raw = str(obj.get("aspect") or "").strip()
    if aspect_raw not in ASPECT_MAP:
        return {"ok": False, "error": f"aspect 不在允许集合：{aspect_raw}"}
    label, tag = ASPECT_MAP[aspect_raw]
    fact = str(obj.get("expect_fact") or "").strip()
    fact = _strip_leading_label(fact, label)
    # 去除行首项目符号
    fact = re.sub(r"(?m)^\s*[-·•]\s*", "", fact).strip()
    if not fact:
        return {"ok": False, "error": "answerable=true 但 expect_fact 为空"}
    gids = obj.get("gold_chunk_ids")
    if isinstance(gids, str):
        gids = [gids]
    if not isinstance(gids, list):
        gids = []
    gids = [str(g).strip() for g in gids if str(g).strip()]
    if not gids:
        return {"ok": False, "error": "answerable=true 但缺少 gold_chunk_ids"}
    seen = res.get("chunks_seen") or {}
    bad = [g for g in gids if g not in seen]
    if bad:
        return {"ok": False, "error": f"gold_chunk_ids 不在本次 search_kb 返回里：{bad}"}
    known_bad = [g for g in gids if g not in chunks_by_id]
    if known_bad:
        return {"ok": False, "error": f"gold_chunk_ids 不在语料库：{known_bad}"}
    doc_ids: list[str] = []
    for g in gids:
        did = str(chunks_by_id[g]["doc_id"])
        if did not in doc_ids:
            doc_ids.append(did)
    if len(doc_ids) != 1:
        return {"ok": False, "error": f"gold 跨了多张券：{doc_ids}"}
    did = doc_ids[0]
    gold_text = "\n".join(str(chunks_by_id[g].get("text") or "")
                          for g in gids if str(chunks_by_id[g]["doc_id"]) == did)
    ok_g, err_g = _ground_fact(fact, gold_text)
    if not ok_g:
        return {"ok": False, "error": err_g}
    serial = str(docs_by_id[did]["serial"])
    # tags 写语料原始券号的数字部分：`canon_code` 一律按原始券号解释，而 chunk 的
    # `serial` 已是 Java 券号，直接取数字会被误当成原始序号（两者取值重叠）。
    tag_num = _legacy_tag(serial)
    expect = f"{label}：{fact}"
    return {
        "ok": True,
        "answerable": True,
        "expect": expect,
        "expect_fact": fact,
        "gold_chunk_ids": gids,
        "gold_docs": [did],
        "aspect": tag,
        "aspect_raw": aspect_raw,
        "tags": [tag_num, tag],
        "serial": serial,
        "reason": reason,
    }


def label_query(query: str, docs_by_id: dict, chunks_by_id: dict, max_attempts: int = 3) -> dict:
    """对单条 query 执行标注，校验失败时最多重试 max_attempts 次。"""
    last = None
    extra = ""
    for attempt in range(1, max_attempts + 1):
        res = _run_judge_once(query, extra=extra)
        v = _validate_judge(query, res, docs_by_id, chunks_by_id)
        last = {"res": res, "v": v, "attempt": attempt}
        if v.get("ok"):
            break
        extra = f"上一次标注未通过校验：{v.get('error')}。请重新按流程调用工具并输出合规 JSON。"
    v = last["v"]
    res = last["res"]
    return {
        "query": query,
        "status": "ok" if v.get("ok") else "rejected",
        "error": "" if v.get("ok") else v.get("error", ""),
        "attempts": last["attempt"],
        "answerable": v.get("answerable"),
        "expect": v.get("expect", ""),
        "expect_fact": v.get("expect_fact", ""),
        "gold_chunk_ids": v.get("gold_chunk_ids", []),
        "gold_docs": v.get("gold_docs", []),
        "aspect": v.get("aspect", ""),
        "aspect_raw": v.get("aspect_raw", ""),
        "tags": v.get("tags", []),
        "reason": v.get("reason", ""),
        "tool_calls": res.get("trace", []),
        "db_called": res.get("db_called", False),
        "kb_called": res.get("kb_called", False),
        "judge_version": JUDGE_VERSION,
    }


# ---------------------------------------------------------------------------
# 出题
# ---------------------------------------------------------------------------
CORE_QUERY_SYSTEM = """你是电商团购券客服评测集的出题人。根据一张券的资料，写 1-2 条真实顾客会问的问题。

要求：
1. 每条只问一个具体事实点，答案必须能在资料中明确找到，不要问资料没写的内容。
2. 每条问题必须完整写出店铺名和券名，脱离上下文也能读懂。
3. 不要问券类型（日常券/秒杀券）或券的形式（满减券/套餐券）。
4. 不要把答案写进问题里；不要照抄资料整句。
5. 两条问题问不同方面（如一条问有效期、一条问套餐明细/使用时间/价格/门店/预约/退款等）；资料只够支撑一条时就只出一条。
6. 问法要自然、像真实用户，不要套机械模板；禁止与【已有旧题】相同或只换一两个字。
7. 不要用“我买的/我的券/我的订单”等已购买口吻，只问券本身的条款。
输出 JSON：{"questions":[{"query":"...","aspect":"有效期"}]}
aspect 只能从：有效期、使用时间、套餐明细、价格、适用门店、预约信息、退款规则、使用规则、限购、其他 里选。"""

COLLO_QUERY_SYSTEM = """你是电商团购券客服评测集的出题人。把给定的正式问题改写成一条老顾客随口问的口语化问题。

要求：
1. 保持原问题问的事实不变，只问这一件事。
2. 口语化、自然、简短，像真实聊天；可以保留店铺简称或口语化线索，但不要出现完整的券名原文，要让熟悉这家店的人能唯一想到这张券。
3. 必须能脱离上下文读懂，不要出现“这个”“那个刚才说的”这类无指代内容（可以用“那个……的券”这类有特征描述的说法）。
4. 不要出现答案或问资料里没有的东西。
5. 不要与【已有旧题】重复。
6. 不要用“我在…买的/我买的/我的券”等已购买口吻，只问券本身的规则。
只输出 JSON：{"query":"..."}"""

NEG_CONCEPT_SYSTEM = """你是电商团购券客服评测集的出题人。请写一些顾客可能会问、但任何优惠券条款都不会写、数据库也无法回答的门店服务或平台功能问题。

要求：
1. 问题与某张券的具体条款无关：不要问有效期、价格、套餐明细、能否退款、几点能用、哪些店能用、能否预约等券面规则。
2. 要具体、自然、像真实用户咨询（如门店设施、支付方式、开票、加盟、会员、配送、预订等），不要和【已有旧题】重复。
3. 不要包含“满减券”“代金券”等券种名称。
只输出 JSON：{"queries":["...", "..."]}"""

NEG_VOUCHER_SYSTEM = """你是电商团购券客服评测集的出题人。请构造用户可能会问、但该店铺实际上并没有的券的问题。

要求：
1. 使用给定的真实店铺名，配一个该店没有的、听起来合理的券名（该店现有券名列表见输入，不要与现有券重名或明显同义）。
2. 每条问题只问一个事实（如多少钱、有效期多久、包含什么、能退吗），自然口语化。
3. 每条问题必须包含店铺名和不存在的券名，脱离上下文能读懂。
4. 不要与【已有旧题】重复。
只输出 JSON：{"queries":["...", "..."]}"""

FALLBACK_TEMPLATE = {
    "有效期": "{shop}的{name}有效期多久",
    "使用时间": "{shop}的{name}几点能用",
    "套餐明细": "{shop}的{name}包含什么",
    "价格": "{shop}的{name}多少钱",
    "适用门店": "{shop}的{name}哪些店能用",
    "预约信息": "{shop}的{name}要预约吗",
    "退款规则": "{shop}的{name}能退吗",
    "使用规则": "{shop}的{name}使用规则是什么",
    "限购": "{shop}的{name}限购几张",
}


def _material(doc: dict, max_chars: int = 2600) -> str:
    """拼接文档全部切片文本，并按 max_chars 截断。"""
    text = "\n".join(str(c.get("text") or "") for c in doc["chunks"])
    return text[:max_chars]


def _name_present(query: str, name: str) -> bool:
    """判断去除空白与括号后的名称是否完整出现在问句中。"""
    q = re.sub(r"[\s()（）\[\]【】]", "", query)
    n = re.sub(r"[\s()（）\[\]【】]", "", name)
    return bool(n) and n in q


def _detect_aspects(doc: dict) -> list[str]:
    """检测资料中明确出现的方面关键词，仅用于兜底与核对。"""
    text = _material(doc, 5000)
    out = []
    rules = [
        ("有效期", r"有效期|有效期内|购买后\s*\d|自购买|使用期限"),
        ("使用时间", r"使用时间|可用时段|营业时间|就餐时间|使用时段"),
        ("套餐明细", r"套餐明细|套餐内容|菜品|包含|明细"),
        ("价格", r"价格：|团购价|门市价|到手|售价|价值\d"),
        ("适用门店", r"适用门店|适用范围|店通用|门店可用|适用餐厅"),
        ("预约信息", r"预约"),
        ("退款规则", r"退款|退吗|退换|自动退"),
        ("限购", r"限购"),
        ("使用规则", r"使用规则|不可同享|不可叠加|仅限|使用须知"),
    ]
    for name, pat in rules:
        if re.search(pat, text):
            out.append(name)
    return out


def gen_core_for_doc(doc: dict, old_by_doc: dict[str, list[str]], old_norm: set[str]) -> list[dict]:
    """为单篇文档生成 1 至 2 条核心问题。

    模型输出需通过筛选：包含完整店铺名与券名、aspect 合法、不与旧题重复且方面
    不重复；不足 2 条时使用资料中检测到的方面配合固定模板补充。
    """
    did = doc["doc_id"]
    old = old_by_doc.get(did, [])
    user = json.dumps({
        "doc_id": did,
        "shop": doc["shop"],
        "voucher_name": doc["voucher_name"],
        "voucher_type": doc.get("voucher_type", ""),
        "form": doc.get("form", ""),
        "已有旧题（不要重复或仅换字）": old[:5],
        "资料": _material(doc),
    }, ensure_ascii=False)
    questions: list[dict] = []
    for attempt in range(2):
        try:
            raw = chat(CORE_QUERY_SYSTEM, user, json_mode=True, max_tokens=450, temperature=0.6)
            obj = load_object(raw)
        except Exception:
            continue
        arr = obj.get("questions")
        if not isinstance(arr, list):
            continue
        for it in arr:
            if not isinstance(it, dict):
                continue
            q = str(it.get("query") or "").strip()
            asp = str(it.get("aspect") or "").strip()
            if not q:
                continue
            if asp not in ASPECT_MAP:
                continue
            if not (_name_present(q, doc["shop"]) and _name_present(q, doc["voucher_name"])):
                continue
            if norm_text(q) in old_norm:
                continue
            if any(norm_text(q) == norm_text(x["query"]) for x in questions):
                continue
            if any(x["aspect"] == asp for x in questions):
                continue
            questions.append({"query": q, "aspect": asp})
            if len(questions) >= 2:
                break
        if len(questions) >= 2:
            break
        if not questions:
            user += "\n\n上一次输出不合格：每条问题必须包含完整店铺名和券名、aspect 合法、且不得与旧题重复。"
    # 不足 2 条时用检测到的方面补充，保证每篇文档至少 1 条、目标 2 条
    detected = _detect_aspects(doc)
    if len(questions) < 2:
        used_asp = {q["aspect"] for q in questions}
        for asp in detected + [k for k in FALLBACK_TEMPLATE if k not in detected]:
            if len(questions) >= 2:
                break
            if asp in used_asp or asp not in FALLBACK_TEMPLATE:
                continue
            tpl = FALLBACK_TEMPLATE[asp].format(shop=doc["shop"], name=doc["voucher_name"])
            q = tpl if norm_text(tpl) not in old_norm else "请问" + tpl
            if norm_text(q) in old_norm:
                q = "想问下" + tpl
            questions.append({"query": q, "aspect": asp})
            used_asp.add(asp)
    if not questions:
        questions.append({"query": "请问" + FALLBACK_TEMPLATE["有效期"].format(
            shop=doc["shop"], name=doc["voucher_name"]), "aspect": "有效期"})
    return [{"doc_id": did, "shop": doc["shop"], "voucher_name": doc["voucher_name"],
             **q} for q in questions[:2]]


def gen_collo_query(doc: dict, aspect: str, old_norm: set[str]) -> str | None:
    """为指定方面生成口语化问法；生成失败或重试后仍不合格时返回 None。"""
    base = FALLBACK_TEMPLATE.get(aspect, "{shop}的{name}怎么规定").format(
        shop=doc["shop"], name=doc["voucher_name"])
    user = json.dumps({
        "shop": doc["shop"],
        "voucher_name": doc["voucher_name"],
        "aspect": aspect,
        "正式问题": base,
        "已有旧题": list(old_norm)[:0],
        "资料摘录": _material(doc, 900),
    }, ensure_ascii=False)
    for _ in range(2):
        try:
            raw = chat(COLLO_QUERY_SYSTEM, user, json_mode=True, max_tokens=120, temperature=0.7)
            obj = load_object(raw)
            q = str(obj.get("query") or "").strip()
        except Exception:
            continue
        if not q:
            continue
        if norm_text(q) in old_norm:
            continue
        if _name_present(q, doc["voucher_name"]):
            # 输出包含完整券名原文时要求改用口语描述
            user += "\n上一次把完整券名写进去了，请改成口语描述，不要出现完整券名原文。"
            continue
        return q
    return None


def gen_neg_queries(existing: set[str], old_norm: set[str], wants: int, system: str,
                    user_extra: dict) -> list[str]:
    """生成负例问句：过滤与旧题及已生成问句重复的条目，最多返回 wants 条。"""
    out: list[str] = []
    user = json.dumps(user_extra, ensure_ascii=False)
    for attempt in range(4):
        try:
            raw = chat(system, user, json_mode=True, max_tokens=600, temperature=0.7)
            obj = load_object(raw)
            arr = obj.get("queries")
        except Exception:
            arr = None
        if isinstance(arr, list):
            for q in arr:
                q = str(q or "").strip()
                if q and norm_text(q) not in old_norm and norm_text(q) not in existing:
                    out.append(q)
                    existing.add(norm_text(q))
        if len(out) >= wants:
            break
        user += "\n请再换不同主题补充生成。"
    return out[:wants]


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def load_trace(path: Path) -> dict[str, dict]:
    """读取已有 trace，仅返回 judge_version 与当前版本一致且 status 为 ok 的记录。"""
    done: dict[str, dict] = {}
    if not path.exists():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except Exception:
            continue
        if r.get("judge_version") == JUDGE_VERSION and r.get("status") == "ok":
            done[norm_text(r.get("query", ""))] = r
    return done


_trace_lock = threading.Lock()


def append_trace(path: Path, rec: dict) -> None:
    """线程安全地向 trace 文件追加一条 JSON 记录。"""
    with _trace_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def run_parallel(items: list, fn, workers: int, label: str) -> list:
    """使用线程池并发执行 fn，按完成顺序收集结果；单条异常记录为 rejected。"""
    results: list = []
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, it): it for it in items}
        for i, fut in enumerate(as_completed(futs), 1):
            it = futs[fut]
            try:
                res = fut.result()
            except Exception as exc:  # noqa: BLE001
                res = {"status": "rejected", "error": f"{type(exc).__name__}: {exc}",
                       "query": (it if isinstance(it, str) else it.get("query", ""))}
            results.append(res)
            if i % 10 == 0 or i == len(items):
                print(f"  [{label}] {i}/{len(items)}  {time.perf_counter()-t0:.0f}s", flush=True)
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "core", "collo", "negative"])
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    ap.add_argument("--trace", default=str(TRACE_PATH))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit-docs", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--target-collo", type=int, default=24)
    ap.add_argument("--target-neg-concept", type=int, default=10)
    ap.add_argument("--target-neg-voucher", type=int, default=8)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = Path(args.trace)
    rows, chunks_by_id, docs_by_id = load_chunks()
    all_docs = sorted(docs_by_id.values(), key=lambda d: d["doc_id"])
    if args.limit_docs:
        all_docs = all_docs[: args.limit_docs]
    old_norm, old_by_doc = load_old_queries()
    done = load_trace(trace_path) if args.resume else {}

    print(f"文档 {len(all_docs)} 篇，语料块 {len(chunks_by_id)}", flush=True)

    def judge_and_record(query: str) -> dict:
        key = norm_text(query)
        if key in done:
            rec = dict(done[key])
            rec["status"] = "ok"
            return rec
        rec = label_query(query, docs_by_id, chunks_by_id)
        rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        # 所有结果均写入 trace（含失败记录，便于复核）；仅 status 为 ok 的记录可复用
        append_trace(trace_path, rec)
        return rec

    core_rows: list[dict] = []
    collo_rows: list[dict] = []
    neg_rows: list[dict] = []
    rng = random.Random(20261214)

    # ---- core ----
    if args.stage in ("all", "core"):
        print("[1/4] 生成 core 问题...", flush=True)
        q_items: list[dict] = []
        qres = run_parallel(all_docs, lambda d: gen_core_for_doc(d, old_by_doc, old_norm),
                            args.workers, "出题")
        for arr in qres:
            if isinstance(arr, list):
                q_items.extend(arr)
        print(f"  待标注 core {len(q_items)} 条", flush=True)
        print("[2/4] 裁判标注 core（先查库/知识库）...", flush=True)
        judged = run_parallel(q_items, lambda it: {**judge_and_record(it["query"]), "meta": it},
                              args.workers, "标注core")
        for r in judged:
            meta = r.get("meta") or {}
            if r.get("status") != "ok" or not r.get("answerable"):
                continue
            core_rows.append({
                "query": meta["query"],
                "gold_docs": r["gold_docs"],
                "expect": r["expect"],
                "tags": r["tags"],
            })
        core_rows.sort(key=lambda x: (int(x["tags"][0]) if str(x["tags"][0]).isdigit() else 0, x["query"]))
        for i, r in enumerate(core_rows, 1):
            r["id"] = f"c{i:03d}"
            rows_move = {"id": r["id"], "query": r["query"], "gold_docs": r["gold_docs"],
                         "expect": r["expect"], "tags": r["tags"]}
            r.clear()
            r.update(rows_move)
        (out_dir / "core.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in core_rows) + "\n", encoding="utf-8")
        print(f"  core 入库 {len(core_rows)} 条", flush=True)

    # ---- colloquial ----
    if args.stage in ("all", "collo"):
        print("[3/4] 生成 colloquial 问题...", flush=True)
        docs_shuffle = all_docs[:]
        rng.shuffle(docs_shuffle)
        # 选择方面：优先在该券检测到的方面之间轮转，保证方面分布均衡
        aspects_pool = ["有效期", "套餐明细", "使用时间", "价格", "适用门店", "预约信息", "退款规则", "使用规则", "限购"]
        cands: list[str] = []
        for i, d in enumerate(docs_shuffle):
            if len(cands) >= args.target_collo + 10:
                break
            det = _detect_aspects(d)
            if not det:
                det = aspects_pool
            asp = det[i % len(det)]
            q = gen_collo_query(d, asp, old_norm)
            if q:
                cands.append(q)
        judged = run_parallel(cands, judge_and_record, args.workers, "标注collo")
        for r in judged:
            if r.get("status") == "ok" and r.get("answerable") and len(collo_rows) < args.target_collo:
                collo_rows.append({
                    "query": r["query"],
                    "gold_docs": r["gold_docs"],
                    "expect": r["expect"],
                    "tags": r["tags"],
                })
        collo_rows.sort(key=lambda x: (x["gold_docs"], x["expect"], x["query"]))
        for i, r in enumerate(collo_rows, 1):
            r["id"] = f"q{i:02d}"
        (out_dir / "colloquial.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in collo_rows) + "\n", encoding="utf-8")
        print(f"  colloquial 入库 {len(collo_rows)} 条（候选 {len(cands)}）", flush=True)

    # ---- negative ----
    if args.stage in ("all", "negative"):
        print("[4/4] 生成 negative 问题...", flush=True)
        neg_seen: set[str] = set()
        # 池外概念
        concept_qs = gen_neg_queries(
            neg_seen, old_norm, args.target_neg_concept + 8, NEG_CONCEPT_SYSTEM, {
                "要求数量": args.target_neg_concept + 8,
                "已有旧题": sorted(old_norm)[:0],
            })
        # 券池无此券
        shop_names = sorted({d["shop"] for d in all_docs})
        sample_shops = rng.sample(shop_names, min(10, len(shop_names)))
        existing_by_shop = {}
        for s in sample_shops:
            names = [str(v.get("name")) for v in _all_vouchers()
                     if str(v.get("shop_name") or "") == s]
            existing_by_shop[s] = names[:8]
        voucher_qs = gen_neg_queries(
            neg_seen, old_norm, args.target_neg_voucher + 8, NEG_VOUCHER_SYSTEM, {
                "要求数量": args.target_neg_voucher + 8,
                "可选店铺及其现有券名": existing_by_shop,
            })
        all_neg = [(q, "池外概念") for q in concept_qs] + [(q, "券池无此券") for q in voucher_qs]
        judged = run_parallel([q for q, _ in all_neg],
                              lambda q: {**judge_and_record(q), "_tag": q}, args.workers, "标注neg")
        kept_concept = 0
        kept_voucher = 0
        for r in judged:
            if r.get("status") != "ok" or r.get("answerable"):
                continue
            tag = next((t for q, t in all_neg if q == r["query"]), "池外概念")
            if tag == "池外概念" and kept_concept >= args.target_neg_concept:
                continue
            if tag == "券池无此券" and kept_voucher >= args.target_neg_voucher:
                continue
            if tag == "池外概念":
                kept_concept += 1
            else:
                kept_voucher += 1
            neg_rows.append({"query": r["query"], "tags": ["", tag]})
        neg_rows.sort(key=lambda x: (0 if x["tags"][1] == "池外概念" else 1, x["query"]))
        for i, r in enumerate(neg_rows, 1):
            r["id"] = f"n{i:02d}"
            # 字段顺序与既有数据集保持一致
            neg_rows[i - 1] = {"id": r["id"], "query": r["query"], "tags": r["tags"]}
        (out_dir / "negative.jsonl").write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in neg_rows) + "\n", encoding="utf-8")
        print(f"  negative 入库 {len(neg_rows)} 条（池外 {kept_concept}，无此券 {kept_voucher}）", flush=True)

    print(f"完成，输出目录 {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
