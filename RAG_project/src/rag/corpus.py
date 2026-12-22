"""语料派生的元数据：按券号取「形式」与「套餐明细」。

券表（`tb_voucher`）只存身份信息，不存事实：券的形式（套餐券 / 满减券）与套餐
明细均来自语料 `chunks.jsonl`。本模块集中读取该文件并按 mtime 失效缓存，供两处
使用，避免各自实现一份解析：

- `rag.db.query_vouchers` 补齐 `form` 字段（券表无该列）；
- `rag.graph.nodes.generate` 在身份行后附加套餐明细。

券号（chunk 的 `serial`）已统一为 Java 侧 `tb_voucher.id` 的字符串形式，由
`ingestion/splitter.py` 依据 `voucher_id_map.json` 覆写；本模块只按该键索引，
不关心其写法。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from rag.config import settings

# 「## 套餐明细」小节标题，以及其后第一个小节标题，用于截取明细正文。
DETAIL_HEAD = re.compile(r"^##\s*套餐明细\s*$", re.M)
_NEXT_HEAD = re.compile(r"^##\s", re.M)
_BULLET = re.compile(r"^\s*\\?[-*]\s+")
# 条款中的条目编号：「1. 」「2、」，提取品项时需移除，避免呈现为清单残片。
_ITEM_NO = re.compile(r"^\s*\d+\s*[.、)．]\s*")
# 明细中部分行仅写选择规则，不写内容：「3选1，不可重复选」「2选1」「任选」。
# 它们属于明细的约束，而非「券包含什么」，这类行整行跳过，取后续列出品项的行。
_ONLY_RULE = re.compile(
    r"^[\d一二三四五六七八九十]+\s*选\s*\d+\s*[，,。；;]?.*$|^不可重复选.*$|^任选.*$"
)
# 明细串进入身份行的长度上限。按整项截断，不切分半句（见 `_join_items`）。
DETAIL_MAX = 160

_cache: tuple[float, list[dict[str, Any]]] | None = None


def _rows() -> list[dict[str, Any]]:
    """读取 `chunks.jsonl` 全部行，按 mtime 缓存。文件不可读时返回空列表。"""
    global _cache
    path = Path(settings.chunks_path)
    try:
        mtime = path.stat().st_mtime
    except OSError:
        return []
    if _cache and _cache[0] == mtime:
        return _cache[1]
    rows: list[dict[str, Any]] = []
    try:
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        return []
    _cache = (mtime, rows)
    return rows


def form_by_serial() -> dict[str, str]:
    """券号 → 形式（套餐券 / 满减券）。同一券号取首个非空值。

    语料中缺失该券时返回的字典不含该键，调用方需按「无此字段」处理，不得补默认
    值——形式属于事实，缺资料时应留空而非猜测。
    """
    out: dict[str, str] = {}
    for d in _rows():
        serial = str(d.get("serial") or "")
        form = str(d.get("form") or "").strip()
        if serial and form and serial not in out:
            out[serial] = form
    return out


def detail_by_serial() -> dict[str, str]:
    """券号 → 套餐明细（全部品项，以「、」连接）。

    必须取全部品项，不能仅取第一行：仅解析第一行时，40 张含明细的券中 35 张
    只剩第一项，答案只会答出一项，而校验无法识别「漏项」（仅检查金额出处）。
    """
    out: dict[str, str] = {}
    for d in _rows():
        serial = str(d.get("serial") or "")
        text = str(d.get("text") or "")
        if not serial or serial in out or "套餐明细" not in text:
            continue
        m = DETAIL_HEAD.search(text)
        if not m:
            continue
        rest = text[m.end():]
        nxt = _NEXT_HEAD.search(rest)
        body = rest[:nxt.start()] if nxt else rest
        items: list[str] = []
        for raw in body.splitlines():
            s = _BULLET.sub("", raw).strip()
            if len(s) < 6 or _ONLY_RULE.match(s):
                continue
            items.append(_ITEM_NO.sub("", s).strip())
        if items:
            out[serial] = _join_items(items)
    return out


def _join_items(items: list[str], sep: str = "、") -> str:
    """将品项串成一行，超过 `DETAIL_MAX` 时按整项截断。

    「整项」为硬性要求：截断在词中间（「封缸肉烩豆」）会使模型照抄不存在的菜名，
    比不提供更糟。
    """
    out = ""
    for it in items:
        cand = f"{out}{sep}{it}" if out else it
        if len(cand) > DETAIL_MAX:
            break
        out = cand
    return out or items[0][:DETAIL_MAX]
