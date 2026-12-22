"""工具注册表模块：集中维护已注册工具及其名称映射。

当前三个工具均为只读操作，因此不包含权限过滤。引入写操作后，再由 `allowed_for()`
按风险等级与上下文进行过滤。
"""

from __future__ import annotations

from typing import Any, Iterable

from rag.tools.base import Tool
from rag.tools.knowledge import SearchKBTool
from rag.tools.order import GetOrdersTool
from rag.tools.voucher import GetVouchersTool

TOOLS: tuple[Tool, ...] = (GetVouchersTool(), GetOrdersTool(), SearchKBTool())

_BY_NAME: dict[str, Tool] = {t.name: t for t in TOOLS}


def names() -> tuple[str, ...]:
    return tuple(_BY_NAME)


def get_tool(name: str) -> Tool:
    tool = _BY_NAME.get(name)
    if tool is None:
        raise KeyError(f"未注册的工具: {name}；已注册: {', '.join(_BY_NAME)}")
    return tool


def schemas(allowed: Iterable[str] | None = None) -> list[dict[str, Any]]:
    """返回 function calling 所需的 schema 列表。`allowed` 为 None 时返回全部工具。"""
    if allowed is None:
        picked = list(_BY_NAME)
    else:
        picked = [n for n in allowed if n in _BY_NAME]
    return [get_tool(n).openai_schema() for n in picked]
