"""工具执行器：由模型选择工具的有界循环。

仅在调用链形状未知时使用该执行器。目录类问题（有哪些券）与纯规则类问题（能否叠加）
由节点直接调用工具，无需额外模型往返；进入该循环会增加一次模型调用，且无法获取
额外信息。适用场景为依赖中间结果的调用链（订单号 → 券号 → 条款），其所需步数取决于
订单对应的券种，无法在编排期确定。

券号过滤由代码强制执行，而非依赖模型遵循。若模型调用 `search_kb` 时未传入
`voucher_ids`，其他券种的条款可能混入结果（如询问 03 号套餐却召回 04 号夜宵套餐，
两者措辞相近，相似度难以区分）。因此此处实现强制规则：本轮 `get_orders` 已取得券号
时，`search_kb` 必须携带该券号，模型未填写时由执行器补充。该约束由代码保证。

执行步数设硬上限。达到上限后以已有结果收尾并将 `final` 留空，由节点决定基于不完整
证据作答或转人工；执行器不替上层做此决策。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Iterable

from rag.llm import chat_tools
from rag.tools.base import ToolContext, ToolResult
from rag.tools.registry import get_tool, schemas

# 单条工具结果回传给模型时的字符上限。工具输出为结构化字段，超长内容会挤占后续
# 对话空间，因此超过上限时截断。
_MAX_TOOL_CHARS = 4000


@dataclass
class ExecResult:
    """一轮工具执行的结果。

    `data` 按工具名分组累积原始输出，供节点提取证据；`trace` 用于观测，记录每步的
    工具名、参数、成功状态与耗时。
    """

    final: str = ""
    data: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0
    note: str = ""

    def rows_of(self, tool: str) -> list[dict[str, Any]]:
        return list(self.data.get(tool) or [])


def _voucher_ids_so_far(data: dict[str, list[dict[str, Any]]]) -> list[str]:
    """从已执行的 get_orders 结果中收集券号，去重并保持出现顺序。"""
    ids: list[str] = []
    for out in data.get("get_orders") or []:
        for row in out.get("orders") or []:
            vid = str(row.get("voucher_id") or "").strip()
            if vid and vid not in ids:
                ids.append(vid)
    return ids


def run_tools(
    question: str,
    system: str,
    allowed: Iterable[str],
    *,
    context: ToolContext | None = None,
    max_steps: int = 3,
) -> ExecResult:
    """在 `allowed` 范围内由模型选择并调用工具，最多执行 `max_steps` 步。

    不向外抛出异常：模型调用失败、参数非合法 JSON、工具名越界等情况均记录至 `trace`
    并以当前结果收尾。取数链失败时返回的证据少于完整链路，而非中断整轮流程。
    """
    ctx = context or ToolContext()
    allow = list(allowed)
    tools = schemas(allow)
    if not tools:
        return ExecResult(note="allowed 为空，未执行")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": question},
    ]
    result = ExecResult()

    for step in range(1, max_steps + 1):
        result.steps = step
        try:
            msg = chat_tools(messages, tools)
        except Exception as exc:  # noqa: BLE001 —— 模型调用失败时按证据不足收尾
            result.note = f"model: {type(exc).__name__}: {exc}"
            return result

        calls = msg.get("tool_calls") or []
        if not calls:
            result.final = str(msg.get("content") or "").strip()
            return result

        messages.append({
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": calls,
        })

        for call in calls:
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            args = _parse_args(fn.get("arguments"))

            if name not in allow:
                res = ToolResult(name=name, success=False,
                                 error=f"工具未授权: {name}；可用: {', '.join(allow)}")
            else:
                if name == "search_kb":
                    args = _enforce_voucher_ids(args, result.data)
                res = get_tool(name).run(args, ctx)

            result.trace.append({
                "step": step,
                "tool": name,
                "args": args,
                "ok": res.success,
                "error": res.error,
                "ms": res.ms,
            })
            if res.success:
                result.data.setdefault(name, []).append(res.output)
            messages.append({
                "role": "tool",
                "tool_call_id": call.get("id") or "",
                "content": _tool_message(res),
            })

    result.note = f"达到步数上限 {max_steps}"
    return result


def _parse_args(raw: Any) -> dict[str, Any]:
    """解析模型返回的 arguments 字符串。解析失败时返回空参数，由 pydantic 报告缺失字段。"""
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _enforce_voucher_ids(args: dict[str, Any], data: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    """本轮已查询订单且模型未传入券号时，补充券号参数。

    仅在模型未填写时补充，不覆盖模型已提供的值：模型可能已从上下文获得更准确的券号。
    """
    if args.get("voucher_ids"):
        return args
    ids = _voucher_ids_so_far(data)
    if ids:
        return {**args, "voucher_ids": ids}
    return args


def _tool_message(res: ToolResult) -> str:
    payload: dict[str, Any] = res.output if res.success else {"error": res.error}
    text = json.dumps(payload, ensure_ascii=False, default=str)
    if len(text) > _MAX_TOOL_CHARS:
        text = text[:_MAX_TOOL_CHARS] + "…(已截断)"
    return text
