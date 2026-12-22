"""工具契约模块：定义工具基类、上下文与统一返回结构。

接口形式参考 JEen-wang/Adaptive-rag 的 `app/tools/base.py`：包含四个类属性
（`name` / `description` / `risk` / `input_model`），`parse()` 使用 pydantic 校验参数，
`run()` 在参数校验后执行，`execute()` 由子类实现，`openai_schema()` 由
`model_json_schema()` 生成，不手写 JSON。

与参考实现在以下三处不同：

1. 同步实现。参考实现的 `execute` 为异步函数，因其 HTTP 客户端至 Milvus、检索器
   的整条链路均为异步。本项目依赖的 pymysql、httpx 客户端与 LangGraph 均为同步，
   若写成 `async def`，只能在外部以 `asyncio.run()` 包装，每次调用都会创建并销毁
   事件循环并占用线程，开销高于同步实现；且节点处于事件循环内时会直接报错。

2. `ToolContext` 仅保留三个只读字段。参考实现包含 `confirmed_action_id` 与
   `idempotency_key`，用于写操作去重与人工确认；当前工具均为只读操作，预留恒为 None
   的字段会造成已具备写操作保障的误解。

3. `ToolResult` 增加 `ms` 字段。参考实现的结果不携带耗时信息，本项目的 `latency`
   字典按节点记录，在工具层测量耗时后调用点无需重复计时。

通用约束：工具层不向外抛出异常。参考实现在 `run()` 中将异常包装为
`ToolExecutionError` 上抛并由 planner 处理；本实现直接将异常转换为 `success=False`
的结果返回调用方。模型收到失败结果后可调整参数重试，节点则将其记录至 `get_note`，
双方均无需额外的 try/except 包装。
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from pydantic import BaseModel, ValidationError


class ToolRisk(str, Enum):
    """工具风险等级。当前仅使用 READ，其余三档为写操作预留。"""

    READ = "read"
    WRITE = "write"
    DESTRUCTIVE = "destructive"
    EXTERNAL = "external"


class ToolError(Exception):
    """工具层异常基类。"""


class InvalidArguments(ToolError):
    """参数未通过 input_model 校验时抛出。"""


class ToolExecutionError(ToolError):
    """执行阶段失败（如数据库连接失败、检索异常）。"""


@dataclass
class ToolContext:
    """每次工具调用注入的上下文。

    `user_id` 由 Java 侧登录态注入（`POST /chat` 的 `user_id`），工具侧不做任何
    回退：留空表示未登录，订单类工具直接返回失败，而不是回退到某个默认用户——
    回退等于以他人身份查询订单。未登录用户仍可使用不涉及订单的工具（券目录、
    条款检索）。
    """

    user_id: str = ""
    session_id: str = ""
    trace_id: str = ""


class ToolResult(BaseModel):
    """工具统一返回结构。`output` 为结构化数据而非自然语言。

    模型接收的始终是结构化字段，最终措辞由 generate 环节决定；同一份结果既可用于
    拼接证据，也可直接返回给执行器中的模型，无需为两个消费方分别实现格式化逻辑。
    """

    name: str
    success: bool
    output: dict[str, Any] = {}
    error: str | None = None
    risk: ToolRisk = ToolRisk.READ
    truncated: bool = False
    ms: int = 0


class Tool:
    """工具基类。子类需声明四个类属性并实现 `execute`。"""

    name: str = ""
    description: str = ""
    risk: ToolRisk = ToolRisk.READ
    input_model: type[BaseModel]

    def parse(self, arguments: dict[str, Any]) -> BaseModel:
        try:
            return self.input_model.model_validate(arguments or {})
        except ValidationError as exc:
            raise InvalidArguments(f"{self.name} 参数不合法: {exc}") from exc

    def run(self, arguments: dict[str, Any], context: ToolContext | None = None) -> ToolResult:
        """校验参数并执行工具；任何失败均转换为 `success=False` 的结果，不向外抛出异常。"""
        ctx = context or ToolContext()
        t0 = time.perf_counter()
        try:
            parsed = self.parse(arguments)
        except InvalidArguments as exc:
            return ToolResult(name=self.name, success=False, error=str(exc),
                              risk=self.risk, ms=_ms(t0))
        try:
            result = self.execute(parsed, ctx)
        except Exception as exc:  # noqa: BLE001 —— 工具失败需降级处理，避免中断整轮流程
            return ToolResult(name=self.name, success=False,
                              error=f"{type(exc).__name__}: {exc}",
                              risk=self.risk, ms=_ms(t0))
        result.ms = _ms(t0)
        return result

    def execute(self, parsed: BaseModel, context: ToolContext) -> ToolResult:
        raise NotImplementedError

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.input_model.model_json_schema(),
            },
        }


def _ms(t0: float) -> int:
    return int((time.perf_counter() - t0) * 1000)
