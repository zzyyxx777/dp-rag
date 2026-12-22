"""POST /chat 的请求与响应模型。

本组模型构成接口契约，变更时需同步 `web/index.html` 的渲染逻辑。

`ChatResponse.verified` 允许为 null：闲聊与拒答不经过 verify，填 true 或
false 均不准确，null 表示未参与校验。
"""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, field_validator

from rag.api.schemas.common import MAX_QUERY, clean_query


class ChatRequest(BaseModel):
    query: str = Field(..., max_length=MAX_QUERY, examples=["清仓券能跟会员折扣叠加吗"])
    session_id: str | None = Field(None, description="多轮时传上一轮返回的会话号")
    user_id: str = Field(
        "",
        max_length=32,
        description="提问者身份（Java 侧 tb_user.id，由登录态注入）。留空表示未登录："
                    "券规则类问题正常回答，涉及订单的问题转「未登录，请登录后再查」。"
                    "**不要从用户问题文本中解析该字段。**",
    )

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        return clean_query(v)


class Citation(BaseModel):
    voucher_id: str
    name: str


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation]
    route: str
    entities: list[str]
    confidence: float
    refused: bool
    login_required: bool = Field(
        False, description="True 表示问题涉及订单但未登录，本次未查询任何订单数据"
    )
    verified: bool | None = Field(None, description="闲聊与拒答不参与校验，为 null")
    session_id: str
    latency: dict[str, int]
    retrieval: dict[str, Any] = Field(
        default_factory=dict,
        description="重检索过程（hops / sufficient / missing / trace）；只查券表时为空",
    )
