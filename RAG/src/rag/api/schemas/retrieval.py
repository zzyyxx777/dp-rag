"""POST /retrieve 的请求与响应模型。

该端点用于参数调整与召回排查。`Hit` 原样展开检索层返回的字段，不在接口层
裁剪，以便分析排序结果与排查召回问题。
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

from rag.api.schemas.common import MAX_QUERY, clean_query


class RetrieveRequest(BaseModel):
    query: str = Field(..., max_length=MAX_QUERY)
    top_k: int = Field(5, ge=1, le=20)
    use_rerank: bool = True
    category: str | None = Field(None, description="元数据过滤，如 voucher / legal")

    @field_validator("query")
    @classmethod
    def _not_blank(cls, v: str) -> str:
        return clean_query(v)


class Hit(BaseModel):
    serial: str
    shop: str
    voucher_name: str
    section: str
    score: float
    text: str


class RetrieveResponse(BaseModel):
    query: str
    hits: list[Hit]
