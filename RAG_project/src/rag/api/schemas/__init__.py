"""接口层请求与响应模型。

按端点分组：`chat.py`、`retrieval.py`、`health.py`，共用组件位于 `common.py`。

模型未置于 `rag/schemas/` 顶层，因为当前仅由 API 层消费；按消费者组织边界更
清晰。
"""
from rag.api.schemas.chat import ChatRequest, ChatResponse, Citation
from rag.api.schemas.common import MAX_QUERY, clean_query
from rag.api.schemas.health import HealthResponse
from rag.api.schemas.retrieval import Hit, RetrieveRequest, RetrieveResponse

__all__ = [
    "MAX_QUERY", "clean_query",
    "ChatRequest", "ChatResponse", "Citation",
    "RetrieveRequest", "RetrieveResponse", "Hit",
    "HealthResponse",
]
