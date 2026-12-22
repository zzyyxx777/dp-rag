"""向量模型出口：查询侧单条编码。

批量编码保留在 `ingestion/indexer.py`：其中包含退避重试、限速判断与 token
统计，属于入库流程职责。本模块仅提供客户端构造与查询侧单条编码，建库仍使用
indexer 自身实现。

**单例带锁。** 与 `chat.py` 一致：查询当前串行执行（图执行锁），API 层后续
放开并发时也不会重复建立连接。`get_client()` 在首次调用时校验 key，导入本模块
不要求 `.env` 配置完整。
"""

from __future__ import annotations

import threading

from openai import OpenAI

from rag.config import settings

_client: OpenAI | None = None
_client_lock = threading.Lock()


def get_client() -> OpenAI:
    """进程级共享的 DashScope 客户端（OpenAI 兼容接口）。"""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                if not settings.dashscope_api_key:
                    raise RuntimeError(
                        "缺少 DASHSCOPE_API_KEY。在项目根目录建 .env 并写入：\n"
                        "    DASHSCOPE_API_KEY=sk-xxxx\n"
                        "（.env 已在 .gitignore 里，不会进 git）"
                    )
                _client = OpenAI(api_key=settings.dashscope_api_key,
                                 base_url=settings.embedding_base_url)
    return _client


def embed_query(text: str) -> list[float]:
    """为单条查询生成向量。建库批量编码位于 `ingestion/indexer.py`。"""
    resp = get_client().embeddings.create(
        model=settings.embedding_model,
        input=[text],
        dimensions=settings.embedding_dim,
        encoding_format="float",
    )
    return resp.data[0].embedding
