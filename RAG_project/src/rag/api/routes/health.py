"""GET /health：连通性探测，不执行查询，不产生模型费用。

三项检查对应不同的故障面：模型 key 缺失时路由模型与生成模型不可用（路由退回
规则兜底）；MySQL 不可用时取数节点无法读取券表与订单数据；Milvus 不可用时
取数节点无法检索条款。分项返回便于定位故障层。
"""
from __future__ import annotations

import socket
from urllib.parse import urlparse

from fastapi import APIRouter

from rag.api.schemas import HealthResponse
from rag.config import settings
from rag.db import ping as db_ping

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    checks = {
        "model_key": bool(settings.deepseek_api_key),
        "mysql": db_ping(),
        "milvus": _check_milvus(),
    }
    return HealthResponse(status="ok" if all(checks.values()) else "degraded",
                          checks=checks)


def _check_milvus() -> bool:
    """仅探测 TCP 连通性，不初始化 MilvusClient：客户端初始化会拉取较多元数据，开销较大。"""
    parsed = urlparse(settings.milvus_uri)
    host = parsed.hostname or "localhost"
    port = parsed.port or 19530
    try:
        with socket.create_connection((host, port), timeout=1.0):
            return True
    except OSError:
        return False
