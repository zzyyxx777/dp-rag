"""GET /health 的响应模型。"""
from __future__ import annotations

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str
    checks: dict[str, bool]
