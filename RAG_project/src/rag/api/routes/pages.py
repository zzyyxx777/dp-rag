"""根路径与网页入口。

前端为无依赖单页（无构建步骤），直接读取文件返回，不使用 StaticFiles 挂载：
挂载到 `/` 会与 root() 路由冲突，挂载到子路径则需调整 HTML 资源前缀。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

# src/rag/api/routes/pages.py 的 parents[4] 为项目根目录。
# 该层级依赖当前文件位置，移动文件时需同步调整，否则 /app 返回 404。
WEB_UI = Path(__file__).resolve().parents[4] / "web" / "index.html"

router = APIRouter(tags=["pages"])


@router.get("/", include_in_schema=False)
def root() -> dict[str, Any]:
    return {"service": "voucher-rag", "ui": "/app", "docs": "/docs",
            "endpoints": ["/chat", "/retrieve", "/health"]}


@router.get("/app", include_in_schema=False)
def app_page() -> FileResponse:
    """网页版对话界面。修改 HTML 后刷新浏览器即可生效，无需重启进程。"""
    if not WEB_UI.exists():
        raise HTTPException(status_code=404, detail=f"前端文件不存在：{WEB_UI}")
    return FileResponse(WEB_UI, media_type="text/html; charset=utf-8")
