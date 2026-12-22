"""HTTP 层入口：组装 FastAPI 应用、注册路由并启动服务。

结构包括：`create_app()` 工厂、按端点拆分的 `api/routes/`、请求与响应模型
`api/schemas/`、内存会话表 `api/session.py`、共享单例 `api/deps.py`。业务逻辑
位于 graph 与 retrieval，本模块仅负责装配。

**请求串行化。** `hybrid_search` 使用的 Milvus 客户端为模块级单例，尚未验证
并发调用时的线程安全性。分词迁移至服务端后，应用层不再持有 BM25 编码器等共享
状态，但客户端连接仍为单例。因此通过 `deps.py` 中的锁保证同一时刻只有一个请求
执行图。代价是并发请求需要排队，收益是避免并发下候选集被重排等难以复现的问题。
单实例演示场景下该取舍成立；若需要更高并发，应在检索层实现连接池，而非仅依赖
接口层加锁。

**会话仅保存在内存中。** 详见 `api/session.py`：记录 route、实体及最近 5 轮
问答。进程重启丢失上下文属于可接受降级（用户重新提问即可）；如需多实例横向
扩展，再引入 Redis 等外部存储。

启动方式：
    python src/rag/api/main.py            # 127.0.0.1:8000，界面在 /app
    python src/rag/api/main.py --port 8080 --reload
"""

from __future__ import annotations

import sys
from pathlib import Path

# 同时支持 `python src/rag/api/main.py` 和 `uvicorn rag.api.main:app`
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from rag.api.routes import chat, health, pages, retrieve


def create_app() -> FastAPI:
    """装配应用。使用工厂函数以便测试创建不监听端口的实例。"""
    app = FastAPI(
        title="券规则客服 RAG",
        version="0.1.0",
        description="路由 → 取数（券表 / 条款 / 两路）→ 生成 → 规则校验",
    )

    # 供本地前端调试使用；生产环境需将 allow_origins 收紧到具体域名
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    app.include_router(health.router)
    app.include_router(chat.router)
    app.include_router(retrieve.router)
    app.include_router(pages.router)
    return app


app = create_app()


def main() -> int:
    import argparse

    import uvicorn

    ap = argparse.ArgumentParser(description="起 HTTP 服务")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--reload", action="store_true", help="改代码自动重启，仅开发用")
    args = ap.parse_args()

    uvicorn.run(
        "rag.api.main:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
