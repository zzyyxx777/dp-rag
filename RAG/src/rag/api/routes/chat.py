"""POST /chat：处理一轮问答。

会话读写在本层完成：读取上一轮状态并写回本轮结果。`ask()` 为无状态的图调用
入口，不感知会话概念。图返回的 `route` 与 `entities` 需写入会话，以供下一轮
追问继承指代。
"""
from __future__ import annotations

import threading

from fastapi import APIRouter, Depends, HTTPException

from rag.api.deps import get_graph_lock, get_sessions
from rag.api.schemas import ChatRequest, ChatResponse, Citation
from rag.api.session import SessionStore
from rag.graph.build import ask

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
def chat(
    req: ChatRequest,
    sessions: SessionStore = Depends(get_sessions),
    graph_lock: threading.Lock = Depends(get_graph_lock),
) -> ChatResponse:
    # 身份由 Java 登录态注入；为空即未登录，图中不会回退任何默认用户。
    user_id = str(req.user_id or "").strip()
    session_id = req.session_id or sessions.new_id()
    prev = sessions.get(session_id, user_id=user_id)

    try:
        with graph_lock:
            state = ask(
                req.query,
                prev_route=prev.route if prev else "",
                prev_entities=prev.entities if prev else None,
                messages=prev.messages if prev else None,
                user_id=user_id,
            )
    except Exception as exc:  # noqa: BLE001 —— 不向调用方暴露堆栈
        raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    # 记录本轮分派结果与实体，并将本轮问答追加到历史（仅保留最近 5 轮）
    sessions.update(
        session_id,
        state.get("route", ""),
        state.get("entities") or [],
        turn=(req.query, state.get("answer") or ""),
        user_id=user_id,
    )

    return ChatResponse(
        answer=state.get("answer") or "",
        citations=[Citation(**c) for c in (state.get("citations") or [])],
        route=state.get("route", ""),
        entities=state.get("entities") or [],
        confidence=float(state.get("confidence") or 0.0),
        refused=bool(state.get("refused")),
        login_required=bool(state.get("login_required")),
        verified=state.get("verified"),
        session_id=session_id,
        latency={k: int(v) for k, v in (state.get("latency") or {}).items()},
        retrieval=state.get("retrieval") or {},
    )
