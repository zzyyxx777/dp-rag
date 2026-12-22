"""POST /retrieve：仅执行单跳检索，不生成答案，也不进行多轮重检索。

用于参数调整与召回排查。该端点刻意不调用 `self_rag_search`：其用途是获取单跳
原始排名，引入 grade 会使不同 top_k 的检索结果失去可比性。若需观察多轮检索
过程，可使用 `python src/rag/retrieval/self_rag.py "..."`，该脚本逐跳输出。
"""
from __future__ import annotations

import threading

from fastapi import APIRouter, Depends, HTTPException

from rag.api.deps import get_graph_lock
from rag.api.schemas import Hit, RetrieveRequest, RetrieveResponse
from rag.retrieval.hybrid import hybrid_search

router = APIRouter(tags=["retrieval"])


@router.post("/retrieve", response_model=RetrieveResponse)
def retrieve(
    req: RetrieveRequest,
    graph_lock: threading.Lock = Depends(get_graph_lock),
) -> RetrieveResponse:
    expr = f'category == "{req.category}"' if req.category else ""
    try:
        with graph_lock:
            hits = hybrid_search(
                req.query,
                top_k=req.top_k,
                expr=expr,
                use_rerank=req.use_rerank,
            )
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=503, detail=f"{type(exc).__name__}: {exc}") from exc

    return RetrieveResponse(
        query=req.query,
        hits=[
            Hit(
                serial=str(h.get("serial") or ""),
                shop=str(h.get("shop") or ""),
                voucher_name=str(h.get("voucher_name") or ""),
                section=str(h.get("section") or ""),
                score=float(h.get("score") or 0.0),
                text=str(h.get("text") or ""),
            )
            for h in hits
        ],
    )
