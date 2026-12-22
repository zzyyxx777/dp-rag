"""Cross-Encoder 重排。

混合检索后仍需重排的原因：
    RRF 仅融合名次，不比较内容。稠密余弦与 BM25 内积量纲不同，融合分数无法
    直接表示“该条比另一条更相关”。Cross-Encoder 将 (query, doc) 拼接后送入
    模型，输出单一相关性分数，使所有候选落在同一标尺上。

使用云端模型而非本地模型的原因：
    项目已使用 DashScope 进行 embedding，可通过同一 key 调用 qwen3-rerank，
    无需下载 BGE 模型、安装 torch 或占用内存。代价是每次查询增加一次 HTTP
    往返（约 0.3~1s），因此候选数量设有上限。

置于 `llm/` 而非 `retrieval/` 的原因：
    与对话、向量模型一致，本质为“一次外部 API 调用获取结果”，失败模式也相同
    （网络、鉴权、限流）。与检索策略放在一起容易误解为检索算法，实际排序完全
    由服务端决定，本地没有排序逻辑。

降级策略：
    配置关闭、未配置 key、网络失败或返回异常时，一律退回原顺序并在 stderr
    输出原因。重排属于增强能力而非必需环节，不能因其故障导致检索不可用。

模型：
    仅调用 `settings.rerank_model`（当前为 qwen3-rerank）。qwen3.7-text-rerank
    与 qwen3-vl-rerank 在免费额度耗尽时返回 403 AllocationQuota.FreeTierOnly；
    没有可用备用模型时，多模型回退重试只会增加一次 403 请求和日志，收益为零，
    因此不保留该逻辑。
    更换模型只需修改配置：请求体、端点与返回结构（`output.results[].index /
    relevance_score`）在这些模型间保持一致。**但 `rerank_score` 的绝对值不可
    跨模型比较**——更换模型后旧的相似度阈值与历史报告中的分数不再具有可比性。
"""
from __future__ import annotations

import sys

import httpx

from rag.config import settings

RERANK_URL = ("https://dashscope.aliyuncs.com/api/v1/services/"
              "rerank/text-rerank/text-rerank")


def _warn(msg: str) -> None:
    print(f"[rerank] {msg}", file=sys.stderr)


def _post(model: str, query: str, docs: list[str], want: int) -> list[dict]:
    """发一次重排请求，返回服务端的结果数组。异常交给调用方处理。"""
    body = {
        "model": model,
        "input": {"query": query, "documents": docs},
        "parameters": {"return_documents": False, "top_n": want},
    }
    resp = httpx.post(
        RERANK_URL,
        headers={"Authorization": f"Bearer {settings.dashscope_api_key}",
                 "Content-Type": "application/json"},
        json=body,
        timeout=settings.rerank_timeout,
    )
    resp.raise_for_status()
    return resp.json()["output"]["results"]


def rerank_hits(query: str, hits: list[dict], top_n: int | None = None,
                max_candidates: int | None = None) -> list[dict]:
    """按 Cross-Encoder 相关性重排候选块。

    `query` 传入用户原始表述，而非归一化结果：归一化用于使 BM25 字面匹配
    （如“一百”→“100”），语义模型无需该处理，保留原话更自然。

    返回的每条记录新增 `rerank_score` 字段，原有字段全部保留。超过
    `max_candidates` 的候选不送入模型，也不会出现在结果中，这是成本控制而非缺陷。

    **本函数不判断 `settings.rerank_enabled`。** 是否重排属于调用方策略
    （`hybrid.py` 由 `use_rerank` 参数决定，`self_rag.py` 决定使用原话还是改写
    查询），本包仅负责在收到调用时发送请求，避免同一判断存在两个入口而导致
    调用方指定重排时仍被全局开关静默关闭。

    环境层面的不可用仍在此降级：未配置 key、网络失败或返回异常时退回原顺序。
    这与策略开关不同：前者属于“无法调用”，后者属于“不调用”。
    """
    if not hits:
        return hits
    if not settings.dashscope_api_key:
        _warn("未配置 DASHSCOPE_API_KEY，跳过")
        return hits[:top_n] if top_n else hits

    cap = max_candidates or settings.rerank_max_candidates
    pool = hits[:cap]
    want = len(pool) if top_n is None else min(top_n, len(pool))
    docs = [h["text"] for h in pool]

    try:
        results = _post(settings.rerank_model, query, docs, want)
    except httpx.HTTPStatusError as e:
        _warn(f"跳过（HTTP {e.response.status_code}: {str(e)[:80]}）")
        return pool[:want]
    except Exception as e:
        # 网络抖动、超时、返回结构变化均在此处兜底。宁可少一层增强，也不能使检索报错。
        _warn(f"跳过（{type(e).__name__}: {str(e)[:100]}）")
        return pool[:want]

    if not results:
        return pool[:want]

    out: list[dict] = []
    for r in results:
        idx = int(r["index"])
        if not 0 <= idx < len(pool):
            continue
        item = dict(pool[idx])
        item["rerank_score"] = float(r["relevance_score"])
        out.append(item)
    # 服务端已按分数降序返回，这里不再排一次，避免两边排序口径不一致
    return out[:want]
