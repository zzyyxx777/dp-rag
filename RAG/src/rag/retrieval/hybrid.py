"""检索模块：稠密检索、稀疏检索与混合检索。

三条路径相互独立，既可单独调用，也可融合使用：
    dense   语义向量检索。用户问「有什么优惠」、文档写「满100减12」时，
            字面不重合仍可召回。
    sparse  BM25 词项检索。用户问「满100减12」时要求字面匹配，弥补稠密检索
            在精确数值与专名上的漂移。
    hybrid  通过 RRF 融合两路结果，两路互补。

单路函数保留在本模块内，便于调参与调试对比（例如评估稀疏检索的贡献需三路并排查看）。

稀疏检索使用 Milvus 内置 BM25，由 `Function(BM25)` 从 text 字段生成稀疏向量。
查询时传入原始文本，而非客户端计算的稀疏向量：分词、IDF 与权重均由 Milvus
analyzer 在服务端完成，索引侧与查询侧共用同一份 analyzer 配置，从而避免应用层
分词导致的词表与 IDF 跨进程不一致问题。

CLI 用法（调参时主要用于对比各路径结果）：
    python src/rag/retrieval/hybrid.py "小龙坎的双人餐多少钱"
    python src/rag/retrieval/hybrid.py "代金券" --mode sparse
    python src/rag/retrieval/hybrid.py "有什么优惠" --shop 西贝莜面村 --mode all
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pymilvus import AnnSearchRequest, MilvusClient, RRFRanker

from rag.config import settings
from rag.llm import embed_query, rerank_hits
from rag.retrieval.rewrite import rewrite_query

VECTOR_FIELD = "vector"
SPARSE_FIELD = "sparse"
TEXT_FIELD = "text"

# 检索结果统一携带这些字段，上层（LangGraph / API）无需关心召回路径。
OUTPUT_FIELDS = ["chunk_id", "text", "shop", "voucher_name", "voucher_type",
                 "form", "section", "serial", "category"]

# 客户端懒加载：模块导入时不连接 Milvus，首次检索时初始化。
_client: MilvusClient | None = None


def get_client() -> MilvusClient:
    global _client
    if _client is None:
        _client = MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)
        _client.load_collection(settings.milvus_collection)
    return _client


def _resolve_top_k(top_k: int | None) -> int:
    """未显式传入时返回配置中的默认 top_k，调参可通过配置或 CLI 完成。"""
    return settings.top_k if top_k is None else top_k


def _rerank_on(use_rerank: bool | None) -> bool:
    return settings.rerank_enabled if use_rerank is None else use_rerank


def _maybe_rerank(query: str, hits: list[dict], top_n: int,
                  use_rerank: bool | None) -> list[dict]:
    """按需重排并截断至 top_n。未启用重排时直接截断，保证返回条数一致。"""
    if not _rerank_on(use_rerank):
        return hits[:top_n]
    return rerank_hits(query, hits, top_n=top_n)


def _flatten(raw, source: str) -> list[dict]:
    """将 Milvus 返回的 [[{id, distance, entity}]] 展平为统一字段结构。"""
    if not raw:
        return []
    out = []
    for hit in raw[0]:
        e = hit.get("entity") or {}
        out.append({
            "chunk_id": e.get("chunk_id"),
            "score": float(hit.get("distance", 0.0)),
            "shop": e.get("shop", ""),
            "voucher_name": e.get("voucher_name", ""),
            "voucher_type": e.get("voucher_type", ""),
            "form": e.get("form", ""),
            "section": e.get("section", ""),
            "serial": e.get("serial", ""),
            "category": e.get("category", ""),
            "text": e.get("text", ""),
            "source": source,
        })
    return out


def expr_by_serials(codes: list[str]) -> str:
    """按券号构造 `serial in [...]` 过滤表达式；列表为空时返回空串，表示不过滤。

    取数节点在券号收窄检索中使用该表达式，将条款检索限定在券表给出的券号范围内。
    券表只提供身份信息，金额与规则位于知识库，但检索范围应由券号而非相似度决定：
    询问「03 号券能不能升级」时，同店其他套餐券的条款措辞相近，仅依靠相似度容易
    召回相邻券种的段落。

    该过滤也是最易出现零结果的环节：券表中存在某张券而知识库未收录其条款时，
    过滤后结果为空。调用方需实现退避策略（参见 `nodes/get.py` 的 `_kb_once`）。
    """
    vals = [f'"{c}"' for c in (codes or []) if c]
    return f"serial in [{', '.join(vals)}]" if vals else ""


def expr_by_shops(shops: list[str]) -> str:
    """按店名构造 `shop in [...]` 过滤表达式，作为券号过滤后的退避档位。

    退避选择店铺而非直接放开至全库：同店条款措辞最接近，先在同店范围内检索，
    仍无结果时再扩大范围，与券号过滤的逐级放宽策略一致。
    """
    vals = [f'"{s}"' for s in (shops or []) if s]
    return f"shop in [{', '.join(vals)}]" if vals else ""


def _expr(shop: str = "", voucher_type: str = "", category: str = "",
          extra: str = "") -> str:
    """拼接标量过滤表达式；参数为空时不追加条件，避免生成非法表达式。"""
    parts = []
    if shop:
        parts.append(f'shop == "{shop}"')
    if voucher_type:
        parts.append(f'voucher_type == "{voucher_type}"')
    if category:
        parts.append(f'category == "{category}"')
    if extra:
        parts.append(f"({extra})")
    return " and ".join(parts)


def dense_search(query: str, top_k: int | None = None, expr: str = "",
                 client: MilvusClient | None = None) -> list[dict]:
    c = client or get_client()
    # MilvusClient.search 的过滤参数名为 filter 而非 expr；传入 expr 会经 **kwargs
    # 透传至下层并与内部同名参数冲突，触发 TypeError。
    kwargs = {"filter": expr} if expr else {}
    raw = c.search(
        collection_name=settings.milvus_collection,
        data=[embed_query(query)],
        anns_field=VECTOR_FIELD,
        search_params={"metric_type": "COSINE"},
        limit=_resolve_top_k(top_k),
        output_fields=OUTPUT_FIELDS,
        **kwargs,
    )
    return _flatten(raw, "dense")


def sparse_search(query: str, top_k: int | None = None, expr: str = "",
                  client: MilvusClient | None = None) -> list[dict]:
    """BM25 词项检索。`data` 传入原始文本，与稠密检索传入向量不同。

    Milvus 使用 text 字段配置的 analyzer 对查询分词（jieba + 领域词典 + 单字过滤），
    与入库阶段使用同一套规则。此处不能由客户端计算稀疏向量：内置 BM25 的表不接受
    客户端写入的稀疏值，传入会导致报错。

    `metric_type` 必须为 `BM25` 而非 `IP`：稀疏字段的值由 Function 生成，只有 BM25
    度量才能综合词频、文档长度与 IDF 计算标准分数。
    """
    c = client or get_client()
    kwargs = {"filter": expr} if expr else {}
    raw = c.search(
        collection_name=settings.milvus_collection,
        data=[query],
        anns_field=SPARSE_FIELD,
        search_params={"metric_type": "BM25"},
        limit=_resolve_top_k(top_k),
        output_fields=OUTPUT_FIELDS,
        **kwargs,
    )
    return _flatten(raw, "sparse")


def hybrid_search(query: str, top_k: int | None = None, expr: str = "",
                  rrf_k: int | None = None,
                  use_rewrite: bool = True, use_rerank: bool | None = None,
                  client: MilvusClient | None = None) -> list[dict]:
    """执行两路召回、融合，并按配置决定是否重排。

    融合仅使用 RRF（倒数排名，1/(k+rank)），不使用加权分数融合。加权融合需要对两路
    分数归一化，而余弦相似度位于 0~1，内置 BM25 分数随文档长度与 IDF 无上界，量级
    差异较大，权重难以稳定标定。RRF 仅依据名次，两路地位对等，更换 embedding 或调整
    k1/b 均无需重新调整权重。

    每路仅召回 top_k 条，不再使用额外的召回宽度参数；召回宽度由 `self_rag_search`
    的多轮重检索保证。加宽单轮 limit 只是在同一批近邻中继续向后取，多轮重检索则通过
    不同表述重新查询，可召回原本不在近邻中的段落。

    启用重排时，融合层取 2*top_k（两路并集上限，且受 `rerank_max_candidates` 约束）
    再交由重排截断回 top_k，以确保重排候选范围大于最终输出；未启用重排时直接输出
    top_k 条。

    两路请求的 data 形态不同：稠密路传入向量，稀疏路传入原始文本，由服务端 analyzer
    分词，这是内置 BM25 的关键约束。
    """
    c = client or get_client()
    n_final = _resolve_top_k(top_k)
    n_fused = min(2 * n_final, settings.rerank_max_candidates) if _rerank_on(use_rerank) \
        else n_final
    k_smooth = settings.rrf_k if rrf_k is None else rrf_k

    # 归一化仅用于召回阶段：中文数字不转写会导致稀疏路全部 OOV 而无法召回。
    # 重排阶段仍使用用户原话，语义模型不依赖该转换。
    q = rewrite_query(query).query if use_rewrite else query

    reqs = [AnnSearchRequest(data=[embed_query(q)],
                             anns_field=VECTOR_FIELD,
                             param={"metric_type": "COSINE"},
                             limit=n_final,
                             expr=expr or None),
            AnnSearchRequest(data=[q],                    # 原始文本，不是向量
                             anns_field=SPARSE_FIELD,
                             param={"metric_type": "BM25"},
                             limit=n_final,
                             expr=expr or None)]

    # RRF 仅依据名次，两路分数量纲不同也无需归一化。
    ranker = RRFRanker(k_smooth)
    raw = c.hybrid_search(
        collection_name=settings.milvus_collection,
        reqs=reqs,
        ranker=ranker,
        limit=n_fused,
        output_fields=OUTPUT_FIELDS,
    )
    return _maybe_rerank(query, _flatten(raw, "hybrid"), n_final, use_rerank)


# ---------------------------------------------------------------------------
# CLI：三路结果并排输出，用于评估稀疏检索的贡献
# ---------------------------------------------------------------------------
def _show(title: str, hits: list[dict]) -> None:
    print(f"\n{title}")
    if not hits:
        print("  （空）")
        return
    for i, h in enumerate(hits, 1):
        cat = f"[{h['category']}] " if h.get("category") else ""
        # 重排后 RRF 分数不再具有排序意义，应以 rerank_score 为准。
        rr = f"  rerank={h['rerank_score']:.3f}" if "rerank_score" in h else ""
        print(f"  {i}. {h['score']:.4f}{rr}  {cat}{h['shop']} / {h['voucher_name']}")
        print(f"     {h['text'][:64].replace(chr(10), ' ')}...")


def main() -> int:
    ap = argparse.ArgumentParser(description="检索调试：稠密 / 稀疏 / 混合")
    ap.add_argument("query")
    ap.add_argument("-k", "--top-k", type=int, default=None,
                    help=f"最终返回条数，也是每路召回条数，默认取配置 {settings.top_k}")
    ap.add_argument("--rrf-k", type=int, default=None,
                    help=f"RRF 平滑常数，默认取配置 {settings.rrf_k}")
    ap.add_argument("--no-rewrite", action="store_true", help="关闭查询改写")
    ap.add_argument("--no-rerank", action="store_true", help="关闭 Cross-Encoder 重排")
    ap.add_argument("--shop", default="", help="按店铺过滤")
    ap.add_argument("--type", default="", help="按券类型过滤，如 日常券 / 秒杀券")
    ap.add_argument("--category", default="", help="按语料类别过滤，如 voucher")
    ap.add_argument("--mode", choices=["dense", "sparse", "hybrid", "all"], default="all")
    args = ap.parse_args()

    expr = _expr(shop=args.shop, voucher_type=args.type, category=args.category)
    if expr:
        print(f"过滤 {expr}")

    use_rewrite = not args.no_rewrite
    use_rerank = False if args.no_rerank else None

    n_final = _resolve_top_k(args.top_k)
    k_smooth = settings.rrf_k if args.rrf_k is None else args.rrf_k
    print(f"参数 top_k={n_final}（每路同数） rrf_k={k_smooth} "
          f"rewrite={'开' if use_rewrite else '关'} "
          f"rerank={'开' if _rerank_on(use_rerank) else '关'}")

    rw = rewrite_query(args.query) if use_rewrite else None
    q = rw.query if rw else args.query
    if rw:
        changed = "" if rw.query == rw.original else f" → {rw.query!r}"
        print(f"改写 {rw.original!r}{changed}")

    if args.mode in ("dense", "all"):
        _show("稠密", dense_search(q, args.top_k, expr))
    if args.mode in ("sparse", "all"):
        _show("稀疏 BM25", sparse_search(q, args.top_k, expr))
    if args.mode in ("hybrid", "all"):
        title = "混合 RRF" + (" + 重排" if _rerank_on(use_rerank) else "")
        _show(title, hybrid_search(args.query, args.top_k, expr,
                                   rrf_k=args.rrf_k,
                                   use_rewrite=use_rewrite,
                                   use_rerank=use_rerank))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
