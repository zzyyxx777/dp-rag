"""知识库工具模块：按问句检索条款，可按券号或店名限定范围。

对应 Adaptive-rag 的 `search_knowledge`。本实现增加 `voucher_ids` 参数，配合
`expr_by_serials` 将检索限定在指定券号范围内。该参数为必要约束：询问 03 号套餐时
若不做过滤，04 号夜宵套餐的条款会因措辞相近被一并召回，导致答案跨券。

`run_search()` 为节点调用接口，`execute()` 为模型调用接口。两者共用同一实现，差异仅在
参数面：模型仅可见 `query` 与 `voucher_ids`（减少参数以降低误填概率）；取数节点的退避
策略需要按店名收窄检索范围，该能力不应暴露为模型可选参数，以免模型凭猜测填写店名。

底层调用 `self_rag_search`，资料不足时改写后再次检索，最多
`settings.retrieval_max_hops` 轮。工具不重复实现检索循环，也不隐藏 `sufficient` 字段：
模型与节点均需区分「已检索但资料不足」与「未检索」。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag.config import settings
from rag.retrieval.hybrid import expr_by_serials, expr_by_shops, hybrid_search
from rag.retrieval.self_rag import self_rag_search
from rag.tools.base import Tool, ToolContext, ToolResult, ToolRisk

# 单块正文截断上限，必须不小于切分后的单块上限，否则块尾内容会被截断。
#
# 有效期等时效条款常位于块尾（单块上限为 500 字，含约 34 字前缀），若截断上限过小，
# 模型与校验环节均无法读取原文，将导致 verify 的有效期原文校验持续失败并最终转人工。
# 该值随 `chunk_size` 动态计算，避免调整切分参数时遗漏同步修改。
_MAX_CHARS = settings.chunk_size + 100

# 覆盖式取数时每张券最多保留的切片数。取 2 的依据见 `run_cover`：名次最高的切片
# 常为「使用说明」类通用描述，具体规则通常位于第二个小节。
_PER_VOUCHER = 2


class KnowledgeQuery(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=200,
        description="检索问句，如「清仓券能跟会员折扣叠加吗」。不要填订单号或券号。",
    )
    voucher_ids: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="限定券号（数字字符串），如 [\"11\"]，来自 get_vouchers 或 get_orders。"
                    "留空则全库检索；已知券号时一定要填。",
    )


class SearchKBTool(Tool):
    name = "search_kb"
    description = (
        "检索券的使用条款原文：叠加规则、可用时段、有效期、预约、退改、升级、不适用商品等。只读。"
        "何时用：问金额（满多少减多少、券后价）、有效期、几点能用、能不能叠加/拆分/升级/退、节假日能不能用。"
        "何时不用：问有哪些券、券叫什么用 get_vouchers；问某笔订单的状态用 get_orders。"
        "优先：已经知道券号（来自 get_vouchers 或 get_orders）时，必须把 voucher_ids 一起传，"
        "否则相似条款会串券；不知道券号先查目录。"
        "参数 query：一句话问句；voucher_ids：券号列表，可选但已知就要填。"
        "返回 chunks[{chunk_id, serial, voucher_name, section, text}] 与 hops、sufficient；"
        "sufficient=false 表示检索到轮数上限仍判定资料不足，此时只能答资料里确实有的部分。"
    )
    risk = ToolRisk.READ
    input_model = KnowledgeQuery

    def _clip(self, hits: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], bool]:
        """按 `_MAX_CHARS` 截断正文，返回 (切片列表, 是否发生截断)，供两路取数共用。"""
        chunks: list[dict[str, Any]] = []
        cut = False
        for h in hits:
            text = str(h.get("text") or "")
            if len(text) > _MAX_CHARS:
                text, cut = text[:_MAX_CHARS], True
            chunks.append({**h, "text": text})
        return chunks, cut

    def run_search(self, query: str, *, voucher_ids: list[str] | None = None,
                   shops: list[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
        """节点调用接口：可按券号或店名收窄范围，返回（切片列表, 检索元信息, 实际生效的 expr）。

        券号优先于店名：两者同时提供时按券号限定；仅当券号过滤结果为零时，由调用方
        使用店名执行退避。此处不实现多级退避，退避属于取数策略，由 `nodes/get.py` 负责。
        """
        expr = expr_by_serials(list(voucher_ids or [])) or expr_by_shops(list(shops or []))
        hits, meta = self_rag_search(query, top_k=settings.top_k, expr=expr)

        chunks, cut = self._clip(hits)
        if cut:
            meta["truncated"] = True
        return chunks, meta, expr

    def run_cover(self, query: str,
                  voucher_ids: list[str]) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
        """按券号分组保底召回，保证每张券至少返回一条条款，供 `nodes/get.py` 锚点分支使用。

        与 `run_search` 的核心差异在于返回条数：`run_search` 按语义返回固定
        `settings.top_k`（5）条结果。对于「逐条说明名下每张券规则」类问题，5 条无法覆盖
        7 张券；在「券可以退款吗」样例中，单次仅覆盖 4 张，其余 3 张（2人餐、玩乐双人套餐、
        80团100元代金券）未进入证据，导致模型只能回答资料缺失，并因证据不全被校验环节
        打回、最终转人工。问题根源为证据数量不足，而非模型稳定性。

        实现方式：先执行一次宽召回（每路 `3×券数` 条；7 张券场景下 21 条可覆盖 7/7，
        耗时约 200ms），按 `serial` 分组；仍未覆盖的券以券号精确过滤单独补查一次，
        该查询必然命中对应券的切片。全程不执行 grade 与 rerank：此处目标是覆盖而非精排，
        多轮改写对「列出每张券规则」无增益，仅增加模型调用。

        每张券最多选取两条不同小节的切片。单券切片中，名次最高者常为「使用说明」
        （发票等通用内容）或「券面参数」，用户所需规则往往位于「使用须知」中；在
        某代金券退款样例中，top1 为「代金券使用规则见券详情页」的通用描述，top2 才是
        「有效期内可随时全额退款」。仅取一条会遗漏关键规则。两条切片按 `section` 去重，
        避免同一小节切出的多个切片重复占位。
        """
        ids = [s for s in dict.fromkeys(str(x) for x in voucher_ids or []) if s]
        if not ids:
            return [], {}, ""
        expr = expr_by_serials(ids)

        want = max(settings.top_k, len(ids) * 3)
        try:
            raw = hybrid_search(query, top_k=want, expr=expr,
                                use_rewrite=False, use_rerank=False)
        except Exception:                                   # noqa: BLE001 —— 交给上层退避
            return [], {}, expr

        # serial -> 该券已选中的切片（按名次），最多 `_PER_VOUCHER` 条且 section 不重复
        best: dict[str, list[dict[str, Any]]] = {}
        for h in raw:                      # raw 已按名次排序，首次出现即为该券最优切片
            s = str(h.get("serial") or "")
            if s not in ids:
                continue
            picked = best.setdefault(s, [])
            if len(picked) >= _PER_VOUCHER:
                continue
            sec = str(h.get("section") or "")
            if sec and any(str(p.get("section") or "") == sec for p in picked):
                continue                   # 同一小节的其他切片，避免重复占位
            picked.append(h)

        # 对宽召回未覆盖的券按券号精确过滤补查，可确保命中。
        for s in ids:
            if best.get(s):
                continue
            try:
                one = hybrid_search(query, top_k=settings.top_k, expr=expr_by_serials([s]),
                                    use_rewrite=False, use_rerank=False)
            except Exception:                               # noqa: BLE001
                continue
            best[s] = [h for h in one if str(h.get("serial") or "") == s][:_PER_VOUCHER]

        # 按请求顺序输出，使证据编号与用户名下券的顺序对应，便于模型按序处理。
        hits = [h for s in ids for h in best.get(s, [])]
        chunks, cut = self._clip(hits)
        meta: dict[str, Any] = {
            "cover": True, "asked": len(ids), "covered": sum(1 for s in ids if best.get(s)),
            "missing": [s for s in ids if not best.get(s)],
        }
        if cut:
            meta["truncated"] = True
        return chunks, meta, expr

    def execute(self, parsed: KnowledgeQuery, context: ToolContext) -> ToolResult:
        chunks, meta, expr = self.run_search(parsed.query, voucher_ids=parsed.voucher_ids)
        return ToolResult(
            name=self.name,
            success=True,
            output={
                "chunks": chunks,
                "retrieval": meta,
                "expr": expr,
            },
            risk=self.risk,
            truncated=bool(meta.get("truncated")),
        )
