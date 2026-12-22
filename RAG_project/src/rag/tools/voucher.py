"""券表工具模块：仅返回券的身份信息，不返回规则事实。

`get_vouchers` 对应 Adaptive-rag 的券查询工具，但语义范围更窄：仅回答「有哪些券、
券名、所属店铺、券类型」，金额、有效期、可用时段、叠加规则均不包含在返回字段中。
工具说明中明确标注该边界，防止模型依据券名推断数值规则。

入参使用店名而非 shop_id。模型可从问句提取「小龙坎」等店名，无法直接获得
`tb_shop.id` 这类店铺编号，若提供 id 参数则实际不可填写。`queries` 中的关键词同样
匹配店名，因此店名放入任一参数均可命中，模型无需区分。
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from rag.db import query_vouchers
from rag.tools.base import Tool, ToolContext, ToolResult, ToolRisk


class VoucherQuery(BaseModel):
    queries: list[str] = Field(
        default_factory=list,
        max_length=8,
        description="券名或店名关键词，如 [\"代金券\",\"小龙坎\"]；任一命中即返回。"
                    "留空返回全部券。不要填订单号。",
    )
    shop: str = Field(
        default="",
        max_length=32,
        description="店铺名，如 小龙坎、西贝莜面村；不知道就留空。不要填店铺号（数字）。",
    )


class GetVouchersTool(Tool):
    name = "get_vouchers"
    description = (
        "查询券目录：券号、券名、券类型（日常券/秒杀券）、形式（满减券/套餐券）、"
        "店铺号、店铺名。只读。"
        "何时用：问有哪些券、这家店有什么券、某张券叫什么、属于哪家店、是满减还是套餐。"
        "何时不用：问满多少减多少、有效期、可用时段、能不能叠加、能不能退——这些表里没有，用 search_kb；"
        "问某笔订单的状态用 get_orders。"
        "优先：目录类问题先用本工具定位券号，再按券号调 search_kb 取条款，不要直接答金额。"
        "参数 queries：券名或店名关键词列表，如 [\"代金券\"]、[\"小龙坎\"]，留空返回全部；"
        "shop 可选，填店铺名（不是店铺号），和 queries 是收窄关系。"
        "券号与店铺号均为数字（Java 侧主键），不要把它们当成金额。"
        "返回 vouchers[{voucher_id, shop_id, shop_name, name, voucher_type, form}]；"
        "空列表表示没有匹配的券。"
        "**本工具不含任何金额与规则，不要据此回答数值问题。**"
    )
    risk = ToolRisk.READ
    input_model = VoucherQuery

    def execute(self, parsed: VoucherQuery, context: ToolContext) -> ToolResult:
        rows = query_vouchers(parsed.queries or None, parsed.shop)
        # updatetime 为运维字段，进入证据后可能被误当作事实写入答案。
        # 必须保留 shop_name：仅提供 shop_id 时模型无法对应到用户所述的店名。
        clean: list[dict[str, Any]] = [
            {k: v for k, v in r.items() if k != "updatetime"} for r in rows
        ]
        return ToolResult(
            name=self.name,
            success=True,
            output={"vouchers": clean, "count": len(clean)},
            risk=self.risk,
        )
