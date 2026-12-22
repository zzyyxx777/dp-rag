"""订单工具模块：按订单号查询单笔订单，或在未提供订单号时列出当前用户的订单。

两种调用方式使用同一身份来源：

1. 提供 `order_id`：按订单号查询，并按 user 限定。查询他人订单号时结果与「订单不存在」
   一致，不暴露该订单号是否存在。
2. 不提供 `order_id`：列出当前用户的订单（按下单时间倒序，上限 20 单）。适用于
   「我买的 2 人餐核销了没」等用户无法提供订单号的场景。该查询按 user_id 过滤且
   不携带外部标识，无法获取他人订单，也无法确认订单号是否存在。

user_id 一律取自 `context.user_id`（由 Java 登录态注入），不从问题文本中解析，
**也不回退默认用户**：`context.user_id` 为空表示未登录，本工具直接返回失败，由
取数节点转成「未登录，请登录后再查」话术。`route.detect_identity_claim` 会对
「我是 1005」这类身份声明直接判定为拒答。

订单号与券号均为 Java 侧主键：订单号是 `RedisIdWorker` 生成的 15~20 位数字，券号
是 `tb_voucher.id`（较小的整数）。`orders` 每行仅表示所购券、状态与时间，不包含
券的使用规则，因此工具说明要求取得 `voucher_id` 后调用 `search_kb` 查询规则。
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag.db import list_user_orders, query_orders
from rag.tools.base import Tool, ToolContext, ToolResult, ToolRisk

_LIST_LIMIT = 20


class OrderQuery(BaseModel):
    order_id: str | None = Field(
        default=None,
        max_length=32,
        description=(
            "订单号，15~20 位纯数字，如 108642649451266058。**只在用户明确给出订单号时填。**"
            "问「我买的券核销了没」「我的订单」时不要填，留空表示列当前用户的订单。"
            "不要填券号（券号是较小的数字，如 11）。"
        ),
    )


class GetOrdersTool(Tool):
    name = "get_orders"
    description = (
        "查订单：状态（未支付/待核销/已核销/已取消/退款中/已退款）、所购券号与券名、"
        "店铺名、下单时间、支付时间与核销时间。只读。"
        "两种用法：（a）用户给了订单号——填 order_id 查这一单；"
        "（b）用户说「我买的」「我的订单」「我买的券核销了没」而没给订单号——order_id 留空，"
        "返回当前用户的全部订单（最多 20 单，新单在前），自己按券名、店铺、时间挑出他问的那一单。"
        "何时不用：只问券的规则（能不能叠加、几点能用、能不能退）用 search_kb；"
        "问有哪些券、券叫什么用 get_vouchers。"
        "优先：拿到订单先看 voucher_id 与券名，需要规则再按 voucher_id 调 search_kb。"
        "返回 orders[{order_id, user_id, voucher_id, name, shop_name, status, createtime, paytime, usetime}]；"
        "空列表表示没有订单——如实说没查到，不要编造状态，也不要拿别的单顶替。"
        "**状态为「未支付」时没有支付时间，不要据此计算有效期。**"
    )
    risk = ToolRisk.READ
    input_model = OrderQuery

    def execute(self, parsed: OrderQuery, context: ToolContext) -> ToolResult:
        # 身份由调用方注入，缺失即未登录：不回退默认用户，避免以他人身份查单。
        user_id = str(context.user_id or "").strip()
        if not user_id:
            return ToolResult(name=self.name, success=False,
                              error="未登录，无法查询订单", risk=self.risk)
        oid = (parsed.order_id or "").strip()
        if oid:
            rows = query_orders(oid, user_id=user_id)
        else:
            rows = list_user_orders(user_id, limit=_LIST_LIMIT)
        return ToolResult(
            name=self.name,
            success=True,
            output={
                "orders": rows,
                "count": len(rows),
                "scope": "one" if oid else "mine",
            },
            risk=self.risk,
        )
