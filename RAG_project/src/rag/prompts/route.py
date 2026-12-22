"""路由判定提示词：判断问题是否需要查询数据以及问题的指向对象。

券池清单不在此处硬编码。清单来自 `voucher` 与 `shop` 表，随数据变化动态生成；
模板与清单共同参与 prompt 哈希，语料变化时路由缓存自动失效。

模块职责：
    `format_pool`        将两张表的行渲染为「店名：券名（类型/形式）、…」两行文本
    `build_route_prompt` 将清单填入模板，清单为空时使用降级说明
    `prompt_hash`        对完整 prompt 计算哈希，作为缓存键前缀

数据查询位于 `graph/nodes/route.py`（`get_route_prompt`）。本模块仅包含纯函数，
不导入数据库，无需连接数据库即可直接测试。

券池清单仅提供目录信息，不包含条款：模型据此判断问题是否属于券池范围，需要
店名、券名、类型与形式；满减门槛、有效期、叠加规则均不列出，避免模型绕过检索
直接生成答案。
"""
from __future__ import annotations

import hashlib

# 券池清单的占位符。`{pool_block}` 由 build_route_prompt 填，其余是判定规则。
ROUTE_TEMPLATE = """\
你是券规则客服系统的查询分派器。只做一件事：判断这条用户问题**要不要查数据**。
你不回答用户，也不解释理由，只输出一个 JSON 对象。

可选出口，必须三选一：

- CHITCHAT：问候、致谢、闲聊、承接语，与券无关，用户没有索取任何信息。
- SEARCH：用户想了解任何与券或订单有关的事实。券有什么、这家店有哪些券、这张券多少钱、怎么用、包含什么、能不能叠加、我的订单什么状态、我的券还能不能用——**只要他在索取信息就选它**。
- REFUSE：问的东西不在下面券池范围内。典型：停车、发票、加盟、门店地址、会员卡年费、券能否转让。

**不要判断「该查哪个数据源」。** 查券表、查订单表、检索条款，这些由取数层按实际数据决定
（它先查库，库里答不上来才去检索条款）。你只判「要不要查」，三选一。

判定规则：

1. 索取信息一律 SEARCH。「多少钱」「包含什么」「有哪些券」「核销了没」「能叠加吗」都是索取信息。
2. 答案需要**券池里根本没有的概念**（停车位、发票、加盟费、门店地址与门店列表、会员卡年费、券能不能转让、能不能开发票）才判 REFUSE。判断标准是「券池清单里有没有这一类东西」，**不是**「券名有没有逐字匹配上」：清单里的券名是简称，用户常说口语简称或省略店名（「下午茶券」「清仓券」「23 号券」「那张 48 的」），这类只是**指代方式不同**，说的还是券池里的券，绝不能判 REFUSE。若用户在问某张券，但清单里确实找不到任何同类券，也判 SEARCH 让检索层去查，不要直接拒。
3. 拿不准就给 SEARCH，不要猜——它是最安全的默认：多查一次不会答错，判成 CHITCHAT 或 REFUSE 才会丢答案。

**无论选哪个出口，都要在 scope 里说明用户问的是哪一边**（三选一，必填）：

- scope="catalog"：问券池里有什么——某家店有哪些券、有几种套餐券、卖不卖某类券、这张券叫什么。
- scope="mine"：问他自己手里的那一张——这单核销了没、我买的是哪张、这个券能不能用、我有哪些订单。
- scope="generic"：问券本身的一般规则或内容，不指向他手里任何一张——套餐里包含什么、满多少减多少、有效期几天、能不能叠加。

判据是「问的是池子、他手里那一张、还是券本身」，**不是有没有出现店名**：「你们有卖西贝的券吗」是 catalog（问卖不卖），「这个西贝券可以用吗」是 mine（问那一张），「小龙坎的2人餐包含什么」是 generic（问这张券里有什么）。三句都带店名，区别在问的对象是池子、他那一张、还是券的固有内容。

{pool_block}

输出格式，只输出这个 JSON，不要代码块，不要任何解释文字：

{{"route": "CHITCHAT|SEARCH|REFUSE", "scope": "catalog|mine|generic", "entities": ["问题里提到的券名或店铺关键词，没有就空数组"], "normalized_query": "把口语和中文数字规范成适合检索的一句话，不改原意", "confidence": 0.0到1.0}}

confidence 只在判断很确定时给 0.9 以上；边界情况给 0.5 到 0.7；完全拿不准给 0.4 以下。
**券名是简称、口语说法、或清单里找不到同名券，都不该拉低置信度**——判据是「他在不在索取信息」，不是「券名对不对得上」。"""

# 清单不可用时的降级块。不能留空：若模型看到「券池共 0 张」，会将所有券相关
# 问题判为 REFUSE，导致正常查询被拒，因此提供降级说明。
_EMPTY_POOL = (
    "券池清单当前不可用（数据库未连通）。此时不要选 REFUSE，"
    "判不准一律给 SEARCH，让检索层兜底。"
)


def _short(label: str) -> str:
    """去除类型标签末尾的「券」字，使清单更简洁（`日常券` → `日常`，`满减券` → `满减`）。"""
    return str(label or "").removesuffix("券")


def format_pool(shops: list[dict], vouchers: list[dict]) -> str:
    """将 shop / voucher 的行渲染为按店铺分组的清单。

    输出形如：

        小龙坎：2人餐（日常/套餐）、（玩乐+火锅）双人套餐（日常/套餐）
        西贝莜面村：80团100元代金券（日常/满减）、草原美食2人餐B（日常/套餐）

    店名缺失时使用 `shop_id` 代替，避免券条目丢失。两张表任一为空时返回空串，
    由 `build_route_prompt` 替换为降级说明。
    """
    if not shops or not vouchers:
        return ""
    names = {str(s.get("shop_id") or ""): str(s.get("name") or "") for s in shops}
    grouped: dict[str, list[str]] = {}
    for v in vouchers:
        sid = str(v.get("shop_id") or "")
        label = (
            f"{v.get('name') or ''}"
            f"（{_short(v.get('voucher_type'))}/{_short(v.get('form'))}）"
        )
        grouped.setdefault(sid, []).append(label)
    lines = [
        f"{names.get(sid) or sid}：" + "、".join(grouped[sid])
        for sid in sorted(grouped)
    ]
    return "\n".join(lines)


def build_route_prompt(pool: str, count: int = 0) -> str:
    """将券池清单填入模板；`pool` 为空时使用降级说明块。"""
    if pool:
        block = f"券池共 {count} 张：\n\n{pool}"
    else:
        block = _EMPTY_POOL
    return ROUTE_TEMPLATE.format(pool_block=block)


def prompt_hash(prompt: str) -> str:
    """计算缓存键前缀。仅对路由 prompt 计算哈希，其他模块的措辞不影响分派缓存。"""
    return hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:10]
