"""转人工节点：按情况选择模板，并拼接固定电话行。

两个来源共用该出口——路由判定 REFUSE，以及 verify 校验不通过。

按情况区分模板的原因：两类来源对用户的意义不同，包括询问内容本就不在券规则
范围内（停车位、加盟、外卖配送），以及「查询后未找到结果」。单一固定话术只能
写为「未查到准确信息」，前者会被理解为系统故障。因此分别准备模板。另外两类
单独列出：身份类（用户报账号要求查询订单），需说明「为何不能按所报账号查询」；
券池中不存在该券（`voucher_miss`），需说明「这张券没有」而非「您名下没有」——
后者会显得券属于该用户、只是未购买。

采用预写模板而非模型生成的原因：该句话不承载任何事实，仅承载语气与信息点，
模型生成不会更优；现场生成需增加一次调用（约 1.1 秒）、增加一套「不得出现
数字/券名/号码」的校验，并需防止号码编造。模板为常量，零延迟、零调用、
逐字可控。如需增加语气种类，在 `TEMPLATES` 中增加一行即可。

模板选择使用 crc32 而非 random 的原因：同一问题始终落到同一模板，评测与复现
不会因「本次换了一句」而无法对应；不同问题之间仍有变化，不会一批转人工全部
使用同一句话。增加模板会扩大分母，旧问题的分配会改变，但同一版本内保持稳定。

电话行由 `SERVICE_LINE` 拼接，`REFUSE_TEXT` 是其加上一句通用前缀的完整版本，
用途包括：`generate` 的 RAG_PROMPT 第 3 条（资料不足时模型应表述的内容）、
`repair` 的 REWRITE_PROMPT 兜底话术，以及 verify 送判前识别并剥离该话术。
号码仅在 `SERVICE_PHONE` 一处定义。
"""

from __future__ import annotations

import time
import zlib
from typing import Any

from rag.graph.state import AgentState, touch

SERVICE_PHONE = "123-XXXX-XXXX"
SERVICE_LINE = f"您可以联系人工客服咨询，电话{SERVICE_PHONE}"
REFUSE_TEXT = f"这个问题我这边没有查到准确信息，{SERVICE_LINE}"

# 前半句上限。`verify._is_refusal` 用它区分「纯话术」与「话术 + 结论」，
# 两处读取同一数值：模板变长时判据同步放宽，避免修改遗漏。
MAX_HEAD_CHARS = 40

# 每种情况三条。措辞不涉及任何事实（券名、金额、门槛、时段），仅说明问题类别
# 与转人工原因。长度均控制在 MAX_HEAD_CHARS 以内。
TEMPLATES: dict[str, tuple[str, ...]] = {
    "out_of_scope": (
        "这类问题不在券规则能查的范围里，需要人工帮您确认",
        "您问的这块我这边查不到，得让客服帮您看看",
        "这个问题超出券规则的范围了，需要人工跟您说明",
    ),
    # 查询但无法回答。仅说明「没有」，不作延伸。
    # 不区分「无任何资料」与「有资料但未通过校验」：两者对用户均表示本次无法
    # 回答，且「这单」在无订单的问题中（「团购券能退吗」）属于额外引入的词，
    # 因此统一为一组。
    "no_evidence": (
        "资料里没有能回答这个问题的内容，需要客服核实后再答复您",
        "这一条我这边没有查到，请人工帮您核实一下",
        "您问的内容资料里没有，需要客服确认后回复您",
    ),
    # 用户点了一张券池中不存在的券（「西贝的烤鸭券」）。必须说明「这张券没有」，
    # 不能说明「您名下没有」——用户名下那张是同一家店的另一张券，两句表述对象
    # 不同，后者会让用户以为券属于自己、只是未购买。
    "no_voucher": (
        "资料里没有这张券，需要客服核实后再答复您",
        "您问的这张券我这边查不到，请人工帮您核实一下",
        "这张券的资料里没有，需要客服确认后回复您",
    ),
    # 用户报出账号要求查单。措辞需说明「为何不可」，不能仅说「在范围外」——
    # 否则用户会认为系统故障。不讨论账号本身，也不确认所报号码是否存在。
    "identity": (
        "查订单只能查当前账号自己的单，不能按您报的账号查",
        "报出账号也不能换别人的单来查，这个得人工核实身份",
        "这边只能查当前登录账号的订单，您说的账号需要人工确认",
    ),
    # 未登录却询问订单。措辞只说明「需要登录」，不涉及任何订单事实，也不确认
    # 用户名下是否有订单——未登录时取数节点不查询任何订单数据。
    "login": (
        "您还没有登录，登录之后才能帮您查订单",
        "查订单需要先登录，麻烦您登录后再问我",
        "这个问题要看您的订单，麻烦先登录再查询",
    ),
}


def _situation(state: AgentState) -> str:
    """按数据来源划分五种情况。

    `login_required` 优先于其他判据：未登录且问题涉及订单时，取数节点未查询任何
    数据，`route` 也不参与该分支的话术选择。

    route 直接判定 REFUSE 时为「不在范围」；其中 `route_reason` 以 `identity:`
    开头的是「希望按自报账号查单」，单独为一类。其余均归为「本次未查到」——
    不区分「有资料但未通过校验」与「无任何资料」：两者对用户均表示本次无法
    回答，表述为「细节无法确认」属于冗余。

    `voucher_miss` 单独为一类：本次已查询，券池中确实不存在用户所述券。它与
    「本次未查到」的区别在措辞落点——「这张券没有」而非「您名下没有」。

    顺序不可颠倒：REFUSE 时 rows/hits 一定为空，先判断 route 才能区分「本来
    不支持」与「本次未取到」。
    """
    if state.get("login_required"):
        return "login"
    if state.get("route") == "REFUSE":
        if str(state.get("route_reason") or "").startswith("identity:"):
            return "identity"
        return "out_of_scope"
    if state.get("voucher_miss"):
        return "no_voucher"
    return "no_evidence"


def _pick(situation: str, query: str) -> str:
    pool = TEMPLATES[situation]
    return pool[zlib.crc32(query.encode("utf-8")) % len(pool)]


def reply_refuse(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    situation = _situation(state)
    head = _pick(situation, str(state.get("query") or ""))

    ms = int((time.perf_counter() - t0) * 1000)
    return {"answer": f"{head}。{SERVICE_LINE}", "citations": [], "refused": True,
            "latency": touch(state, "reply_refuse", ms)}
