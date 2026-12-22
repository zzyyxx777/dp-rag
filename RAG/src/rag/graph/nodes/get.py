"""取数节点：图内唯一执行数据访问的节点。

节点 `search` 按实际数据决定数据源，内部依次执行三步，顺序由成本低到高：

1. **查库**：查询券表与订单表。结果确定、完整，并为后续检索提供范围依据。
2. **`grade_evidence` 评估库证据**：证据足以回答时直接交给 generate，不执行条款检索
   （例如「我有哪些订单」「这个西贝券可以用吗」）。
3. **证据不足时检索条款**：以库中的 `voucher_id` 限定检索范围，避免命中其他店铺的同名券。

补充规则（1.5，见 `search`）：问题未点名任何具体券（例如「券可以退款吗」）时，
`rows` 为全池数据，语义检索只能覆盖全库，模型无法确定所指券种。此类问题改以
用户名下订单为锚点，回答「您名下的券各自适用什么规则」。

将「证据是否充足」的判断放在第 2 步而非路由层，是因为路由层无法获知
「用户名下是否存在该券」；取得库数据后再判断证据充足性，依据的是可见事实，
且无需新增阈值。

**数据访问统一通过 `rag/tools/` 完成。** 节点不直接调用 `query_vouchers` 或
`self_rag_search`，而是调用 `get_vouchers` / `get_orders` / `search_kb`。
两种驱动方式共用同一批实现：
- 结构已知的问题由节点直接调用，单次调用通常为毫秒级；
- 结构未知的链（订单号 → 券号 → 条款）交给 `run_tools`，由模型决定下一步。

后者仅在问题包含订单号时启用。该判断使用正则而非模型，因为需要决定的是
「是否增加一次模型往返」，而非「查询哪个数据源」。

**券表只提供身份信息，条款才提供事实。** 券表包含券号、店铺、券名、类型、形式，
足以回答「有哪些券」，但不足以回答「满多少减多少」。涉及数值或规则的证据必须
来自知识库；检索时通过 `expr_by_serials` 将范围限定在这几张券上，避免相似度
偏移到其他券。

条款检索使用 `self_rag_search`：每轮检索后判断证据是否充足，不足则更换角度
重检，最多执行 `settings.retrieval_max_hops` 轮。循环在检索层内部完成，图上
不添加回边。

**所有异常均不向外抛出**，而是写入 `get_note` 返回状态。工具层已将异常转为
`success=False` 的结果，这里负责转换为可读说明。取数失败的正确表现是「未取得
数据」，交由 verify 拒答；抛出异常会导致整张图失败，用户无法看到转人工提示。
"""

from __future__ import annotations

import re
import time
from typing import Any

from rag.config import settings
from rag.db import ORDER_LABELS, VOUCHER_LABELS
from rag.prompts import TOOL_CHAIN_PROMPT
from rag.graph.state import AgentState, touch
from rag.retrieval.self_rag import grade as grade_evidence
from rag.tools import ToolContext, get_tool, run_tools

# 订单号形状：Java 侧 `RedisIdWorker` 生成的纯数字主键（`时间戳 << 32 | 当日序列`，
# 实测 18~19 位）。券号是 `tb_voucher.id`（小整数），与订单号相差一个量级，不会
# 互相误判；价格、人数均为 1~4 位，也不会命中。`get.py` 与 `route.py` 中与订单号
# 相关的规则需同步修改。
_ORDER_ID = re.compile(r"\b(\d{15,20})\b")

# 工具循环的步数上限。最长链路为三步：订单 → 券 → 条款；第四步属于无效尝试。
_MAX_STEPS = 3

# 「询问用户自己的订单」这一判断不依赖句式枚举，避免因问法多样而遗漏
# （例如「我那张探鱼」「这个还能用吧」「我的呢」）。当前按「订单属于用户名下」
# 在语言中的三个落点分档（详见 `_wants_mine`）：订单词、所有者，以及需要与
# 数据比对后才成立的指代。数据承担两项职责：为指代提供证据（「那个」是否指
# 用户名下的券），以及在取数层定位具体订单（`match_my_orders`）。
#
# 原则：语言标记决定「是否为订单类问题」，数据比对决定「具体是哪一单」。
# 反向做法（以券名是否出现在订单中判断订单类问题）会误判「双人套餐券多少钱一张」，
# 使 57 条基线从 0.983 降至 0.912。
_FIRST_PERSON = re.compile(r"我|咱|本单|这单|那单|这笔|那笔|这张券|那张券|这券|那券")
# 所有者标记：「我买的」「我的单」「我那个」「我那张」。「我」后必须紧跟
# 所有格或动作；裸「我」（如「我下午去买」）不构成所有者，因此不匹配 `我(下)`，
# 仅匹配 `我下的单|我下单|买了`。该规则统一表达「这张券属于谁」，比枚举
# 「我买的|我的订单|这单核销了没」更短，也能覆盖新说法（「我那张」「咱这单」）。
_OWNER = re.compile(
    r"我(的|买|购|有|拿|自己|那[张个单笔份]?|这[张个单笔份]?|下的单|下单)"
    r"|咱(的|那|这)|本单|本券"
)
# 指代：「这张/那个/它」「那张券」。对象由上下文确定，但具体对象仍需数据确认
# （见 `_wants_mine`：带指代时须同时匹配用户名下某一单）。未经数据比对的
# 指代不足以说明问题指向：「双人套餐148那张，能加钱把鱼升级成大份吗」属于纯规则问题。
#
# 「这张券 / 那张券」单独列出：它只表明「在说一张券」，不带指代距离感，因此即使
# 未匹配用户名下任何一单（「西贝的券能用吗」），也按订单类问题处理——用户名下
# 可能刚购买该券，也可能未购买，两种情况的正解都是先查询其订单。
_REFER = re.compile(r"这(张|个|份|单|笔)券?|那(张|个|份|单|笔)券?|它|此券|本券")
# 订单词：「我有哪些订单」「我的单子」，问题未提及其他线索时由这一档覆盖。
# 这些词本身即指用户名下的订单，无需数据比对放行：「我有哪些订单」即为列单请求，
# 即使用户名下没有订单也成立。`这单|那单` 不归入此类（并入 `_REFER`），
# 否则「这单多少钱」会被误判为用户名下的订单。
_ORDER_WORD = re.compile(r"订单|单子|核销|消费记录|购买记录")

# 二元组重合度阈值：低于该值判定为「不是同一张券」。0.34 的依据是券名普遍为
# 8~12 字，命中 3~4 个连续二元组才表示「指到同一张券」，而非偶然共用「券」字。
_MATCH_MIN = 0.34

# 数字剥离规则：模糊比对时「双人套餐148」与「双人套餐158元」需要能够匹配，而数字
# 通常表示价格、面额或人数，几乎不会相等。仅剥离数字、不剥离汉字——「套餐」等
# 品类词需保留作为依据。
_NO_DIGIT = re.compile(r"[0-9０-９]+")

# 店名通用后缀。「西贝莜面村」→「西贝」，「海底捞火锅」→「海底捞」。
# 库中店名为全称，用户表述通常省略此类后缀。
_SHOP_TAIL = re.compile(
    r"(莜面村|酸菜鱼|火锅|茶憩|餐厅|餐饮|烤肉|烧烤|酒家|食府|小吃|门店|店)$"
)


# 比较/罗列句式：「小龙坎和西贝哪个划算」「太二和西贝的券哪个便宜」。
# 此类句子包含两个以上店名，主语是「哪个」，而非「我那张」。
_COMPARE = re.compile(r"哪个|哪一个|哪家|比较|对比|便宜|划算|性价比|区别|推荐")


def _shop_core(shop: str) -> str:
    """店名的识别核心，如「西贝莜面村」→「西贝」，核心至少两字。

    该结果用于判断句子是否提及某家店，不采用前缀匹配规则：`西贝` 出现在句子
    任意位置均视为提及该店。位置与主语判断交由 `_states_subject` 负责，
    「是否为订单类问题」不应由语序决定。
    """
    s = str(shop or "").strip()
    if len(s) < 2:
        return ""
    core = _SHOP_TAIL.sub("", s) or s
    return core if len(core) >= 2 else s


# 「X 的券」「X 那张券」：明确指向一张券，区别于「X 有哪些券」这类目录问法。
# 未匹配用户名下任何一单时由该规则覆盖：用户可能刚购买该券，也可能未购买，
# 两种情况的正解都是先查询订单，再决定回答状态或回答无此订单。
#
# 仅匹配「的券」这一所有格形式，不匹配裸「券」字：「你们有卖咖啡券吗」
# 「下午茶券原价多少」「西贝有哪些券」虽含券字，但询问的是目录与金额，
# 而非「我的那一张」。
_VOUCHER_NOUN = re.compile(r"的券")


# 紧跟在店名/券名后的「那张」「这个」：「肯德基**那张**香辣黄金鸡柳券」
# 「我买的**那个**探鱼券」。此处「那张」表示指代（即这一单），不是数量；
# 「两张」才表示数量，如「我有两张探鱼券吗」。
_REFER_INLINE = re.compile(r"(这|那)(张|个|份|单|笔)(?!券)")


# 目录/数量问法：「西贝有哪些券」「肯德基有几种券」「你们有卖咖啡券吗」。
# 句中出现用户购买过的店名，但询问的是券池中的类别数量或是否售卖，并非其名下订单。
#
# 该规则不决定「是否按店名收窄」（`match_my_orders` 中不设对应档位，原因见该处）：
# 「有什么」既可表示「西贝有哪些券」，也可表示「这张券有什么」，字面上无法区分，
# 而后者的正解恰恰是将范围收窄至该券。当前该规则仅有两个用途，均用于判断
# 「是否将用户订单带入证据」，而非「收窄至哪一单」：`_wants_mine` 中排除目录句，
# 以及 1.5 锚点中排除询问券池全貌的句子。
_CATALOG = re.compile(r"有哪些|有什么|有几种|几种|有多少|哪几种|哪些券|卖不卖|有没有卖")


def _states_subject(text: str, order: dict[str, Any]) -> bool:
    """判断句子是否在描述这一单：不看位置，看主语指向。

    判据：问题中出现该订单的券名或店名（含简称），且不是比较句。

    不按位置判断（如要求店名位于句首）：用户会使用简称、别称，并表述为
    「西贝的券能用吗」「刚在西贝吃的那张还行吗」，位置并不固定。将位置作为判据
    等同于用语序推断归属。

    需要排除的是「句中出现了用户购买过的店名，但主语并非该店」的情况，例如
    「小龙坎和西贝哪个划算」——两家店均在其订单中，询问的却是目录比较。
    此类句子具有共同特征（比较词），使用 `_COMPARE` 排除比按位置判断更稳定。
    """
    q = str(text or "")
    if _COMPARE.search(q):
        return False
    name = str(order.get("name") or "")
    shop = str(order.get("shop_name") or "")
    if len(name) >= 3 and name in q:
        return True
    if len(shop) >= 2 and shop in q:
        return True
    if name and shop and f"{name} @ {shop}" in q:
        return True
    core = _shop_core(shop)
    return bool(core) and core in q


# 工具循环的步数上限。最长链路为三步：订单 → 券 → 条款；第四步属于无效尝试。
_MAX_STEPS = 3


def _ngrams(text: str, n: int = 2) -> set[str]:
    """汉字二元组集合，用于模糊比较「问题与用户购买的券是否为同一张」。

    不使用原文包含判断的原因：用户说「探鱼券」时，券名可能为「100元代金券不限张数」，
    字面无重合；用户说「两张券」时，券名也不含「两张」。二元组重合度能够识别
    「同店同款」，且不会因都含「券」字而误配（单字不参与）。
    """
    # 语料中个别券名用异体字「劵」（如 103茶餐厅「100元代金劵」），
    # 统一归一为「券」，避免用户说「代金券」时被误判成另一张券。
    t = re.sub(r"\s+", "", str(text or "")).replace("劵", "券")
    return {t[i:i + n] for i in range(len(t) - n + 1)} if len(t) >= n else set()


def _match_orders(
    query: str,
    orders: list[dict[str, Any]],
    *,
    allow_shop: bool = False,
    allow_fuzzy: bool = True,
    include_verbatim: bool = False,
    mentioned: set[str] | None = None,
) -> list[dict[str, Any]]:
    """返回用户名下与问题匹配的订单行（保持顺序，可能为空）。

    判据分三档，由严格到宽松：

    1. **券名命中**：问题中出现某订单的完整券名（至少 3 字）。该档最严格，
       不受开关影响。
    2. **店名命中**：`allow_shop=True` 时启用。店名范围较宽——「探鱼有哪些券」
       是询问目录，「探鱼那个还能用吧」是询问其订单，由 `match_my_orders`
       决定是否启用。
    3. **二元组重合度**：`allow_fuzzy=True` 时启用。用于「2人餐」「双人套餐」等
       说法与库中券名存在差异的情况。

    0. **全文照抄**（`include_verbatim=True` 时启用）：问题中原样出现券名（≥3 字），
       一字不差。仅供 `_wants_mine` 使用——「我买的探鱼券」中的「探鱼」是店名，
       无法命中前两档，但用户订单行的 `name` 列为「100元代金券不限张数 @ 探鱼」，
       该档识别的正是这种照抄自订单的原文。该档不可用于取数层收窄：将券名与店名
       拼接后比对，会把「探鱼有哪些券」也收窄为该用户的券，导致纯目录问题只剩一张券。

    **实体定位（取数层收窄 `orders`）启用 1~3 档**，倾向于多带入订单以避免遗漏；
    **判断「是否询问用户自己的订单」使用 `_wants_mine` 自身的两档**（见该处）。

    提到店名时，券名命中需先通过店名校验。券名命中可能由子串造成：
    「必胜客的2人餐经典普装铁盘比萨」中包含「2人餐」——该词是用户名下小龙坎订单的
    完整券名。句子已指明必胜客，不应以小龙坎订单匹配。

    该校验仅约束券名判据，不约束整句：用户问「我很久之前买的券还能用吗」时，
    「很久之前」既是券池中的店名，也是时间状语，无条件收窄会清空其名下订单
    （曾导致答案变为券池中该券的规则）。因此未点名券名时，店名仍交由上述各档判断。
    """
    q = str(query or "")
    if not q or not orders:
        return []
    if mentioned is None:
        mentioned = _mentioned_shops(q)
    # 短券名（「2人餐」）较泛，属于品类词，命中不足以证明「在说用户的订单」。
    # 仅在启用模糊档（取数层收窄）时识别，严格档要求完整券名。
    min_len = 3 if allow_fuzzy else 5
    hits: list[tuple[float, dict[str, Any]]] = []
    qgrams = _ngrams(q) if allow_fuzzy else set()
    qbare = _ngrams(_NO_DIGIT.sub("", q)) if allow_fuzzy else set()
    for o in orders:
        name = str(o.get("name") or "")
        shop = str(o.get("shop_name") or "")
        # 券名判据的店名校验：句子点名了店名且该订单不属于该店时，券名命中与
        # 模糊重合均不生效（券名可能是子串：「2人餐」⊂「2人餐经典普装铁盘比萨」）。
        # 仅约束券名类判据；`shop in q` 等档位本身按店名匹配，无需重复约束。
        name_ok = not mentioned or _order_in_shops(o, mentioned)
        if include_verbatim:
            # 全文照抄：券名或券名@店名这两串原文出现在问题里，一字不差
            full = f"{name} @ {shop}".strip()
            if name_ok and len(name) >= 3 and name in q:
                hits.append((1.0, o))
                continue
            if len(full) >= 3 and full in q:
                hits.append((1.0, o))
                continue
        if not allow_fuzzy:
            # 严格档：完整券名（≥3 字，含「2人餐」这类短名）一字不差。
            #
            # 不识别前五字。该档假设「券名前五字即用户表述中的简称」，
            # 但同品类券名前五字高度重合（「100元代金券不限张数」与
            # 「100元代金券佛山23店」均以「100元代」开头），会将用户询问的另一张券
            # 误认为其名下该券。简称由 `_by_entities` 依据模型给出的全称处理，
            # 不依赖字面截断。
            if len(name) < 3:
                continue
            if name_ok and name in q:
                hits.append((1.0, o))
            elif len(shop) >= 2 and shop in q:
                # 「探鱼那个还能用吧」：问题中仅有店名。店名在「券名 @ 店名」
                # 这一订单格式中属于名称的组成部分，视为照抄订单原文。
                hits.append((1.0, o))
            elif name_ok and _states_subject(q, o):
                # 券名或店名（含简称）被提及且不是比较句，如「西贝券」「西贝的券」。
                # `name_ok` 也需约束：`_states_subject` 仅要求券名在句中出现即成立，
                # 「必胜客的2人餐经典普装铁盘比萨」中的「2人餐」即由此命中。
                # 店名确实在句中时 `mentioned` 必然包含该店，`name_ok` 为真，
                # 依靠店名识别的「西贝券」不会受影响。
                hits.append((1.0, o))
            continue
        if len(name) < min_len:
            continue
        # 同样仅识别完整券名。前四字档位与严档前五字存在相同的失效模式：同品类
        # 券名开头相同（「双人套餐158元」「双人套餐99元」均以「双人套餐」开头），
        # 导致「双人套餐99元能用吗」被识别为用户名下 158 元那张。应使用的模糊档
        # 是下方的二元组重合度——它按整串名称比例计算，不受共同前缀影响。
        if name_ok and name in q:
            hits.append((1.0, o))
            continue
        if allow_shop and shop and shop in q:
            hits.append((1.0, o))
            continue
        if allow_shop and _shop_core(shop) and _shop_core(shop) in q:
            # 简称宽档：取数层收窄使用该档（「西贝券」→ 西贝莜面村的三张券均需带入）。
            # 收窄范围略宽不会造成数据缺失，收窄过严则会遗漏数据。
            hits.append((1.0, o))
            continue
        # 店名本身带品类后缀（如「小龙坎火锅」）时，用户说「小龙坎的2人餐包含什么」
        # 不含「小龙坎火锅」五个字，上述档位均不命中，但 `2人餐` 这一券名确实出现。
        # 曾因此将「西贝的券能用吗」答为「名下没有订单」。
        # 命中短券名后需再确认句子主语是否指向该店（`_states_subject` 不含
        # 模糊档，因此「双人套餐券多少钱一张」这类目录问题仍被排除）。
        if name_ok and len(name) >= 3 and name in q and _states_subject(q, o):
            hits.append((1.0, o))
            continue
        # 短券名（「2人餐」）在该店名下仅有一个候选时，视为同一张——
        # 用户说「2人餐」时通常不指其他店的 2 人餐。两家店存在同款（券名重复）时
        # 不命中，交由店名判据处理。
        same_name = [x for x in orders if str(x.get("name") or "") == name]
        if (allow_shop and len(name) >= 3 and name in q
                and _shop_core(shop) in q and len(same_name) == 1):
            hits.append((1.0, o))
            continue
        if not qgrams:
            continue
        # 模糊档取「原文重合」与「剥离数字后重合」的较大值；店名不参与剥离数字比较，
        # 否则「双人套餐」四个字即可命中用户名下任意订单。
        scores = []
        for cand, qq in ((_ngrams(name), qgrams), (_ngrams(_NO_DIGIT.sub("", name)), qbare)):
            if cand and qq:
                scores.append(len(qq & cand) / len(cand))
        overlap = max(scores, default=0.0)
        if name_ok and overlap >= _MATCH_MIN:
            hits.append((overlap, o))
    if not hits:
        return []
    hits.sort(key=lambda x: -x[0])
    top = hits[0][0]
    # 仅保留并列最高分的订单：两个 1.0 表示两张券均被提及，两单均需回答
    return [o for score, o in hits if score >= top - 1e-9]


def _user_orders(user_id: str = "") -> list[dict[str, Any]]:
    """当前用户名下的全部订单。未登录或无法获取时返回空列表，不抛出异常。

    `user_id` 由 Java 登录态注入；为空表示未登录，此时**不查询任何数据**（工具层
    同样不做默认用户回退）。
    """
    uid = str(user_id or "").strip()
    if not uid:
        return []
    try:
        r = get_tool("get_orders").run({}, ToolContext(user_id=uid))
        return list((r.output or {}).get("orders") or [])
    except Exception:  # noqa: BLE001 —— 订单取不到时退化成「没命中」，不拖垮链路
        return []


def _pool_grams() -> frozenset[str]:
    """券池所有券名的二元组集合。进程内缓存一次，券表变更后重启生效。

    用于回答：用户提到的词是否为某张券名称的一部分。判据来自数据（券表内容），
    而非词表——「双人餐」「烤鱼」「不限张数」等词无法写入正则，但券名中明确存在。
    """
    global _pool_grams_cache
    if _pool_grams_cache is None:
        grams: set[str] = set()
        try:
            r = get_tool("get_vouchers").run({"queries": []})
            for v in (r.output or {}).get("vouchers") or []:
                grams |= _ngrams(str(v.get("name") or ""))
        except Exception:  # noqa: BLE001 —— 取不到就当没有词，退化成「不判」
            pass
        _pool_grams_cache = frozenset(grams)
    return _pool_grams_cache


_pool_grams_cache: frozenset[str] | None = None


def _pool_shop_names() -> frozenset[str]:
    """券池所有店名。进程内缓存一次。"""
    global _pool_shops_cache
    if _pool_shops_cache is None:
        names: set[str] = set()
        try:
            r = get_tool("get_vouchers").run({"queries": []})
            for v in (r.output or {}).get("vouchers") or []:
                shop = str(v.get("shop_name") or "")
                if shop:
                    names.add(shop)
        except Exception:  # noqa: BLE001 —— 取不到就当没有，退化成「不判」
            pass
        _pool_shops_cache = frozenset(names)
    return _pool_shops_cache


_pool_shops_cache: frozenset[str] | None = None


def _mentioned_shops(
    text: str = "",
    entities: tuple[str, ...] | list[str] | None = None,
) -> set[str]:
    """问题/上下文（实体）中点到的店名——基于券池店名表，含简称。

    在比对券名之前执行该步骤的原因：券名是「该用户这一单」的强线索，但券名命中
    可能由子串造成——「必胜客的2人餐经典普装铁盘比萨」包含「2人餐」三个字，
    该词是用户名下小龙坎订单的完整券名。句子已指明必胜客，不应以小龙坎订单匹配。

    判据来自数据（券池店名表），而非词表；简称通过 `_shop_core` 去除后缀
    （「太二酸菜鱼」→「太二」）。实体中也会包含店名（路由已将简称规范为
    全称），一并识别。
    """
    q = str(text or "")
    shops = _pool_shop_names()
    found: set[str] = set()
    for s in shops:
        if not s:
            continue
        core = _shop_core(s)
        if s in q or (core and core in q):
            found.add(s)
    for e in entities or ():
        es = str(e).strip()
        if len(es) < 2:
            continue
        for s in shops:
            if not s:
                continue
            if es == s or es in s or s in es:
                found.add(s)
    return found


def _order_in_shops(order: dict[str, Any], shops: set[str]) -> bool:
    """判断订单所属店铺是否属于被点到的店名集合（全称与简称均识别）。"""
    shop = str(order.get("shop_name") or "")
    if not shop:
        return False
    core = _shop_core(shop)
    for s in shops:
        if shop == s or (len(shop) >= 2 and (shop in s or s in shop)):
            return True
        if core and _shop_core(s) == core:
            return True
    return False


def _mentions_pool_entity(entities: tuple[str, ...] | list[str] | None) -> bool:
    """模型给出的实体中是否存在券池内真实存在的券名或店名。

    「肯德基的券能用吗」的 entities 为 `['肯德基']`——券池中确实存在该店，
    但用户未购买。区分该情况与「我有哪些订单」（未点名任何券）具有意义：
    前者不应将用户名下 7 单带入证据（询问的是其他店铺），后者应全部带入。
    """
    shops = _pool_shop_names()
    grams = _pool_grams()
    for e in entities or ():
        s = str(e).strip()
        if len(s) < 2:
            continue
        if any(s == sh or s in sh or sh in s for sh in shops):
            return True
        if any(s[i:i + 2] in grams for i in range(len(s) - 1)):
            return True
    return False


def _voucher_mismatch(query: str, names: list[str]) -> bool:
    """判断问题是否点了一个券名片段，但给出的券名均不包含该片段。

    「我的太二双人餐券能用吗」中，「双人」是多张券名的组成部分（经典日料
    双人餐、招牌烤肉双人餐等），但太二名下仅有「87.5元抵100元代金券」，不含该片段。
    这说明用户所指为另一张券，不能以该店的券替代。

    相反，「我的太二券能用吗」中「太二」仅是店名，不在任何券名中，不触发该判据。

    `names` 仅传入已按店名收窄的订单。传入全部订单会导致漏判：用户名下
    云海肴订单名为「双人套餐158元」，「双人」在该名称中同样存在。
    """
    q = re.sub(r"\s+", "", str(query or ""))
    if len(q) < 2:
        return False
    pool = _pool_grams()
    if not pool:
        return False
    own: set[str] = set()
    for n in names:
        own |= _ngrams(str(n or ""))
    for frag in _ngrams(q):
        if frag in own:
            continue
        if frag in pool:
            return True
    return False


# 品类词：「套餐券」「双人餐券」「代金券」——仅说明券的种类，并非某张券的名称。
# 它们是 `_unknown_voucher` 的主要误报来源：西贝存在「草原美食2人餐B」与
# 「葱香烤鱼2-3人餐」两张套餐券，用户说「西贝的套餐券」时，该词与任何券名
# 均无连续重合，判据会判定「券池中没有这张券」。
#
# 判据为「去除品类词和数字后是否仍有其他字」：剩余内容（烤鸭、酸菜鱼、香辣鸡腿堡）
# 表明指向具体券，若无剩余则仅为品类。与「品类词不是实体」原则一致，仅落点不同。
_CLASS_WORD = re.compile(
    r"^(?:[0-9０-９一二三四五六七八九十]+|[双单多]人|套餐|餐|团购|满减|代金"
    r"|抵用|折扣|兑换|抵扣|电子|自助|优惠|组合|券|的|类)+$"
)


def _is_class_word(term: str) -> bool:
    """判断词项是否为品类词：「套餐券」是品类，「烤鸭券」是具体一张券。见 `_CLASS_WORD`。"""
    return bool(_CLASS_WORD.match(str(term or "").strip()))


_CN_DIGIT = {"一": 1, "二": 2, "两": 2, "双": 2, "三": 3, "四": 4, "五": 5,
             "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
_PARTY = re.compile(r"([0-9]+(?:\s*[-~—至到]\s*[0-9]+)?|[一二三四五六七八九十两双]+)\s*(?:人|位)")


def _party_counts(text: str) -> set[int]:
    """抽取「N人/双人/两位」中的用餐人数，区间展开为集合（2-3人 → {2,3}）。
    双/两 归一为 2，中文数字转为阿拉伯数字；无法抽取时返回空集。"""
    out: set[int] = set()
    for m in _PARTY.finditer(str(text or "")):
        raw = m.group(1).strip()
        parts = re.split(r"\s*[-~—至到]\s*", raw)
        for part in parts:
            if part.isdigit():
                out.add(int(part))
                continue
            if part in _CN_DIGIT:
                out.add(_CN_DIGIT[part])
                continue
            if len(part) >= 2 and part[0] == "十" and part[1] in _CN_DIGIT:
                out.add(10 + _CN_DIGIT[part[1]])
            elif len(part) == 2 and part[1] == "十" and part[0] in _CN_DIGIT:
                out.add(_CN_DIGIT[part[0]] * 10)
            elif len(part) == 3 and part[1] == "十" and part[0] in _CN_DIGIT and part[2] in _CN_DIGIT:
                out.add(_CN_DIGIT[part[0]] * 10 + _CN_DIGIT[part[2]])
    return out


def _unknown_voucher(entities: list[str] | None,
                     rows: list[dict[str, Any]]) -> bool:
    """判断用户是否点了一张券池中不存在的券（如「西贝的烤鸭券」）。

    判据：`entities` 中除可匹配店名的词之外，存在其他词（模型视为券名），
    且该词的二元组与本次查出的券名重合度低于阈值。

    「几乎没有重合」按 `_MATCH_MIN` 判定（重合比例 < 0.34），而非「完全无重合」：
    仅要求零重合会漏掉「香辣鸡腿堡券」——该词与肯德基「5份香辣黄金鸡柳」
    共用「香辣」，零重合判据会将其视为同一张券，导致答案指向用户未询问的券。
    用户明确点名的券名不会仅有两个字匹配。

    以 `rows` 而非整个券池比较的原因：`rows` 按实体查询得到（「西贝的烤鸭券」
    → 西贝的三张券），比全池更准确。使用全池会误判——「2人餐」也出现在其他店的券名中。

    不能仅依赖 `_voucher_mismatch`：该函数判断「用户所指是否为另一张券」，要求
    词在券池中出现过；「烤鸭」不在任何券名中，无法由其识别，同店另一张券会被作为
    答案输出。

    **品类词不计入**（`_is_class_word`）：「西贝的套餐券」仅说明种类，西贝确实有
    两张套餐券，不能判定「没有这张券」。

    **「套餐里带 XX」的表述不计入**（`_in_voucher_details`）：用户描述的是菜品而非券名，
    「带黄米凉糕的套餐」在券名中无法查到，但明细中存在。

    **该判据仅用于决定是否回答「没有」**，不参与「是否为用户的订单」判断——后者由 `_wants_mine` 负责。
    """
    if not rows:
        return False
    shops = {str(r.get("shop_name") or "") for r in rows}
    grams: set[str] = set()
    names_combo: set[int] = set()
    for r in rows:
        grams |= _ngrams(str(r.get("name") or ""))
        names_combo |= _party_counts(str(r.get("name") or ""))
    for e in entities or ():
        s = str(e).strip()
        if len(s) < 2:
            continue
        if any(s in sh or sh in s for sh in shops):
            continue                      # 这个是店名，不是券名
        own = _ngrams(s)
        if not own:
            continue
        low = len(own & grams) / len(own) < _MATCH_MIN
        # 人数不一致同样表示另一张券：「四人烤串餐」与「2人烤串餐29.9元」二元组重合
        # 3/4，按比例接近同一张，但 4 人餐与 2 人餐不同。
        # 仅比较券名中的「N人/双人」，不比较明细；「双人/两人」均归一为 2。
        ent_combo = _party_counts(s)
        if not low and ent_combo and names_combo and not (ent_combo & names_combo):
            low = True
        if low:
            # 券名中重合度不足。先排除品类词：「套餐券」指向某一类券，
            # 不属于「池中没有该产品」；指名的「烤鸭券」才属于。
            if _is_class_word(s):
                continue
            # 也可能用户是在描述套餐内容，而非报告券名。
            # 「西贝那个带黄米凉糕的套餐都有啥」的实体为「黄米凉糕套餐」——
            # 券名中不存在该词，但「草原美食2人餐B」的套餐明细第一条即为黄米凉糕。
            # 仅按券名比较就判定「池中没有这张券」，会拒绝可回答的问题。
            if _in_voucher_details(s, rows):
                continue
            return True
    return False


def _in_voucher_details(term: str, rows: list[dict[str, Any]]) -> bool:
    """判断该表述是否出现在这几张券的套餐明细中（按二元组重合比例判定）。

    仅比较套餐明细，不比较条款全文：店名常含品类词（探鱼·鲜青椒爽麻烤鱼），
    比较全文会使「探鱼的烤鱼券」这类确实不存在的券通过判定。
    明细是「套餐包含什么」的唯一权威位置，也是用户描述的依据。
    """
    try:
        from rag.graph.nodes.generate import _detail_by_serial
    except Exception:  # noqa: BLE001 —— 取不到明细就退回原判据
        return False
    details = _detail_by_serial()
    if not details:
        return False
    grams: set[str] = set()
    for r in rows:
        t = details.get(str(r.get("voucher_id") or "")) or ""
        if t:
            grams |= _ngrams(t)
    if not grams:
        return False
    own = _ngrams(term)
    return bool(own) and len(own & grams) / len(own) >= _MATCH_MIN


def _by_entities(
    orders: list[dict[str, Any]], entities: tuple[str, ...] | list[str] | None
) -> list[dict[str, Any]]:
    """返回模型给出的实体中，直接匹配用户名下某订单店名的部分。

    模型在路由层已将简称规范为全称（「太二那个还能用吧」→「太二酸菜鱼」，
    「西贝的券能用吗」→「西贝莜面村」），该信息比从原文剥离后缀（`_shop_core`）
    更可靠——能够识别别称，且无需维护后缀表。

    仅与 `shop_name` 比较，不做券名比对：`entities` 中同时包含券名与品类词
    （「2人餐」「满减券」），它们与店名做等值匹配天然不会命中，无需额外过滤。
    双向包含用于兼容模型给出的半称（「西贝」）或带分店名称（「西贝莜面村西田城店」）
    的情况；长度限制为 2 字以上，避免单字误配。
    """
    names = [str(e).strip() for e in (entities or ()) if str(e).strip()]
    if not names:
        return []
    hits: list[dict[str, Any]] = []
    for o in orders:
        shop = str(o.get("shop_name") or "")
        if not shop:
            continue
        if any(n == shop or (len(n) >= 2 and (n in shop or shop in n)) for n in names):
            hits.append(o)
    return hits


def match_my_orders(
    query: str,
    orders: list[dict[str, Any]] | None = None,
    entities: tuple[str, ...] | list[str] | None = None,
    user_id: str = "",
) -> list[dict[str, Any]]:
    """返回用户名下与问题匹配的订单——取数层用于收窄范围，判据最宽松。

    三档全部启用：券名、店名、模糊重合。此处倾向于多带入订单，避免遗漏用户
    询问的券；多带入的订单由生成侧按券名筛选，遗漏则无法作答。

    `orders=None` 时查询一次「我的订单」——这是唯一不需要订单号的查询，
    按 `user_id` 过滤，不会查到他人订单；`user_id` 为空（未登录）时返回空列表。

    `entities` 传入路由层模型给出的实体：店名优先按实体匹配（模型已将简称规范为
    全称），无法匹配时再退回从原文剥离后缀（`_shop_core`）。模型未提供实体时，
    行为与不传完全一致。

    比较句例外：句中的店名仅作为话题，「哪个划算」需要券池全貌，不能收窄至用户订单。
    目录句不再例外，原因见下方注释。
    """
    if orders is None:
        orders = _user_orders(user_id)
    q = str(query or "")
    # 顺序不可调整：先按店名收窄。「西贝的券能用吗」未出现任何券名字符，完全依赖
    # 店名识别；反之若先看券名会出错：本用户名下有两张小龙坎订单，其中一张名为
    # 「(玩乐+火锅)双人套餐」，券名模糊命中后，「小龙坎的2人餐包含什么」只剩该单，
    # 实际询问的「2人餐」被排除。
    #
    # 此处不对目录句额外使用 `_CATALOG` 过滤。该过滤属于「询问券池还是用户某张券」
    # 的第二个判据——这一问题由路由的 `scope` 表达（`scope=catalog` 时 `search`
    # 不进入订单分支）。`_CATALOG` 按字面词猜测，区分能力有限：「有什么」既可用于
    # 「西贝有哪些券」，也可用于「西贝的草原美食2人餐B有什么」。后者被判定为目录
    # 问题后，纯券名模糊匹配会选中用户名下小龙坎的「2人餐」，`serials` 随之变为
    # 小龙坎订单的券号，检索范围限定在其他店铺——五条条款全部来自小龙坎，答案仅剩一句明细。
    #
    # 词表判据无法表达「指整家店还是指某张券」，因此判断交由 `scope` 与下方的
    # 分级逻辑。比较句仍需保留：两句中两家店均为话题，句法特征明确。
    if _COMPARE.search(q):
        # 「小龙坎和西贝哪个划算」询问券池全貌，而非用户某笔订单。按店名收窄会把
        # 用户订单压入答案（会收窄出两家各三张券）。
        return _match_orders(q, orders, allow_shop=False, allow_fuzzy=True)
    # 提到店名时券名命中需先通过店名校验，校验逻辑在 `_match_orders` 的 `name_ok`。
    # 此处不先按店名过滤 `orders`：否则「我很久之前买的券还能用吗」也会被清空
    # ——「很久之前」既是券池中的店名，也是时间状语，无条件收窄会丢弃用户名下订单
    # （答案会变为券池中该券的规则，而用户询问的是自己的券）。
    # 店名匹配分两路：模型给出的全称优先（可识别别称、无需维护后缀表），
    # 无法匹配时退回原文剥离后缀（模型漏实体或仅提供「2人餐」等券名时）。
    mentioned = _mentioned_shops(q, entities)
    by_shop = _by_entities(orders, entities) or _match_orders(
        q, orders, allow_shop=True, allow_fuzzy=True, mentioned=mentioned
    )
    if by_shop:
        # 店名命中后，若用户还给出了券名，则进一步收窄：
        # 同一家店可能存在多张订单（西贝有 2人餐B / 80团100元代金券 / 葱香烤鱼），
        # 「肯德基那张香辣黄金鸡柳券还能换吗」中点明的券才是询问对象。
        # 紧跟店名的「那张」仅表示指代这一单（「肯德基那张套餐能升级吗」），
        # 不表示数量，因此先去除「那张」再匹配。
        #
        # 此处仅识别券名，不识别店名：若复用 `_match_orders` 的严档，其
        # `_states_subject` 会将店名简称视为命中，导致「我的太二双人餐券」因「太二」
        # 命中即判定「券名也匹配」，双人餐部分被忽略。
        #
        # 同时仅识别完整券名，不识别前五字：前五字匹配假设「券名前五字即用户表述中的
        # 简称」，但同品类券名前五字高度重合。用户名下「100元代金券不限张数」前五字为
        # 「100元代」，与「探鱼的100元代金券佛山23店能用吗」中的「100元代」相同，
        # 会被判定为同一张，将「另一张券」答成用户名下该券的状态。同类问题还包括
        # 「西贝的80团100元代金券」跨店匹配到探鱼券号。
        # 经 100 条全量对比，无正例依赖前五字规则，该规则仅产生误配。
        # 简称已由 `_by_entities` 处理（模型给出全称、双向包含），无需字面截断。
        stripped = _REFER_INLINE.sub("", q)
        named = [
            o for o in by_shop
            if (nm := str(o.get("name") or "")) and len(nm) >= 3
            and nm in stripped
        ]
        if named:
            return named
        # 店名命中但券名均未命中时，判断用户是否在说明另一张券。
        # 「我的太二双人餐券」：太二命中，但太二名下仅有「87.5元抵100元代金券」，
        # 而「双人」是多张券名的组成部分（经典日料双人餐、招牌烤肉双人餐等）。
        # 用户所指为太二没有的券，此时应查询订单表回答「没有这张券」，
        # 不能以太二的代金券替代并回答「已退款」——那是另一张券的状态。
        #
        # 比较范围仅限 `by_shop`（该店命中的订单），不是全部订单。
        # 使用全部订单比较会漏判：用户名下云海肴订单名为「双人套餐158元」，
        # 「双人」在该名称中同样存在，会导致「太二双人餐」被误判为匹配。
        if _voucher_mismatch(q, [str(o.get("name") or "") for o in by_shop]):
            return []
        return by_shop
    # 店名均未命中时（库中店名带品类后缀，「小龙坎火锅」无法匹配「小龙坎」），
    # 退回仅看券名：「小龙坎的2人餐包含什么」依靠「2人餐」确定。
    return _match_orders(q, orders, allow_shop=False, allow_fuzzy=False,
                         mentioned=mentioned)


def _literally_in(query: str, order: dict[str, Any]) -> bool:
    """判断句子是否在描述这一单（券名/店名原文或简称出现在句中，且不是比较句）。

    作为第二道校验，确保判断依据是「句子确实提到了这一单」，而非仅比较两家店，
    判据见 `_states_subject`。
    """
    return _states_subject(query, order)


def _wants_mine(text: str, orders: list[dict[str, Any]] | None = None,
                user_id: str = "") -> bool:
    """判断句子是否在询问「我自己的订单」。路由层与取数层共用该判据。

    判据不依赖问法枚举，而是「订单属于用户名下」在语言中的三个落点，
    三者强度不同，放行条件也不同：

    - **订单词**（「订单」「单子」「核销」「消费记录」）—`_ORDER_WORD`
      这些词本身即指用户名下的订单，无条件放行。「我有哪些订单」即使无订单也成立。
    - **所有者**（「我买的」「我的」「咱这单」「本券」）—`_OWNER`
      同样无条件放行。所有格或购买动作已表达「属于用户名下」。
    - **指代**（「这张」「那个」「它」）—`_REFER`
      必须与用户名下某一订单的内容匹配（`_states_subject`）：
      - 券名完整出现：「我那张2人餐呢」「海底捞那张核销了没」
      - 店名出现（全称或简称均可，「西贝」「西贝莜面村」等价）
      - 照抄订单原文（`券名 @ 店名`）
      - 且不是比较句：「小龙坎和西贝哪个划算」「太二和西贝的券哪个便宜」询问的是
        目录对比，不是用户某笔订单——由 `_COMPARE` 排除。

      不按位置判断（不要求店名位于句首）：用户会使用简称、别称，也会说
      「西贝的券能用吗」「刚在西贝吃的那张还行吗」。以语序作为判据等同于枚举说法。

      判据补充遵循该原则：
      - 库中店名带品类后缀（「小龙坎火锅」「太二酸菜鱼」），用户通常省略后缀。
        通过 `_shop_core` 去除后缀取得简称，简称出现在任意位置均视为命中。
      - 券名在句中出现、店名使用简称时（「小龙坎的2人餐包含什么」，库中为
        「小龙坎火锅」，`shop in q` 不成立），`_match_orders` 仍需识别该店订单，
        由 `_states_subject` 确认主语指向该店。

      不识别模糊重合：模糊档会将「双人套餐148那张」匹配到用户购买的「双人套餐158元」
      ——两张不同价位的套餐，询问的是目录中该券的升级规则，而非用户购买的券。
      放宽模糊档曾使 r20/r55 两条规则题被误判为订单类问题。

      该档不排除店名：若将店名仅视为「在讨论该店」，会遗漏「这个西贝券可以用吗」
      （库中店名为「西贝莜面村」）这类问题。能否识别店名不应取决于店名长度。

    裸「我」（「我下午去买行吗」）不构成所有者判断，属于口语主语。因此
    `_OWNER` 要求「我」后紧跟所有格或动作。

    数据比对（`match_my_orders`）在此仅为指代提供证据，不参与「所问内容是否
    在用户订单中」的判断：券名出现在订单中不代表用户在询问该订单
    （「双人套餐券多少钱一张」是纯价格问题，由 `_OWNER` 拦截）。
    """
    t = str(text or "")
    if _ORDER_ID.search(t):
        return False        # 给了订单号，走另一条路，不算「我的订单」
    if _ORDER_WORD.search(t) or _OWNER.search(t):
        return True
    if _REFER.search(t) or (_VOUCHER_NOUN.search(t) and not _COMPARE.search(t)):
        # 严格档查找候选（券名 / 券名@店名 / 店名，含简称），再由 `_states_subject`
        # 确认「描述的是这一单」而非「比较两家店」。
        pool = orders if orders is not None else _user_orders(user_id)
        hit = _match_orders(t, pool, allow_shop=True, allow_fuzzy=False,
                            include_verbatim=True)
        if any(_literally_in(t, o) for o in hit):
            return True
        # 对不上具体订单时，以下两种按订单类问题处理：
        # 1) 「X 的券 / X 那张券」——明确指向一张券，但未知是否属于用户；
        # 2) 含「券」字且不是比较句（「西贝的券能用吗」无指代词，仅含券字）。
        # 若用户名下确实没有，取数层会回答「名下没有这张券的订单」，这是正确答复。
        # 「双人套餐148那张能升级吗」「这个还能用吗」这类不带券字的指代不放行，
        # 它们属于纯规则问题或上下文残缺句。
        return bool(_VOUCHER_NOUN.search(t)) and not _COMPARE.search(t)
    if _COMPARE.search(t):
        return False
    # 无指代词、无「的券」，但句子中直接出现用户某订单的券名或店名，
    # 且不是目录问法——「小龙坎的2人餐包含什么」「西贝莜面村那张套餐在哪看」。
    # 目录问法（「西贝有哪些券」「肯德基有几种券」）由 `_CATALOG` 排除，
    # 它们询问的是券池类别数量，不是用户名下的订单。
    if _CATALOG.search(t):
        return False
    pool = orders if orders is not None else _user_orders(user_id)
    return any(_states_subject(t, o)
               for o in _match_orders(t, pool, allow_shop=True, allow_fuzzy=False,
                                      include_verbatim=True))


# 「用户明确表示订单属于自己」——仅在判断「用户名下没有」时使用，比 `_wants_mine` 更窄。
#
# 不直接使用 `_wants_mine` 的原因：该判据的最后一个落点（「句中出现了用户购买过的
# 店名或券名」）只能说明在讨论该店，不能说明询问的是自己那一单。曾出现三类误判：
# 探鱼的50元代金券怎么用 / 云海肴的双人套餐99元能用吗 / 太二的176元招牌双人餐包含什么
# ——券均在池中（用户未购买），询问的是券本身的条款，却因「探鱼」「云海肴」「太二」
# 匹配到用户名下某订单，被答为「您名下没有这张券的订单」。
#
# 判据仅保留两个词法落点：所有者（我的 / 我买的 / 我那张 / 咱这单 / 本券）与订单词
# （订单 / 单子 / 核销 / 消费记录 / 购买记录）。这两类均指「用户名下的订单」，
# 而不仅是「讨论到的店铺」。指代（这张 / 那个）不计入——它需要依赖数据匹配某一订单
# 才成立，未匹配时同样属于纯规则问题（「这张券能退吗」）。
#
# 误判代价不对称：漏判 order_miss 只会多检索一次条款并回答券本身；误判则会
# 以「您名下没有」拒绝一个可回答的问题，且答案看似确定。
# 订单词仅在「我/咱/本人/名下」之后出现时才视为「用户的订单」，单独出现不计。
# 例如「喜茶25元抵扣券…每笔订单可以用几张」「奈雪100元代金券…未核销
# 过期后会自动退款吗」询问的是券条款中的通用规则（每笔订单/未核销），`订单`、
# `核销` 却命中了 `_ORDER_WORD`，被 `_claims_mine` 判为「用户明确表示是自己的订单」，
# 进入 order_miss 分支，答为「您名下没有这张券的订单」。规则词与拥有词需区分。
_MY_ORDER = re.compile(
    r"(?:我|咱|本人|名下)[^。！？?!\n]{0,10}(?:订单|单子|核销|消费记录|购买记录)"
    r"|消费记录|购买记录"
)


def _claims_mine(text: str) -> bool:
    """判断用户是否明确表示该订单属于自己（所有者，或「我…订单/核销」）。判据见上方注释。"""
    t = str(text or "")
    if _ORDER_ID.search(t):
        return False        # 给了订单号走工具循环，不算「我的单」
    return bool(_OWNER.search(t) or _MY_ORDER.search(t))


def _order_id(state: AgentState) -> str:
    """从用户原话中提取订单号。未找到时返回空串。"""
    text = state.get("query") or state.get("normalized_query") or ""
    m = _ORDER_ID.search(text)
    return m.group(1) if m else ""


def _needs_login(state: AgentState) -> bool:
    """未登录时判断问题是否涉及订单。

    判据与登录态共用同一套信号：订单号（走工具循环的路径）、`_claims_mine`
    （所有者或「我…订单/核销」）、以及路由模型给出的 `scope=mine`。

    **不含指代档**（`_REFER`）：「这张券能退吗」在未登录时按规则问题回答，无需登录。
    也不含订单词单独出现（「每笔订单可以用几张」是条款规则，不是查单）。
    """
    if _order_id(state):
        return True
    if _claims_mine(str(state.get("query") or "")):
        return True
    return str(state.get("route_scope") or "") == "mine"


def _vouchers(res: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for out in res.rows_of("get_vouchers"):
        rows.extend(out.get("vouchers") or [])
    return rows


def _orders(res: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for out in res.rows_of("get_orders"):
        rows.extend(out.get("orders") or [])
    return rows


def _hits(res: Any) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """合并循环里所有 search_kb 的块，取最后一轮的检索元信息。"""
    hits: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    for out in res.rows_of("search_kb"):
        hits.extend(out.get("chunks") or [])
        meta = dict(out.get("retrieval") or {})
        if out.get("expr"):
            meta["expr"] = out["expr"]
    return hits, meta


def _kb_once(query: str, voucher_ids: list[str],
             shops: list[str] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """确定性的一次检索（工具内部仍会执行多轮重检索）。返回 (hits, meta, note)。

    按券号过滤命中为零时执行退避：券号 → 同店 → 全库，退避级别记录在
    `meta["expr_level"]` 中。

    需要该机制的原因：券号过滤范围最窄，库中存在该券但知识库未收录其条款
    （解析遗漏、被体检隔离、券号错误）时，过滤结果为空，会直接转人工；而用户
    询问的通常是同店同类券的通用规则，这些条款在知识库中存在。数据库查询
    已具备同样的三级退避（AND → 仅按店 → 全表），检索侧此前缺少该机制，两者不对称。

    退避仅在零结果时触发：有结果时按最小范围返回，不为增加召回而放宽。
    因此不通过扩大 top_k 作为补救——名次与范围是两个维度。
    """
    tool = get_tool("search_kb")
    attempts: list[tuple[str, dict[str, Any]]] = []
    if voucher_ids:
        attempts.append(("serial", {"voucher_ids": voucher_ids}))
    if shops:
        attempts.append(("shop", {"shops": shops}))
    attempts.append(("all", {}))

    fallback: list[str] = []
    for level, kwargs in attempts:
        try:
            hits, meta, expr = tool.run_search(query, **kwargs)
        except Exception as exc:                     # noqa: BLE001 —— 不往外抛，见模块注释
            return [], {}, f"kb: {type(exc).__name__}: {exc}"
        if hits:
            meta["expr_level"] = level
            if fallback:
                meta["expr_fallback"] = fallback       # 退过几级，排查召回变化用
            if expr:
                meta["expr"] = expr
            return hits, meta, ""
        fallback.append(level)
    return [], {}, "kb: 检索无结果"










# ---------------------------------------------------------------------------
# 统一取数节点：单节点按实际数据选择数据源
# ---------------------------------------------------------------------------
# 路由统一为三值（CHITCHAT / SEARCH / REFUSE）后，「查询哪个数据源」不再由路由决定，
# 改由本节点按实际数据决定：先查库（成本低、结果确定、可预期），库中数据不足以
# 回答时才检索条款。
# 提供给 grade 的字段显示名与证据渲染共用 `rag.db` 中的 `VOUCHER_LABELS` /
# `ORDER_LABELS`，不在此处重复定义中文名——新增列时仅修改 db.py，各处渲染同步生效。
# 此处仅声明「渲染哪些列、按何顺序」。
#
# 一张表同时服务券表行与订单行：券表行无 status，订单行无 form/voucher_type，
# `r.get(k) is not None` 会过滤缺失列，无需单独判断列所属表。
_FIELD_LABELS = {**VOUCHER_LABELS, **ORDER_LABELS}
_DB_LABELS = {
    k: _FIELD_LABELS[k]
    for k in ("name", "shop_name", "voucher_type", "form", "status",
              "createtime", "paytime", "usetime")
}


def _db_evidence(rows: list[dict[str, Any]],
                 orders: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """将券表行与订单行转换为 `grade` 可读的资料结构。

    `grade` 判断「这些资料是否足以回答」，读取的是 chunk 的 `text` 字段。
    库中的行本身为结构化事实，展开为单行文本即可——字段名使用中文，
    模型读取比 `voucher_type` 等列名更直观。
    """
    hits: list[dict[str, Any]] = []
    for r in rows:
        text = "｜".join(f"{_DB_LABELS[k]}={r.get(k)}" for k in _DB_LABELS
                         if r.get(k) is not None)
        hits.append({
            "chunk_id": f"row:{r.get('voucher_id')}",
            "shop": str(r.get("shop_name") or ""),
            "voucher_name": str(r.get("name") or ""),
            "section": "券表",
            "text": text,
        })
    for o in orders:
        text = "｜".join(f"{_DB_LABELS[k]}={o.get(k)}" for k in _DB_LABELS
                         if o.get(k) is not None)
        hits.append({
            "chunk_id": f"order:{o.get('order_id')}",
            "shop": str(o.get("shop_name") or ""),
            "voucher_name": str(o.get("name") or ""),
            "section": "订单",
            "text": text,
        })
    return hits


def search(state: AgentState) -> dict[str, Any]:
    """按需取数：先查库，库中数据不足以回答时检索条款。

    路由仅判断「是否查询」，「查询哪个数据源」在此确定：

    1. **查询券表与订单**——成本低、结果确定、可预期，数据完整。
    2. **grade 评估这些证据**：是否足以回答？足够则交给 generate，不执行检索。
    3. **不足时检索条款**，并使用库中的券号限定范围——避免命中其他店铺的同名券。

    该顺序的目的是让判断在有数据的位置进行：路由时模型无法得知「用户名下是否
    存在该券」，只能猜测；此处查库后再判断是否需要条款，依据可见数据。

    **未登录**（`user_id` 为空）时：问题涉及订单则不查询任何订单数据，标记
    `login_required` 交由 `reply_refuse` 返回「未登录，请登录后再查」；券规则类
    问题照常查券池与条款。
    """
    t0 = time.perf_counter()
    query = state.get("normalized_query") or state.get("query", "")
    raw = state.get("query") or ""
    trace: list[dict[str, Any]] = []
    note = ""
    # 身份由 Java 登录态注入，按请求隔离；为空即未登录，不回退默认用户。
    user_id = str(state.get("user_id") or "").strip()
    ctx = ToolContext(user_id=user_id)

    # 未登录且问题涉及订单：不查询任何订单数据，直接转「未登录，请登录后再查」。
    if not user_id and _needs_login(state):
        ms = int((time.perf_counter() - t0) * 1000)
        return {"rows": [], "order_rows": [], "hits": [], "retrieval": {},
                "get_note": "未登录，订单类问题无法查询", "login_required": True,
                "tool_trace": trace, "latency": touch(state, "search", ms)}

    # 存在订单号：交由工具循环，由模型决定调用哪个工具（查询链路确定）。
    if _order_id(state):
        res = run_tools(query, TOOL_CHAIN_PROMPT,
                        {"get_orders", "get_vouchers", "search_kb"},
                        context=ctx,
                        max_steps=_MAX_STEPS)
        rows, orders, trace, note = _vouchers(res), _orders(res), res.trace, res.note
        hits, meta = _hits(res)
        if not hits:
            # 模型仅查询了表未获取条款：补充一次确定性检索，保证条款证据完整。
            serials = [str(o.get("voucher_id") or "") for o in orders]
            shops = [str(o.get("shop_name") or "") for o in orders if o.get("shop_name")]
            hits, meta, kb_note = _kb_once(query, serials, shops)
            note = "; ".join(n for n in (note, kb_note) if n)
        ms = int((time.perf_counter() - t0) * 1000)
        return {"rows": rows, "order_rows": orders, "hits": hits, "retrieval": meta,
                "get_note": note, "tool_trace": trace,
                "latency": touch(state, "search", ms)}

    # --- 1. 查库 ---
    v = get_tool("get_vouchers").run({"queries": list(state.get("entities") or [])})
    rows = (v.output or {}).get("vouchers") or []
    note = "" if v.success else f"db: {v.error}"

    # 订单：`catalog` 范围询问券池，不将用户订单加入证据。
    orders: list[dict[str, Any]] = []
    everything: list[dict[str, Any]] = []
    if state.get("route_scope") != "catalog":
        everything = _user_orders(user_id)
        # **用户点名的券在池中不存在**（「西贝的烤鸭券」）：应回答没有，
        # 不能以同店其他券替代。曾将该问题答为「这单的80团100元代金券已核销、
        # 有效期 2021-10-01 至 2021-10-31、已过期」——引用了有效期原文，规则与
        # 判官均通过，但回答的是另一张券。此类错误比转人工更严重。
        if _unknown_voucher(state.get("entities"), rows):
            ms = int((time.perf_counter() - t0) * 1000)
            return {"rows": [], "order_rows": [], "hits": [], "retrieval": {},
                    "get_note": "db: 券池里没有这张券",
                    "voucher_miss": True, "tool_trace": trace,
                    "latency": touch(state, "search", ms)}
        matched = match_my_orders(raw, everything, state.get("entities") or ())
        if matched:
            orders = matched
        elif _voucher_mismatch(raw, []):
            # 用户点名了一张券但用户名下没有该券，分两种走向：
            #
            # 判据使用 `_claims_mine`（仅所有格或订单词），比 `_wants_mine` 更窄：
            # 前者要求用户明确表示「这是我的单」，后者只要有用户购买过的店名或券名
            # 匹配即成立。曾有三类问题「券在池中、用户未购买、询问券本身」
            # （探鱼的50元代金券怎么用 / 云海肴的双人套餐99元能用吗 / 太二的176元
            # 招牌双人餐包含什么）均被 `_wants_mine` 判为「我的单」，答为「您名下
            # 没有这张券的订单」——该回答并非事实错误，而是未针对所问内容。
            #
            # 另外两种走向的判据也不能使用 `scope=mine`：模型会将「香辣黄金鸡柳券
            # 还能换吗」「单杯饮品兑换券过期了没」等未带「我的」的句子判为 mine，
            # 按 scope 处理会全部答为「您名下没有这张券」。
            if _claims_mine(raw):
                # 「我的太二双人餐券」——询问的是用户名下该券，而该券不存在。
                # 查询结果即为没有，无需再检索条款：以券池中同名券回答「已过期」
                # 只会误导。
                ms = int((time.perf_counter() - t0) * 1000)
                return {"rows": [], "order_rows": [], "hits": [], "retrieval": {},
                        "get_note": "db: 该用户名下没有这张券的订单",
                        "order_miss": True, "tool_trace": trace,
                        "latency": touch(state, "search", ms)}
            # 「探鱼的50元代金券怎么用」——未声明为自己的订单，询问的是券本身，
            # 未购买也可提问，且券池中已有其条款。不加入任何订单行（那是用户其他券），
            # 照常检索条款，答案给出该券的规则。
            orders = []
        elif _mentions_pool_entity(state.get("entities")):
            # 提到券池中的某家店或某张券，但均不在用户名下（「肯德基的券能用吗」）。
            # 询问的是其他店铺，不将任何订单行加入证据，照常检索条款。
            orders = []
        elif not _wants_mine(raw, everything):
            # 通用规则问题（「券过期了怎么办」「团购券能退吗」「一次能用几张券」）：
            # 未点名券，也未声明「我的」，用户的 7 单暂不加入——加入后 grade 会判定
            # 「充足」，从而跳过条款检索，导致规则问题无法回答。
            # 完全未点名券的句子由下方 1.5 决定是否以用户券作为锚点。
            orders = []
        else:
            # 声明了「我的」但未点名券（「我的订单到哪了」「我买的券核销了吗」），
            # 保留全部订单，交由生成侧逐单列出。
            orders = everything

    # --- 1.5 未点名任何券：以用户名下券作为锚点 ---
    # 「券可以退款吗」这类句子无法指向任何一张券：entities 中没有匹配券池的词，
    # `rows` 因此为全池 95 张，检索只能覆盖全库。证据包含数十张不同券时，
    # 模型无法确定所指券种，曾反问「您问的是哪张券？」——追问机制已取消
    # （`prompts/answer.py` 第 15 条亦禁止反问），且该反问不提供任何信息。
    #
    # 此类问题唯一能确定指向的券是用户名下的几张，因此以其订单作为锚点：答案为
    # 「您名下的券有哪几张、各自适用什么规则」；用户下一句点名其中一张时，
    # 由 `match_my_orders` 收窄到该订单（「探鱼那张」可直接命中用户名下该单）。
    #
    # 以下三个限制缺一不可，否则可能误伤：
    # - `route_scope == "catalog"` 的问题不进入此分支（上述逻辑整体跳过，`everything` 为空）；
    # - `_CATALOG` 排除「你们有什么券」这类询问券池全貌的句子，它们需要的是目录；
    # - 句子中需包含「券」这一主语词。不含该词的句子（「退款多久到账」）不是
    #   在询问券，使用用户名下的券作为锚点会导致回答偏离问题。
    anchor_mine = False
    if (everything and not orders
            and "券" in raw
            and not _mentions_pool_entity(state.get("entities"))
            and not _CATALOG.search(raw)
            and not _claims_mine(raw)):
        orders = everything
        # 券行同步收窄至用户名下这几张：全池 95 行进入证据会使答案展开为目录，
        # 且每增加一张券就增加一个需与条款对齐的金额，校验更容易驳回。
        mine = {str(o.get("voucher_id") or "") for o in orders}
        rows = [r for r in rows if str(r.get("voucher_id") or "") in mine] or rows
        anchor_mine = True

    # --- 2. 库证据够不够 ---
    verdict = grade_evidence(query, _db_evidence(rows, orders))
    # grade 内部异常时返回 sufficient=True 并附带 `reason`，表示「无法判断」而非「充足」。
    # 锚点路径不参考 grade：它需要回答「这几张券各自适用什么规则」，身份行不足以回答，
    # 仅凭订单行会被判定「充足」，从而跳过检索、答成一串状态。
    enough = verdict.sufficient and not str(verdict.reason or "") and not anchor_mine

    # --- 3. 不足时检索条款，并以库中的券号限定范围 ---
    hits: list[dict[str, Any]] = []
    meta: dict[str, Any] = {}
    # **需要「逐张说明」的问题必须使用覆盖式取数。** 判据是「证据中需包含用户名下
    # 多张券」：语义检索固定返回 `top_k`=5 条，券数超过该值时必然遗漏部分条款，
    # 模型只能回答「资料里没有」，判官再按「应逐条说明」驳回——曾出现「券可以退款吗」
    # 7 张券仅覆盖 4 张的情况，属于证据缺失而非模型不稳定。
    #
    # 两处会将订单量设为全量：锚点分支（`anchor_mine`）与「声明了『我的』但未点名券」
    # （「我的券里有没有能退的」）。后者同样是逐张说明的需求，因此判据不写在
    # `anchor_mine` 上，而写为「券数超过语义检索可提供的上限」。
    #
    # **`not enough` 这一前提不可省略。** 「我有哪些订单」同样为 7 单全量，但它
    # 只需订单行、身份行即可（grade 判定「充足」），此处无条件覆盖会执行一次无效
    # 检索——曾增加约 200ms 和 7 条无关条款。锚点问题例外：
    # 它需要的是券规则，订单行无法回答，因此不参考 grade（见 `enough` 行）。
    cover = bool(orders) and len(orders) > settings.top_k and not enough
    if anchor_mine or cover:
        serials = [str(o.get("voucher_id") or "") for o in orders
                   if o.get("voucher_id")]
        hits, meta, kb_expr = get_tool("search_kb").run_cover(query, serials)
        if kb_expr:
            meta = {**meta, "expr": kb_expr}
        if not hits:
            note = "; ".join(n for n in (note, "kb: 检索无结果") if n)
    elif not enough:
        serials = ([str(o.get("voucher_id") or "") for o in orders]
                   or [str(r.get("voucher_id") or "") for r in rows])
        shops = ([str(o.get("shop_name") or "") for o in orders if o.get("shop_name")]
                 or [str(r.get("shop_name") or "") for r in rows if r.get("shop_name")])
        hits, meta, kb_note = _kb_once(query, serials, shops)
        note = "; ".join(n for n in (note, kb_note) if n)
    if meta.get("expr"):
        meta = {**meta, "expr": meta["expr"]}

    ms = int((time.perf_counter() - t0) * 1000)
    result: dict[str, Any] = {
        "rows": rows, "order_rows": orders, "hits": hits, "retrieval": meta,
        "get_note": note, "tool_trace": trace,
        "latency": touch(state, "search", ms),
    }
    if anchor_mine:
        # 证据标题写为「我的订单」（`generate.evidence_units` 依据该词决定标题）。
        # 否则标题为「订单」，模型会将这些行视为他人样本，从而反问
        # 「您问的是哪张券」——这正是锚点机制要消除的问题。这些行本即用户订单，
        # 标记为其订单不属于编造。
        result["order_scope"] = "mine"
    return result
