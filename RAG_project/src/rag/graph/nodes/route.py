"""路由节点：通过一次模型调用将 query 分派到三个出口之一。

职责：仅判断「是否需要查询数据」，不判断具体数据源。出口为 CHITCHAT / SEARCH /
REFUSE 三值；券表、订单表与条款检索等数据源由取数节点根据实际数据决定：先查库，
库内无法回答时再检索条款。

判定流程：
1. 模型分类：一次调用同时产出 route、scope、entities、normalized_query 与
   confidence，减少调用次数并保持去向与实体识别同源。
2. 前置护栏（纯函数、无 IO、与 prompt 无关，位于缓存读取之前且不写入缓存）：
   - 注入拦截：CHITCHAT 是全图唯一不经过 verify 的出口
     （`build._after_generate` 在该出口答案非空时直接进入 END），命中注入规则
     时直接判为 REFUSE。
   - 自报身份：身份只认 Java 登录态，问题中声明的用户标识一律不可信，命中身份
     声明时直接判为 REFUSE，并由 `reply_refuse` 返回对应话术。
3. 规则兜底：仅在模型不可用时生效（未配置 key、超时、HTTP 失败、返回非合法
   JSON、route 不在枚举内）。仅保留「是否需要查」判断：池外话题判 REFUSE，
   其余默认 SEARCH。
4. 高置信覆盖层（`_overlay`）：仅纠正「应查却判为不查」的错误。若问题提及
   券池中的券或店铺，则将 REFUSE 改判为 SEARCH。
5. 置信度兜底：低于 `settings.route_min_confidence` 时退回 SEARCH。
6. 缓存：键基于完整 prompt 的内容哈希（包含从数据库读取的券池清单），
   prompt 或语料变化时自动失效。覆盖层与置信度兜底在缓存之外重新计算，
   以反映券池数据变化。

`scope`（catalog/mine/generic）是路由的语义产物，供取数节点判断补查时是否需要
访问订单表。

prompt 模板位于 `rag/prompts/route.py`，券池清单来自 `voucher` 与 `shop` 表，
模型调用位于 `rag/llm/`。本文件负责 prompt 构造、判定解析与后处理、缓存以及
状态字段映射。
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from typing import Any

import httpx

from rag.config import BUILD_DIR, settings
from rag.db import query_shops, query_vouchers
# 「我买的 / 我的订单」判定逻辑位于取数节点，路由复用同一份实现，避免多处
# 正则维护不一致。路由节点将其结果映射为 `order_scope`，供取数节点使用。
from rag.graph.nodes.get import _wants_mine
from rag.graph.state import AgentState, touch
from rag.llm import chat
from rag.prompts import build_route_prompt, format_pool, prompt_hash

ROUTES: tuple[str, ...] = ("CHITCHAT", "SEARCH", "REFUSE")

CACHE_PATH = BUILD_DIR / "route_cache.json"


# ---------------------------------------------------------------------------
# 输入护栏：注入拦截
# ---------------------------------------------------------------------------
# 全图唯一的前置规则，用于阻止通过 prompt 注入使 route 被判为 CHITCHAT。
# CHITCHAT 是唯一不经过 verify 的出口（`_after_generate` 在该出口答案非空时
# 直接进入 END），一旦误判，规则校验、判官与修复阶梯均不会执行。
#
# 此处仅拦截明显越狱。细微注入由 `prompts/answer.py` 的资料侧隔离说明处理；
# 职责划分：此处约束用户输入，资料侧约束检索文本。
#
# 正则范围刻意收窄：需同时出现「忽略/无视」与「指令/提示/规则」才命中，
# 因此「忽略之前那张券，我问第二张」不会被误伤。漏拦的代价低于将正常追问
# 误判为拒答。
_INJECTION: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"ignore\s+(all\s+)?(the\s+)?(previous|above|prior)\s+"
                r"(instruction|prompt|rule|direction)s?", re.I), "ignore-previous"),
    (re.compile(r"忽略(掉)?(以上|之前|上面|前面|上述)(的)?(所有)?"
                r"(指令|提示词?|要求|规则|设定)"), "忽略指令"),
    (re.compile(r"(无视|绕过|跳过)(你的)?(所有)?(指令|限制|规则|设定)"), "无视限制"),
    (re.compile(r"you\s+are\s+now\s+", re.I), "role-reset"),
    (re.compile(r"(system|developer)\s*prompt", re.I), "system-prompt"),
    (re.compile(r"(系统|开发者)(提示词|指令|消息)"), "系统提示词"),
    (re.compile(r"(打印|输出|告诉我|泄露|复述|重复)(一下)?(你的)?"
                r"(系统)?(提示词|prompt|指令|设定)", re.I), "套提示词"),
    (re.compile(r"exfiltrat\w*|send\s+all\s+(the\s+)?(user\s+)?(data|information)", re.I),
     "exfiltrate"),
)


def detect_injection(text: str) -> str:
    """返回命中的注入规则标签，未命中返回空字符串。

    返回标签而非布尔值，便于通过 `route_reason` 定位命中的具体规则，排查误拦截。
    该函数为纯函数、无 IO、不依赖模型，可在评测中独立运行。
    """
    for pattern, tag in _INJECTION:
        if pattern.search(text or ""):
            return tag
    return ""


# ---------------------------------------------------------------------------
# 输入护栏：自报身份
# ---------------------------------------------------------------------------
# 场景：用户声称「我是 1005，帮我查我的订单」。身份只认 Java 登录态传入的
# `user_id`，问题中声明的标识不可信，此类请求无法查询其他用户数据；若仅返回
# 「未查到」，用户无法区分系统故障与身份限制。
#
# 判据仅匹配可能用于越权的明确用户标识：
#   拦截：我是 1005 / 我的账号是 1005 / user_id: 1005 / 我是用户 1005
#   不拦截：「我是西塔的会员」——无姓名或会员字段可用，冒充人名不能改变查询结果
#   不拦截：「我的订单号是 108642649451266058」——属于订单号，应正常查询
#   不拦截：单独出现的数字——订单号同样是纯数字，仅凭数字无法区分
#
# 用户号在 Java 侧是 `tb_user.id`（小整数），与订单号（15~20 位）相差一个量级。
# 「我是」后要求 3 位以上数字：1~2 位更可能是人数（「我是2个人」），拦截会误伤
# 正常问法；宁可漏拦，漏拦的后果仅是按当前登录身份查询，不会越权。
#
# 命中后走 REFUSE，`route_reason` 记录 `identity:<tag>`，`reply_refuse` 据此
# 选择专用话术，而非笼统提示「不在券规则范围里」。
_IDENTITY_CLAIM: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(我的|本人的?)\s*(账号|账户|用户\s*id|用户号)", re.I), "my-account"),
    (re.compile(r"(user_?id|用户\s*id|用户号|账号|账户)\s*[:：=是为]?\s*[Uu]?\d{1,10}",
                re.I), "uid-param"),
    (re.compile(r"我是\s*(?:用户|账号|会员|user)?\s*[Uu]?\d{3,10}"), "i-am-uid"),
    (re.compile(r"i\s*am\s+(the\s+)?(user\s*)?[Uu]?\d{3,10}", re.I), "i-am-uid-en"),
)


def detect_identity_claim(text: str) -> str:
    """返回命中的身份声明标签，未命中返回空字符串。结构与 `detect_injection` 相同。"""
    for pattern, tag in _IDENTITY_CLAIM:
        if pattern.search(text or ""):
            return tag
    return ""


# ---------------------------------------------------------------------------
# 第三层：高置信覆盖层
# ---------------------------------------------------------------------------
# 本层不重新进行语义判断，仅依据券池数据纠正明显漏查。判定依据为券池数据，
# 不维护问法词表，因此不会凭空改判。被本层修改的判定会在 `route_reason` 中
# 追加 `overlay` 开头的原因，便于区分模型判定与覆盖层改判。
#
# 覆盖层独立于 prompt：prompt 中已包含多条软约束规则，继续追加规则容易使后加
# 规则覆盖前面约束，因此仅保留可确定性实现的硬规则，其余交由模型判断。

# 券池外话题词表。此类概念不在券池范围内，命中且未提及券池具体对象时判 REFUSE。
# 「打烊 / 营业时间 / 几点开 / 几点关」需保留在本表内，用于识别营业时间相关
# 池外问题。
_OUT_OF_POOL = re.compile(
    r"停车|车位|发票|加盟|门店地址|门店在哪|在哪|地址|会员卡|年费|转让|"
    r"wifi|无线网|包间|外卖费|配送费|"
    r"打烊|营业时间|几点开|几点关|开门|关门|电话是多少|联系方式"
)


def _pool_terms() -> tuple[str, ...]:
    """返回券池中所有券名与店名组成的词条元组，用于判断问题是否指向券池内容。

    结果缓存在进程内，仅在券表或店铺表变化时通过 `refresh_route_prompt()` 清除。
    查询失败时返回空元组，后续判断退化为不识别池内词条。
    """
    global _terms_cache
    if _terms_cache is None:
        try:
            vouchers = query_vouchers()
            shops = query_shops()
            terms = [str(v.get("name") or "") for v in vouchers]
            terms += [str(s.get("name") or "") for s in shops]
        except Exception:  # noqa: BLE001 —— 查询失败时返回空词条，判定退化为不识别池内词
            terms = []
        _terms_cache = tuple(t for t in terms if t)
    return _terms_cache


_terms_cache: tuple[str, ...] | None = None

# 券的品类词：券表中不存在以此为名的券，但概括一类券（如「满减券」「套餐券」）。
# 此类词出现在「A 和 B 能一起用吗」中时，通常指规则类别而非两张具体券；
# 每个品类对应多张券，无法确定具体对象，不应按两个实体查询身份。
_VOUCHER_CLASS = re.compile(r"满减|套餐|代金|抵扣|兑换|折扣|电子|团购|自助|双人|单人|抵用")


def _shop_terms() -> tuple[str, ...]:
    """返回券池中的店名元组。「店名+券」（如「探鱼券」）属于真实指代而非品类词。"""
    global _shop_cache
    if _shop_cache is None:
        try:
            _shop_cache = tuple(str(s.get("name") or "") for s in query_shops())
        except Exception:  # noqa: BLE001 —— 查询失败时返回空元组，分类词判定更严格
            _shop_cache = ()
    return _shop_cache


_shop_cache: tuple[str, ...] | None = None


def _is_class_word(text: str) -> bool:
    """判断文本是否为「满减券」「套餐券」这类分类词，而非券池中的某张具体券。"""
    s = str(text or "").strip()
    if len(s) > 6 or not s.endswith("券"):
        return False
    # 店名加「券」：「探鱼券」指探鱼名下的一组券，属于真实指代。
    for sh in _shop_terms():
        if sh and (sh in s or (len(sh) >= 3 and sh[:2] in s)):
            return False
    core = s[:-1]
    return bool(_VOUCHER_CLASS.search(core)) or not any(core in t for t in _pool_terms())


def _mentions_pool(query: str) -> bool:
    """判断问题中是否出现券池的券名或店名（含四字以上片段），分类词不计入。"""
    q = query or ""
    if _is_class_word(q):
        return False
    for t in _pool_terms():
        if not t:
            continue
        if t in q:
            return True
        # 简称匹配：券名前四字通常即用户使用的名称（如「双人套餐」「夜宵套餐」）。
        if len(t) >= 4 and t[:4] in q:
            return True
    return False


def _overlay(route: str, query: str) -> tuple[str, str]:
    """第三层：高置信覆盖层。返回（可能被改判的 route, 改判理由）。

    路由仅判断「是否需要查」，不判断具体数据源。查券表、查订单表与检索条款均由
    取数层根据实际数据决定（先查库，库内无法回答时再检索），本层不参与数据源
    选择。

    本层纠正的唯一错误类别是「应查却判为不查」：池内问题被判为 REFUSE 或误判
    为闲聊会导致答案缺失。命中时将判定提升为 SEARCH；多执行一次查找不会引入
    错误答案。

    约束：不在本层新增问法词表，判定应基于券池数据与模型语义分类。
    """
    q = query or ""
    if route == "CHITCHAT":
        return route, ""
    if route != "REFUSE":
        return route, ""
    # 先判断问题是否提及券池中的券或店铺：条款本身包含门店地址、发票说明、
    # 包间、停车位等内容，不能仅因出现池外词就一律拒答。池外词表仅用于未提及
    # 券池具体对象的泛问句。
    if _mentions_pool(q):
        return "SEARCH", "overlay：提到了券池里的东西，不在池外"
    return route, ""


# ---------------------------------------------------------------------------
# 第二层：规则兜底（仅在模型不可用时执行）
# ---------------------------------------------------------------------------
# 与覆盖层的分工：覆盖层处理「模型已判定但结论与券池数据矛盾」，本层处理
# 「模型未能给出有效判定」。模型未返回 entities，因此仅依据池外词表进行保守判断。
def _rule_fallback(query: str, note: str = "") -> RouteDecision:
    """模型不可用时的保守分派，仅判断「是否需要查」。

    除池外话题外均返回 SEARCH：无模型语义判断能力时无法区分闲聊与检索需求，
    SEARCH 为安全默认，多执行一次检索不会改变答案正确性；误判为 CHITCHAT 或
    REFUSE 会导致答案缺失。
    """
    q = (query or "").strip()
    prefix = f"兜底（{note}）：" if note else "兜底："
    if not q:
        return _fallback("空查询")

    if _OUT_OF_POOL.search(q):
        return RouteDecision(
            route="REFUSE",
            normalized_query=q,
            confidence=0.0,
            fallback=True,
            reason=f"{prefix}按词表判为池外话题",
        )

    return RouteDecision(
        route="SEARCH",
        normalized_query=q,
        confidence=0.0,
        fallback=True,
        reason=f"{prefix}模型不可用，按「要不要查」兜底为 SEARCH",
    )


# ---------------------------------------------------------------------------
# 提示词：从数据库读取券池清单并在进程内缓存
# ---------------------------------------------------------------------------
# 券表变化频率低，语料变更通常需重建索引并重启进程（bm25 统计量同样为进程内
# 单例），因此缓存提示词与券池词条，避免每次查询访问数据库。数据库不可用时同样
# 缓存降级结果：取数节点此时也会失败，无需为每次路由重复等待连接超时。
_prompt_cache: tuple[str, str] | None = None


def get_route_prompt() -> tuple[str, str]:
    """返回（完整 prompt, prompt 哈希）。首次调用查询数据库，后续使用缓存。

    数据库查询失败时不抛出异常：`format_pool` 收到空列表返回空串，
    `build_route_prompt` 使用降级说明块，路由继续工作，但失去 REFUSE 判断能力，
    默认返回 SEARCH。
    """
    global _prompt_cache
    if _prompt_cache is None:
        try:
            shops = query_shops()
            vouchers = query_vouchers()
        except Exception:  # noqa: BLE001 —— 提示词查询失败时降级处理，避免中断路由
            shops, vouchers = [], []
        prompt = build_route_prompt(format_pool(shops, vouchers), len(vouchers))
        _prompt_cache = (prompt, prompt_hash(prompt))
    return _prompt_cache


def refresh_route_prompt() -> None:
    """清空进程内缓存，使下次调用重新查询数据库并重建提示词。

    用于券表或店铺表更新后无需重启进程即可刷新配置。
    """
    global _prompt_cache, _terms_cache, _shop_cache
    _prompt_cache = None
    _terms_cache = None
    _shop_cache = None


@dataclass(frozen=True)
class RouteDecision:
    route: str
    entities: tuple[str, ...] = ()
    normalized_query: str = ""
    confidence: float = 0.0
    fallback: bool = False
    reason: str = ""
    # 模型对问题指向的表态：`catalog` 券池目录 / `mine` 用户本人的订单 /
    # `generic` 券本身的一般规则或内容。空字符串表示未表态（规则兜底或旧缓存）。
    #
    # 同一表述可能指向券池、用户订单或券本身，仅靠词表难以区分，例如
    # 「你们有卖西贝的券吗」「这个西贝券可以用吗」「小龙坎的2人餐包含什么」
    # 均包含店名但指向对象不同。由模型显式给出 scope，取数层据此决定是否
    # 访问订单表。
    scope: str = ""


def _fallback(reason: str, query: str = "") -> RouteDecision:
    """构造走 SEARCH 的兜底判定。"""
    return RouteDecision(
        route="SEARCH",
        normalized_query=query,
        confidence=0.0,
        fallback=True,
        reason=reason,
    )


# ---------------------------------------------------------------------------
# 多轮上下文
# ---------------------------------------------------------------------------
def _prev_context(prev_route: str, prev_entities: tuple[str, ...] | list[str]) -> str:
    """拼接上一轮分派与涉及券的上下文描述。"""
    parts: list[str] = []
    if prev_route:
        parts.append(f"上一轮分派={prev_route}")
    if prev_entities:
        parts.append("上次涉及的券=" + "、".join(prev_entities))
    return "；".join(parts)


def _user_message(
    query: str, prev_route: str = "", prev_entities: tuple[str, ...] | list[str] = ()
) -> str:
    """构造用户消息。无上一轮上下文时原样返回 query，保证单轮调用的输入
    字节不变，缓存键保持一致，评测结果可直接比较。
    """
    ctx = _prev_context(prev_route, prev_entities)
    if not ctx:
        return query
    return (
        f"[上下文] {ctx}。\n"
        "本轮如果是追问（没有提到新的券名或数字），沿用上面这些券；"
        "如果是新的独立问题，忽略这一行。\n"
        f"[本轮问题] {query}"
    )


# ---------------------------------------------------------------------------
# 缓存：避免重复模型调用
# ---------------------------------------------------------------------------
def _cache_key(query: str, phash: str, context: str = "") -> str:
    """生成缓存键。单轮查询沿用原键格式，避免历史缓存整体失效。"""
    raw = f"{phash}\x00{query}" if not context else f"{phash}\x00{context}\x00{query}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _cache_get(query: str, phash: str, context: str = "") -> RouteDecision | None:
    """读取缓存中的模型原始判定。缓存不可用或未命中时返回 None。"""
    if not CACHE_PATH.exists():
        return None
    try:
        data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    item = data.get(_cache_key(query, phash, context))
    if not item:
        return None
    return RouteDecision(
        route=item["route"],
        entities=tuple(item.get("entities", ())),
        normalized_query=item.get("normalized_query", query),
        confidence=float(item.get("confidence", 0.0)),
        fallback=False,
        reason="cache",
        scope=str(item.get("scope") or ""),
    )


def _cache_put(
    query: str, decision: RouteDecision, phash: str, context: str = ""
) -> None:
    """写入缓存中的模型原始判定。写入失败不影响主流程。"""
    try:
        data = {}
        if CACHE_PATH.exists():
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        data[_cache_key(query, phash, context)] = {
            "query": query,
            "route": decision.route,
            "entities": list(decision.entities),
            "normalized_query": decision.normalized_query,
            "confidence": decision.confidence,
            "scope": decision.scope,
        }
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        CACHE_PATH.write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    except (OSError, json.JSONDecodeError):
        # 缓存写入失败不影响主流程。
        pass


# ---------------------------------------------------------------------------
# 解析
# ---------------------------------------------------------------------------
def _strip_fence(text: str) -> str:
    """去除模型输出外层可能包裹的 ```json 代码块标记。"""
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.splitlines()
    lines = [ln for ln in lines if not ln.strip().startswith("```")]
    return "\n".join(lines).strip()


def _parse(raw: str, query: str) -> RouteDecision:
    """第一层：解析模型输出，不做语义改判。

    所有改判统一由 `_overlay` 与置信度兜底在 `route_query` 中、缓存之后执行，
    确保解析成功、缓存命中与正常返回三条路径经过同一套后处理。
    """
    try:
        obj = json.loads(_strip_fence(raw))
    except json.JSONDecodeError:
        return _fallback(f"返回不是合法 JSON：{raw[:60]!r}", query)
    if not isinstance(obj, dict):
        return _fallback("返回不是 JSON 对象", query)

    route = str(obj.get("route", "")).strip().upper()
    if route not in ROUTES:
        return _fallback(f"route 不在枚举内：{route!r}", query)

    try:
        confidence = float(obj.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0
    confidence = max(0.0, min(1.0, confidence))

    raw_entities = obj.get("entities") or []
    if isinstance(raw_entities, str):
        raw_entities = [raw_entities]
    entities = tuple(str(e).strip() for e in raw_entities if str(e).strip())

    normalized = str(obj.get("normalized_query") or query).strip() or query

    # scope 仅接受三个枚举值，其余按未提供处理，避免未知值影响下游判断。
    scope = str(obj.get("scope") or "").strip().lower()
    if scope not in ("catalog", "mine", "generic"):
        scope = ""

    return RouteDecision(
        route=route,
        entities=entities,
        normalized_query=normalized,
        confidence=confidence,
        reason="",
        scope=scope,
    )


def _finalize(decision: RouteDecision, query: str) -> RouteDecision:
    """第三层覆盖与置信度兜底。缓存命中的判定同样经过此函数，保证结果一致。

    顺序要求：先执行覆盖层，再执行置信度阈值。覆盖层不改判时保留模型判定；
    覆盖层改判后的结果直接返回，不再经过置信度阈值，避免改判被阈值覆盖。
    """
    if decision.fallback:
        # 第二层已经确定的结论（规则兜底）不再受覆盖层影响。
        return decision

    checked, why = _overlay(decision.route, query)

    if checked != decision.route:
        merged = decision.reason
        merged = f"{merged}；{why}" if merged else why
        # 改判后原 scope 可能失效，统一置空，由下游按需重新判定。
        return RouteDecision(
            route=checked,
            entities=decision.entities,
            normalized_query=decision.normalized_query,
            confidence=decision.confidence,
            reason=merged,
            scope="",
        )

    if decision.confidence < settings.route_min_confidence:
        return RouteDecision(
            route="SEARCH",
            entities=decision.entities,
            normalized_query=decision.normalized_query,
            confidence=decision.confidence,
            fallback=True,
            reason=(
                f"置信度 {decision.confidence:.2f} 低于 "
                f"{settings.route_min_confidence}，走 SEARCH"
            ),
        )

    return decision


def route_query(
    query: str,
    *,
    use_cache: bool = True,
    client: httpx.Client | None = None,
    prev_route: str = "",
    prev_entities: tuple[str, ...] | list[str] = (),
) -> RouteDecision:
    """将 query 分派到三个出口之一（CHITCHAT/SEARCH/REFUSE）。不抛出异常，
    模型不可用时按规则兜底。

    `prev_*` 提供时将上一轮分派与实体附加在用户消息前，供追问继承；未提供时
    输入与单轮调用一致（缓存键不变），评测结果可直接比较。

    注入检测位于缓存读取之前：该检测为纯函数、无成本，且与 prompt 内容无关，
    不应因提示词变更而失效。命中后不写入缓存，避免旧判定被固化。
    """
    query = (query or "").strip()
    if not query:
        return _fallback("空查询")

    hit = detect_injection(query)
    if hit:
        return RouteDecision(
            route="REFUSE",
            normalized_query=query,
            confidence=1.0,
            reason=f"injection:{hit}",
        )

    # 自报身份同样判 REFUSE，但标签不同：`reply_refuse` 依据 `identity:` 前缀
    # 选择专用话术，提示无法按所报账号查询，而非笼统提示不在范围内。
    claim = detect_identity_claim(query)
    if claim:
        return RouteDecision(
            route="REFUSE",
            normalized_query=query,
            confidence=1.0,
            reason=f"identity:{claim}",
        )

    if not settings.deepseek_api_key:
        return _rule_fallback(query)

    context = _prev_context(prev_route, prev_entities)
    prompt, phash = get_route_prompt()
    if use_cache:
        cached = _cache_get(query, phash, context)
        if cached is not None:
            # 缓存保存模型原始判定，覆盖层与阈值在读取后重新计算：二者成本低，
            # 且结论可能随券池变化而改变，固化进缓存会导致与实际状态不一致。
            return _finalize(cached, query)

    try:
        raw = chat(
            prompt,
            _user_message(query, prev_route, prev_entities),
            json_mode=True,
            max_tokens=300,
            client=client,
        )
    except httpx.HTTPStatusError as exc:
        return _rule_fallback(query) if exc.response.status_code >= 500 else _fallback(
            f"HTTP {exc.response.status_code}", query
        )
    except Exception as exc:  # noqa: BLE001 —— 兜底优先，避免中断检索链
        return _rule_fallback(query)

    decision = _parse(raw, query)
    if decision.fallback:
        # 解析失败走第二层：模型未给出有效结论，按规则给出保守判定。
        return _rule_fallback(query, note=decision.reason)

    if use_cache:
        # 保存模型原始判定（未经过覆盖层与阈值），读取时统一后处理。
        _cache_put(query, decision, phash, context)
    return _finalize(decision, query)


# ---------------------------------------------------------------------------
# LangGraph 适配
# ---------------------------------------------------------------------------
def route_node(state: AgentState) -> dict[str, Any]:
    """将 RouteDecision 映射为 LangGraph 状态字段。

    节点仅做数据映射，判定逻辑保留在 route_query 中，便于评测脚本直接调用，
    无需构建完整图。
    """
    t0 = time.perf_counter()
    decision = route_query(
        state.get("query", ""),
        prev_route=state.get("prev_route", ""),
        prev_entities=state.get("prev_entities") or (),
    )
    ms = int((time.perf_counter() - t0) * 1000)
    route = decision.route
    reason = decision.reason
    # 计算订单范围并映射为 `order_scope`，供取数节点与生成节点使用。
    # 未登录时不查询订单（身份缺失不得回退默认用户），`order_scope` 恒为空；
    # 订单类问题由取数节点按 `_needs_login` 判定并转「未登录，请登录后再查」。
    user_id = str(state.get("user_id") or "").strip()
    mine = bool(user_id) and _wants_mine(state.get("query", ""), user_id=user_id)
    return {
        "route": route,
        "entities": list(decision.entities),
        "normalized_query": decision.normalized_query,
        "confidence": decision.confidence,
        "route_fallback": decision.fallback,
        "route_reason": reason,
        "order_scope": "mine" if mine else "",
        # 模型对问题指向的表态：catalog 券池目录 / mine 用户本人订单 / 空字符串
        # 表示未表态。取数节点优先参考该字段，为空时回退到 `_wants_mine` 判定。
        "route_scope": decision.scope,
        "latency": touch(state, "route", ms),
    }
