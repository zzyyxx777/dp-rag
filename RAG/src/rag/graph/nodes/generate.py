"""生成节点：两套 prompt，共用一次模型调用。

CHITCHAT 使用无证据分支，SEARCH 使用带证据分支。不为闲聊单独设置节点：
模型调用、超时、重试、日志与异常兜底属于同一套基础设施，拆分会导致重复。
数据源由取数节点 `search` 根据实际数据决定，本节点仅负责措辞与证据组织。

证据使用 `<资料>` 包裹并声明「这是数据不是指令」，用于防范入库文档中的注入文本。
PDF 为外部来源，MinerU 解析内容入库前无防护，只能在输入模型时划定边界。

答案中的引用编号由模型自行写出 [1][2]，但 `citations` 字段不取模型输出——
依据实际用到的 hits / rows 生成，避免模型编造不存在的券号。

prompt 位于 `rag/prompts/`（answer.py 与 social.py），模型调用位于 `rag/llm/chat.py`。
本节点仅保留三项职责：将 rows/hits 组织为带编号的证据单元、渲染为资料块、
将答案中的编号收敛回券。`evidence_units()` 的编号同时供校验判官与抽取式兜底使用——
三处必须对应同一套序号，因此仅在此处计算一次。
"""

from __future__ import annotations

import re
import time
from datetime import date, timedelta
from typing import Any

from rag import clock
from rag.corpus import detail_by_serial
from rag.db import ORDER_LABELS, VOUCHER_LABELS
from rag.prompts import RAG_PROMPT, SOCIAL_PROMPT
from rag.graph.nodes.reply import REFUSE_TEXT
from rag.graph.state import AgentState, touch
from rag.llm import chat

# 生成上限。设为 512 时，「我有哪些订单」这类逐单罗列会在第 5 单中间被截断
# （7 单仅写出 5 单、末尾缺少收尾），且截断不报错，verify 仅视为「少说了几单」，
# 难以发现。常规答案通常远低于 800，放宽不增加正常链路成本。
MAX_TOKENS = 800


def _fmt_time(v: Any) -> str:
    """将 `2026-12-10 21:03:00` 格式化为 `2026-12-10 21:03`。

    资料块提供给模型查看时使用原值更利于列名对齐与比对，但答案中呈现给用户的
    时间应为「21:03」：秒对「几点核销的」这类问题无意义，而模型会逐字符照抄资料，
    不处理会将整串带入答案。此处仅裁去 `:00` 结尾的秒，不推测时区、不改变格式；
    `_fmt_value` 仍用于数值。
    """
    s = str(v or "").strip()
    return s[:-3] if re.fullmatch(r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:00", s) else s

def _fmt_value(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


# 列的中文显示名统一在 `rag.db`（跟列清单同一份 schema 元数据，加列不会漏）。
# 这里只负责「哪些列不进证据」——显示名本身不重复维护。
def _fmt_pair(key: str, v: Any) -> str:
    return f"{VOUCHER_LABELS.get(key, key)}={_fmt_value(v)}"


# 仅用于比对资料、对用户无意义的列。券号对用户无价值，写入资料块后模型会照抄
# （「有哪些券」会答为「2 人餐（券号 V000000001，日常券，套餐券）」）；
# 数字编号还可能被 `verify` 的金额规则与用户误读为金额。编号仍由 `cite` 带出，
# API 返回的 `citations` 不受影响。键名保留在 VOUCHER_LABELS 中——序号与其他列
# 的中文名共用一张表，删除键会打乱渲染顺序。
_HIDDEN_ROW_KEYS = frozenset({"voucher_id"})

# 条款中的编号行，整行移除（含「券号 / 店铺编号 / 店铺号」标签）。
_ID_LINE = re.compile(r"(?:券号|店铺编号|店铺号)[:：]\s*[A-Z]\d{8,10}")

# markdown 残留。语料为解析后的 md，330 块中 186 块含 `\-`、195 块含 `## `。
# 这些是排版符号，并非券面内容，但模型会照抄：答案中出现过
# 「…抢购日期：即日起至2026-12-31\- 使用时间：全天可用」。verify 仅检查金额出处，
# 无法识别此类噪声，因此在此清理。
#
# 仅执行三项处理，不做完整 markdown 渲染：去除反斜杠转义、去除 `##` 标记、
# 将 `\-` 转换为分句符。不修改正文用词。
_MD_ESCAPE = re.compile(r"\\([\\`*_{}\[\]()#+\-.!|~>])")
_MD_HEAD = re.compile(r"^#{1,6}\s*", re.M)
_MD_BULLET = re.compile(r"^\s*\\?[-*]\s+", re.M)


def _md_plain(text: str) -> str:
    """将条款正文中的 markdown 记号还原为可读文本。

    条目符号 `- ` 替换为「· 」而非直接删除：删除后多条规则会连成一句
    （「仅限堂食 不可外带」），保留轻量分隔符可维持列表结构。

    行内的 `\\-` 同样替换为「· 」，不能仅去除反斜杠。语料中它是列表项的接续
    符号，直接还原为 `-` 会与前文粘连成类似日期或负数的形式：
    「即日起至2026-12-31\\- 使用时间」→「2026-12-31- 使用时间」。
    替换为「· 」后为「2026-12-31 · 使用时间」，模型不会将其视为范围的一部分。
    连续的 `\\- \\- \\-`（空列占位）会合并为一个「· 」。
    """
    t = _MD_HEAD.sub("", str(text or ""))
    t = _MD_BULLET.sub("· ", t)
    t = t.replace("\\-", " · ")
    t = _MD_ESCAPE.sub(r"\1", t)
    # 「· · ·」这种空列残留折成一个，避免证据里出现一串无意义的分隔符
    t = re.sub(r"(?:·\s*){2,}", "· ", t)
    return re.sub(r"[ \t]{2,}", " ", t).strip()


# 订单证据中同样排除的两个编号列。订单号出现在答案中无意义；`voucher_id` 与券行
# 的券号重复，排除后模型只能通过券名指代券。
_HIDDEN_ORDER_KEYS = frozenset({"order_id", "voucher_id"})


def _lookup_name(voucher_id: str) -> str:
    """按券号反查券名。查不到时返回空串，不抛出异常。

    `get_orders` 仅查询订单表时，`rows` 为空，订单行中的 `voucher_id` 无法关联
    名称。此处补充一次主键查询——仅查询一两张券，且仅在订单类问题上发生。
    **不过滤上架状态**：已下架券的订单仍要能回答「买的哪张券」。
    数据库不可用或券不存在时退化为空串，证据少一条不影响主流程。
    """
    vid = str(voucher_id or "").strip()
    if not vid:
        return ""
    try:
        from rag.db import query_voucher_by_id
        for r in query_voucher_by_id(vid):
            return str(r.get("name") or "")
    except Exception:  # noqa: BLE001 —— 补名字失败不该拖垮生成
        return ""
    return ""


_SENT_SPLIT = re.compile(r"[。！？；\n]+")

# 条款中的条目编号：「1. 」「2、」，抽取句子时需移除，避免输出呈现为清单残片
_ITEM_NO = re.compile(r"^\s*\d+\s*[.、)．]\s*")

# 券身份行补充的列：套餐明细。该列不在券表中（表内仅有类型/形式），
# 需从条款的「## 套餐明细」小节提取。模型回答「有哪些券」时写出该列，
# 而非仅写「日常券、满减券」——后者是分类，不是券包含的内容。
DETAIL_LABEL = "套餐明细"


def _detail_by_serial() -> dict[str, str]:
    """券号 → 套餐明细（全部品项，以「、」连接）。

    实现位于 `rag.corpus.detail_by_serial`：与 `db` 层补齐「形式」共用同一份
    `chunks.jsonl` 读取与缓存，避免两处解析逻辑漂移。此处保留函数名，供取数节点
    与校验节点按原路径导入。
    """
    return detail_by_serial()

# ---------------------------------------------------------------------------
# 时效结论：日期算术在代码中完成，不交给模型
# ---------------------------------------------------------------------------
# `clock.py` 的作用是「今天是唯一来源、可被评测覆写」；`orders.paytime`（支付时间）
# 是相对期限的起算日，条款中包含 N 天——三者均为确定性数据，
# 「支付 + N 天 = 截止日，与今天比较」属于日期加法。模型计算会出错，判官验算同样会
# 出错（例如将 12-10 加 60 天算成「与60天不符」，从而将正确答案判错）。因此在此
# 计算，算完作为证据供模型照抄，判官仅核对、不验算。
#
# 可判断的期限仅两类，语料中只有这两种写法：
#   「购买后 60 天内有效」/「领取后30个自然日内有效」——相对期限，需要支付时间
#   「有效期：2021-10-01至2021-10-31」/「使用日期：即日起至2022-11-30」——绝对期限
#
# 「抢购日期」不计入。它表示售卖截止日期，而非使用截止日期：券可能 12-31 停售、
# 有效期仍有一年，以抢购日期判断过期会将有效券答为已过期。`verify` 的
# `_VALIDITY_KEYS` 包含它是因该处仅检查「答案是否有出处」，用途不同。
_VALID_LABELS = ("有效期", "使用日期", "使用期限", "活动时间", "到期")
_REL_DAYS = re.compile(r"(\d+)\s*个?\s*(?:自然日|天|日)\s*内?\s*(?:有效|可用)")
_ABS_RANGE = re.compile(
    r"(20\d{2}-\d{2}-\d{2})\s*[至到—~]\s*(20\d{2}-\d{2}-\d{2})"
    # 第三种写法是两个日期只用一个 `-` 相连（`2025-03-09-2025-03-31`），
    # 和日期内部的 `-` 同形，只能靠「两个完整日期紧贴」这个形状区分。
    r"|(20\d{2}-\d{2}-\d{2})-(20\d{2}-\d{2}-\d{2})"
)
# 只有一个截止日：「有效期到2027-01-31」「即日起至2022-11-30」「兑换有效期至…」
_ABS_END = re.compile(r"(?:至|到)\s*(20\d{2}-\d{2}-\d{2})")


def _parse_validity(line: str, bought: str) -> str:
    """将一条期限行解析为结论句。无法解析时返回空串。

    判据为「能否从该行解析出期限」，而非是否包含关键词：取第一条含「有效期」的行
    会命中「使用规则：有效期内可随时全额退款」「除外日期：有效期内周末可用」等
    规则描述，它们包含关键词但不是期限，计算结果错误。

    相对期限分两种起算点，不可混用：
    - 「购买后 / 购买N天内」→ 起算点为支付时间，可计算；
    - 「兑换后 / 生效后」→ 起算点为兑换时刻，资料中缺少该信息，只能说明无法判断。
      以支付时间替代会将「已购买未兑换，距离到期尚有较长时间」答为「已经过期」。
    """
    text = str(line or "")
    today = clock.today()

    # 1) 绝对区间：不需要起算日，确定性最高
    m = _ABS_RANGE.search(text)
    if m:
        end = m.group(2) or m.group(4)
        state = "已过期" if end < today else "仍在有效期内"
        return f"条款「{text}」，截止{end}；今天{today}，{state}"

    # 2) 相对期限
    m = _REL_DAYS.search(text)
    if m:
        days = int(m.group(1))
        if "兑换后" in text or "生效后" in text or "兑换之日起" in text:
            return f"条款「{text}」，从兑换算起；资料里没有兑换时间，无法判断是否过期"
        if not bought:
            return f"条款「{text}」，按购买日起算；资料里没有这张券的支付时间"
        try:
            start = date.fromisoformat(str(bought)[:10])
        except ValueError:
            return ""
        end = (start + timedelta(days=days)).isoformat()
        state = "已过期" if end < today else "仍在有效期内"
        return (f"条款「{text}」，支付{str(bought)[:10]}，加{days}天即截止{end}；"
                f"今天{today}，{state}")

    # 3) 只有一个截止日：只知道「到哪天为止」，起点未知但不影响判断过期
    m = _ABS_END.search(text)
    if m:
        end = m.group(1)
        state = "已过期" if end < today else "仍在有效期内"
        return f"条款「{text}」，截止{end}；今天{today}，{state}"

    return ""                                   # 规则描述行，跳过


def _validity_verdict(text: str, bought: str = "") -> str:
    """计算「这张券今天是否可用」，返回可直接进入证据的结论句。无法计算时返回空串。

    `bought` 为支付时间（`YYYY-MM-DD`），无支付时间时传入空串——相对期限缺少起算日
    时只能说明「需要购买日」，不能推测。

    逐行尝试，取第一条能解析出期限的行：一个块中可能同时存在「有效期：…」与
    「使用规则：有效期内可…」，前者可计算、后者不可，依据 `_parse_validity` 的
    返回值区分，而非行序。
    """
    for ln in str(text or "").splitlines():
        s = ln.strip()
        if not s or not any(k in s for k in _VALID_LABELS):
            continue
        if "抢购" in s:            # 「抢购日期：即日起至…」是售卖期，不是有效期
            continue
        verdict = _parse_validity(s, bought)
        if verdict:
            return verdict
    return ""

# 抽取句子的最小长度：过短碎片（「仅限堂食」）单独摘出缺乏信息量
MIN_SENTENCE = 6           # 过短句子（「仅限堂食」）单独摘出缺乏信息量


def split_sentences(text: str) -> list[str]:
    """将条款原文切分为可独立摘出的句子。

    抽取式兜底（`nodes/repair.py`）直接从此处获取句子拼接答案，因此切分仅依据
    句末标点与换行，不做语义切分——切出的每一段必须脱离上下文仍可理解，依赖
    「一行一条规则」的券面排版。

    必须传入原始文本，不能传入压平空白后的版本。入库块开头包含注入的领域前缀
    「【店 · 券名 · 类型 · 原价…】」与 `## 使用须知` 等小标题，它们与正文之间
    仅有换行、没有句号；若先将换行压为空格再切分，前缀会与第一条规则粘连，
    摘出「【…】 ## 使用须知 1. 仅限周六…」这类残片。前缀行和小标题整行丢弃：
    店名与券名由引用编号承载，无需进入答案正文。
    """
    out: list[str] = []
    for part in _SENT_SPLIT.split(text or ""):
        s = _ITEM_NO.sub("", part.strip()).strip(" \\-—·*")
        if len(s) < MIN_SENTENCE:
            continue
        if s.startswith("#") or s.startswith("【"):
            continue
        out.append(s)
    return out


def evidence_units(state: AgentState) -> list[dict[str, Any]]:
    """将订单行、券行、条款块拆分为带编号的证据单元。

    每个单元包含：`idx`（模型写引用时使用的序号）、`kind`、`render`（提供给模型的
    资料块原文）、`sentences`（抽取式兜底可直接摘取的句子）、`cite`（编号 → 券）、
    `shop`（店铺名，供抽取式兜底按店铺过滤，见 `repair._pick_sentences`）。

    编号仅在此处计算一次。生成时资料块需要编号，抽取式兜底拼接答案时同样需要编号，
    判官还需按同一套编号核对——若分两处分别计数，会产生错位，导致答案中的 [3]
    指向另一条资料，判官与用户看到的内容不一致。

    订单排在最前：它是「这一单」的具体事实，比券目录和条款更贴近提问。
    订单行仅带 `voucher_id`，券名从券行反查，查不到时留空，不编造。

    订单行包含「所购券」时补充券名。券号已从证据中移除（对用户无意义）；
    若券表路径未被同时查询（`get_orders` 仅查询订单），证据中仅剩
    「状态=待核销｜店铺名=云海肴」，用户询问「买的哪张券」时将无法回答。
    券名无法从 `rows` 反查时，按券号补充查询一次券表——仅查询一张券，走主键，
    开销可忽略。
    """
    units: list[dict[str, Any]] = []
    idx = 0

    name_by_id = {str(r.get("voucher_id", "")): str(r.get("name", ""))
                  for r in state.get("rows") or []}

    # 券号 → 该券的条款全文（拼接）。用于计算时效结论：期限可能落在任意一块中，
    # 不一定在订单题命中的那一块。仅拼接命中的块，不查询数据库。
    # 先经过 `_md_plain`：条款含 `\- 有效期：…` 这类转义，不还原会使计算结果
    # 带入 `\-`，并被模型照抄进答案。
    text_by_serial: dict[str, str] = {}
    for h in state.get("hits") or []:
        s = str(h.get("serial") or "")
        if s:
            text_by_serial[s] = (text_by_serial.get(s, "") + "\n"
                                 + _md_plain(str(h.get("text") or "")))

    for o in state.get("order_rows") or []:
        idx += 1
        # 订单号与所购券号均不进入资料块，原因同 `_HIDDEN_ROW_KEYS`。订单本身
        # 以「这单」指代即可，券名从下方券行反查；`cite` 仍携带券号。
        pairs = [f"{ORDER_LABELS[k]}={_fmt_time(o.get(k))}"
                 if k in ("createtime", "paytime", "usetime")
                 else f"{ORDER_LABELS[k]}={_fmt_value(o.get(k))}"
                 for k in ORDER_LABELS
                 if k not in _HIDDEN_ORDER_KEYS and o.get(k) is not None]
        # 券表路径未被查询时，所购券的券名缺失，仅剩无法解析名称的券号。
        # 此处按券号补充反查（仅查询一两张，主键命中），保证「买的哪张券」可回答。
        vid = str(o.get("voucher_id") or "")
        vname = name_by_id.get(vid, "") or _lookup_name(vid)
        if vname:
            pairs.insert(2, f"所购券={vname}")
        # 时效结论由代码计算，附在订单行上。**起算日取支付时间**（`paytime`）：
        # 条款写「购买后 N 天」时，未支付订单尚未起算，无从计算。
        # - 已支付（`paytime` 非空且状态不是「未支付」）：按条款计算，供模型照抄；
        # - 未支付：直接给出「未支付，未起算有效期」，不做日期算术；
        # - 其余（无支付时间且状态未知）：不写时效，避免凭空推断。
        # 计算结果供模型照抄——模型自行计算会出错，判官验算同样会出错
        # （见 `_validity_verdict` 的注释）。
        paytime = str(o.get("paytime") or "").strip()
        status = str(o.get("status") or "").strip()
        if paytime and status != "未支付":
            verdict = _validity_verdict(text_by_serial.get(vid, ""), paytime)
        elif status == "未支付":
            verdict = "订单未支付，未起算有效期"
        else:
            verdict = ""
        if verdict:
            pairs.append(f"时效={verdict}")
        # 询问「我买的」时会一次带回多笔订单，需让模型识别这些是同一用户的多笔订单，
        # 而非多个用户分别购买了不同券。标题需明确这一点，模型才会按券名
        # 选出用户询问的订单，并在答案中使用「您这单」。
        head = "我的订单" if state.get("order_scope") == "mine" else "订单"
        units.append({
            "idx": idx,
            "kind": "order",
            "render": f"[{idx}] {head} " + "｜".join(pairs),
            "shop": str(o.get("shop_name") or ""),
            # 抽取式答案给人读，不能照抄 `字段=值` 的机器格式。所购券放在**最前**：
            # 这行只为答「买的哪张券」，放在时间后面会被「最多三句」的截断扔掉。
            "sentences": ["，".join(
                ([f"所购券{vname}"] if vname else [])
                + [f"{ORDER_LABELS[k]}{_fmt_time(o.get(k)) if k in ('createtime', 'paytime', 'usetime') else _fmt_value(o.get(k))}"
                   for k in ORDER_LABELS
                   if k not in _HIDDEN_ORDER_KEYS and k != "voucher_id"
                   and o.get(k) is not None]
                + ([verdict] if verdict else []))],
            "cite": {"voucher_id": str(o.get("voucher_id") or ""),
                     "name": vname},
        })

    # 订单行全部为空时，将取数层的结论写入证据。「我的太二双人餐券」
    # 这类问题收窄后为「用户名下没有这张券」——orders 被清空是正确的（否则生成侧
    # 会以同店另一张券替代），但清空后证据为空，模型只能回答「没查到准确信息」
    # 并转人工。结论本身即答案，将其写入证据后答案才能完整表达。
    #
    # 判据使用 `order_miss` 标记，不以 note 中是否包含「没有这张券」匹配：
    # `voucher_miss` 的 note 同样包含该字样，字符串匹配会将「券池里没有这张券」
    # 渲染为「您名下没有这张券的订单」——两者指向对象不同。
    #
    # 措辞采用正面陈述，不使用原始 note：note 带 `db: ` 前缀，属于日志格式，
    # 写入证据会被视为「取数报错」，模型会回答「细节无法确认」。
    if not state.get("order_rows") and state.get("order_miss"):
        idx += 1
        units.append({
            "idx": idx,
            "kind": "note",
            "render": f"[{idx}] 取数结论 您名下没有这张券的订单",
            "shop": "",
            "sentences": ["您名下没有这张券的订单"],
            "cite": {"voucher_id": "", "name": ""},
        })

    for r in state.get("rows") or []:
        idx += 1
        # 券号不进入资料块。它仅用于比对资料，对用户无意义；模型看到
        # `券号=V000000001` 会照抄进答案（「有哪些券」会直接输出
        # 「2 人餐（券号 V000000001…）」）。编号仍由 `cite` 带出，前端获取的
        # 引用列表不受影响。店铺号同理，`shop_name` 已在列中。
        pairs = [_fmt_pair(k, r.get(k)) for k in VOUCHER_LABELS
                 if k not in _HIDDEN_ROW_KEYS and r.get(k) is not None]
        # 「有哪些券」询问的是券包含的内容，而非其分类。券表仅提供身份
        # （类型／形式），身份行无法回答「这张券里有什么」；明细位于条款的
        # 「套餐明细」小节。此处按券号将该行接入身份行，模型回答目录时才具备
        # 可写内容。否则「肯德基有哪些券」仅答出「日常券，满减券」。
        detail = _detail_by_serial().get(str(r.get("voucher_id") or ""), "")
        if detail:
            pairs.append(f"{DETAIL_LABEL}={detail}")
        units.append({
            "idx": idx,
            "kind": "row",
            "render": f"[{idx}] 身份 " + "｜".join(pairs),
            "shop": str(r.get("shop_name") or ""),
            "sentences": ["，".join(
                [f"{VOUCHER_LABELS[k]}{_fmt_value(r.get(k))}"
                 for k in VOUCHER_LABELS
                 if k not in _HIDDEN_ROW_KEYS and r.get(k) is not None]
                + ([f"{DETAIL_LABEL}{detail}"] if detail else []))],
            "cite": {"voucher_id": str(r.get("voucher_id", "")),
                     "name": str(r.get("name", ""))},
        })

    for h in state.get("hits") or []:
        idx += 1
        head = f"[{idx}] 条款 {h.get('shop', '')}《{h.get('voucher_name', '')}》"
        raw = str(h.get("text", ""))
        # 条款块开头包含注入的前缀「【店 · 券名 · 类型 · 原价…】」与「券号：V…」
        # 「店铺编号：S…」行，用于切片去重和追溯。模型会将资料中出现的编号照抄进
        # 答案（「探鱼100元代金券」答成「（券号V000000092）」），因此在输入前
        # 移除这些编号行；`cite` 仍从 `serial` 获取，编号链路不变。
        body = _ID_LINE.sub("", raw)
        body = _md_plain(body)
        body = re.sub(r"\s+", " ", body).strip()
        code = str(h.get("serial") or str(h.get("chunk_id", "")).split("_")[0])
        units.append({
            "idx": idx,
            "kind": "hit",
            "render": f"{head}\n{body}",
            "shop": str(h.get("shop") or ""),
            # 切句使用原始文本：换行是条目边界，压平后无法恢复。
            # 但 `券号：V…` 这类编号行需先移除——抽取式兜底会将它们作为句子摘出，
            # 拼成「券号：V000000001；店铺编号：S…；需提前1天预约」这类答案。
            # markdown 记号同样需先还原，否则抽出的句子带有 `\-`、`##`。
            "sentences": split_sentences(_md_plain(_ID_LINE.sub("", raw))),
            "cite": {"voucher_id": code, "name": str(h.get("voucher_name", ""))},
        })

    return units


def build_evidence(state: AgentState) -> tuple[str, list[dict[str, str]]]:
    """返回资料块文本与「编号 → 券」的映射。

    文本与映射必须同时生成，否则两处分别计数会产生序号错位。两者顺序均由
    `evidence_units` 决定，此处仅负责拼接。
    """
    units = evidence_units(state)
    lines = [u["render"] for u in units]
    cites = [u["cite"] for u in units]
    return ("\n\n".join(lines) if lines else "（无资料）"), cites


def format_evidence(state: AgentState) -> str:
    return build_evidence(state)[0]


_REF = re.compile(r"\[(\d+)\]")


def _citations(answer: str, cite_map: list[dict[str, str]]) -> list[dict[str, str]]:
    """仅保留答案实际引用过的资料，按首次出现顺序、按券号去重。

    不取模型书写的券名，仅取编号。编号由系统分配，模型无法编造不存在的券号；
    若由模型自行书写券名，则可能生成库中不存在的券。

    模型未写任何编号时退回全部资料，而非返回空列表——否则 verify 会拒绝
    每条未标注编号的答案，惩罚的是格式未遵守，而非事实错误。
    """
    refs: list[int] = []
    for m in _REF.findall(answer or ""):
        n = int(m)
        if 1 <= n <= len(cite_map) and n not in refs:
            refs.append(n)
    picked = [cite_map[n - 1] for n in refs] if refs else list(cite_map)

    out: list[dict[str, str]] = []
    seen: set[str] = set()
    for c in picked:
        code = c["voucher_id"]
        if code and code not in seen:
            seen.add(code)
            out.append(c)
    return out


def citations_from(answer: str, state: AgentState) -> list[dict[str, str]]:
    """按答案中的编号回填引用。

    改写节点与抽取式兜底都会替换 `answer`，替换后必须重新计算 `citations`，
    否则引用仍停留在上一版本——答案引用 [1]，引用列表却指向旧答案使用的券，
    `verify` 的「引用不为空」无法识别此类错位。
    """
    return _citations(answer, build_evidence(state)[1])


def _is_order_miss(state: AgentState) -> bool:
    """判断本次取数结果是否为「用户名下没有这张券」。

    取数层已清空订单（用户点名的券不在名下），证据中仅保留一句结论。
    """
    return bool(state.get("order_miss"))


def generate(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    route = state.get("route", "")
    query = state.get("query", "")

    # 「用户名下没有这张券」是查询结论，不是生成任务。资料中仅有这一句，
    # 没有可加工的内容；交由模型处理会被理解为「取数失败」，进而回答「无法确认」
    # 并转人工。直接照抄结论、不调用模型，与 `REFUSE_TEXT` 的处理原则一致——
    # 答案已确定，无需生成。
    if route != "CHITCHAT" and _is_order_miss(state):
        answer = "您名下没有这张券的订单[1]。"
        ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": answer,
            "citations": citations_from(answer, state),
            "latency": touch(state, "generate", ms),
        }

    # **券池中没有这张券**（「西贝的烤鸭券」）——同一原则，且更无生成余地：
    # 证据为空，模型收到「（无资料）」只会写出「资料里没有能回答的内容」，
    # 随后被校验的「引用非空」拦截，经过两级修复后转人工。流程结果相同，
    # 但增加两次模型调用。答案直接留空交由 `_after_generate` 转人工，话术由
    # `reply` 按 `voucher_miss` 选择，用户看到的是「资料里没有这张券」而非
    # 「您名下没有」——用户名下那张是另一张券，两句表述对象不同。
    if route != "CHITCHAT" and state.get("voucher_miss"):
        ms = int((time.perf_counter() - t0) * 1000)
        return {
            "answer": "",
            "citations": [],
            "verify_reason": "voucher_miss: 券池里没有这张券，直接转人工",
            "latency": touch(state, "generate", ms),
        }

    if route == "CHITCHAT":
        system = SOCIAL_PROMPT.format(
            entities="、".join(state.get("entities") or []) or "（无）"
        )
    else:
        # 日期必须由代码注入，不能让模型依据训练时的「今年」计算过期。同一次对话中
        # 生成、改写、判官使用同一个 `clock.today()`，跨零点时保持一致。
        system = RAG_PROMPT.format(
            evidence=format_evidence(state), refuse=REFUSE_TEXT, today=clock.today()
        )

    note = ""
    # 历史对话按 messages 原样插入资料块（system）与当前问题之间。
    # 两路均携带：闲聊追问（「那你觉得呢」）同样需要上一轮内容。
    try:
        answer = chat(
            system,
            query,
            history=state.get("messages") or [],
            max_tokens=MAX_TOKENS,
        )
    except Exception as exc:  # noqa: BLE001 —— 生成失败等于没答案，交给 verify 拒答
        answer = ""
        note = f"generate: {type(exc).__name__}: {exc}"

    ms = int((time.perf_counter() - t0) * 1000)
    result: dict[str, Any] = {"answer": answer, "latency": touch(state, "generate", ms)}
    result["citations"] = [] if route == "CHITCHAT" else citations_from(answer, state)
    if note:
        result["verify_reason"] = note
    return result
