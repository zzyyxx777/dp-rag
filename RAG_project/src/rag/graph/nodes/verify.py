"""校验节点：先执行规则校验，规则通过后调用模型判官；未通过交由 `repair` 阶梯处理。

## 校验内容

规则共六条，均为可复现的硬性错误，不产生模型调用成本：

1. 答案不为空——生成失败、被截断、模型返回空串均在此拦截。
2. 引用不为空——取数路径已生成答案但无可引用数据，表明答案缺乏依据。
3. 金额有出处——答案中的每个金额均需能在资料或用户问句中找到同一数字。
4. 时效结论有依据——答案给出「已过期 / 还能用」时，必须同时引用条款中的
   有效期原文或其中日期。用户会询问「这券还能不能用」，此类二元结论错误会
   直接造成用户损失，且字面上没有可查数字，只能依据「是否带出条款原文」判断。
5. 不写编号——答案中不能出现券号、店铺号、订单号（V/S/A + 9 位）。用户需要的
   是内容，编号用于系统比对资料；仅在用户直接询问编号（「券号多少」）时允许。
6. 不许反问——答案中出现问号，或要求用户补充「是哪张券 / 哪家店」，均属于将
   问题退回用户。追问机制已取消，此类答案在规则层直接判定不通过。

规则通过后才调用模型判官（`deepseek-flash`，json_mode，temperature 0）。两层
校验并非冗余：规则只能检查「数字是否在资料中」，无法识别「数字正确但结论错误」——
资料写「满 100 减 20」，答案写「满 100 减 20，折后 80」，20 有出处，80 为计算值，
规则放行，判官应拦截。反之，判官也无法识别「答案为空」，其读取的仅是空文本。

第 3 条仅检查具有量纲语义的数字，不检查所有数字：模型写「第 1 张」「三点后」
这类序数与泛指属于正常表达，全部检查会产生大量误拒；金额是最容易编造、也最能
反映幻觉的字段，检查收益最高。

仅匹配「N元」不充分。券面标准写法为「满68减25」，数字后不带「元」；仅匹配
`\\d+元` 会漏过「满100减50」这类编造金额。因此按语义词抽取：满X、减Y、原价、
券后、实付、¥X、X元。

用户原话中的数字同样视为有出处。仅从 `rows` / `hits` 收集时，「105 块在小龙坎
能用哪张券」这类问题中，答案复述「105 元可以用这几张」会被判定为编造金额。
105 是用户提供的条件，不是幻觉。因此将 `query` 与 `normalized_query` 中的数字
一并加入已知集合——`normalized_query` 也需读取，因为路由会将「一百零五」转为
「105」，而答案使用阿拉伯数字。

放宽的边界：用户询问「满 200 减 80 的券」而库中不存在该券时，模型顺着问句复述
「满 200 减 80」会放行。这属于复述用户前提，而非编造事实；前提错误应由生成层
纠正，`verify` 无法处理。资料中没有且用户未提及的金额仍会被拦截。

## 校验不通过的处理：三段阶梯

```
判不过 → rewrite_answer（带批评重写一次）→ 再判
       → 仍不过 → extract_answer（摘原句拼答案）→ 再判
       → 仍然不过 → reply_refuse（转人工）
```

阶梯位置记录在 `verify_attempt`：0 为首次生成，1 为重写后，2 为抽取后。达到
`MAX_ATTEMPT` 后仅剩转人工——必须设置该上限，否则 `verify ↔ repair` 将形成
死循环，连续两次判定不通过会阻塞查询并持续消耗调用。

每跳结论记录在 `verify_trace`（stage / pass / reason / ms），用于排查「该问题
为何转人工」，无需查阅日志。

## 判官偏差的处理

判官与生成器使用同一模型，评分偏松——这是设计的已知代价，换取的是拦截规则
无法识别的语义漂移。因此判官仅输出「通过 / 不通过 + 一句批评」，不修改答案：
批评交由 `rewrite_answer` 处理；若判官同时改写，会将「判定」与「改写」混合为
同一输出，改写后的答案是否需要再次校验无法界定。

判官自身异常（超时、JSON 不合法）时按规则结论放行，并将原因写入 trace：
判定服务不可用不应导致所有查询转人工，漏判仍有规则层兜底。

`verified` 的口径为「规则未发现错误且判官认可」。`eval/run_eval.py --task answer`
的通过率基线需重新运行，不应与旧数字直接对比。
"""

from __future__ import annotations

import re
import time
from typing import Any

from rag import clock
from rag.graph.nodes.generate import format_evidence
from rag.graph.nodes.reply import MAX_HEAD_CHARS, REFUSE_TEXT, SERVICE_LINE
from rag.graph.state import AgentState, touch
from rag.llm import as_bool, chat, load_object
from rag.prompts import JUDGE_PROMPT, JUDGE_USER

# 阶梯上限：0 首次生成、1 重写后、2 抽取后。达到 2 仍未通过则转人工。
# `build.py` 的条件边同样读取该常量，两处共用，仅需修改此处。
MAX_ATTEMPT = 2

STAGES = ("generate", "rewrite", "extract")

JUDGE_MAX_TOKENS = 200

_ANY_NUM = re.compile(r"\d+(?:\.\d+)?")

# 引用编号。转人工话术中不应出现——出现表明模型除「说明情况」外还给出了结论。
_CITE = re.compile(r"\[\d+\]")

# 订单号：Java 侧 `RedisIdWorker` 生成的 15~20 位纯数字。用户不关心该编号，答案中
# 出现即为噪声，且其中的数字会被当作金额、被复述为「满 000000001 减」。询问编号
# 本身的情况除外，此时编号为有用信息。判据放在规则层而非仅依赖 prompt：prompt 是
# 软约束，该规则为可逐字对照的硬约束。
#
# **券号与店铺号不再纳入本规则**：两者已改为 Java 侧主键（`tb_voucher.id` /
# `tb_shop.id`），是 1~4 位整数，与金额、人数在字面上无法区分，按编号拦截会误杀
# 正常答案。券号本就隐藏于证据之外（`generate._HIDDEN_ROW_KEYS`），模型无从照抄；
# 是否复述用户自己给出的编号由提示词约束。
_ID_CLAIM = re.compile(r"\b(\d{15,20})\b")

# 用户明确询问编号的问法。命中即放行，其他问法均要求答案不带编号。
_ID_ASK = re.compile(r"券号|店铺号|订单号|编号|单号")

# 纯话术必须属于「说明情况 + 请人工」。采用白名单而非黑名单：漏判
# （应跳过而未跳过）仅增加一次判官调用；误判（应校验而跳过）会将错误答案
# 直接返回用户。
_REFUSE_WORDS = re.compile(
    r"人工|客服|确认|核实|核对|范围|资料|情况|答复|回复|查不到|没有"
)

# 向用户索取信息不属于「说明情况」，不能免判。
#
# 典型漏判：模型将反问写为陈述句——
# 「您问的是哪张券的退款规则，资料里没有指定具体券，我这边无法给出准确答复」
# 无问号（`_QUESTION` 不触发）、头 37 字、无数字无引用、含「资料/答复/没有」
# （命中 `_REFUSE_WORDS`），被判为纯话术并跳过判官。但证据中包含用户名下
# 7 单的退款条款，该答案未提供任何事实。同一问题「券可以退款吗」3 次运行仅 1 次正确。
#
# 判官能够识别该答案，批评为「资料有多张券的退款条款，应逐条说明，不能反问用户
# 是哪张券」——因此修复方式是放开免判通道，而非增加新判据。
#
# 判据仅识别明确的索取动作，不识别「资料里有多张券」这类客观陈述：后者是兜底
# 话术的正常组成（「资料里没有能回答这个问题的内容」同样如此）。10 条合法模板
# 误伤 0 条，真实日志 5 条免判样本仅新增 1 条送判。
_REBUFF = re.compile(
    r"哪张券|哪一张券|哪一种券|哪种券|哪家店|哪一家"
    r"|说明券名|指明|指定具体|请提供|烦请提供"
)

# 反问：答案中出现问号，表明其在向用户索取信息，而非答复。
#
# 这是「追问机制已取消」的硬性兜底。「券可以退款吗」曾答为
# 「您问的是哪张券？资料里有多张券的退款条款…」——未提供任何事实，却因
# 未写引用编号、判官认为「在澄清」而整条放行；改写为「…麻烦您说明券名，
# 我再按对应条款答复。」后问号移至句中，仅检查句尾仍会漏判。
#
# 客服答案应为陈述句：条款、状态、兜底话术中均无问号。因此判据为
# 「整条答案不得出现问号」，不判断问句内容。prompt 第 15 条已禁止反问，
# 但 prompt 是软约束，该形状可逐字对照。
_QUESTION = re.compile(r"[？?]")

# 金额出现的几种写法。「满/减」必须紧跟数字，避免「满足」「减少」这类词误命中。
_AMOUNT_PATTERNS = (
    re.compile(r"(\d+(?:\.\d+)?)\s*元"),
    re.compile(r"满\s*(\d+(?:\.\d+)?)"),
    re.compile(r"减\s*(\d+(?:\.\d+)?)"),
    re.compile(r"原价\s*(\d+(?:\.\d+)?)"),
    re.compile(r"券后\s*(\d+(?:\.\d+)?)"),
    re.compile(r"实付\s*(\d+(?:\.\d+)?)"),
    re.compile(r"省\s*(\d+(?:\.\d+)?)"),
    re.compile(r"[¥￥]\s*(\d+(?:\.\d+)?)"),
)


def _amounts(text: str) -> list[str]:
    found: list[str] = []
    for pat in _AMOUNT_PATTERNS:
        found.extend(pat.findall(text))
    return found


# 时效结论：用户询问「还能不能用」，答案回答「已过期 / 还能用」这类二元判断。
# 该类编造比金额更危险：金额错误可通过「数字在资料中找不到」识别，
# 「已过期」字面上没有可查内容，金额规则与判官均可能放行。
# 因此单独设置规则：给出时效结论时，必须同时写出条款中的有效期原文（或其中日期），
# 以便回溯条款。
_TIME_CLAIM = re.compile(
    r"已过期|已经过期|已过有效期|有效期已过|未过期|还没过期|仍在有效期"
    r"|仍可使用|仍能使用|还能用|已失效"
)

_DATE = re.compile(r"(20\d{2})\s*[年./-]\s*(\d{1,2})\s*[月./-]\s*(\d{1,2})")

# 有效期原文可能位于这些行。除「有效期」外还需包含「使用日期/使用时间/活动时间」，
# 语料中约半数截止日期写在这些行（「使用日期：即日起至2022-11-30」）。
_VALIDITY_KEYS = ("有效期", "使用日期", "使用时间", "活动时间", "抢购日期", "截止", "到期")


def _canon_dates(text: str) -> set[str]:
    """将 2026.3.31 / 2026年3月31日 / 2026-03-31 归一为同一写法后再比较。"""
    return {f"{y}-{int(m):02d}-{int(d):02d}" for y, m, d in _DATE.findall(text or "")}


def _validity_lines(state: AgentState) -> list[str]:
    """用于核对「时效结论」的原文行。

    两个来源，缺一不可：
    1. **条款块**（`hits`）中命中有效期关键词的行——答案照抄条款时的出处；
    2. **订单行上由代码计算的 `时效=` 结论**（`generate.evidence_units` 产出）。
       该项包含条款原文、下单日、截止日与今天，是 `clock.py` 日期算术的结果。
       若不纳入该来源，正确答案会被此规则误杀：模型照抄「截止 2027-02-08，
       仍在有效期内」，而 2027-02-08 不在任何条款块中（属于计算结果），
       规则层会判定「未引用有效期原文」。
    """
    lines: list[str] = []
    for h in state.get("hits") or []:
        for ln in str(h.get("text") or "").splitlines():
            if any(k in ln for k in _VALIDITY_KEYS):
                lines.append(ln.strip())
    # 订单行里的时效结论。只扫订单单元，不重复扫条款块。
    from rag.graph.nodes.generate import evidence_units
    for u in evidence_units(state):
        if u.get("kind") != "order":
            continue
        for ln in str(u.get("render") or "").split("｜"):
            if "时效=" in ln:
                lines.append(ln.strip())
    return lines


def _quote_in_validity(answer: str, lines: list[str]) -> bool:
    """判断答案中是否存在 ≥8 字的连续片段出现在有效期原文中。

    使用 8 字而非更短：券面句子中「有效期：2026」「至2026-03」等片段过短，
    6 字以内易与「已过期」这类通用话术偶然重合，产生误通过。
    """
    if not lines:
        return False
    windows = {answer[i:i + 8] for i in range(max(1, len(answer) - 7))}
    return any(w in ln for w in windows for ln in lines)


def _norm(num: str) -> str:
    """将 12 与 12.0 视为同一个数；字符串比较会产生遗漏，需归一化。"""
    try:
        f = float(num)
    except ValueError:
        return num
    return str(int(f)) if f.is_integer() else str(f)


def _evidence_numbers(state: AgentState) -> set[str]:
    nums: set[str] = set()
    for r in state.get("rows") or []:
        for v in r.values():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                nums.add(_norm(str(v)))
            elif isinstance(v, str):
                nums.update(_norm(m) for m in _ANY_NUM.findall(v))
    for h in state.get("hits") or []:
        nums.update(_norm(m) for m in _ANY_NUM.findall(str(h.get("text", ""))))
    return nums


def _query_numbers(state: AgentState) -> set[str]:
    """用户问句中出现的数字。答案复述这些数字不属于编造。

    `normalized_query` 必须一并读取：路由会将「一百零五」转为「105」，答案使用
    阿拉伯数字，仅读取 `query` 会无法对应。
    """
    text = " ".join(str(state.get(k) or "") for k in ("query", "normalized_query"))
    return {_norm(m) for m in _ANY_NUM.findall(text)}


def _is_refusal(answer: str) -> bool:
    """判断答案是否为「一句情况说明 + 固定电话行」。

    话术前半句由 `reply_refuse` 按情况生成，整条比对 `REFUSE_TEXT` 已不适用，
    转为检查三个特征：以电话行结尾、不含引用编号、电话行前的内容不超过
    `MAX_HEAD_CHARS`。

    三个条件缺一不可。仅判断「以电话行结尾」会放行「满 200 减 80 可以用，另外
    您可以联系人工客服咨询，电话…」——前半句为编造内容，必须交由判官。引用编号、
    阿拉伯数字与长度用于区分此类答案与纯话术：情况说明中不应包含金额、门槛、
    时段，出现数字表明其越界提供了事实。

    另增加一条排除：向用户索取信息的答案不属于纯话术（`_REBUFF`）。「您问的是
    哪张券的退款规则」改为陈述句式即可同时绕过 `_QUESTION` 与白名单，而这是
    取消追问机制后最不应放行的答案类型。

    句末标点在比对前去除：模型常在末尾多写一个句号。
    """
    a = (answer or "").strip().rstrip("。.!！")
    if not a.endswith(SERVICE_LINE):
        return False
    if _CITE.search(a):
        return False
    head = a[: -len(SERVICE_LINE)].strip(" ，,、；;。.")
    if len(head) > MAX_HEAD_CHARS or _ANY_NUM.search(head):
        return False
    if _REBUFF.search(head):
        # 将问题退回用户：无结论，判官应查看。放开该条后可恢复「逐条列出用户
        # 名下各券规则」的回答。
        return False
    return bool(_REFUSE_WORDS.search(head))


def _known_ids(state: AgentState) -> set[str]:
    """资料中真实出现过的订单号。仅拦截这些——用户自行输入的数字串不计入。"""
    ids: set[str] = set()
    for coll in (state.get("rows"), state.get("order_rows")):
        for row in coll or []:
            for v in row.values():
                if isinstance(v, str):
                    ids.update(_ID_CLAIM.findall(v))
    for h in state.get("hits") or []:
        ids.update(_ID_CLAIM.findall(str(h.get("text") or "")))
        serial = str(h.get("serial") or "")
        # 券号（`serial`）已是小整数，不再是编号形态；仅当它本身是订单号形状时纳入。
        if serial and _ID_CLAIM.fullmatch(serial):
            ids.add(serial)
    return ids


def _known_names(state: AgentState) -> str:
    """资料中出现过的券名，拼接为一段文本。

    券名中的数字需视为有出处。语料中许多券名自带金额（「双人套餐158元」
    「80团100元代金券」），订单类问题仅查询订单表时，`rows`/`hits` 均为空，
    模型依据 `所购券=双人套餐158元` 回答「您买的是双人套餐158元」会被金额规则
    判定为编造 158——实际上是在照抄证据中的券名。因此将券名并入已知数字集合。

    证据来自 `rows`/`order_rows`/`hits`，不仅是 rows。券名不在 `rows` 中，而在
    `generate.evidence_units` 中按券号反查得到（`所购券=…` / `cite.name`），
    该层无法获取此派生值，只能按券号再次查询。否则该规则对订单类问题无效：
    券名已在证据中，数字仍被判定为编造。
    """
    names: list[str] = []
    missing: list[str] = []
    for coll in (state.get("rows"), state.get("order_rows")):
        for row in coll or []:
            if row.get("name"):
                names.append(str(row["name"]))
            elif row.get("voucher_id"):
                missing.append(str(row["voucher_id"]))
    if missing:
        from rag.graph.nodes.generate import _lookup_name
        names.extend(n for n in (_lookup_name(v) for v in missing) if n)
    return " ".join(names)


def _known_details(state: AgentState) -> str:
    """套餐明细中的数字同样需视为有出处。

    `generate.evidence_units` 会按券号从语料中提取一行「套餐明细」附在身份行后
    （「含黄米凉糕39元1份」），它不在 `rows` 也不在 `hits` 中——属于按券号
    查询得到的派生证据。若不并入已知集合，目录类问题复述明细会被判定为编造金额。
    例如「西贝有哪些套餐券」回答「草原美食2人餐B，含黄米凉糕39元1份」
    被拦截为「金额在资料中找不到：39、89」并转人工。

    与 `_known_names` 原理相同：证据中出现的内容由模型复述不属于幻觉。
    """
    from rag.graph.nodes.generate import _detail_by_serial
    detail = _detail_by_serial()
    return " ".join(
        detail.get(str(r.get("voucher_id") or ""), "")
        for r in state.get("rows") or []
    )


def _rule_reason(state: AgentState, answer: str) -> str:
    """执行硬性规则校验，返回不通过的原因；全部通过返回空串。"""
    if not answer:
        return "答案为空"
    if not state.get("citations") and not state.get("order_miss"):
        return "有答案但没有任何可引用的数据"
    # 反问不是答复。判据见 `_QUESTION`：整条答案不得出现问号。
    if _QUESTION.search(answer):
        return "答案里有反问，把问题退给了用户，没有给出结论"
    known = _evidence_numbers(state) | _query_numbers(state)
    # 券名中的数字也视为有出处：订单类问题 `rows` 为空，券名仅出现在订单行/证据文本中，
    # 不并入时「您买的是双人套餐158元」这类照抄会被判定为编造金额。
    known |= {_norm(m) for m in _ANY_NUM.findall(_known_names(state))}
    # 套餐明细同理：它是生成侧按券号提取的证据，`rows` / `hits` 中均不存在。
    known |= {_norm(m) for m in _ANY_NUM.findall(_known_details(state))}
    missing = sorted({m for m in _amounts(answer) if _norm(m) not in known})
    if missing:
        return "答案里的金额在资料中找不到：" + "、".join(missing)
    # 第 4 条：时效结论必须有条款中的有效期原文或日期作为依据。资料中即使缺少
    # 有效期行也会拦截——此时「已过期/还能用」只能是推测。
    if _TIME_CLAIM.search(answer):
        lines = _validity_lines(state)
        if not (_canon_dates(answer) & _canon_dates(" ".join(lines))) \
                and not _quote_in_validity(answer, lines):
            return "答案给了能否使用的结论，但没有引用条款里的有效期原文"
    # 第 5 条：不在答案中写入券号、店铺号、订单号。用户需要的是内容，编号仅在
    # 被直接询问时有意义（`_ID_ASK` 命中即放行）。仅识别资料中真实存在的编号，
    # 避免将用户自行输入的编号串视为违规。
    query = " ".join(str(state.get(k) or "") for k in ("query", "normalized_query"))
    if not _ID_ASK.search(query):
        leaked = sorted(set(_ID_CLAIM.findall(answer)) & _known_ids(state))
        if leaked:
            return "答案里写了用户不关心的编号：" + "、".join(leaked)
    return ""


def _strip_service_line(answer: str) -> str:
    """在送判前移除系统拼接的兜底话术。

    `SERVICE_LINE`（「您可以联系人工客服咨询，电话123-XXXX-XXXX」）由系统拼接，
    并非模型从资料中读取。判官不了解这一点，看到电话会按第 2 条判定「引入了
    资料之外的内容」——「券可以退款吗」的驳回原因原文为「答案却称可联系人工
    并给出资料外的电话」。

    该误判仅在「结论 + 兜底」混排的答案上触发：`_is_refusal` 仅对纯话术跳过
    判官，带引用编号的答案一律送判（该判据不能放宽，否则「满200减80可以用，
    另外您可以联系…」这类编造会通过）。因此正确做法是保持跳过条件不变，将这段
    不属于事实的内容从待判文本中移除，使判官仅查看模型生成的结论。

    仅剥离该确定字符串，不按「类似电话」的正则扫描——条款中商家的咨询电话是
    真实内容，按模式删除会一并移除有用信息。
    """
    a = str(answer or "")
    for piece in (SERVICE_LINE, SERVICE_LINE.rstrip("。"), REFUSE_TEXT):
        a = a.replace(piece, "")
    return a.strip(" ；;，,。、\n")


def _model_judge(state: AgentState, answer: str) -> tuple[bool | None, str, str]:
    """调用模型核对答案。返回 (是否通过, 批评, 异常说明)。

    `通过` 为 None 表示判官自身异常，调用方按规则结论放行。

    送判内容为移除兜底话术后的答案，见 `_strip_service_line`：该段话由系统拼接，
    判官按「资料中没有」判定会产生误杀。
    """
    judged = _strip_service_line(answer) or answer
    user = JUDGE_USER.format(
        today=clock.today(),
        query=state.get("query") or "",
        answer=judged,
        evidence=format_evidence(state),
    )
    try:
        raw = chat(JUDGE_PROMPT, user, json_mode=True,
                   max_tokens=JUDGE_MAX_TOKENS, temperature=0.0)
        obj = load_object(raw)
    except Exception as exc:  # noqa: BLE001 —— 见模块 docstring「判官偏差的处理」
        return None, "", f"judge: {type(exc).__name__}: {exc}"

    ok = as_bool(obj.get("pass"))
    reason = str(obj.get("reason") or "").strip()[:80]
    return ok, reason, ""


def verify(state: AgentState) -> dict[str, Any]:
    t0 = time.perf_counter()
    attempt = int(state.get("verify_attempt") or 0)
    prev = (state.get("verify_reason") or "").strip()
    answer = (state.get("answer") or "").strip()

    reason = _rule_reason(state, answer)
    judge_note = ""
    if not reason and _is_refusal(answer):
        # 转人工话术没有可核对的事实，额外调用判官没有意义。判据见
        # `_is_refusal`：带引用编号或前半句过长的一律不属于纯话术，仍需送判。
        judge_note = "转人工话术，跳过判官"
    elif not reason:
        ok, why, judge_note = _model_judge(state, answer)
        if ok is False:
            reason = why or "判官判定答案与资料不符"

    ms = int((time.perf_counter() - t0) * 1000)

    trace = list(state.get("verify_trace") or [])
    trace.append({
        "stage": STAGES[min(attempt, len(STAGES) - 1)],
        "pass": not reason,
        "reason": reason or judge_note,
        "ms": ms,
    })

    if reason and prev:
        # 逐跳拼接：「金额错 | 答案为空」比仅保留最后一跳更易判断哪一步未修复。
        # 最多三段（生成 / 重写 / 抽取），长度有上限。
        reason = f"{prev} | {reason}"

    return {"verified": not reason, "verify_reason": reason,
            "verify_trace": trace, "latency": touch(state, "verify", ms)}
