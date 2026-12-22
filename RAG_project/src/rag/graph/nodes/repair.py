"""修复节点：校验不通过后的两级降级处理。

```
verify 不通过 ─→ rewrite_answer（模型按批评重写一次）─→ verify
verify 仍不通过 ─→ extract_answer（从证据摘句子）  ─→ verify
verify 仍不通过 ─→ reply_refuse（转人工）
```

顺序不可颠倒。重写是「让模型重新表述」，抽取是「不让模型生成」。优先给予模型
一次修改机会——它可获得判官的批评，通常能够修正；无法修正时再剥夺其措辞权，
直接从条款中摘取原句。若先执行抽取，抽出的句子常未针对问题（条款按条目排列，
并非按问法排列），会浪费一次可修正的机会。

抽取式不会编造内容。它不调用模型，每个字均来自 `evidence_units` 切出的原句，
金额、门槛、时段均为原文拷贝，因此未通过校验的原因只可能是「未答到问题上」，
不可能是编造数据。这是其位于重写之后仍能保底的意义：模型两次未能改好时，
至少给出一段有出处的内容，比直接转人工多一次机会。

重写仅提供一次。第二次改写通常只是同一批问题的不同表述，继续改写会增加调用
成本；无法通过重写修复的问题，抽取式兜底同样无法修复。

不实施「按 missing 重新检索」：该方案属于升源，修改的是取数而非措辞，需要在
取数节点上增加分支并在图中增加边，与本节点的答案修复职责不同。当前需求
明确不进行升源。
"""

from __future__ import annotations

import re
import time
from typing import Any

from rag import clock
from rag.graph.nodes.generate import citations_from, evidence_units, format_evidence
from rag.graph.nodes.reply import REFUSE_TEXT
from rag.graph.state import AgentState, touch
from rag.llm import chat
from rag.prompts import REWRITE_PROMPT, REWRITE_USER

MAX_TOKENS = 512
MAX_SENTENCES = 3          # 抽取式答案最多摘取的句子数：过多会变成条款罗列，无法聚焦问题

_WS = re.compile(r"\s+")


def _bigrams(text: str) -> set[str]:
    t = _WS.sub("", text or "")
    return {t[i:i + 2] for i in range(len(t) - 1)}


def _score(query: str, text: str, entities: list[str]) -> float:
    """句子与问题的贴合度：字符二元组重合，按句长开方归一。

    不使用 BM25：此处仅在一份资料内部的十余句中排序，没有 idf 意义，也无需
    建立索引。除以 `sqrt(len)` 是为避免长句仅因字数多而排名靠前——条款中最长的
    句子通常是「本券不可与其他优惠同享，不设找零，不兑现金」这类通用免责条款，
    它对任何问题都有字面重合，但对任何问题都不是答案。

    实体命中单独加分：询问「小龙坎有哪些券」时，包含店名的句子应排名靠前，
    而「小龙坎」三个字在二元组中仅贡献两个重合，无法抵消长句的优势。
    """
    tb = _bigrams(text)
    if not tb:
        return 0.0
    base = len(_bigrams(query) & tb) / (len(tb) ** 0.5)
    return base + 0.8 * sum(1 for e in entities if e and e in text)


def _pick_sentences(state: AgentState) -> list[tuple[int, str]]:
    """选出与问题最贴合的句子，返回 [(资料编号, 句子)]，按资料顺序排列。

    仅从一块条款中摘取，不跨块拼接。跨块选取「每块最相关的一句」看似覆盖全面，
    实际会将两张券的限制混合为一段：询问「套餐券要预约吗」时，摘出
    「需提前预约[1]；套餐内容不可拆分[3]」，而 [3] 属于另一张券——判官可直接
    识别引用不一致，该级处理无法通过。块按「一张券的一节」切分，仅块内内容
    属于同一张券。

    选块方式：选择整块文本与问题贴合度最高的块。选块使用 `render`（含店名、
    券名与全文），比逐句打分稳定——询问「夜宵券几点能用」时，「21:00 至 24:00」
    与问题无字面重合，逐句打分为零，但其所在块整体命中「夜宵」，可被选中。

    选块后在块内按句打分取前几句，不过滤零分：块内句子本就在描述同一张券，
    零分句子（时段、免责）常常正是答案，过滤后反而无法摘出内容。
    """
    query = " ".join(str(state.get(k) or "") for k in ("query", "normalized_query"))
    entities = [str(e) for e in (state.get("entities") or []) if e]

    units = evidence_units(state)
    # 条款块优先：券行仅包含身份信息，无法回答「能否叠加」「几点能用」。
    # 仅查库的 SEARCH 分支不返回 hits，此时退回券行——「有哪些券」这类问题
    # 券行即可回答。
    pool = [u for u in units if u["kind"] == "hit"] or units
    if not pool:
        return []

    # 问题点名了店铺时，仅从该店摘取。检索为提升召回会同时返回多家店的券
    # （询问「小龙坎的套餐券」时其他店的套餐券同样命中「套餐券」），不按店过滤
    # 会摘到其他店的内容。仅当确认该实体是某个单元中的店名时才过滤，避免将券名、
    # 类型词误认为店名。
    shops = {str(u.get("shop") or "") for u in pool if u.get("shop")}
    named = [e for e in entities if any(e in s for s in shops)]
    if named:
        narrowed = [u for u in pool if any(e in str(u.get("shop") or "") for e in named)]
        pool = narrowed or pool

    best = max(pool, key=lambda u: _score(query, u["render"], entities))

    ranked = sorted(enumerate(best["sentences"]),
                    key=lambda p: (-_score(query, p[1], entities), p[0]))
    # 按块内原顺序输出，不按得分排序：同一节条款原文的顺序连贯，
    # 按得分排序会形成「金额 → 限制 → 时段」这类跳跃式片段。
    chosen = sorted(ranked[:MAX_SENTENCES], key=lambda p: p[0])
    return [(best["idx"], sent) for _, sent in chosen]


def rewrite_answer(state: AgentState) -> dict[str, Any]:
    """依据判官的批评重写一次。失败时返回空答案，由抽取式兜底接手。"""
    t0 = time.perf_counter()
    attempt = int(state.get("verify_attempt") or 0) + 1
    reason = (state.get("verify_reason") or "").strip() or "答案与资料不一致"

    system = REWRITE_PROMPT.format(
        refuse=REFUSE_TEXT, evidence=format_evidence(state), today=clock.today()
    )
    user = REWRITE_USER.format(
        query=state.get("query") or "",
        reason=reason,
        answer=(state.get("answer") or "").strip() or "（空）",
    )

    note = ""
    try:
        answer = chat(system, user, max_tokens=MAX_TOKENS, temperature=0.0)
    except Exception as exc:  # noqa: BLE001 —— 改不出来就交给下一级，不拖死整条链
        answer = ""
        note = f"rewrite: {type(exc).__name__}: {exc}"

    ms = int((time.perf_counter() - t0) * 1000)
    result: dict[str, Any] = {
        "answer": answer,
        "citations": citations_from(answer, state),
        "verify_attempt": attempt,
        "latency": touch(state, "rewrite_answer", ms),
    }
    if note:
        result["verify_reason"] = f"{reason} | {note}"
    return result


def extract_answer(state: AgentState) -> dict[str, Any]:
    """从证据中摘取句子拼接答案，不调用模型。

    输出形如「满 100 减 20[3]；仅限堂食，不与其他优惠同享[3]。」——编号逐句标注。
    仅从一块条款中摘取，编号实际相同，但仍逐句标注：判官按句核对出处。

    该级的定位是「原文 + 出处」，而非「综合为结论」。曾尝试改为「每张券各摘一句」
    （多券证据时说明所属券），同一证据下判官结果仍为 0/6，没有提升：问题询问
    「过期怎么办」时，条款只写「有效期：购买后60天内有效」，判官要求的是结论，
    摘录无法给出结论，逐券摘录仍是摘录。由于输出相同，因此不保留该分支——
    仅增加代码而不改变结果。

    此类问题的解决依赖生成侧：`answer.py` 第 16 条要求「有几张券说几张」，
    将三条多券问题的通过率从 3/9 提升至 6/9。无法抽取结论的问题交由人工处理，
    比拼接大量条款原文更合适。

    无法选出任何句子（问题与资料无字面交集，或未取得证据）时返回空答案，
    下一跳 `verify` 会以「答案为空」判定不通过，最终转人工。
    """
    t0 = time.perf_counter()
    attempt = int(state.get("verify_attempt") or 0) + 1

    picked = _pick_sentences(state)
    answer = "；".join(f"{sent}[{idx}]" for idx, sent in picked) + "。" if picked else ""

    ms = int((time.perf_counter() - t0) * 1000)
    return {
        "answer": answer,
        "citations": citations_from(answer, state),
        "verify_attempt": attempt,
        "latency": touch(state, "extract_answer", ms),
    }
