"""图组装：节点连接、条件边与运行入口。

图结构：

```
START → route ─┬ CHITCHAT → generate ──────────────→ END
               ├ REFUSE   → reply_refuse → END
               └ SEARCH → search ─┬ 未登录且涉及订单 → reply_refuse → END
                                   └ generate → verify
                                                  ├ 通过 ──────────────────────→ END
                                                  └ 不过 → rewrite_answer → verify
                                                                  ├ 通过 ───────→ END
                                                                  └ 不过 → extract_answer → verify
                                                                                  ├ 通过 → END
                                                                                  └ 不过 → reply_refuse
```

校验阶段包含带长度上限的环路。`verify → repair → verify` 为回边，通过
`verify_attempt` 限制执行次数：0 首次生成、1 重写、2 抽取，达到 `MAX_ATTEMPT`
后转为人工处理。该上限定义在校验节点，条件边读取同一常量，避免多处维护。
若无上限，模型连续校验失败会使单条查询在环内反复调用模型。

允许校验环而不对取数阶段重试的原因：重写答案具有明确输入（判官意见）与明确
输出（新版答案），失败时按阶梯降级；重复检索缺乏确定性改进依据，且会增加
额外检索开销。

闲聊不经过 verify：闲聊无检索证据，不适用「引用必须可追溯」约束；但闲聊生成
失败（答案为空）仍需转人工，避免向用户返回空答案。

未登录分支：`user_id` 为空且问题涉及订单时，取数节点不查询任何订单数据并标记
`login_required`，条件边直接转 `reply_refuse`，不进入生成与校验——此时没有任何
订单证据可写，生成只会得到「资料不足」。券规则类问题不受影响。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

# 同时支持 `python src/rag/graph/build.py` 与 `python -m rag.graph.build`。
# 前者 sys.path[0] 为脚本目录（src/rag/graph），无法导入 rag 包，需将 src/ 加入路径。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from langgraph.graph import END, START, StateGraph

from rag.graph.nodes.get import search
from rag.graph.nodes.generate import generate
from rag.graph.nodes.repair import extract_answer, rewrite_answer
from rag.graph.nodes.reply import reply_refuse
from rag.graph.nodes.route import route_node
from rag.graph.nodes.verify import MAX_ATTEMPT, verify
from rag.graph.state import AgentState

_ROUTE_TARGET = {
    "CHITCHAT": "generate",
    "REFUSE": "reply_refuse",
    "SEARCH": "search",
}


def _after_route(state: AgentState) -> str:
    """返回路由枚举值（即 path_map 的键），而非节点名。

    `route_query` 已将非法枚举转为 SEARCH；此处再次兜底用于防止上游手动构造
    state 绕过该函数，避免枚举值不在表中时 path_map 查找抛出 KeyError。
    """
    route = state.get("route", "")
    return route if route in _ROUTE_TARGET else "SEARCH"


def _after_generate(state: AgentState) -> str:
    """生成后分支：闲聊跳过 verify，空答案与券池未命中转人工。

    闲聊无检索证据，不适用「引用必须可追溯」校验；但答案为空时需返回转人工，
    避免向用户返回空字符串。

    `voucher_miss`（券池中不存在该券）同样转人工：`generate` 为此保留空答案，
    该情况不是生成失败，而是没有可校验内容。话术由 `reply` 按情况选择，不进入
    校验阶梯，因为此处未执行生成。
    """
    if state.get("route") == "CHITCHAT":
        return END if (state.get("answer") or "").strip() else "reply_refuse"
    if state.get("voucher_miss"):
        return "reply_refuse"
    return "verify"


def _after_search(state: AgentState) -> str:
    """取数后分支：未登录且问题涉及订单时直接转人工，不进入生成与校验。

    该分支下取数节点未查询任何订单数据，证据中没有订单行，生成侧无内容可写；
    由 `reply` 依据 `login_required` 返回「未登录，请登录后再查」话术。
    """
    return "reply_refuse" if state.get("login_required") else "generate"


def _after_verify(state: AgentState) -> str:
    """校验后路由：校验通过进入 END，否则按阶梯降级，达上限后转人工。

    `verify_attempt` 表示已修复次数：0 为首次生成答案，进入重写；1 为重写后答案，
    进入抽取式降级；达到 `MAX_ATTEMPT` 后转人工。字段缺失时（上游手动构造 state
    绕过 repair）按 0 处理，最坏情况下多执行一次阶梯，不会越界。
    """
    if state.get("verified"):
        return END
    attempt = int(state.get("verify_attempt") or 0)
    if attempt >= MAX_ATTEMPT:
        return "reply_refuse"
    return "rewrite_answer" if attempt == 0 else "extract_answer"


def build_graph():
    """构建并编译 LangGraph 状态图。"""
    g = StateGraph(AgentState)

    g.add_node("route", route_node)
    g.add_node("search", search)
    g.add_node("generate", generate)
    g.add_node("verify", verify)
    g.add_node("rewrite_answer", rewrite_answer)
    g.add_node("extract_answer", extract_answer)
    g.add_node("reply_refuse", reply_refuse)

    g.add_edge(START, "route")
    g.add_conditional_edges("route", _after_route, _ROUTE_TARGET)

    g.add_conditional_edges("search", _after_search,
                            {"generate": "generate", "reply_refuse": "reply_refuse"})

    g.add_conditional_edges("generate", _after_generate,
                            {END: END, "verify": "verify", "reply_refuse": "reply_refuse"})
    g.add_conditional_edges("verify", _after_verify,
                            {END: END,
                             "rewrite_answer": "rewrite_answer",
                             "extract_answer": "extract_answer",
                             "reply_refuse": "reply_refuse"})
    # 两级修复节点均回到同一校验节点，保证修复结果按同一标准重新判定。
    g.add_edge("rewrite_answer", "verify")
    g.add_edge("extract_answer", "verify")
    g.add_edge("reply_refuse", END)

    return g.compile()


# 图在模块加载时编译一次并复用。修改节点实现后需重启进程以加载新图。
GRAPH = build_graph()


def ask(
    query: str,
    prev_route: str = "",
    prev_entities: list[str] | None = None,
    messages: list[dict[str, str]] | None = None,
    user_id: str = "",
) -> dict[str, Any]:
    """执行单条查询并返回最终状态，供调试与 API 层使用。

    `prev_*` 与 `messages` 仅在多轮场景传入：上一轮分派结果、候选实体及最近
    若干轮问答由 API 层从会话中读取并传入，节点不自行推断。单轮调用不传这些
    参数，保持既有行为（`messages` 为空时 `generate` 收到空列表）。

    `user_id` 由调用方注入（Java 登录态），空串表示未登录：券规则类问题照常
    回答，涉及订单的问题转「未登录，请登录后再查」。本函数**不做任何默认用户
    回退**。
    """
    state: dict[str, Any] = {
        "query": (query or "").strip(),
        "user_id": str(user_id or "").strip(),
    }
    if prev_route:
        state["prev_route"] = prev_route
    if prev_entities:
        state["prev_entities"] = list(prev_entities)
    if messages:
        state["messages"] = list(messages)
    return GRAPH.invoke(state)


def main() -> int:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="跑一条 query 走完整张图")
    ap.add_argument("query")
    ap.add_argument("--json", action="store_true", help="输出完整状态")
    ap.add_argument("--user-id", default="",
                    help="提问者 user_id（Java 侧 tb_user.id）；留空表示未登录，"
                         "此时涉及订单的问题会转「未登录，请登录后再查」")
    args = ap.parse_args()

    state = ask(args.query, user_id=args.user_id)
    if args.json:
        print(json.dumps(state, ensure_ascii=False, indent=2, default=str))
        return 0

    print(f"route       {state.get('route')}  conf={state.get('confidence')}"
          f"{'  [兜底]' if state.get('route_fallback') else ''}")
    if state.get("route_reason"):
        print(f"reason      {state['route_reason']}")
    if state.get("entities"):
        print(f"entities    {state['entities']}")
    for r in state.get("rows") or []:
        print(f"  DB  {r['voucher_id']} {r['name']}")
    for h in state.get("hits") or []:
        print(f"  KB  {h.get('serial')} {h.get('voucher_name', '')} score={h.get('score', 0):.4f}")
    trace = state.get("verify_trace") or []
    if trace:
        print("verify      " + " → ".join(
            f"{t['stage']}{'✓' if t['pass'] else '✗'}({t['ms']}ms)" for t in trace))
    print(f"verified    {state.get('verified')}  ({state.get('verify_reason') or 'ok'})")
    if state.get("login_required"):
        print("login       未登录，订单类问题已拒答")
    print(f"refused     {state.get('refused', False)}")
    print(f"latency     {state.get('latency')}")
    print(f"\nanswer\n{state.get('answer') or '（空）'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
