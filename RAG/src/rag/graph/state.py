"""图状态：节点之间的数据契约。

**覆盖式更新，不使用 reducer。** 所有字段声明为 `total=False`，节点仅返回自身
写入的键，由 LangGraph 合并到已有状态。未使用 `Annotated[list, add]`：不同节点
会写入 `hits` / `rows`，使用 reducer 会变为追加，重复检索会产生重复内容并持续
增大上下文。需要追加合并的场景由节点显式处理，保持可见。

字段分为四组：输入、路由产物、取数产物、输出与观测。
"""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- 输入 ---
    query: str                    # 用户原话，generate 用它而不是改写后的版本
    # 提问者身份，由 Java 侧登录态注入（`POST /chat` 的 `user_id`）。空串表示
    # 未登录：券规则类问题正常回答，涉及订单的问题转「未登录，请登录后再查」。
    # 节点只读不写，且必须按请求隔离——图与检索组件均为模块级单例。
    user_id: str

    # --- 多轮继承 ---
    # 追问（如「那第二张呢」）可能不含券名与槽位信息，需依赖上一轮保留的 route
    # 与实体。这两个字段由 API 层在下次请求时回填，图中节点只读不写。
    prev_route: str
    prev_entities: list[str]
    # 最近几轮问答，OpenAI messages 格式：[{"role": "user"|"assistant", ...}]。
    # prev_* 仅用于确定所指券，无法涵盖依赖上一轮原话与答案的追问（如「那它几点
    # 开始」）。该字段同样由 API 层回填，节点只读。
    messages: list[dict[str, str]]

    # --- route 节点产出 ---
    route: str                    # CHITCHAT / SEARCH / REFUSE
    entities: list[str]           # 问题提到的券名或店铺关键词
    normalized_query: str         # 规范后的检索用语句，口语与中文数字已转换
    confidence: float
    route_fallback: bool          # True 表示走了异常兜底（默认 SEARCH）
    route_reason: str             # 兜底或改判原因，正常判定为空
    # "mine" 表示问题在询问「我自己的订单」且未提供订单号（route 由模型判定，
    # 该项由 `_wants_mine` 确定性计算）。取数节点据此调用「列我的订单」，
    # 生成节点据此决定是否在答案中说明具体订单。取数层的「无锚点」分支
    # （未点名任何券时以用户券作为锚点）也会写入 "mine"，使证据中的订单行
    # 与标题「我的订单」一致。
    order_scope: str
    # 模型对问题指向的表态：`catalog` 问券池目录 / `mine` 问本人订单 /
    # 空字符串表示未表态（规则兜底、覆盖层改判）。该字段与 `order_scope` 不同：
    # `order_scope` 由词表计算，供生成侧措辞使用；`route_scope` 由模型给出，
    # 供取数节点决定查询范围。词表仅在模型未表态时作为兜底。
    route_scope: str
    # True 表示已完成查询且用户本人名下不存在所问的券（取数节点收窄查询后判定）。
    # 此时证据中仅包含结论而无券行可引用，`verify` 的「引用非空」校验应放行：
    # 该状态表示查询已完成但无匹配项，而非查询失败。
    order_miss: bool
    # True 表示券池中不存在用户所指的券（如「西贝的烤鸭券」）。与 `order_miss`
    # 含义不同：`order_miss` 为「池中存在但用户未购买」，本字段为「池中不存在
    # 该产品」。不得以同店其他券替代，否则会回答另一张券，且其引用可能通过校验。
    # `generate` 在此情况下保留空答案，`reply` 据此选择对应话术，不进入校验阶梯。
    voucher_miss: bool

    # --- 取数节点产出 ---
    hits: list[dict[str, Any]]    # Milvus chunk：chunk_id / text / shop / voucher_name / score
    rows: list[dict[str, Any]]    # MySQL 券行，字段名与 voucher 表列名一致
    # 订单行，字段名与 orders 表列名一致。由两类路径写入：问题包含订单号
    # （按号查询单笔订单），或问题询问「我买的 / 我的订单」（列出当前用户订单，
    # 见 `order_scope`）。均未命中时为空。订单为私有数据，始终按 user_id 收窄。
    order_rows: list[dict[str, Any]]
    get_note: str                 # 取数异常说明（连不上库、collection 空等）
    # 重检索过程：hops / sufficient / missing / reason / trace。
    # 由执行检索的路径写入；仅查库未触发检索时可能为空，不能据此判断是否查过库。
    retrieval: dict[str, Any]
    # 工具循环的每步记录：tool / args / ok / error / ms。确定性路径不执行循环，
    # 该字段为空列表；它记录模型选择的工具调用而非查询过的数据源。
    tool_trace: list[dict[str, Any]]
    # True 表示问题涉及订单但当前未登录，取数节点未查询任何订单数据。此时不进入
    # 生成与校验，由 `reply_refuse` 返回「未登录，请登录后再查」话术。
    login_required: bool

    # --- generate 节点产出 ---
    answer: str
    citations: list[dict[str, str]]   # [{"voucher_id": "V000000003", "name": "外送捞派猪黄喉券"}]

    # --- verify 节点产出 ---
    verified: bool
    verify_reason: str
    # 校验阶梯所处级别：0 首次生成、1 重写后、2 抽取式兜底后。达到上限后转人工。
    # 由 `repair` 节点自增，`verify` 只读；读写分离以便条件边获取准确级别。
    verify_attempt: int
    # 每跳校验的结论：[{"stage": "generate"|"rewrite"|"extract", "pass": bool,
    # "reason": str, "ms": int}]。`verify_reason` 仅保留最后一跳原因，排查转人工
    # 原因时需查看完整链路。
    verify_trace: list[dict[str, Any]]

    # --- 出口 ---
    refused: bool                 # True 表示返回的是转人工话术

    # --- 观测 ---
    # 各节点将自身阶段耗时写入该字典，便于定位性能瓶颈。
    latency: dict[str, int]


def touch(state: AgentState, key: str, ms: int) -> dict[str, int]:
    """记录一段耗时，返回可直接写入返回值的完整 latency 字典。

    每个节点执行「读取旧值 → 写入自身耗时 → 整体返回」。由于未使用 reducer，
    返回的 latency 会整体替换原字段，若遗漏旧值将丢失前置节点耗时。统一使用
    本函数可避免遗漏。
    """
    lat = dict(state.get("latency") or {})
    lat[key] = ms
    return lat

