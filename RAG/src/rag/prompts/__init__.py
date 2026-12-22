"""所有提供给模型的提示词。

**独立成包的原因。** 提示词是系统中调整最频繁的部分，集中管理后“调整提示词”
与“调整逻辑”互不干扰。

**按角色拆分文件。** 各提示词服务于不同判定，修改路由规则时无需查看 RAG 的
引用格式要求，避免无关变更混杂在同一文件中。

**路由提示词由模板拼接生成，而非固定常量。** 券池清单从 `voucher` 与 `shop`
表读取，由 `format_pool` 渲染，`build_route_prompt` 填入模板。更换语料只需修改
表数据，代码无需调整。缓存键为 `sha1(完整 prompt)[:10]`，语料变更后哈希自动
变化，旧缓存失效。

**哈希仅覆盖路由提示词。** 修改 `RAG_PROMPT` / `SOCIAL_PROMPT` 不影响路由缓存，
无需重跑路由评测；答案会变化，但该变化由另一套指标评估（检索集金标评估召回，
不评估措辞）。

各文件分工：
- `route.py`     判定是否查询，输出 JSON，产出 route/scope/entities/normalized_query/confidence
- `answer.py`    `RAG_PROMPT`   基于证据作答，强制标注引用编号
- `social.py`    `SOCIAL_PROMPT` 闲聊回复，不提供证据，禁止编造券信息
- `judge.py`     `JUDGE_PROMPT`  校验答案是否超出资料，输出 pass 与一句批评
- `repair.py`    `REWRITE_PROMPT` 根据批评重写答案，兜底话术由调用方注入
- `tools.py`     `TOOL_CHAIN_PROMPT` 工具循环系统提示，仅负责取数，不负责措辞

转人工话术**不在此包中**：它属于预先写好的模板，按情况选取并拼接电话行，
不输入模型，因此位于 `nodes/reply.py`。
"""
from rag.prompts.answer import RAG_PROMPT
from rag.prompts.judge import JUDGE_PROMPT, JUDGE_USER
from rag.prompts.repair import REWRITE_PROMPT, REWRITE_USER
from rag.prompts.route import (
    ROUTE_TEMPLATE,
    build_route_prompt,
    format_pool,
    prompt_hash,
)
from rag.prompts.social import SOCIAL_PROMPT
from rag.prompts.tools import TOOL_CHAIN_PROMPT

__all__ = [
    "ROUTE_TEMPLATE", "build_route_prompt", "format_pool", "prompt_hash",
    "RAG_PROMPT",
    "SOCIAL_PROMPT",
    "JUDGE_PROMPT", "JUDGE_USER",
    "REWRITE_PROMPT", "REWRITE_USER",
    "TOOL_CHAIN_PROMPT",
]
