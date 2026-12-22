"""模型出口：对话、向量、重排统一经由本包访问。

三者均属于“一次外部 API 调用获取结果”，失败模式一致：网络错误、鉴权失败、
限流、超时。集中管理后，更换 key、模型名、超时或代理只需修改本包。

**本包仅负责发送请求与解析响应。** 是否调用及失败后的降级策略由调用方决定：
`hybrid.py` 判断稀疏路是否有词可检索以及是否重排（`use_rerank`）；`self_rag.py`
决定重排使用原话还是改写后的查询、是否继续多跳检索；取数节点 `search` 决定
取数失败时如何写入 `get_note`。本包仅处理环境层面的不可用——未配置 key、网络
失败、返回异常等“无法调用”的情况。

**不引入 Protocol 抽象。** 当前只有一套实现和一个供应商，增加抽象层没有实际
替换对象；出现第二个实现时再引入。
"""

from __future__ import annotations

from rag.llm.chat import chat, chat_tools
from rag.llm.embed import embed_query, get_client as get_embed_client
from rag.llm.parse import as_bool, load_object, strip_fence
from rag.llm.rerank import rerank_hits

__all__ = [
    "chat",
    "chat_tools",
    "embed_query",
    "get_embed_client",
    "rerank_hits",
    "as_bool",
    "load_object",
    "strip_fence",
]
