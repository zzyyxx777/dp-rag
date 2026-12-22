"""对话模型出口：route、generate、self_rag、verify、rewrite_answer/extract_answer、
executor 共用。

统一封装请求体构造、鉴权头、thinking 开关、状态码判断与响应解析，避免各调用方
重复实现。

**`thinking` 必须显式关闭。** flash 档默认开启 thinking，开启会增加两三秒延迟；
更重要的是 thinking 模式下 `temperature` 不生效，结果不可复现——路由需要缓存
并统计准确率，不可复现的判定无法使用。

**客户端为模块级单例。** 复用连接池，避免每次调用新建 `httpx.Client` 带来的
TCP/TLS 握手开销；`chat()` 仍支持传入外部 client，供评测脚本注入 mock 或
自定义超时使用。
"""

from __future__ import annotations

import threading

import httpx

from rag.config import settings

_DEFAULT_MAX_TOKENS = 512

_client: httpx.Client | None = None
_client_lock = threading.Lock()


def get_client() -> httpx.Client:
    """进程级共享的 httpx 客户端，超时取 `settings.chat_timeout`。"""
    global _client
    if _client is None:
        with _client_lock:
            if _client is None:
                _client = httpx.Client(timeout=settings.chat_timeout)
    return _client


def _endpoint() -> str:
    return settings.deepseek_base_url.rstrip("/") + "/chat/completions"


def _headers() -> dict[str, str]:
    return {
        "Authorization": f"Bearer {settings.deepseek_api_key}",
        "Content-Type": "application/json",
    }


def chat(
    system: str,
    user: str,
    *,
    history: list[dict[str, str]] | None = None,
    json_mode: bool = False,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    temperature: float | None = None,
    client: httpx.Client | None = None,
) -> str:
    """执行一次对话调用，返回文本。

    `history` 为 OpenAI 格式的 `[{"role": "user"|"assistant", "content": ...}]`，
    按原顺序插入 system 与当前问题之间。仅包含**对话**内容，不包含证据——证据
    属于 system 中的资料块，混入历史会使模型无法区分外部文档与自身先前输出。

    非法条目（role 无法识别、content 为空）直接跳过而非报错：历史来自进程内
    会话表，脏数据不应导致整条查询失败。

    `json_mode=True` 时要求模型输出合法 JSON 对象（路由使用）。异常不捕获，
    由调用方决定降级方式：路由回落 SEARCH（规则兜底），生成回落空答案。
    """
    messages: list[dict[str, str]] = [{"role": "system", "content": system}]
    for h in history or []:
        role = h.get("role")
        content = h.get("content")
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": str(content)})
    messages.append({"role": "user", "content": user})

    payload: dict[str, object] = {
        "model": settings.chat_model,
        "messages": messages,
        "temperature": settings.chat_temperature if temperature is None else temperature,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
    }
    if json_mode:
        payload["response_format"] = {"type": "json_object"}

    resp = (client or get_client()).post(
        _endpoint(), headers=_headers(), json=payload
    )
    resp.raise_for_status()
    return (resp.json()["choices"][0]["message"]["content"] or "").strip()


def chat_tools(
    messages: list[dict[str, object]],
    tools: list[dict[str, object]],
    *,
    max_tokens: int = _DEFAULT_MAX_TOKENS,
    temperature: float | None = None,
    client: httpx.Client | None = None,
) -> dict[str, object]:
    """带 function calling 的一次调用，返回**原始 message**（content + tool_calls）。

    单独实现而不给 `chat()` 增加参数，是因为 `chat()` 的契约为“返回文本”，路由
    与生成均依赖该契约；带 tool_calls 的返回为 dict，混入同一函数会迫使所有
    调用点先判断类型，降低契约清晰度。

    `messages` 由调用方维护，因为工具循环需追加 assistant/tool 消息。
    `deepseek-flash` 原生支持 `tools`：返回 `finish_reason=tool_calls`，
    arguments 为标准 JSON 字符串，无需退回让模型输出 JSON 步骤的方案。
    """
    payload: dict[str, object] = {
        "model": settings.chat_model,
        "messages": messages,
        "temperature": settings.chat_temperature if temperature is None else temperature,
        "max_tokens": max_tokens,
        "thinking": {"type": "disabled"},
        "tools": tools,
        "tool_choice": "auto",
    }
    resp = (client or get_client()).post(
        _endpoint(), headers=_headers(), json=payload
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]
