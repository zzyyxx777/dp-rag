"""会话状态：上一轮分派结果、提到的券实体及最近 5 轮问答。

**仅保存在内存中。** 多轮继承只需当前进程内状态，进程重启丢失上下文属于可接受
降级（用户重新提问即可）。引入 Redis 用于多实例横向扩展；当前为单进程部署，
无需额外依赖。若后续需要多副本，可将本类的方法改为 Redis 读写，调用方无需调整。

**route / entities 用于路由与取数。** “那第二张呢”“能叠加吗”等追问不含券名或
字段槽位，仅凭当前句子无法判断意图。上一轮的 `route`（CHITCHAT / SEARCH /
REFUSE）用于多轮上下文继承，`entities` 供取数节点收窄券表与订单范围，并用于
构造检索词。

**messages 用于生成。** `route` 与 `entities` 无法处理“那它几点开始”“上面
提到的第二点”等依赖上一轮**原话和答案**的追问，实体继承无法覆盖此类指代。
因此按 OpenAI messages 格式保存问答对，`generate` 将其插入对话数组。

**仅限制轮数，不截断单条。** 本场景答案通常为二三十字（`max_tokens=512`
限制），按字符截断极少触发；一旦触发会从句子中间截断，破坏列表式答案。上下文
长度应通过轮数控制，而非截断。超长输出由 `_MAX_ANSWER_CHARS` 兜底，正常情况
不会触发。
"""

from __future__ import annotations

import re
import threading
import time
import uuid
from dataclasses import dataclass, field

# 保留最近 5 轮（一问一答算一轮），messages 中共保存 10 条
MAX_TURNS = 5

# 保护性上限而非截断策略：仅拦截模型偶发的超长输出，正常答案通常为二三十字
_MAX_ANSWER_CHARS = 2000

# 引用编号（[1] / 【1】）指向**上一轮**的资料序号，而本轮证据从 1 重新编号。
# 若保留旧编号，模型会误以为 [1] 仍指向上一轮资料，导致引用错位；前端不展示编号。
_REF = re.compile(r"[【\[]\s*\d+\s*[】\]]")


def _clean(text: str) -> str:
    """去除引用编号及产生的多余空格，返回可存入历史的答案。"""
    s = _REF.sub("", text or "")
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r" +([，。！？；：、])", r"\1", s)
    return s.strip()[:_MAX_ANSWER_CHARS]


@dataclass
class SessionState:
    route: str = ""
    entities: list[str] = field(default_factory=list)
    messages: list[dict[str, str]] = field(default_factory=list)
    # 会话归属。`session_id` 由客户端回传，必须与创建时的身份一致，否则 A 用户可
    # 拿 B 用户的 session_id 继承上下文（指代、上一轮实体）。未登录会话为空串。
    user_id: str = ""
    updated_at: float = field(default_factory=time.monotonic)



class SessionStore:
    """进程内会话表。读写均加锁，因为 FastAPI 同步端点运行在线程池中。

    容量达到上限时按 `updated_at` 淘汰最旧会话，不抛出异常——会话丢失仅影响
    多轮对话，不应导致请求失败。
    """

    def __init__(self, ttl: int = 1800, max_sessions: int = 500) -> None:
        self.ttl = ttl
        self.max_sessions = max_sessions
        self._data: dict[str, SessionState] = {}
        self._lock = threading.Lock()

    @staticmethod
    def new_id() -> str:
        return uuid.uuid4().hex

    def get(self, session_id: str, user_id: str = "") -> SessionState | None:
        with self._lock:
            item = self._data.get(session_id)
            if item is None:
                return None
            if time.monotonic() - item.updated_at > self.ttl:
                self._data.pop(session_id, None)
                return None
            # 归属校验：身份不一致时按「新会话」处理（返回 None），不抛异常——
            # 上下文丢失只影响多轮指代，不应使请求失败。
            if item.user_id != (user_id or ""):
                return None
            return item

    def update(
        self,
        session_id: str,
        route: str,
        entities: list[str],
        turn: tuple[str, str] | None = None,
        user_id: str = "",
    ) -> None:
        """写回本轮结果。`turn` 为 (用户原话, 助手答案)，两者均非空时才加入历史。

        空答案不加入历史：生成失败时 `answer` 为空串，存入历史会使下一轮模型
        看到空回复，干扰指代判断。

        截断仅按轮数从头部丢弃，单条内容只经 `_clean` 处理（去除引用编号）。
        """
        with self._lock:
            prev = self._data.get(session_id)
            # get() 会淘汰过期项；此处直接读取字典，需自行判断一次
            if prev is not None and time.monotonic() - prev.updated_at > self.ttl:
                prev = None

            messages = list(prev.messages) if prev else []
            if turn and turn[0] and turn[1].strip():
                messages.append({"role": "user", "content": turn[0]})
                messages.append({"role": "assistant", "content": _clean(turn[1])})
                messages = messages[-2 * MAX_TURNS:]

            self._data[session_id] = SessionState(
                route=route, entities=list(entities or []), messages=messages,
                user_id=str(user_id or ""),
            )
            if len(self._data) > self.max_sessions:
                self._evict_locked()

    def _evict_locked(self) -> None:
        # 先清理过期项，再按最久未更新顺序淘汰，直至不超过上限
        now = time.monotonic()
        for sid in [k for k, v in self._data.items() if now - v.updated_at > self.ttl]:
            self._data.pop(sid, None)
        overflow = len(self._data) - self.max_sessions
        if overflow > 0:
            oldest = sorted(self._data.items(), key=lambda kv: kv[1].updated_at)
            for sid, _ in oldest[:overflow]:
                self._data.pop(sid, None)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def size(self) -> int:
        with self._lock:
            return len(self._data)
