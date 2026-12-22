"""接口层共享依赖：会话表与图执行锁。

两者均为进程级单例，置于本模块而非 `main.py`，使路由模块可以独立导入和测试，
无需经过完整的应用装配。

通过 `Depends` 暴露而非由路由直接导入实例，测试可使用
`app.dependency_overrides[get_sessions] = lambda: fake_store` 替换，无需修改全局状态。
"""
from __future__ import annotations

import threading

from rag.api.session import SessionStore

_sessions = SessionStore(ttl=1800, max_sessions=500)
# 图内涉及的检索组件是模块级单例，串行执行；理由见 `main.py` 的模块 docstring
_graph_lock = threading.Lock()


def get_sessions() -> SessionStore:
    return _sessions


def get_graph_lock() -> threading.Lock:
    return _graph_lock
