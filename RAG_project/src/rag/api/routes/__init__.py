"""路由表：按端点分文件，本模块负责汇总。

`main.py` 的 `create_app()` 按顺序注册四个 router。新增端点时新建文件并在此处
增加导入，无需修改既有文件。
"""
from rag.api.routes import chat, health, pages, retrieve

__all__ = ["chat", "health", "pages", "retrieve"]
