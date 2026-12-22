"""集中配置导出。

`settings.py` 保存环境变量与路径等启动配置，`chunking.py` 保存语料领域常量
（支持的格式与分块参数）。本模块统一导出两侧名称，调用方只需
`from rag.config import settings`，无需感知具体子模块，后续拆分也不影响调用点。

用法：
    from rag.config import settings
    settings.embedding_dim

    from rag.config import build_profile
    prof = build_profile("voucher")
"""
from rag.config.chunking import (
    CATEGORY_PROFILES,
    HTML_SUFFIXES,
    MINERU_SUFFIXES,
    ChunkProfile,
    build_profile,
    category_of,
)
from rag.config.settings import (
    BUILD_DIR,
    DATA_DIR,
    RAW_DIR,
    ROOT,
    Settings,
    settings,
)

__all__ = [
    "ROOT", "DATA_DIR", "RAW_DIR", "BUILD_DIR",
    "Settings", "settings",
    "MINERU_SUFFIXES", "HTML_SUFFIXES",
    "ChunkProfile", "CATEGORY_PROFILES", "category_of", "build_profile",
]
