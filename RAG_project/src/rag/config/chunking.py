"""语料领域常量：支持的文档格式与分块参数。

这些常量描述语料解析与切分的领域知识，与进程启动配置（环境变量、路径、模型
参数）分离后置于 `chunking.py`；调整分块参数时无需在数据库与模型配置中查找。

`build_profile` 读取 `Settings`，因此本模块依赖 `settings.py`，反向不依赖。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rag.config.settings import RAW_DIR, settings

# ---------------------------------------------------------------------------
# 文档解析支持的输入格式
# ---------------------------------------------------------------------------
# 以实际验证结果为准，不直接照搬官方 README：README 列出的是本地 CLI（mineru-kit）
# 的能力，云端 SDK 接口支持范围不同。逐项验证结果：
#   pdf / 图片 / docx / xlsx / pptx / html  → 可解析
#   csv / tsv                               → 返回 unsupported file type，已移除
#
# 未逐项验证的格式（doc/ppt/xls 旧格式、rtf、odt/ods/odp、epub、ofd、mhtml）
# 按官方清单保留：若服务端不支持，会明确报错并进入 failed 列表，不会静默丢弃文件。
#
# 纯文本（.txt/.md/.rst/.tex）不列入：MinerU 不解析此类文件，可直接读取。
MINERU_SUFFIXES: frozenset[str] = frozenset({
    # PDF 与图片：支持全部质量档位（flash/basic/standard/advanced）
    ".pdf",
    ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif", ".jp2",
    # Office：服务端只在 flash 档解析，但仍能出 markdown
    ".doc", ".docx", ".ppt", ".pptx", ".xls", ".xlsx",
    # 其他文档格式
    ".rtf", ".odt", ".ods", ".odp", ".epub", ".ofd",
    ".html", ".htm", ".shtml", ".mhtml", ".mht",
})

# HTML 系文件使用 MinerU-HTML 模型。SDK 可根据后缀自动推断，但前提是调用方
# 不显式传入 model；显式传入 vlm 会覆盖该推断。
HTML_SUFFIXES: frozenset[str] = frozenset({".html", ".htm", ".shtml"})


# ---------------------------------------------------------------------------
# 分块参数
# ---------------------------------------------------------------------------
# 参数分三层，优先级从高到低：命令行 > 类别表 > 全局默认。
#
#   chunk_size     单块目标上限（字符）。只有超过它才二次切分；没超过就按
#                  文档自身的结构（## 小节 / 空行段落）切，不硬凑。
#   chunk_overlap  二次切分时相邻块共享的尾部字数。防止一句话、一个条款正好
#                  落在切点上，两块各拿半句、谁都不完整。
#   min_chunk      小于此值的碎片并入相邻块，收拢目录、页眉、孤立的时间标签。
#
# 重叠比例建议 10%~20%：太小救不了跨界信息，太大则重复内容挤占召回名额。
@dataclass(frozen=True)
class ChunkProfile:
    chunk_size: int
    overlap: int
    min_chunk: int
    category: str = ""
    # 标题白名单：仅包含这些词的 ## 才视为标题，其余降级为正文。
    # 空 tuple 表示不启用——标题本身具有编号结构（第一章/第X条）的文档
    # 不需要业务词表，可依据长度与标点判断。
    heading_whitelist: tuple[str, ...] = ()
    heading_max_len: int = 16
    # 是否为每块注入领域前缀（本语料为"店名·券名·券型·面额"）。
    # 块脱离原文后依赖该前缀识别所属券；法条这类正文自解释的语料不需要。
    inject_prefix: bool = False


# 类别 → 分块参数。仅登记与全局默认不同的项，未登记类别使用 Settings 中的
# 通用值。新增语料类别时在此增加一行，切分代码无需调整。
CATEGORY_PROFILES: dict[str, dict[str, int]] = {
    # 电商优惠券：单券一份、几百字、条目彼此独立，块小召回准
    "voucher": {"chunk_size": 500, "chunk_overlap": 60, "min_chunk": 30},
}


def category_of(path: Path, root: Path | None = None) -> str:
    """按目录结构判定类别：<root>/<category>/x.ext 归 category，根目录文件归默认类别。

    不使用文件名启发式规则（如“含券字即券”），避免命名习惯变化导致判定失效；
    目录结构为显式声明，新增语料时建立对应子目录即可。

    root 默认取 RAW_DIR；splitter 读取 build/parsed 时传入 PARSED，使类别沿
    目录结构传递至 chunk 元数据，无需额外映射文件。
    """
    base = (root or RAW_DIR).resolve()
    try:
        rel = path.resolve().relative_to(base)
    except ValueError:
        return settings.default_category
    return rel.parts[0] if len(rel.parts) > 1 else settings.default_category


def build_profile(category: str = "", chunk_size: int | None = None,
                  overlap: int | None = None,
                  min_chunk: int | None = None) -> ChunkProfile:
    """组装分块参数：命令行 > 类别表 > 全局默认。"""
    p = CATEGORY_PROFILES.get(category, {})
    whitelist = tuple(w.strip() for w in settings.heading_whitelist.split(",")
                      if w.strip())
    return ChunkProfile(
        chunk_size=chunk_size or p.get("chunk_size") or settings.chunk_size,
        overlap=(overlap if overlap is not None
                 else p.get("chunk_overlap", settings.chunk_overlap)),
        min_chunk=min_chunk or p.get("min_chunk") or settings.min_chunk,
        category=category,
        heading_whitelist=whitelist,
        heading_max_len=settings.heading_max_len,
        inject_prefix=settings.inject_prefix,
    )
