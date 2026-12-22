"""基于 MinerU 将 raw 目录下的原始文档统一解析为 markdown 的加载模块。

支持 MinerU 可解析的格式：PDF、图片（png/jpg/jpeg/webp/gif/bmp/tiff/jp2）、
Office（doc/docx/ppt/pptx/xls/xlsx）、RTF、OpenDocument（odt/ods/odp）、EPUB、
OFD、HTML/MHTML。完整清单见 config.MINERU_SUFFIXES。

CSV/TSV 不包含在上述清单中：云端 SDK 对这类格式返回 unsupported file type，
因此不在支持范围内。官方格式清单对应本地 CLI（mineru-kit）的能力，
不能直接等同于 SDK 接口的支持范围。

解析模式：
    full   完整模式（默认）。启用版面分析、OCR、公式与表格识别，输出的 markdown
           标题层级最可靠；下游 splitter 依赖 `##` 进行切分，标题层级错误会
           影响后续切分结果。该模式需要 token，耗时较长且受配额限制。
           PDF 与图片支持全部质量档位；Office/HTML/CSV/EPUB/OFD 在服务端仅按
           flash 档解析，但使用同一接口，因此无需单独分支处理。
    flash  快速模式。无需 token，响应较快，但仅输出 markdown，不进行精细版面
           分析，表格与标题层级容易丢失。

用法：
    python src/rag/ingestion/loader.py                  # 完整模式
    python src/rag/ingestion/loader.py --model pipeline # 更换解析模型
    python src/rag/ingestion/loader.py --flash          # 使用 flash 模式
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mineru import MinerU

from rag.config import (HTML_SUFFIXES, MINERU_SUFFIXES, RAW_DIR,
                        category_of, settings)

# src/rag/ingestion/loader.py -> parents[3] = RAG_project
DATA = Path(__file__).resolve().parents[3] / "src" / "data"
RAW = RAW_DIR
# 解析生成的 md 属于派生产物，与 chunks.jsonl 一并存放在 build/ 下
# （analyzer 词典不存放于此，而是写入 Milvus 挂载目录，见 settings 与 indexer）
OUT = DATA / "build" / "parsed"

RETRY = 4       # 单文件最多尝试次数
BACKOFF = 25    # 限速退避基数（秒），第 n 次重试等 BACKOFF * n
TRANSIENT = 5   # 瞬时故障退避基数（秒）。502 等网关错误较常见，采用较短等待时间
GAP = 3         # 文件之间的间隔（秒）
TIMEOUT = 900   # 完整模式单文件超时，比 flash 长得多


def _retry_kind(err: str) -> str:
    """根据错误信息判断是否重试及对应的退避类型。

    返回值：
        rate      触发限速，需要较长等待（配额窗口按分钟计）；
        transient 网关或网络抖动，Office 文件解析中较常见，短暂等待后重试即可；
        ""        不重试，直接判定失败（格式不支持、token 失效、文件损坏等）。
    """
    low = err.lower()
    if "429" in err or "rate limit" in low or "too many" in low:
        return "rate"
    if any(k in low for k in ("502", "503", "504", "bad gateway",
                              "service unavailable", "gateway timeout",
                              "proxyerror", "connection reset",
                              "connection aborted", "timed out")):
        return "transient"
    return ""


def collect_sources(root: Path) -> tuple[list[Path], list[Path]]:
    """按 MinerU 支持的格式筛选文件，返回（可解析文件列表, 被跳过文件列表）。

    被跳过的文件不会静默丢弃，由调用方打印输出，以便确认格式不符的文件未被处理，
    避免误判为已处理完成。
    """
    ok: list[Path] = []
    skipped: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file() or p.name.startswith("."):
            continue
        (ok if p.suffix.lower() in MINERU_SUFFIXES else skipped).append(p)
    return ok, skipped


def build_client(full: bool) -> MinerU:
    if not full:
        # flash 模式使用免鉴权接口，无需传入 token
        return MinerU()
    if not settings.mineru_token:
        raise SystemExit(
            "完整模式需要 MinerU token，但 .env 里没有 MINERU_TOKEN。\n"
            "  1. 到 https://mineru.net 申请 API token\n"
            "  2. 在项目根目录 .env 里写 MINERU_TOKEN=你的token\n"
            "临时先用快速模式：python src/rag/ingestion/loader.py --flash"
        )
    return MinerU(token=settings.mineru_token)


def parse_one(client: MinerU, path: Path, full: bool, model: str):
    """解析单个文件。完整模式需显式开启 OCR、公式与表格识别，否则这些能力默认关闭。

    HTML 系文件不传 model：SDK 会根据后缀自动切换为 MinerU-HTML；若显式传入
    vlm，将覆盖该推断，导致 HTML 按通用文档解析。
    """
    if not full:
        return client.flash_extract(str(path), timeout=300)
    kw = dict(ocr=True, formula=True, table=True, language="ch", timeout=TIMEOUT)
    if path.suffix.lower() in HTML_SUFFIXES:
        return client.extract(str(path), **kw)
    return client.extract(str(path), model=model, **kw)


def main() -> None:
    ap = argparse.ArgumentParser(description="文档 → markdown（MinerU）")
    ap.add_argument("--flash", action="store_true", help="用 flash 快速模式")
    ap.add_argument("--model", default=settings.mineru_model,
                    choices=["vlm", "pipeline", "html"], help="完整模式的解析模型")
    args = ap.parse_args()

    full = not args.flash and settings.mineru_full
    OUT.mkdir(parents=True, exist_ok=True)

    files, skipped = collect_sources(RAW)
    if not files:
        allow = " ".join(sorted(s.lstrip(".") for s in MINERU_SUFFIXES))
        raise SystemExit(
            f"没有找到可解析的文件：{RAW}\n"
            f"  支持的格式：{allow}\n"
            f"  纯文本（txt/md/rst/tex）MinerU 不解析，直接读原文即可。"
        )
    if skipped:
        print(f"跳过 {len(skipped)} 个不支持的格式：")
        for p in skipped[:10]:
            print(f"  - {p.relative_to(RAW)}")
        if len(skipped) > 10:
            print(f"  ... 另有 {len(skipped) - 10} 个")

    client = build_client(full)
    print(f"模式 {'完整 ' + args.model if full else 'flash'}，{len(files)} 份文档")

    done, failed = [], []
    total = len(files)
    used: set[Path] = set()

    for i, p in enumerate(files, 1):
        for attempt in range(1, RETRY + 1):
            try:
                result = parse_one(client, p, full, args.model)
                if not result.markdown:
                    raise RuntimeError("服务端返回空内容")
                # 输出保留类别子目录：build/parsed/<category>/x.md。
                # 类别通过目录结构传递给 splitter，无需额外的映射文件。
                cat = category_of(p, RAW)
                dest = OUT / cat / f"{p.stem}.md"
                # 同一文档存在多种格式（如 x.pdf 与 x.docx）时 stem 相同，后者
                # 追加原后缀，避免静默覆盖前一份解析结果
                if dest in used:
                    dest = OUT / cat / f"{p.stem}.{p.suffix.lstrip('.').lower()}.md"
                used.add(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                result.save_markdown(str(dest))
                print(f"[{i}/{total}] {cat}/{p.name:<34} "
                      f"{len(result.markdown):>5} 字")
                done.append(p.name)
                break
            except Exception as e:
                err = str(e)
                kind = _retry_kind(err)
                if kind and attempt < RETRY:
                    wait = (BACKOFF if kind == "rate" else TRANSIENT) * attempt
                    label = "触发限速" if kind == "rate" else "网关抖动"
                    print(f"[{i}/{total}] {p.name} {label}，{wait}s 后重试"
                          f"（{attempt}/{RETRY - 1}）")
                    time.sleep(wait)
                    continue
                print(f"[{i}/{total}] {p.name} 失败: {err[:150]}")
                failed.append((p.name, err[:150]))
                break

        if i < total:
            time.sleep(GAP)

    print(f"\n完成 {len(done)}/{total}，失败 {len(failed)}")
    for name, err in failed:
        print(f"  - {name}: {err}")


if __name__ == "__main__":
    main()
