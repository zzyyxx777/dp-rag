"""将解析后的 markdown 按小节切分为可入库 chunk 的切分模块。

处理流程：表格线性化 → 标题层级归一 → 零宽字符清理 → 全角数字与字母转半角 →
PII 脱敏 → 日期格式归一 → 移除溯源小节 → 按 `##` 切分 → 伪标题降级 →
短块合并 → 超长块二次切分 → 前缀注入。

切分前后各设一道校验：
    - 进入 `split_doc` 前执行文档体检，正文过短或乱码过多时隔离，不进入切分与入库；
    - 全部切分完成后执行精确去重，内容完全相同的块仅保留首次出现；正文相同但前缀
      不同的块仅输出告警，不删除。

用法：
    python src/rag/ingestion/splitter.py                        # 使用配置中的参数
    python src/rag/ingestion/splitter.py --chunk-size 1000 --overlap 200
    python src/rag/ingestion/splitter.py --out /tmp/try.jsonl   # 试用参数，不覆盖产物

切分逻辑与语料无关，尺寸参数来自 ChunkProfile（见 rag/config/chunking.py）。
更换语料只需调整参数；仅当文档标题体系或文件名约定发生变化时，才需修改本文件中
parse_meta 等领域相关代码。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from langchain_text_splitters import MarkdownHeaderTextSplitter

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rag.config import ChunkProfile, build_profile, category_of, settings

DATA = Path(__file__).resolve().parents[3] / "src" / "data"
BUILD = DATA / "build"
PARSED = BUILD / "parsed"

# ---------------------------------------------------------------------------
# 券号
# ---------------------------------------------------------------------------
# 规范写法：`V` + 9 位数字，定长 10（与 orders 的 10 位 id 宽度一致）。
# 解析层负责归一：文件名前缀写作 `V000000001`、`000000001`、`1`、`01` 均可识别，
# 入库与写入 payload 时统一采用规范写法。
#
# 券号格式仅在此处定义。表、Milvus payload 与 `chunk_id` 均取自
# `meta["serial"]`，修改格式时只需修改此处并重建，不应在其他位置重复定义。
VOUCHER_ID_WIDTH = 9
VOUCHER_ID_RE = re.compile(r"^[Vv]?\s*0*(\d{1,9})$")


def normalize_voucher_id(raw: str) -> str:
    """将任意写法归一为 `V` + 9 位数字；无法解析出数字时返回空串。"""
    m = VOUCHER_ID_RE.match(str(raw).strip())
    return f"V{m.group(1).zfill(VOUCHER_ID_WIDTH)}" if m else ""


# 券号映射：由券池导入脚本写出（`settings.voucher_id_map_path`），切分时据此覆写
# `serial`，使 chunk 的券号与券表主键一致——按券号过滤检索、`run_cover` 覆盖、
# 套餐明细索引都依赖这一致性。`doc_id` / `chunk_id` 仍取文件名，评测金标（文档级）
# 不受影响。
#
# 文件含三段：`vouchers`（语料原始券号 `V` + 9 位 → Java 券号）、`native`（导入前
# 已存在的券号 → 自身）、`seckill`（最终券号中属于秒杀券的列表）。
_MAP_CACHE: dict | None = None


def _load_map() -> dict[str, Any]:
    """读取映射文件整体。文件缺失、解析失败或结构不符时返回空字典。"""
    global _MAP_CACHE
    if _MAP_CACHE is None:
        try:
            data = json.loads(
                Path(settings.voucher_id_map_path).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError):
            data = {}
        _MAP_CACHE = data if isinstance(data, dict) else {}
    return _MAP_CACHE


def voucher_id_map() -> dict[str, str]:
    """券号映射：合并 `vouchers`（语料原始券号）与 `native`（既有券号）。"""
    data = _load_map()
    out: dict[str, str] = {}
    for key in ("vouchers", "native"):
        for k, v in (data.get(key) or {}).items():
            out[str(k)] = str(v)
    return out


def seckill_serials() -> set[str]:
    """最终券号中属于秒杀券的集合（由导入脚本按优惠力度判定）。"""
    return {str(s) for s in (_load_map().get("seckill") or [])}


# 原生券条款文档的文件名前缀标记，见 `resolve_serial`。
_NATIVE_MARK = "native-"


def resolve_serial(raw: str) -> str:
    """把文件名里的券号前缀解析为最终券号（Java 侧 `tb_voucher.id`）。

    原生券（导入前就存在于 `tb_voucher` 的券）的条款文档，文件名前缀带
    `native-` 标记，例如 `native-10_103茶餐厅_100元代金劵.md`。**标记不可省略**：
    语料原始券号用两位序号命名（`10_湊湊…`），与原生券号 `10` 归一后都是
    `V000000010`，靠查找顺序无法区分，撞名会让两篇文档共用一个券号。

    其余前缀归一为 `V` + 9 位后查映射；未命中时返回归一后的原始券号——这不是静默
    降级：券表里查不到该券号时按券号过滤的检索会零命中，由 `indexer` 的校验与
    评测的 `db_ok` 核查暴露，而不是在切分阶段猜测。
    """
    s = str(raw or "").strip()
    m = voucher_id_map()
    if s.startswith(_NATIVE_MARK):
        vid = s[len(_NATIVE_MARK):].strip()
        return m.get(vid, vid)
    legacy = normalize_voucher_id(s) or s
    return m.get(legacy, legacy)


# 正文中的编号行（券号 / 店铺编号 / 订单号）。编号由 `serial` 与数据库主键承载，
# 正文不再保留：旧编号（`V`/`S`/`O` + 9 位）与 Java 侧数字主键不一致，留在正文里
# 会被模型照抄进答案，也会污染 BM25 词表。仅匹配「整行只有一个编号」的写法，
# 避免误删带其他信息的行。
_ID_LINE = re.compile(
    r"^[ \t]*(?:\\?[-*]\s*)?(?:券号|店铺编号|店铺号|订单号)\s*[:：]\s*[A-Za-z]?\d{1,20}[ \t]*$",
    re.M,
)


def strip_id_lines(text: str) -> str:
    """移除正文中的编号行，返回新文本。"""
    return _ID_LINE.sub("", str(text or ""))


# ---------------------------------------------------------------------------
# 标题合法性
# ---------------------------------------------------------------------------
TABLE_RE = re.compile(r"<table.*?</table>", re.S | re.I)
HEADING_RE = re.compile(r"^#{1,6}\s+", re.M)

# 日期写法归一：将 `2026年3月31日`、`2026.03.31`、`2026/3/31` 统一为 `2026-03-31`。
# 仅调整格式，不改变语义。原因：答案需要将有效期原文与“今天”比较，模型读取
# “即日起至2026.03.31”时需自行解析多种分隔符，`verify` 的日期比对也需先归一才能
# 匹配；同一语料混用多种写法时，BM25 会将 `2026.03.31` 与 `2026-03-31` 切分为
# 两组不同 token。分隔符字符类不包含 `-`，因此归一后的字符串再次处理不会被二次
# 替换（幂等）。
DATE_RE = re.compile(r"(20\d{2})\s*[年./]\s*(\d{1,2})\s*[月./]\s*(\d{1,2})\s*日?")


def normalize_dates(text: str) -> str:
    """将中文、点号、斜杠写法的日期统一为 `YYYY-MM-DD`。"""
    return DATE_RE.sub(
        lambda m: f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}", text
    )


def normalize_width(text: str) -> str:
    """将全角数字与字母转换为半角，标点保持原样。

    该处理需在入库前完成：分词迁移至 Milvus analyzer 后，analyzer 不包含 NFKC
    归一能力（仅有处理西欧重音的 ascii_folding）。PDF 解析出的“满１００减１２”与
    “满100减12”在倒排索引中属于两组不同 token，查询无法匹配。分词不再位于
    应用层，因此归一化需前置到切分阶段。

    未采用 `unicodedata.normalize("NFKC")` 的原因：NFKC 会同时将中文标点转换为
    半角（如“，”转为“,”、“：”转为“:”），影响正文可读性，而分词并不需要这一步。
    此处仅转换全角数字与全角字母，覆盖 PDF 中常见的全角字符范围，同时保持源文本可读。
    """
    table = {code: code - 0xFEE0 for code in range(0xFF10, 0xFF1A)}      # ０-９
    table.update({code: code - 0xFEE0 for code in range(0xFF21, 0xFF3B)})  # Ａ-Ｚ
    table.update({code: code - 0xFEE0 for code in range(0xFF41, 0xFF5B)})  # ａ-ｚ
    return text.translate(table)


# 不可见字符：零宽空格、零宽连接、零宽非连接、方向标记、BOM、软连字符。
# PDF 与网页解析文本中较常见，进入 jieba 后可能生成独立 token 或切断词语；
# 分词位于服务端，analyzer 不会清理这类字符。移除后不影响文本可读性。
_INVISIBLE = dict.fromkeys(map(ord, "\u200b\u200c\u200d\u200e\u200f\ufeff\u00ad"), None)


def strip_invisible(text: str) -> str:
    """移除零宽字符与软连字符。"""
    return text.translate(_INVISIBLE)


# ---------------------------------------------------------------------------
# 解析产物体检
# ---------------------------------------------------------------------------
# 设置该检查的原因：raw 目录包含网页与 PDF，解析质量差异较大。曾出现 3.9MB 的
# 网页仅解析出 68 字（正文为 JS 渲染），以及 1200 字但无任何 `##` 标题的网页。
# 此类产物若直接进入切分并入库，会表现为检索不到结果，容易被误判为召回问题，
# 实际原因是上游解析未获得有效正文。
#
# `##` 数量仅作告警，不作拦截。网页本身常无小节标题，切分仍可通过超长块二次切分
# 处理；若将其作为硬性门槛会误隔离整批 HTML 文档。
#
# 字数阈值仅作告警，不作拦截。若将 `MIN_DOC_CHARS = 200` 作为硬性拦截条件，
# 会误隔离正文 156–185 字的真实 PDF 条款（如 43/60/61/77/84 号文档），这些文档
# 券号、店铺编号、价格、有效期均完整，属于“短条款”而非解析失败。200 基于 HTML
# 长文体量设定，不适用于仅十余行的条款类 PDF。
#
# 当前判据以结构证据为主：券面区块是否包含“券号：<编号>”。该行在源文件中必然
# 存在（PDF 正文与 HTML 模板均包含），解析成功即可提取，解析失败才会缺失。该
# 依据比字数更能说明文档可用性，因为下游 `serial` 为必要依赖，缺少券号的块即使
# 入库也无法匹配券表。编号既可以是语料原始写法（`V` + 9 位），也可以是 Java 侧
# 主键（纯数字，原生券的条款文档用这种写法）。
MIN_DOC_CHARS = 200          # 仅用于提示“长度偏短、疑似异常”，不作拦截
MAX_BAD_RATIO = 0.02         # U+FFFD 替换符占比超过 2% 视为编码坏了

_SERIAL_LINE = re.compile(r"券号[:：]\s*([A-Za-z]?\d{1,20})")
# 券文档的共性特征。不应写死字段名：“使用须知”属于特定模板的叫法，实际团购页
# 使用“团购券详情”“每人限购”“购买后30天内有效”“A/B 可选”等表述。硬编码字段
# 清单会在更换站点模板时误判，例如 48/86/89 号 400–1200 字的完整团购页会因此
# 被拦截。
#
# 因此按语义判断：解析出正文的券页面至少命中以下类别之一：
#   价格/面额（¥、元、抢、团购、抵）
#   有效期（有效、过期、可用期）
#   限用（限用、限购、每人、最多、次数）
#   适用范围（门店、通用、可用）
# 仅剩标题残片的文档（如 93 号）不会命中上述任何类别，属于需要拦截的情况。
_STRUCT_SIGNALS = {
    "面额": re.compile(r"[¥￥]|元|抢|团购|抵"),
    "有效期": re.compile(r"有效|过期|可用期|使用期|截止"),
    "限用": re.compile(r"限用|限购|每人|最多|次数|限\d+张"),
    "范围": re.compile(r"门店|通用|可用|适用|范围|分店"),
}


def _structure_hits(body: str) -> list[str]:
    """返回正文命中的特征类别名称列表。"""
    return [k for k, pat in _STRUCT_SIGNALS.items() if pat.search(body)]


def inspect_doc(text: str) -> tuple[list[str], list[str]]:
    """检查文档解析质量，返回（阻断原因列表, 警告列表）。阻断原因非空时不切分该文档。

    拦截条件共两条，均不依赖文档篇幅：
    1. 乱码过多（U+FFFD 占比超过阈值），说明编码异常，提取文本不可用；
    2. 既无券号，也无任何券文档特征（面额、有效期、限用、范围），仅剩标题或
       导航残片，不属于可用券页面。
    """
    blocks: list[str] = []
    warns: list[str] = []
    body = text.split("## 来源")[0]
    chars = len(body.strip())

    bad = body.count("\ufffd")
    if chars and bad / chars > MAX_BAD_RATIO:
        blocks.append(f"替换符 {bad} 个，占 {bad / chars:.1%}（> {MAX_BAD_RATIO:.0%}）")
    elif bad:
        warns.append(f"有 {bad} 个替换符，未超阈值但建议核对原文")

    has_serial = bool(_SERIAL_LINE.search(body))
    hits = _structure_hits(body)
    # 标题行本身可能包含“220元”“不限张数”等词，单行文档也会命中特征。实际判据
    # 在于是否存在正文：去除首个标题行后是否仍有实质内容（如 93 号仅剩一行）。
    rest = "\n".join(
        ln for ln in body.splitlines()[1:] if ln.strip()
    ) if body.splitlines() else ""
    if not has_serial and len(body.strip()) < MIN_DOC_CHARS and len(rest) < 40:
        # 仅有标题、无任何券要素，判定为未解析出正文
        blocks.append(
            f"正文仅 {chars} 字且去掉标题后剩 {len(rest)} 字，"
            f"无券号、无实质条款，疑似只解析出标题"
        )
    elif not has_serial and not hits:
        blocks.append(
            f"正文 {chars} 字但无券号、无任何券要素（面额/有效期/限用/范围），"
            f"疑似只解析出标题"
        )
    elif not has_serial:
        # 有券要素但无券号：通常为 HTML 页面未提供券号，仍可入库参与检索，
        # 但下游按券号匹配券表会失败。该情况属于数据缺口，仅告警不拦截。
        warns.append(f"无券号（命中 {'/'.join(hits)}），检索可用、按券号匹配不可用")
    elif len(hits) < 2:
        # 有券号但要素单薄：可能条款被截断，值得看一眼
        warns.append(f"券要素偏少（仅 {'/'.join(hits) or '无'}），建议核对条款是否完整")

    if chars < MIN_DOC_CHARS:
        warns.append(f"正文仅 {chars} 字（< {MIN_DOC_CHARS}），短但有结构，按短条款处理")
    heads = sum(1 for ln in body.splitlines() if ln.startswith("## "))
    if heads < 2:
        warns.append(f"只有 {heads} 个小节标题，结构层可能失效（靠超长二次切兜底）")
    return blocks, warns


SPLITTER = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("##", "section")],
    strip_headers=False,       # 标题留在正文里，块自解释
)


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    shop: str
    voucher_name: str
    voucher_type: str      # 日常券 / 秒杀券
    form: str             # 满减券 / 套餐券
    section: str
    serial: str = ""
    page: int = 1
    category: str = ""    # 语料类别，由 raw/ 下的子目录决定

    @property
    def chars(self) -> int:
        return len(self.text)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["chars"] = self.chars
        return d


# ---------------------------------------------------------------------------
# PII 脱敏
# ---------------------------------------------------------------------------
# 规则顺序有约束：身份证必须排在银行卡之前。18 位身份证同样落在 16-19 位数字
# 区间，先替换为含 * 的字符串后，银行卡规则不会再次命中。
#
# 不处理姓名与地址：中文姓名缺乏可靠正则，强行匹配会误伤菜品名与店名，导致检索时
# 店名变为“***”，效果劣于不脱敏。企业 400 电话不在规则范围内（不以 1[3-9] 开头），
# 券规则中的咨询电话可以保留。
PII_RULES = (
    # 手机号 13812345678 → 138****5678
    (re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)"),
     lambda m: m.group()[:3] + "****" + m.group()[-4:]),
    # 身份证 18 位（末位可 X）/ 15 位 → 保留前 6 后 4
    (re.compile(r"(?<!\d)(?:\d{17}[\dXx]|\d{15})(?!\d)"),
     lambda m: m.group()[:6] + "*" * (len(m.group()) - 10) + m.group()[-4:]),
    # 银行卡 16-19 位 → 保留前 4 后 4
    (re.compile(r"(?<!\d)\d{16,19}(?!\d)"),
     lambda m: m.group()[:4] + " **** " + m.group()[-4:]),
    # 邮箱 abc@x.com → a***@x.com
    (re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
     lambda m: m.group()[0] + "***@" + m.group().split("@", 1)[1]),
    # 固话 010-12345678 → 010-****5678
    (re.compile(r"(?<!\d)(0\d{2,3})-(\d{7,8})(?!\d)"),
     lambda m: m.group(1) + "-****" + m.group(2)[-4:]),
)


def mask_pii(text: str) -> str:
    """对正文中的个人身份信息进行脱敏。该函数在表格线性化之后调用，因此表内数据同样覆盖。

    仅处理可确定性识别的格式（号码类），不处理姓名、地址等需要 NER 的内容。
    """
    if not settings.mask_pii:
        return text
    for pattern, repl in PII_RULES:
        text = pattern.sub(repl, text)
    return text


# ---------------------------------------------------------------------------
# 表格
# ---------------------------------------------------------------------------
def linearize_table(html: str) -> str:
    """将单列或多列 HTML 表格转换为逐行键值文本。

    Flash 对无线框表格输出 colspan=1 的单格，列信息仅通过空格对齐体现，此处按
    连续 2 个及以上空格还原列；真实多列 td 表格则直接按单元格提取。
    """
    rows: list[tuple[list[str], bool]] = []
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S | re.I):
        cells: list[str] = []
        has_th = False
        # 同时识别 td 与 th，并记录该行是否为表头。Excel 解析出的表头为 <th>，
        # 若仅匹配 td 会丢失整行字段名，导致后续数据缺少列名。
        for m in re.finditer(r"<t([dh])[^>]*>(.*?)</t\1>", tr, re.S | re.I):
            if m.group(1).lower() == "h":
                has_th = True
            cells.append(re.sub(r"<[^>]+>", "", m.group(2)).strip())
        if not cells:
            continue
        if len(cells) == 1:
            cells = [c for c in re.split(r"\s{2,}", cells[0]) if c]
        rows.append(([re.sub(r"\s+", " ", c).strip() for c in cells], has_th))

    if not rows:
        return ""

    # 存在 th 表头时按字段名配对。数据表列序无统一约定，按列序硬编码会错位，
    # 例如 4 列的“券名/面额/门槛/有效期”被当作 3 列套餐明细处理，第 4 列丢失。
    header: list[str] = []
    if rows[0][1] and len(rows[0][0]) >= 2:
        header = rows[0][0]
        rows = rows[1:]

    # 无 th 时的表头判定：仅在可明确识别时跳过首行，避免误删参数表（首行即为数据）
    if not header:
        head = rows[0][0]
        is_header = (len(head) >= 3 and "套餐内容" in head[0]) or \
                    ("可以用" in head[0] and "不可以" in "".join(head))
        if is_header:
            rows = rows[1:]

    out: list[str] = []
    for cols, _ in rows:
        if header:
            pairs = [f"{h}={v}" for h, v in zip(header, cols) if v]
            if pairs:
                out.append("- " + "，".join(pairs))
            continue
        # 列内容串位修正：名称末尾粘连份数、末列末尾粘连括号内文字
        # 示例：['手冲咖啡（美式／拿铁任2杯', '44元选）']
        if len(cols) == 2:
            m_qty = re.search(r"(\d+[杯份碗个块])$", cols[0])
            m_tail = re.fullmatch(r"(\d+元)(.+)$", cols[1])
            if m_qty and m_tail:
                cols = [cols[0][:m_qty.start()] + m_tail.group(2),
                        m_qty.group(1), m_tail.group(1)]

        if len(cols) >= 3:
            # 仅当第三列确为价格时，才套用“菜品：份数，原价X”的套餐明细模板。
            # 时刻表、对比表同样为 3 列，套用该模板会将“21:30 后闭店”写成
            # “原价21:30 后闭店”，产生错误字段。
            if re.fullmatch(r"\d+\s*元", cols[2]):
                out.append(f"- {cols[0]}：{cols[1]}，原价{cols[2]}")
            else:
                out.append("- " + "，".join(c for c in cols if c))
        elif len(cols) == 2:
            sep = " ｜ " if ("√" in cols[0] or "×" in cols[0]) else "："
            out.append(f"- {cols[0]}{sep}{cols[1]}")
        elif cols:
            out.append(f"- {cols[0]}")
    return "\n".join(out)


def replace_tables(text: str) -> str:
    """将表格就地线性化，不额外添加 ## 标题，避免原文档已有标题时产生重复标题。"""
    return TABLE_RE.sub(lambda m: "\n\n" + linearize_table(m.group(0)) + "\n\n", text)


def strip_provenance(text: str) -> str:
    """移除文末的 `## 来源` 小节。

    该小节属于流水线溯源信息（抓取 URL、抓取日期、免责声明），并非券面内容：
    用户查询不会涉及其内容，但检索会将其作为候选召回。语料中 96 篇有 84 篇包含
    该小节，每节独立成块（约 98 字），在 `top_k=5` 时会占用一个名额，压缩有效条款
    的召回空间。

    判定依据不是“是否像噪声”，而是该段文本按构造不属于正文——`inspect_doc`
    同样以 `text.split("## 来源")[0]` 提取正文。此处复用同一约定，使切分与体检
    对“哪部分属于正文”的判断保持一致。

    仅处理最后一个来源小节：语料中 84 篇的来源小节均位于文末（其后没有其他 `##`），
    因此不会误删中间小节。若将来出现位于中间的来源小节，当前行为为“从来源小节
    删除至文末”，以避免保留仅含 URL 的块。
    """
    m = None
    for m in re.finditer(r"^##\s*来源\s*$", text, re.M):
        pass
    return text[:m.start()].rstrip() if m else text


# ---------------------------------------------------------------------------
# 切分
# ---------------------------------------------------------------------------
def is_real_heading(title: str, voucher_name: str, profile: ChunkProfile) -> bool:
    """判断一个 ## 是真实小节标题，还是被误标为标题的正文。

    通用规则（适用于任何语料）：长度需在区间内、不以句末标点结尾、不为纯数字串。
    优惠券专属规则（仅在 profile 配置白名单时启用）：面额行、时刻行、3 字以内的
    事件标签一律降级，其余候选必须命中白名单词。
    法律与公文语料无白名单，标题通过“第X章/第X条”等编号结构成立，通用规则即可放行。
    """
    t = title.strip()
    # 券名一定是真实标题。由于警示语可能排在券名之前、券名与面额可能粘连为一行，
    # 不能通过“是否为第一个标题”判断，需与文件名解析出的券名比对。
    if voucher_name and (t == voucher_name or t.startswith(voucher_name)):
        return True
    if not 2 <= len(t) <= profile.heading_max_len:
        return False
    if t[-1] in "。！？；，":
        return False
    if re.fullmatch(r"[\d\s:：.．元份杯碗张%]+", t):
        return False

    if not profile.heading_whitelist:
        return True

    if len(t) <= 3:
        # 优惠券语料中最短的真实标题为“使用须知”“券面参数”等 4 字词，
        # 3 字以内通常为“开抢”“券失效”等事件标签
        return False
    if re.search(r"\d+\s*元", t):            # 面额行：满100元减12元 / 券后98元立省70元
        return False
    if re.search(r"\d{1,2}[:：]\d{2}", t):   # 时刻行：仅限当日 21:00 至 24:00 核销
        return False
    return any(k in t for k in profile.heading_whitelist)


def merge_small(blocks: list[dict], min_chunk: int) -> list[dict]:
    """将短块向后合并，用于收拢时刻表经切分后产生的 10:30、开抢、午市开始等碎片块。"""
    out: list[dict] = []
    for b in blocks:
        if out and len(out[-1]["content"]) < min_chunk:
            out[-1]["content"] += "\n" + b["content"]
            out[-1]["section"] = out[-1]["section"] or b["section"]
        else:
            out.append(dict(b))

    # 末尾短块仅在“没有独立标题”时并入前一块。法律条文中的“第四章 附则”
    # 可能仅有一句“本条例自公布之日起施行”，带标题说明其属于独立章节，若合并进
    # 上一章会丢失“附则”这一层级指代。优惠券语料的末尾块均带标题且长度远超
    # min_chunk，该限制对其无影响。
    if (len(out) > 1 and len(out[-1]["content"]) < min_chunk
            and not out[-1]["section"]):
        out[-2]["content"] += "\n" + out[-1]["content"]
        out.pop()
    return out


def split_sections(text: str, profile: ChunkProfile, voucher_name: str = "",
                   merge_floor: int | None = None) -> list[dict]:
    """`merge_floor` 为碎片合并下限，默认为 `profile.min_chunk`。

    该参数需单独传入的原因：`split_sections` 在拼接前缀之前执行，比较的是纯正文
    长度；下游越界检查（`main` 中对应逻辑）比较的是含前缀总长度，其下限为
    `min_chunk + 30`。若两侧下限不一致，正文长度 30–40 字的块可能同时无法通过
    两项检查：合并阶段认为其长度足够，越界检查认为其过短。语料中曾出现 12/15/28/66/69
    等块在 57–62 字区间反复越界。传入调整后的下限可使合并与校验采用同一标准。
    """
    docs = SPLITTER.split_text(text)
    blocks: list[dict] = []
    for d in docs:
        section = (d.metadata.get("section") or "").strip()
        content = d.page_content.strip()
        if voucher_name and section.startswith(voucher_name):
            section = voucher_name          # 标题粘连面额时，section 仅保留券名
        elif section and not is_real_heading(section, voucher_name, profile):
            # 伪标题降级为正文：先移除正文中残留的 ## 标题行，再以分隔符引出，
            # 避免出现“午市开始：## 午市开始”这类重复内容
            content = re.sub(rf"^#{{1,6}}\s*{re.escape(section)}\s*\n?", "",
                             content, count=1).strip()
            # 面额类伪标题（满100元减12元）后接字段列表，使用换行更合适；
            # 事件类伪标题（开抢/午市开始）后接说明句，使用冒号
            sep = "\n" if re.search(r"\d+\s*元", section) else "："
            content = f"{section}{sep}{content}".strip() if content else section
            section = ""
        blocks.append({"section": section, "content": content})
    floor = profile.min_chunk if merge_floor is None else merge_floor
    return merge_small([b for b in blocks if b["content"]], floor)


SENT_END = "。！？；!?;\n"


def _split_by_sentence(text: str, size: int) -> list[str]:
    """将超长段落拆分为句子级单元；单句仍超过 size 时按字符截断（最终兜底）。"""
    units: list[str] = []
    for s in re.split(r"(?<=[。！？；!?;])", text):
        s = s.strip()
        while len(s) > size:
            units.append(s[:size])
            s = s[size:].strip()
        if s:
            units.append(s)
    return units


def _tail_overlap(text: str, n: int) -> str:
    """取块尾 n 字作为下一块的开头，并回退到最近的句首，避免出现半句重叠。"""
    if n <= 0 or len(text) <= n:
        return ""
    seg = text[-n:]
    for i, ch in enumerate(seg):
        if ch in SENT_END:
            rest = seg[i + 1:].strip()
            if rest:
                return rest
    return seg.strip()


def split_long(block: dict, profile: ChunkProfile, budget: int | None = None) -> list[dict]:
    """对超过 chunk_size 的块进行二次切分，相邻块共享 overlap 字。

    切分优先级：先按空行段落装箱；段落仍超长时降级为句子级切分；句子仍超长时
    按字符截断。重叠内容取上一块尾部最后一个完整句；若加入后超出块大小上限则
    放弃重叠，优先保证不因前缀超出上限。

    budget 为正文可用预算（chunk_size 减去前缀占用），未传入时使用 chunk_size。
    """
    size = budget if budget and budget > 0 else profile.chunk_size
    if len(block["content"]) <= size:
        return [block]

    units: list[str] = []
    for p in block["content"].split("\n\n"):
        p = p.strip()
        if not p:
            continue
        units.extend([p] if len(p) <= size else _split_by_sentence(p, size))

    parts: list[str] = []
    cur = ""
    for u in units:
        if cur and len(cur) + len(u) + 2 > size:
            parts.append(cur)
            carry = _tail_overlap(cur, profile.overlap)
            fits = carry and len(carry) + len(u) + 2 <= size
            cur = f"{carry}\n\n{u}".strip() if fits else u
        else:
            cur = f"{cur}\n\n{u}".strip()
    if cur:
        parts.append(cur)

    return [{"section": block["section"], "content": p} for p in parts]


# ---------------------------------------------------------------------------
# 元数据与前缀
# ---------------------------------------------------------------------------
# “满减券 / 套餐券”的判别。不能仅匹配“套餐”二字：仅以 `"套餐" in name` 为规则
# 时，会将 18 张套餐券误判为满减券，例如“2人餐”“双人餐”“双人尝鲜餐”
# “3-4人豪华餐”均不包含“套餐”。这类名称含“餐”字，售卖内容为搭配好的菜品，
# 本质上属于套餐；而“80团100元代金券”“8.3折饮品券”等属于面额券。
#
# 语料统计：90 张券中含“餐”的 37 张均为套餐券，不含“餐”的 53 张均为面额券，
# 两类无交叉。因此判据为是否含“餐”字，不额外枚举“双人/单人/2人”等写法，枚举
# 会遗漏“2到3人”“2大1小”“多人”等情况。若后续出现含“餐”但实为面额的券名
# （如“餐后甜点券”），再收窄规则。
_PACKAGE_HINT = re.compile(r"餐")


def classify_form(voucher_name: str) -> str:
    """根据券名判断券形态，返回 `套餐券` 或 `满减券`。"""
    return "套餐券" if _PACKAGE_HINT.search(voucher_name) else "满减券"


def parse_meta(stem: str, text: str) -> dict:
    """解析优惠券语料的元数据，文件名约定为 `券号_店简称_券名.md`。

    券号部分经 `resolve_serial` 解析为最终券号（Java 侧 `tb_voucher.id`）：文件名
    中的 `V000000001`、`000000001`、`01` 归一后查映射，原生券号（`1`、`10`）按
    原样查映射。`doc_id` 保留文件名原文，`chunk_id` 基于其构造；评测金标为文档级，
    不应因券号写法变化而全部重标。
    """
    serial_raw, shop_short, voucher_name = stem.split("_")
    m = re.search(r"本规则由(.+?)制定并公示", text)
    serial = resolve_serial(serial_raw)
    return {
        "doc_id": stem,
        "serial": serial,
        "shop": m.group(1).strip() if m else shop_short,
        "voucher_name": voucher_name,
        # 券是否秒杀是运营属性，券名关键词只是兜底（现有语料的券名都不含这些词，
        # 因此全部落在「日常券」）。导入脚本按优惠力度判定后把最终券号写入映射的
        # `seckill` 列表，此处优先采用，保证券池与条款前缀的类型一致。
        "voucher_type": (
            "秒杀券" if serial in seckill_serials()
            or re.search(r"秒杀|限时|清仓", voucher_name) else "日常券"
        ),
        "form": classify_form(voucher_name),
    }


def plain_meta(stem: str) -> dict:
    """处理无领域约定的语料，仅保留 doc_id，其余券字段置空。

    shop / voucher_name 属于优惠券 schema 的字段，法律条文等语料不存在对应概念。
    此处不构造替代值；此类语料入库应使用对应 schema，而非向券字段填入空串。
    """
    return {"doc_id": stem, "serial": "", "shop": "", "voucher_name": "",
            "voucher_type": "", "form": ""}


def make_prefix(meta: dict, profile: ChunkProfile) -> str:
    if not profile.inject_prefix:
        return ""
    parts = [meta["shop"], meta["voucher_name"],
             f'{meta["voucher_type"]}·{meta["form"]}']
    return "【" + " · ".join(p for p in parts if p) + "】"


# ---------------------------------------------------------------------------
def split_doc(path: Path, profile: ChunkProfile) -> list[Chunk]:
    raw = path.read_text(encoding="utf-8")
    meta = parse_meta(path.stem, raw) if profile.inject_prefix else plain_meta(path.stem)

    text = replace_tables(raw)
    text = HEADING_RE.sub("## ", text)          # 标题层级归一，仅保留标题标记
    text = strip_invisible(text)                # 清理零宽字符与软连字符，analyzer 不处理
    text = normalize_width(text)                # 全角数字与字母转半角
    text = mask_pii(text)                       # 表格已线性化，表内 PII 一并覆盖
    text = normalize_dates(text)                # 有效期日期统一为 YYYY-MM-DD
    # 溯源小节在切分前移除，使其不形成独立块，避免入库后再按内容判定为噪声。
    # 置于最后一步：前述表格、标题、日期处理不依赖该步骤，同时此处已可读取归一后的标题。
    text = strip_provenance(text)
    # 编号行整行移除（券号 / 店铺编号 / 订单号）。体检读的是原始文本（`inspect_doc`
    # 依赖正文中的券号行判断解析是否完整），因此该步骤放在体检之后、切分之前。
    text = strip_id_lines(text)

    prefix = make_prefix(meta, profile)
    # 前缀会拼入每块正文，切分预算需扣除其长度，否则正文达到上限时加前缀会越界
    budget = profile.chunk_size - (len(prefix) + 1 if prefix else 0)
    # 合并下限同样计入前缀长度，与 main 中越界检查的 floor 保持一致
    merge_floor = profile.min_chunk + (len(prefix) + 1 if prefix else 0)

    blocks = split_sections(text, profile, meta["voucher_name"], merge_floor)
    blocks = [b for blk in blocks for b in split_long(blk, profile, budget)]

    chunks = []
    for i, b in enumerate(blocks):
        # 优惠券首块为券面信息（券名、面额、限领、套餐明细），为其设置语义标签，
        # 避免 payload 中 section 为空。其他语料无此约定，保持为空。
        section = b["section"] or ("券面信息" if i == 0 and prefix else "")
        chunks.append(Chunk(
            chunk_id=f'{meta["doc_id"]}#{i}',
            doc_id=meta["doc_id"],
            text=f'{prefix}\n{b["content"]}' if prefix else b["content"],
            shop=meta["shop"], voucher_name=meta["voucher_name"],
            voucher_type=meta["voucher_type"], form=meta["form"],
            section=section, serial=meta["serial"],
            category=profile.category,
        ))
    return chunks


def main() -> None:
    ap = argparse.ArgumentParser(description="markdown → chunks.jsonl")
    ap.add_argument("--chunk-size", type=int, help="单块上限（字符），默认读配置")
    ap.add_argument("--overlap", type=int, help="二次切分时的重叠字数，默认读配置")
    ap.add_argument("--min-chunk", type=int, help="碎片合并阈值，默认读配置")
    ap.add_argument("--parsed", type=Path, default=PARSED, help="md 来源目录")
    ap.add_argument("--out", type=Path, default=None, help="输出 jsonl（默认读配置）")
    args = ap.parse_args()

    out_path = args.out or settings.chunks_path
    files = sorted(args.parsed.rglob("*.md"))
    if not files:
        raise SystemExit(f"没有找到 md：{args.parsed}")

    all_chunks: list[Chunk] = []
    blocked: list[tuple[str, list[str]]] = []       # 体检未通过、未切分的文档
    warned: list[tuple[str, list[str]]] = []        # 可切分但存在告警、需核对的文档
    print(f"{'类别':<10}{'文档':<24}{'块数':>4}  字数分布 / 小节")
    print("-" * 100)
    for f in files:
        # 类别取自 build/parsed/<category>/ 的目录结构，参数按类别分派
        cat = category_of(f, args.parsed)
        prof = build_profile(cat, args.chunk_size, args.overlap, args.min_chunk)

        # 体检在切分之前执行：正文未解析出的文档切分后仍为无效块，并会污染倒排索引。
        # 拦截依据为正文结构与乱码比例，`##` 数量仅告警（网页通常无小节标题）。
        reasons, warns = inspect_doc(f.read_text(encoding="utf-8"))
        if reasons:
            blocked.append((f.name, reasons))
            print(f"{cat:<10}{f.stem[:22]:<24}{'隔离':>4}  {'；'.join(reasons)}")
            continue
        if warns:
            warned.append((f.name, warns))

        chunks = split_doc(f, prof)
        all_chunks.extend(chunks)
        sizes = [c.chars for c in chunks]
        secs = " | ".join(c.section or "(无标题)" for c in chunks)
        print(f"{cat:<10}{f.stem[:22]:<24}{len(chunks):>4}  {sizes}  {secs}")

    sizes = [c.chars for c in all_chunks]
    print("-" * 100)
    if not all_chunks:
        # 全部文档被体检隔离时进入此分支：避免后续 min() 调用失败，也不写出空 jsonl，
        # 因为空 chunks.jsonl 会使 indexer 认为流程已执行但没有数据。
        raise SystemExit(
            f"没有任何文档通过体检，未生成 chunks。\n"
            f"  隔离 {len(blocked)} 篇，原因见上。先修 raw 的解析，再回来切分。"
        )
    print(f"合计 {len(all_chunks)} 块，平均 {len(all_chunks)/len(files):.1f} 块/份，"
          f"字数 {min(sizes)}–{max(sizes)}，中位 {sorted(sizes)[len(sizes)//2]}")

    # ---------------------------------------------------------------------
    # 精确去重：同一段内容在库中出现两次会导致 RRF 两路名次偏高并浪费召回名额。
    # 仅按完整块文本（含前缀）判等，避免误删。
    #
    # “正文相同但前缀不同”不删除，仅告警：通常为同一页面被两个券名引用
    # （raw 中存在 md5 相同的两份文件），删除任一份都可能导致券信息缺失，需人工核对，
    # 不应由切分器自动决定。
    # ---------------------------------------------------------------------
    seen: dict[str, str] = {}
    deduped: list[Chunk] = []
    dropped: list[tuple[str, str]] = []
    for c in all_chunks:
        key = hashlib.sha1(c.text.encode("utf-8")).hexdigest()
        if key in seen:
            dropped.append((c.chunk_id, seen[key]))
            continue
        seen[key] = c.chunk_id
        deduped.append(c)
    if dropped:
        print(f"\n精确重复块 {len(dropped)} 个（保留首见）")
        for dup, kept in dropped[:10]:
            print(f"  {dup} 与 {kept} 内容完全相同")

    body_seen: dict[str, str] = {}
    suspects: list[tuple[str, str]] = []
    for c in deduped:
        body = c.text.split("\n", 1)[1] if c.text.startswith("【") and "\n" in c.text else c.text
        key = hashlib.sha1(body.encode("utf-8")).hexdigest()
        prior = body_seen.get(key)
        if prior and prior != c.chunk_id:
            suspects.append((c.chunk_id, prior))
        else:
            body_seen[key] = c.chunk_id
    if suspects:
        print(f"\n疑似同一份内容被多张券引用 {len(suspects)} 处（未删除，建议核对语料）")
        for a, b in suspects[:10]:
            print(f"  {a} 与 {b} 正文相同，只有前缀不同")

    all_chunks = deduped

    # 输出各类别实际使用的参数配置
    for cat in dict.fromkeys(c.category for c in all_chunks):
        p = build_profile(cat, args.chunk_size, args.overlap, args.min_chunk)
        print(f"  [{cat}] chunk_size={p.chunk_size} overlap={p.overlap} "
              f"min_chunk={p.min_chunk} 前缀={'是' if p.inject_prefix else '否'}")

    # 前缀约 40 字，低于 min_chunk 的块通常为碎片。阈值按各类别实际参数计算。
    bad = []
    for c in all_chunks:
        p = build_profile(c.category, args.chunk_size, args.overlap, args.min_chunk)
        floor = p.min_chunk + (30 if p.inject_prefix else 0)
        if c.chars < floor or c.chars > p.chunk_size:
            bad.append((c, floor, p.chunk_size))
    print(f"越界块：{len(bad)}")
    for c, floor, cap in bad:
        print(f"  {c.chunk_id}  {c.chars} 字（{floor}–{cap}）  {c.text[:46]!r}")

    if warned:
        print(f"\n体检警告 {len(warned)} 篇（已切分，建议核对）")
        for name, ws in warned[:10]:
            print(f"  {name}：{'；'.join(ws)}")

    if blocked:
        print(f"\n隔离 {len(blocked)} 篇（未切分，不会进库）")
        for name, rs in blocked:
            print(f"  {name}：{'；'.join(rs)}")
        print("  这些应当在 loader 阶段重抓或换解析方式，而不是调切分参数。")

    with out_path.open("w", encoding="utf-8") as fh:
        for c in all_chunks:
            fh.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
    print(f"\n已导出 {out_path}")

    print("\n" + "=" * 94)
    print("抽样检查")
    # 取语料中最先出现的两个文档进行抽样，不写死 doc_id，以适配语料变化。
    targets: list[str] = []
    for c in all_chunks:
        if c.doc_id not in targets:
            targets.append(c.doc_id)
        if len(targets) == 2:
            break
    for target in targets:
        for c in [x for x in all_chunks if x.doc_id == target][:2]:
            print(f"\n--- {c.chunk_id}  {c.chars} 字  section={c.section!r}")
            print(c.text[:420])


if __name__ == "__main__":
    main()
