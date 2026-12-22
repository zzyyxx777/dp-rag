"""为 Milvus 内置 BM25 的 jieba analyzer 生成词表并构造 analyzer 配置。

职责：
    1. 从语料中收集领域词与实体名（店名、券名及其前缀），生成 jieba 自定义词典；
    2. 提供 analyzer 参数，供建表 schema 与查询侧共用。

流程：indexer 在读取并校验 chunks 之后调用 `write` 生成词典文件，再将
`analyzer_params` 写入 collection 的 schema；索引与查询使用同一份配置，
分词由 Milvus 的 analyzer 完成，因此不再需要应用层自行分词和维护稀疏向量编码。

关键配置项与约束：
    hmm: False
        关闭新词发现，避免产生跨词边界的伪词。例如“满100元减12元”在开启新词
        发现时可能被切分为 满 / 100 / 元减 / 12 / 元，其中“元减”并不构成有效
        词项，会丢失“减”这一关键匹配项。
    mode: search
        搜索模式会额外输出长词的子词，例如“满减券”输出“满减”与“满减券”。
        若仅使用精确模式，查询“满减”无法匹配文档中的“满减券”。
    dict + extra_dict_file
        领域词与实体名（含 2..n-1 字前缀）需写入词典。若仅登记全名，用户使用
        简称时会被切分为单字并被正则过滤器丢弃，导致店名等检索锚点失效。

词典文件位置：
    `extra_dict_file` 支持两种形态：
        {"type": "remote", ...}  上传至 Milvus 配置的对象存储，通过 add_file_resource 注册
        {"type": "local",  "path": "/容器内绝对路径"}

    本项目采用 local 形态：不配置 S3/MinIO，将生成的 txt 写入 Milvus 宿主机的
    挂载目录。单机 Docker 布局直接写挂载目录；Milvus 在另一台机器时（当前为
    Ubuntu 虚拟机），indexer 先写本地暂存文件再用 scp 推到该挂载目录
    （见 `settings.analyzer_dict_remote` 与 indexer._push_analyzer_dict）。
    约束是文件必须存在于每个 Milvus 组件（查询/数据/流节点）
    的同一绝对路径；standalone 部署仅有一个容器，只需挂载一处；集群部署若某节点
    未挂载，该节点加载 analyzer 时会抛出 `IOError`。
"""
from __future__ import annotations

import re
from pathlib import Path

# ---------------------------------------------------------------------------
# 词表
# ---------------------------------------------------------------------------
# 领域词。缺少这些词时，jieba 会将“满减”切分为“满”“减”，将“券后价”切分为
# “券”“后价”，跨词边界的切分会破坏 BM25 匹配。更换领域时修改该元组。
DEFAULT_DOMAIN_WORDS = (
    "满减券", "秒杀券", "套餐券", "日常券", "代金券", "折扣券", "兑换券",
    "满减", "秒杀", "限时", "清仓", "券后价", "券后", "立省", "原价",
    "堂食", "外卖", "自提", "打包", "叠加", "不叠加", "可叠加", "不与其他优惠同享",
    "有效期", "领取", "限领", "不限量", "不找零", "不兑现", "过期作废",
    "单人套餐", "双人套餐", "三人套餐", "家庭套餐",
    "午市", "晚市", "夜宵", "工作日", "节假日", "周末",
)

# 供 analyzer 的 `stop` filter 使用的停用词表。仅收录纯虚词与疑问词，有实义的词
# 一律保留，例如“不与任何优惠叠加”中的“不”属于语义核心，移除后会将限制条款误读为肯定句。
STOPWORDS = tuple("""
的 了 是 在 和 与 及 或 而 也 都 就 被 把 让 给 对 从 到 于 为 以
这 那 这个 那个 这些 那些 一个 一种 一下 我们 你们 他们 它们
可以 需要 进行 以及 并且 但是 因为 所以 如果 那么 还有 什么 怎么 怎样
啊 吧 呢 吗 哦 嗯 呀 的话 一些 左右 时候 已经 还是 就是 不是 有没有
""".split())

# 单字汉字的过滤规则。统计显示单字约占全部 token 的 22.8%：例如“套餐券打完折多少钱”
# 中的“完”会命中另一张券的“领完即止”，单项贡献 9.8 分（总分 10.3），使无关券排在首位。
#
# analyzer 的 `length` filter 仅提供 `max` 而无 `min`，无法过滤单字，因此使用 `regex`
# 过滤器：匹配则保留，其余丢弃。该正则保留单个 ASCII 字母数字，或长度 ≥2 的任意
# token。数字与字母必须保留（如 `×1` 中的 `1`、`满100` 中的 `100` 均为有效检索词），
# 单字汉字予以丢弃。
SINGLE_CHAR_KEEP = r"^(?:[0-9A-Za-z]|.{2,})$"

# 词频：词典文件必须使用 jieba 原生三列格式，词频列不可省略。
#
# 在 Milvus 3.0.6 使用 run_analyzer 验证：仅写“一行一个词”时，`满减券` 会被切分为
# `满/减/券` 三个单字并被正则过滤器清空，召回为 0；`西塔老太太泥炉烤肉` 会被切分为
# `老太/老太太/烤肉`，简称“西塔”无法命中。写成 `词 1000 n` 后两者均可整词命中。
# 原因在于自定义词需携带词频才会参与 DAG 的概率比较，否则会输给内置词典中的
# 常用短词。
#
# 词频取 1000 而非更大值：999999 会使 `小龙坎` 的前缀“小龙”吞并“小龙虾”
# （切分为“小龙”+“虾”，其中“虾”为单字被过滤，整词消失）。1000 足以优先于内置
# 切分，又不会合并无关词项。
TERM_FREQ = 1000
TERM_TAG = "n"

# 输出文件名。写入 analyzer 配置的是容器内路径，本地副本用于查看与挂载。
DICT_NAME = "voucher_terms.txt"

# 名字开头的“中文/字母数字”连续段，用于截取前缀（见 `terms`）。
_WORD_HEAD = re.compile(r"^[\u4e00-\u9fffa-zA-Z0-9]+")


def terms(rows) -> list[str]:
    """从 chunk 中收集需要写入词典的词：领域词以及店名、券名及其前缀。

    前缀处理用于覆盖简称检索：店名“西塔老太太泥炉烤肉”仅登记整词时，用户使用
    简称“西塔”会被 jieba 切分为单字，与文档侧无共同词项。将 2..n-1 字前缀一并
    登记后，简称可整词命中。前缀数量随名称长度呈平方增长，但店名与券名通常为
    5-10 字，数百个实体仅产生数千行，jieba 可正常处理。

    前缀仅从以“中文/字母数字”开头的连续段中截取。语料中存在如
    `(玩乐+火锅)双人套餐` 这类以括号开头的券名，若按整串截取会产生 `(玩`、`(玩乐`
    等以标点开头的词条，既无效又会与正则过滤器冲突。以标点开头的名称仅登记全名，
    不生成前缀。
    """
    out: set[str] = set(DEFAULT_DOMAIN_WORDS)
    for r in rows:
        for key in ("shop", "voucher_name"):
            name = str(r.get(key) or "").strip()
            if len(name) < 2:
                continue
            out.add(name)
            head = _WORD_HEAD.match(name)
            base = head.group(0) if head else ""
            out.update(base[:n] for n in range(2, len(base)))
    # 单字不写入词典（会导致 jieba 切分错误），停用词也无须写入
    return sorted(t for t in out if len(t) >= 2 and t not in STOPWORDS)


def write(path: Path, rows) -> tuple[Path, int]:
    """将词表写成 jieba 原生格式 `词 词频 词性`，返回（路径, 词数）。

    不可退化为“一行一个词”：缺少词频时自定义词会被内置词典的短词切碎，
    导致词典不生效（参见 `TERM_FREQ` 的说明）。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    vocab = terms(rows)
    lines = [f"{t} {TERM_FREQ} {TERM_TAG}" for t in vocab]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path, len(vocab)


def analyzer_params(dict_path: str) -> dict:
    """返回 analyzer 配置。`dict_path` 必须为 Milvus 组件内的绝对路径，而非本地路径。

    返回的配置直接用于 `FieldSchema(analyzer_params=...)`，也可用于 `run_analyzer`
    自测；两处必须使用同一份配置，否则可能出现自测通过但建表未生效。

    过滤器仅使用两个，原因是当前 Milvus 3.0.6 仅支持这两个。`removepunct`、
    `alphanumonly`、`cnalphanumonly`、`lowercase` 均返回 `unsupport filter type`；
    `stop`、`regex`、`length` 可用。文档中列出的其余过滤器属于云端或其他版本的
    能力，不能直接套用。

    标点由 `regex` 规则一并过滤：单个标点既非 ASCII 字母数字，长度又为 1，
    会被同一条规则丢弃，因此无需单独的 `removepunct` 过滤器。
    """
    return {
        "tokenizer": {
            "type": "jieba",
            "dict": ["_default_"],
            "mode": "search",
            "hmm": False,
            "extra_dict_file": {"type": "local", "path": dict_path},
        },
        "filter": [
            {"type": "stop", "stop_words": list(STOPWORDS)},
            # 保留单字符 ASCII 字母数字及长度 ≥2 的 token，单字汉字与单个标点丢弃
            {"type": "regex", "expr": SINGLE_CHAR_KEEP},
        ],
    }
