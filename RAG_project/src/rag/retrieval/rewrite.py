"""查询改写模块：将用户口语表述转换为适合检索的文本。

本模块仅负责归一化，包括中文数字转阿拉伯数字与去除口语填充词。意图判定与三出口
路由由 `graph/nodes/route.py` 负责，本模块不参与路由或意图分类。

改写独立成层而不合并入分词逻辑的原因：
    分词器在索引端与查询端共用，若将「一百→100」纳入分词规则，索引阶段同样会执行。
    该规则对现有文档无害（文档本身使用阿拉伯数字），但同义词扩展、错别字纠正、
    简称补全等只应作用于查询侧，放入共用分词器会影响索引。共用层仅保留对两端均成立
    的规则（NFKC、分隔符替换、停用词）。

归一化的必要性依据：
    tokenize('满一百减十二') 输出 ['一百', '十二']，两个词均不在 IDF 词表中，
    全部作为 OOV 丢弃，稀疏检索返回 0 条，属于召回缺失而非排序退化。
    归一化后 tokenize('满100减12') 输出 ['100', '12']，稀疏检索可命中并获得 4.39 分。

用法：
    python src/rag/retrieval/rewrite.py "满一百减十二的券有什么限制"
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Rewritten:
    original: str    # 原话，给 rerank 和日志用
    query: str       # 归一化后，送检索

    def __str__(self) -> str:
        return f"{self.original!r} → {self.query!r}"


# ---------------------------------------------------------------------------
# 中文数字 → 阿拉伯数字
# ---------------------------------------------------------------------------
# 仅转换上下文明确的数字。中文的「一」「两」出现频率极高，缺少语境判断时会将
# 「看一下」「一样」「一点」误转为阿拉伯数字，产生无效查询。
CN_DIGITS = {"零": 0, "〇": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
             "五": 5, "六": 6, "七": 7, "八": 8, "九": 9}
CN_UNITS = {"十": 10, "百": 100, "千": 1000, "万": 10000}

CN_NUM_RE = re.compile(r"[零〇一二三四五六七八九十百千万两]+")

# 数量语境：数字后接这些字符时，表明其为数量或金额。
NUM_SUFFIX = set("元块折天张杯份人个次件碗壶盘只号满减领限门槛")
# 数字前接这些字符时，表明其为被修饰的数量（如「减十二」「满一百」）。
NUM_PREFIX = set("满减第多低过超约领限")

MAX_CN_VALUE = 99999   # 券场景无需更大取值，超出该范围视为非数量


def _parse_cn(s: str) -> int | None:
    """解析中文数字串，遇到无法识别的字符时返回 None。

    需处理「十二」这类省略十位前数字的写法（十前无数字时按 1 处理），否则会被解析为 2。
    """
    total = section = num = 0
    for ch in s:
        if ch in CN_DIGITS:
            num = CN_DIGITS[ch]
        elif ch in CN_UNITS:
            unit = CN_UNITS[ch]
            if unit == 10000:
                section = (section + num) * unit
                total += section
                section = num = 0
            else:
                if num == 0 and unit == 10:
                    num = 1          # 「十二」= 12，不是 2
                section += num * unit
                num = 0
        else:
            return None
    return total + section + num


def cn_to_arabic(text: str) -> str:
    """将数量语境中的中文数字转换为阿拉伯数字，其余文本原样保留。"""
    out: list[str] = []
    i = 0
    while i < len(text):
        m = CN_NUM_RE.match(text, i)
        if not m:
            out.append(text[i])
            i += 1
            continue
        token = m.group(0)
        nxt = text[m.end()] if m.end() < len(text) else ""
        prv = out[-1] if out else ""
        if nxt in NUM_SUFFIX or prv in NUM_PREFIX:
            value = _parse_cn(token)
            if value is not None and value <= MAX_CN_VALUE:
                out.append(str(value))
                i = m.end()
                continue
        out.append(token)
        i = m.end()
    return "".join(out)


# ---------------------------------------------------------------------------
# 口语填充词
# ---------------------------------------------------------------------------
# 按长度降序替换，避免「请问」先匹配并截断「请问一下」。
# 这些词在语义上冗余，删除后不影响 BM25 命中，并可减少无法匹配的词项。
FILLERS = tuple(sorted({
    "我想问一下", "我想问下", "我想问", "想问一下", "想问下", "想请问",
    "请问一下", "请问下", "请问", "麻烦问一下", "麻烦问下", "麻烦",
    "帮我看看", "帮我查一下", "帮我查查", "帮我看下", "帮我",
    "我想知道", "我想了解", "能不能", "可不可以", "是否可以",
    "有没有", "有吗", "有木有", "谢谢", "感谢", "一下",
}, key=len, reverse=True))

_SPACE_RE = re.compile(r"\s{2,}")

# ---------------------------------------------------------------------------
def rewrite_query(text: str) -> Rewritten:
    """执行查询归一化。纯函数，不访问网络与磁盘，便于单元测试。"""
    original = text.strip()

    q = original
    for f in FILLERS:
        q = q.replace(f, " ")
    q = cn_to_arabic(q)
    q = _SPACE_RE.sub(" ", q).strip()

    # 全部内容均为填充词时回退至原话，避免使用空串检索。
    if not q:
        q = original
    return Rewritten(original=original, query=q)


def main() -> int:
    if len(sys.argv) < 2:
        print("用法: python src/rag/retrieval/rewrite.py \"查询语句\" ...")
        return 1
    for raw in sys.argv[1:]:
        print(rewrite_query(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
