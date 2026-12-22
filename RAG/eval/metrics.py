"""离线评测指标：纯函数实现，不访问网络、磁盘与配置。

结构参考 JEen-wang/Adaptive-rag 的 `eval/metrics.py`：每个指标对应一个函数，
统一签名为 `(relevant, retrieved, k)`。`relevant` 为金标集合，`retrieved` 为
按名次排列的列表。统计粒度为文档级或切片级，由调用方决定，本模块仅处理字符串。

与参考实现相比有两处差异：

1. 不批量输出 min/max。参考实现为每个指标计算 mean/min/max，其中 `hit@k`
   的 min/max 恒为 0/1，在报告中无实际信息量。延迟等连续指标需要区间时，
   调用方应自行调用 `percentile()`。
2. `mrr` 不接收 k 参数。MRR 的定义是第一个相关结果名次的倒数，引入截断会改变
   指标含义。需要「前 k 名内的 MRR」时，应先截取列表再传入。

独立成文件的原因：入口 `run_eval.py` 以 `__main__` 方式运行，四层评测判据均在
其中实现。指标同时被检索、路由、答案与端到端四层使用，若在各层分别复制实现，
口径调整时容易遗漏；抽出后本模块不依赖项目内其他模块，可在脱离语料与数据库的
环境下单独测试。
"""
from __future__ import annotations

from collections import defaultdict


def accuracy(pairs: list[tuple[str, str]]) -> float:
    """分类型指标，返回判对数占总数的比例。空输入返回 0.0，不抛出异常。"""
    if not pairs:
        return 0.0
    return sum(1 for gold, pred in pairs if gold == pred) / len(pairs)


def hit_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """判断前 k 名中是否存在任一相关结果，返回 1.0 或 0.0。"""
    return 1.0 if any(item in relevant for item in retrieved[:k]) else 0.0


def recall_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """返回金标集合被前 k 名覆盖的比例。仅在存在多个金标时才会低于 hit@k。"""
    if not relevant:
        return 0.0
    return sum(1 for item in relevant if item in retrieved[:k]) / len(relevant)


def precision_at_k(relevant: set[str], retrieved: list[str], k: int) -> float:
    """返回前 k 名中相关结果所占比例。分母取实际返回条数，不足 k 时不补足。"""
    top = retrieved[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def mrr(relevant: set[str], retrieved: list[str]) -> float:
    """返回第一个相关结果名次的倒数；未命中时返回 0.0。"""
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def classification_report(pairs: list[tuple[str, str]]) -> dict[str, dict]:
    """按金标类别分组统计，返回各类别的样本数、判对数与判对率。

    输出仅包含 `n` 与 `hit` 两项，不计算 precision/recall。路由评测关注各类别
    是否被判错，混淆矩阵已反映错误流向，额外计算 P/R 不会提供新的信息。
    """
    by_label: dict[str, list[bool]] = defaultdict(list)
    for gold, pred in pairs:
        by_label[gold].append(gold == pred)
    return {
        label: {"n": len(hits), "hit": round(sum(hits) / len(hits), 4) if hits else 0.0}
        for label, hits in sorted(by_label.items())
    }


def mean(values: list[float]) -> float:
    """返回算术平均值，保留四位小数；空列表返回 0.0。"""
    return round(sum(values) / len(values), 4) if values else 0.0


def percentile(values: list[float], p: float) -> float:
    """按最近秩法计算分位数。样本量较小时不宜使用 p99 等高阶分位数，其结果等同于样本最大值。"""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((p / 100) * (len(ordered) - 1))))
    return float(ordered[index])
