"""接口层共用校验组件。

包含查询长度上限，以及去除首尾空白并拒绝空串的校验逻辑。两个请求模型共用
该实现，避免复制后修改上限遗漏。
"""
from __future__ import annotations

MAX_QUERY = 500


def clean_query(v: str) -> str:
    """校验 query 非空。空串表示调用方输入错误，而非查询无结果，应在入口拦截。"""
    v = v.strip()
    if not v:
        raise ValueError("query 不能为空")
    return v
