"""模型输出 JSON 解析：去除代码围栏与宽容布尔转换。

重检索的 grade 与答案校验的 judge 均需读取模型输出的 JSON 对象。去除 ```
围栏等逻辑集中在此，避免多处重复实现及修复不一致——模型可能将 `true` 写成
`"true"`，或将整个对象包裹在 ```json 围栏中。

**本模块不做字段校验。** 各调用方字段不同（grade 需要 sufficient/missing/queries，
judge 需要 pass/reason），字段语义保留在各自模块；本模块仅保证返回 dict。
"""

from __future__ import annotations

import json


def strip_fence(raw: str) -> str:
    """去除 ``` / ```json 围栏，并截取最外层花括号之间的内容。

    模型偶尔在 JSON 前后附加说明文字（如“好的，以下是结果”），直接 `json.loads`
    会失败。截取第一个 `{` 到最后一个 `}` 是简单且有效的兜底方式，不尝试解析
    不完整的 JSON。
    """
    t = (raw or "").strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[-1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    start, end = t.find("{"), t.rfind("}")
    return t[start:end + 1] if start >= 0 and end > start else t


def load_object(raw: str) -> dict:
    """将模型输出解析为 dict；解析失败时抛出 ValueError，由调用方决定降级。"""
    obj = json.loads(strip_fence(raw))
    if not isinstance(obj, dict):
        raise ValueError("不是 JSON 对象")
    return obj


def as_bool(v: object) -> bool:
    """`bool("false")` 结果为 True，因此字符串需单独判断，不能直接转换。"""
    if isinstance(v, bool):
        return v
    if isinstance(v, str):
        return v.strip().lower() in ("true", "1", "yes", "是")
    return bool(v)
