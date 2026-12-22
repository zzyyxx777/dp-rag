"""当前日期：判断券是否在有效期内时的唯一时间来源。

独立模块而非各节点自行调用 `date.today()` 的原因：

1. **时区。** 服务器通常使用 UTC，而券有效期按北京时间计算天数。北京时间固定为
   +08:00，无夏令时，使用固定偏移即可，不引入 tzdata（Windows 无系统时区库，
   `zoneinfo` 会直接报错）。
2. **可替换。** 评测需复现“在某个历史日期询问券是否可用”时，将 `today()` 替换为
   固定值即可，无需修改节点。任何绕过该模块直接读取系统时间的实现都会破坏评测
   的可复现性。

生产链路中生成、改写、判官三处使用同一个“今天”。若各自获取一次时间，跨零点时
可能出现答案与判官日期不一致。
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

# 北京时间。使用固定偏移即可：中国不实行夏令时。
CST = timezone(timedelta(hours=8))


def today() -> str:
    """返回 `YYYY-MM-DD`。"""
    return datetime.now(CST).date().isoformat()
