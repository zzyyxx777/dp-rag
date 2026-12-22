"""数据库访问：直连 Java 项目（dianping）的 MySQL 库，两侧共用同一份数据。

涉及三张表，均为 Java 侧的 `tb_*` 表：

- `tb_voucher`：券（`id` / `shop_id` / `title` / `type` / `status` / `update_time`）
- `tb_shop`：店铺（`id` / `name`）
- `tb_voucher_order`：订单（`id` / `user_id` / `voucher_id` / `status` /
  `create_time` / `pay_time` / `use_time` / `update_time`）

**表中仅存身份信息，不存事实。** 门槛、面额、有效期、时段、叠加规则全部位于
知识库；表只回答「有哪些券、券叫什么、券的类型」。`pay_value` / `actual_value`
（单位：分）刻意不查询、不进入证据——与语料形成第二份事实来源会让 `verify` 的
「金额必须有出处」规则失效。

**券号即 `tb_voucher.id`，店铺号即 `tb_shop.id`。** 语料 chunk 的 `serial` 已由
`ingestion/splitter.py` 按 `voucher_id_map.json` 覆写为同一 id 的字符串形式，
两侧可直接比对；本模块统一把 id 转成字符串返回，避免与语料键做类型比较。

**券池只取上架券（`status = 1`）。** 下架（2）与过期（3）的券不进入券池、检索
范围与 `run_cover`。订单查询的 JOIN **不过滤**该状态：已下架券的订单仍需查到
券名，否则「我买的那张券」会查不到。

**订单状态为整型**，按 Java 侧枚举映射为中文后再进入证据：
1 未支付 / 2 待核销 / 3 已核销 / 4 已取消 / 5 退款中 / 6 已退款。

**订单没有 `shop_id`**，店铺名经 `tb_voucher` 关联 `tb_shop` 得到。

**「形式」不在表中**，由 `rag.corpus.form_by_serial()` 按券号从语料补齐；语料
中不存在该券时留空，不猜测。

访问数据库并非某个节点专属，因此独立于图节点：
- `api/routes/health.py` 的 `/health` 使用 `ping()` 探活；
- 券查询与订单查询封装在 `tools/voucher.py` / `tools/order.py`，共用本模块的连接与 SQL；
- 路由节点构建券池清单时直接使用 `query_shops` / `query_vouchers`，不经过 tools。

**列的中文显示名集中在此**（`VOUCHER_LABELS` / `ORDER_LABELS`）：它们与
`*_COLUMNS` 属于同一份 schema 元数据，新增列时需同时修改列清单与显示名，置于
一处可避免遗漏。渲染层（`generate` 的证据块、`search` 提供给 grade 的文本）均从
此处读取，不再分别维护。

**使用短连接，不使用连接池。** MySQL 的 `wait_timeout` 会断开空闲连接，而本场景
每条查询仅访问一次数据库，连接池带来的复杂度不划算。仅在确实需要高并发时再考虑池化。

**默认不做 LIKE 过滤全表。** 将全表提供给模型由其筛选，比使用 LIKE 猜测关键词
更可靠；LIKE 未命中时退回全表——宁可多提供几行，也不能因匹配失败漏掉正确答案。
当券池规模增长到数百张时，应改为按槽位构造 SQL，而非继续扩大 LIKE。

**实体过滤同时匹配券名与店名。** `entities` 中的每个词同时用于 LIKE 匹配券名和
店名：用户说「西贝」时是店名，说「代金券」时是券名，工具层无需要求模型区分二者。
店名命中则按 `shop_id` 收窄，券名命中则按券名收窄，均未命中时退回全表。

**订单查询必须带 user_id。** 身份由 Java 侧登录态传入，本模块不再有默认用户；
`user_id` 为空时订单查询直接返回空列表，不查询任何数据。
"""

from __future__ import annotations

import re
from decimal import Decimal
from typing import Any

import pymysql
from pymysql.cursors import DictCursor

from rag.config import settings
from rag.corpus import form_by_serial

# 返回行的键顺序（同时是 schema 元数据的一部分，与 `*_LABELS` 对应）。
# 券号 / 订单号 / 用户号一律以字符串返回，与语料 `serial` 的类型保持一致。
VOUCHER_COLUMNS: tuple[str, ...] = (
    "voucher_id", "shop_id", "shop_name", "name", "voucher_type", "form", "updatetime",
)

# 券表列的中文显示名，**渲染顺序与键顺序一致**。
#
# 转换为中文的原因：直接向模型提供 `voucher_type=日常券`，模型会将整串照抄进
# 答案，用户会看到「字段表标注 voucher_type=日常券」这类输出。
#
# 仅包含五列：`shop_id` 替换为 JOIN 得到的 `shop_name`（用户说「小龙坎」时，
# 证据中若只有店铺号，模型无法对应）；`updatetime` 不进入——它属于运维
# 字段，模型可能将其作为事实写入答案（对用户无意义）。
#
# `voucher_id` 保留在表中但渲染时隐藏，见 `generate._HIDDEN_ROW_KEYS`：保留键名
# 用于维持顺序，券号本身对用户无价值，写入资料块会导致模型照抄。
VOUCHER_LABELS: dict[str, str] = {
    "voucher_id": "券号",
    "shop_name": "店铺名",
    "name": "券名",
    "voucher_type": "券类型",
    "form": "形式",
}

# 订单行。`user_id` 不进入显示名——将用户标识写入答案对客服对话无价值；
# `updatetime` 同为运维字段，不进入显示名（`usetime` 已覆盖「几点核销的」）。
ORDER_COLUMNS: tuple[str, ...] = (
    "order_id", "user_id", "voucher_id", "shop_id", "shop_name", "name",
    "status", "createtime", "paytime", "usetime", "updatetime",
)

ORDER_LABELS: dict[str, str] = {
    "order_id": "订单号",
    "status": "状态",
    "voucher_id": "所购券号",
    "shop_name": "店铺名",
    "createtime": "下单时间",
    "paytime": "支付时间",
    "usetime": "核销时间",
}

# 店铺表。仅两列具有业务含义；`query_shops` 只返回名下存在上架券的店铺。
SHOP_COLUMNS: tuple[str, ...] = ("shop_id", "name")

# `tb_voucher.type`：0 普通券 / 1 秒杀券。语料侧写作「日常券 / 秒杀券」，导入时
# 已按语料的 `voucher_type` 决定该列，两侧保持一致。
_VOUCHER_TYPE: dict[int, str] = {0: "日常券", 1: "秒杀券"}

# `tb_voucher_order.status`：1 未支付 / 2 已支付 / 3 已核销 / 4 已取消 / 5 退款中 /
# 6 已退款。「已支付」在客服语境下称「待核销」，与提示词中的用词一致。
_ORDER_STATUS: dict[int, str] = {
    1: "未支付",
    2: "待核销",
    3: "已核销",
    4: "已取消",
    5: "退款中",
    6: "已退款",
}

# 券池过滤：仅上架券。写成 SQL 片段而非散落在调用方，便于核对「哪些查询带此过滤」。
_ACTIVE = "v.`status` = 1"

# 券查询。`voucher_type_raw` 为原始整型列，转换后由 `_voucher_row` 改写为中文键，
# 避免把整型列直接暴露给模型。
_SQL_SELECT = (
    "SELECT v.`id` AS voucher_id, v.`shop_id` AS shop_id, s.`name` AS shop_name, "
    "v.`title` AS name, v.`type` AS voucher_type_raw, v.`update_time` AS updatetime "
    "FROM tb_voucher v LEFT JOIN tb_shop s ON v.`shop_id` = s.`id`"
)

# 订单查询：经 `tb_voucher` 取 `shop_id` 与券名，再关联店铺。**不过滤券状态**——
# 已下架券的订单仍需返回券名。
_SQL_ORDER = (
    "SELECT o.`id` AS order_id, o.`user_id` AS user_id, o.`voucher_id` AS voucher_id, "
    "v.`shop_id` AS shop_id, s.`name` AS shop_name, v.`title` AS name, "
    "o.`status` AS status_raw, o.`create_time` AS createtime, "
    "o.`pay_time` AS paytime, o.`use_time` AS usetime, o.`update_time` AS updatetime "
    "FROM tb_voucher_order o "
    "LEFT JOIN tb_voucher v ON o.`voucher_id` = v.`id` "
    "LEFT JOIN tb_shop s ON v.`shop_id` = s.`id`"
)

# 店铺查询：仅返回名下存在上架券的店铺。券池目录、店名识别（`_shop_terms`）与
# 实体收窄均以此为准，避免「没有可售券的店」被当作券池内实体。
_SQL_SHOP = (
    "SELECT s.`id` AS shop_id, s.`name` AS name FROM tb_shop s "
    "WHERE EXISTS (SELECT 1 FROM tb_voucher v "
    "WHERE v.`shop_id` = s.`id` AND v.`status` = 1)"
)

# 实体尾部包含这些后缀时 LIKE 必然无法匹配，先去除再匹配
_NOISE = re.compile(r"(那张|这张|那个|这个|的|券$)")


def connect(timeout: int | None = None) -> pymysql.connections.Connection:
    """建立短连接。传入 `timeout` 时覆盖默认的 `settings.db_timeout`。"""
    t = settings.db_timeout if timeout is None else timeout
    return pymysql.connect(
        host=settings.db_host,
        port=settings.db_port,
        user=settings.db_user,
        password=settings.db_password,
        database=settings.db_name,
        charset="utf8mb4",
        cursorclass=DictCursor,
        connect_timeout=t,
        read_timeout=t,
    )


def _entity_patterns(entities: list[str] | None) -> list[str]:
    pats: list[str] = []
    for raw in entities or []:
        word = _NOISE.sub("", str(raw).strip())
        # 单字范围过宽，会匹配全表，等同于未过滤
        if len(word) >= 2:
            pats.append(f"%{word}%")
    return pats


def _plain(row: dict[str, Any]) -> dict[str, Any]:
    """将 pymysql 返回的 Python 对象转换为可 JSON 序列化的值。

    `create_time` 等列返回 `datetime`，`json.dumps` 会抛出 TypeError；接口层与评测
    均会序列化 state，因此必须在此转换为字符串。

    DECIMAL 同理转换为 float（当前查询已无数值列，保留该分支以便后续加回金额列时
    无需再处理 `68.00` 等格式化问题）。转换放在此处而非节点内：否则任何直接
    调用 `query_vouchers` 的场景（调试、评测、后续 agent 工具）仍会获得原始类型。

    **只转换 Decimal，不转换 int。** 券号 / 店铺号 / 订单号均为 `bigint`，若按
    「有 `as_integer_ratio` 即转 float」处理会得到 `1.0` 这类字符串，与语料
    `serial`（`"1"`）无法相等，检索的券号过滤会全部落空。
    """
    for k, v in row.items():
        if isinstance(v, Decimal):
            row[k] = float(v)
        elif hasattr(v, "isoformat"):
            # datetime/date 都有 isoformat；datetime 才吃 sep 参数
            try:
                row[k] = v.isoformat(sep=" ", timespec="seconds")
            except TypeError:
                row[k] = v.isoformat()
    return row


def _voucher_row(row: dict[str, Any]) -> dict[str, Any]:
    """券行归一：券号转字符串、券类型转中文、补齐语料中的「形式」。"""
    r = _plain(dict(row))
    raw_type = r.pop("voucher_type_raw", None)
    r["voucher_id"] = str(r.get("voucher_id") or "")
    try:
        r["voucher_type"] = _VOUCHER_TYPE.get(int(raw_type), "")
    except (TypeError, ValueError):
        r["voucher_type"] = ""
    r["form"] = form_by_serial().get(r["voucher_id"], "")
    return r


def _order_row(row: dict[str, Any]) -> dict[str, Any]:
    """订单行归一：编号转字符串、状态整型转中文。"""
    r = _plain(dict(row))
    raw_status = r.pop("status_raw", None)
    r["order_id"] = str(r.get("order_id") or "")
    r["voucher_id"] = str(r.get("voucher_id") or "")
    r["user_id"] = str(r.get("user_id") or "")
    try:
        r["status"] = _ORDER_STATUS.get(int(raw_status), "")
    except (TypeError, ValueError):
        r["status"] = ""
    return r


def _query(where: str = "", params: tuple = ()) -> list[dict[str, Any]]:
    """券池查询：始终附带上架过滤，`where` 为调用方追加的收窄条件。"""
    clause = _ACTIVE if not where else f"{_ACTIVE} AND {where}"
    sql = f"{_SQL_SELECT} WHERE {clause} ORDER BY v.`id`"
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, params)
        return [_voucher_row(r) for r in cur.fetchall()]


def query_shops() -> list[dict[str, Any]]:
    """获取券池内的店铺（名下存在上架券），按店铺号排序。

    内部消费者包括：路由节点构建提示词时按店分组列出券目录；`query_vouchers`
    将店名映射为 `shop_id` 后收窄查询。券池规模小，不分页、不按名称过滤——调用方
    如需过滤可在内存中筛选，减少 SQL 分支。
    """
    with connect() as conn, conn.cursor() as cur:
        cur.execute(_SQL_SHOP + " ORDER BY s.`id`")
        return [_plain(dict(r)) for r in cur.fetchall()]


def query_vouchers(
    entities: list[str] | None = None, shop: str = ""
) -> list[dict[str, Any]]:
    """查询券池（上架券）行，包含 `shop_name` 与语料补齐的 `form`。

    `entities` 中的词先判断是否为店名（与店铺表逐行做子串匹配），是则转换
    为 `shop_id` 做硬性收窄，否则作为券名关键词。多个条件为 AND 关系——
    「西贝的套餐券」应只返回该店的套餐券，不包含其他店铺的同类型券。

    工具层无需模型判断「西贝」是店名还是券名，模型从问句中抽取的词由本函数
    区分。

    未匹配时退回全表：将全表提供给模型自行筛选，比 LIKE 猜关键词导致漏答更安全。
    """
    pats = _entity_patterns(entities)
    clauses: list[str] = []
    params: list[Any] = []

    shop_ids: list[str] = []
    name_pats: list[str] = []
    if pats:
        # 券池店铺数量小，读取全量后在内存比较子串，比增加 SQL 分支更简单
        shops = query_shops()
        for p in pats:
            word = p.strip("%")
            hit = [
                str(s.get("shop_id"))
                for s in shops
                if word and word in str(s.get("name") or "")
            ]
            if hit:
                shop_ids.extend(hit)
            else:
                name_pats.append(p)

    if shop_ids:
        clauses.append("v.`shop_id` IN (" + ", ".join(["%s"] * len(shop_ids)) + ")")
        params.extend(dict.fromkeys(shop_ids))  # 去重并保持顺序

    if name_pats:
        ors: list[str] = []
        for p in name_pats:
            ors.append("v.`title` LIKE %s")
            ors.append("s.`name` LIKE %s")
            params.extend([p, p])
        clauses.append("(" + " OR ".join(ors) + ")")

    shop = (shop or "").strip()
    if shop:
        clauses.append("s.`name` LIKE %s")
        params.append(f"%{shop}%")

    if clauses:
        rows = _query(" AND ".join(clauses), tuple(params))
        if rows:
            return rows
        # 券名未命中但店名命中时，退回仅按店收窄，不退回全表。
        # 例如「小龙坎的停车券」，提供该店券列表让模型说明没有，优于提供全表。
        if shop_ids:
            ids = tuple(dict.fromkeys(shop_ids))
            rows = _query(
                "v.`shop_id` IN (" + ", ".join(["%s"] * len(ids)) + ")", ids
            )
            if rows:
                return rows
    return _query()


def query_voucher_by_id(voucher_id: str) -> list[dict[str, Any]]:
    """按券号主键查询单张券，**不过滤上架状态**。

    订单行只有券号，生成侧需要补券名（`generate._lookup_name`）。已下架券的订单
    仍要能回答「买的哪张券」，因此此处不能套用券池过滤。券号非数字时返回空列表，
    避免把任意字符串交给数据库比较。
    """
    vid = str(voucher_id or "").strip()
    if not vid.isdigit():
        return []
    sql = f"{_SQL_SELECT} WHERE v.`id` = %s"
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, (int(vid),))
        return [_voucher_row(r) for r in cur.fetchall()]


def query_orders(order_id: str, user_id: str = "") -> list[dict[str, Any]]:
    """按订单号查询单笔订单，**必须同时提供 user_id**。查询不到返回空列表。

    仅使用等值匹配，不使用 LIKE：订单号由用户提供，模糊匹配可能命中他人订单，
    而订单属于私有数据，错配的代价远高于查不到。

    `user_id` 为空时直接返回空列表——本模块不再有默认用户，身份缺失时不得查询
    任何订单。传入 user_id 时追加 `AND user_id = %s`，因此「查询他人订单」与
    「查询不存在订单」返回相同结果——空列表。**刻意不区分二者**，区分等于确认
    该订单号存在。

    返回行仅说明购买了哪张券、当前状态及所属店铺；叠加规则与可用时段不在表中，
    需使用 `voucher_id` 到知识库获取条款。
    """
    oid = str(order_id or "").strip()
    uid = str(user_id or "").strip()
    if not oid or not uid or not oid.isdigit():
        return []
    sql = _SQL_ORDER + " WHERE o.`id` = %s AND o.`user_id` = %s"
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, (int(oid), uid))
        return [_order_row(r) for r in cur.fetchall()]


def list_user_orders(user_id: str, limit: int = 20) -> list[dict[str, Any]]:
    """列出指定用户自己的订单，按下单时间倒序。user_id 为空时返回空列表。

    **这是唯一不需要订单号的订单查询**，仅用于「我买的券核销了没」类问题。允许
    该查询的前提是按 `user_id` 过滤且不接收任何外部标识：无法获取他人订单，
    也无法确认订单号是否存在。调用方必须传入可信身份（由 Java 登录态注入），
    不能将用户问题中出现的 user_id 直接透传。

    `limit` 为硬上限：多用户场景下不会无限拉取全表。
    """
    uid = str(user_id or "").strip()
    if not uid:
        return []
    n = max(1, min(int(limit or 20), 100))
    sql = _SQL_ORDER + " WHERE o.`user_id` = %s ORDER BY o.`create_time` DESC LIMIT %s"
    with connect() as conn, conn.cursor() as cur:
        cur.execute(sql, (uid, n))
        return [_order_row(r) for r in cur.fetchall()]


def ping() -> bool:
    """连通性探测，不经过查询逻辑、不拉取全表。供 `/health` 使用。"""
    try:
        with connect(timeout=2) as conn, conn.cursor() as cur:
            cur.execute("SELECT 1")
            cur.fetchone()
        return True
    except pymysql.MySQLError:
        return False
