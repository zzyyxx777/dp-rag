"""将 chunks.jsonl 写入 Milvus 的离线入库模块。

职责与流程（按执行顺序）：
    1. 读取并校验 chunks.jsonl，非法记录记录原因后跳过；
    2. 根据语料生成 jieba 自定义词典并写入 analyzer 配置指定位置；
    3. 检查并建立 collection（或复用结构一致的已有 collection）；
    4. 对有效文本生成稠密向量，以 chunk_id 为主键幂等 upsert。

约束：稀疏向量不由应用层编码，由 Milvus Function 基于 `text` 字段自动生成。
analyzer 词典必须早于建表步骤写入，因为 analyzer 属于 schema 的一部分，
`create_collection` 时会打开 `extra_dict_file`。词典先写到本机暂存路径
（`settings.analyzer_dict_path`）；配置了 `settings.analyzer_dict_remote` 时
（Milvus 在另一台机器，当前为 Ubuntu 虚拟机），立即用 scp 推到 Milvus 所在
宿主机的挂载目录，推送失败会在建表/drop 之前中止；未配置时视为同机挂载布局，
写入即容器可读。因此整条链路可由 splitter 生成 chunks，再由本模块完成入库。

两路检索共用同一份 text 字段：
    vector  稠密向量，用于语义相似匹配（如“有什么优惠”与“满100减12”）；
    sparse  内置 BM25，用于词项精确匹配（如“满100减12”与“满100减12”）。
稠密向量适用于模糊表达，稀疏向量适用于金额、专名等需要字面匹配的查询，二者互补。

设计约束：稀疏向量由 Milvus 的 BM25 Function 生成，应用层不负责分词、idf 计算与
稀疏向量编码。analyzer 作为 schema 的一部分由索引与查询共用，保证两侧使用同一套
分词规则与词表。

用法：
    python src/rag/ingestion/indexer.py
    python src/rag/ingestion/indexer.py --drop      # 更换模型、维度或 analyzer 后重建
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# 同时支持 `python src/rag/ingestion/indexer.py` 与 `python -m rag.ingestion.indexer`。
# 以脚本方式运行时 sys.path[0] 为脚本所在目录，无法导入 rag 包，需将 src/ 加入路径。
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from openai import OpenAI
from pymilvus import DataType, Function, FunctionType, MilvusClient

from rag.config import settings
from rag.ingestion import jieba_dict
from rag.ingestion.splitter import normalize_voucher_id
from rag.llm import get_embed_client

VECTOR_FIELD = "vector"
SPARSE_FIELD = "sparse"
TEXT_FIELD = "text"
BM25_FUNCTION = "text_bm25"

# 必需字段。任一字段缺失时该条记录不写入，以避免入库残缺数据：
# 检索阶段依赖 shop / voucher_type 进行元数据过滤，字段缺失将导致无法过滤。
#
# section 不在必需字段之列：部分块（如时刻表中的时间标签被降级为正文后）
# 没有独立话题名，section 为空串。空串属于合法状态而非脏数据，
# 若按缺字段处理会误丢弃有效语料。
REQUIRED = ("chunk_id", "doc_id", "text", "shop", "voucher_name",
            "voucher_type", "form", "serial")

# VARCHAR 的 max_length 单位为字节而非字符。UTF-8 编码下单个中文字符占 3 字节，
# 上限需按字节数设置，否则写入时会抛出 string exceeds max length。
TEXT_MAX_BYTES = 4096

RETRY = 3
BACKOFF = 20          # 429 限速退避基数，第 n 次重试等待 BACKOFF * n 秒


@dataclass
class Stats:
    total: int = 0                      # jsonl 里的有效条数
    embedded: int = 0                   # 稠密向量化成功条数
    vocab: int = 0                      # 写进 analyzer 词典的词数
    upserted: int = 0                   # Milvus 确认写入的条数
    tokens: int = 0
    elapsed: float = 0.0
    invalid: list[tuple[str, str]] = field(default_factory=list)
    failed: list[tuple[str, str]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# 1. 读 + 校验
# ---------------------------------------------------------------------------
def load_chunks(path: Path) -> tuple[list[dict], list[tuple[str, str]]]:
    """逐行读取并校验 chunks.jsonl，非法行记录原因后跳过，不中断整批处理。

    返回 (有效行列表, [(标识, 原因)])。校验置于向量化之前：embedding API
    按调用条数计费，无效数据应在调用 API 之前被拦截。
    """
    rows: list[dict] = []
    bad: list[tuple[str, str]] = []
    seen: set[str] = set()

    if not path.exists():
        raise FileNotFoundError(f"找不到 {path}，先跑 splitter.py 生成 chunks.jsonl")

    # 使用 utf-8-sig 读取以去除 BOM，否则首行 json.loads 会报 Unexpected UTF-8 BOM
    with path.open(encoding="utf-8-sig") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                bad.append((f"L{lineno}", f"JSON 解析失败：{e.msg}"))
                continue

            missing = [k for k in REQUIRED if not str(row.get(k) or "").strip()]
            if missing:
                bad.append((f"L{lineno}", f"缺字段 {missing}"))
                continue

            cid = row["chunk_id"]
            if cid in seen:
                bad.append((cid, "chunk_id 重复"))
                continue

            # 券号格式校验。若格式不规范的券号写入 payload，按券号收窄检索
            # （如 `serial in [...]` 过滤）时无法命中，检索结果为空且不报错，
            # 回答将退化为仅依赖身份目录。因此在此处整批拦截。
            #
            # 接受两种写法：Java 券号（`tb_voucher.id`，纯数字，导入后的目标形态）与
            # 语料原始券号（`V` + 9 位，映射缺失时的过渡形态）。其余一律拦截。
            serial = str(row["serial"]).strip()
            if not (serial.isdigit() or normalize_voucher_id(serial) == serial):
                bad.append((cid, f"券号 {serial!r} 既不是 Java 券号（纯数字）也不是规范写法 "
                                 f"V+9位数字，"
                                 f"重跑 splitter.py 生成 chunks.jsonl"))
                continue

            nbytes = len(row["text"].encode("utf-8"))
            if nbytes > TEXT_MAX_BYTES:
                bad.append((cid, f"text {nbytes} 字节，超出 schema 上限 {TEXT_MAX_BYTES}"))
                continue

            row["page"] = int(row.get("page") or 1)
            row["chars"] = int(row.get("chars") or len(row["text"]))
            # section 允许为空串，但键必须存在，否则 upsert 时会触发 KeyError
            row["section"] = str(row.get("section") or "")
            seen.add(cid)
            rows.append(row)

    return rows, bad


# ---------------------------------------------------------------------------
# 2. 向量化
# ---------------------------------------------------------------------------
# 客户端构造统一在 `rag.llm.embed`，建库与查询共用同一份 key 校验与超时配置。
# 此处 `embed_batch` 仅负责入库阶段特有的批量请求、退避重试与 token 统计。


def embed_batch(client: OpenAI, texts: list[str]) -> tuple[list[list[float]], int]:
    """对单批文本生成稠密向量，仅对可能恢复的错误重试，参数类错误立即抛出。

    该函数不强制批大小，由调用方按配置的批大小划分；重试次数由 RETRY 控制，
    限速错误按 BACKOFF * attempt 退避，网络类错误等待较短时间。返回向量列表
    与 token 用量，重试耗尽后抛出 RuntimeError。
    """
    last: Exception | None = None
    transient = ("timeout", "connection", "502", "503", "504", "overload")

    for attempt in range(1, RETRY + 1):
        try:
            resp = client.embeddings.create(
                model=settings.embedding_model,
                input=texts,
                dimensions=settings.embedding_dim,
                encoding_format="float",
            )
            # 按 index 排序，不依赖返回顺序与入参顺序一致
            ordered = sorted(resp.data, key=lambda d: d.index)
            return [d.embedding for d in ordered], (resp.usage.total_tokens or 0)
        except Exception as e:                      # noqa: BLE001
            last = e
            msg = str(e)
            low = msg.lower()
            limited = "429" in msg or "rate" in low or "throttl" in low
            recoverable = limited or any(k in low for k in transient)

            # 400/401/404 等不可恢复错误重试结果相同，直接结束重试
            if not recoverable or attempt == RETRY:
                break

            wait = BACKOFF * attempt if limited else 3
            print(f"    {'限速' if limited else '网络异常'}，{wait}s 后重试"
                  f"（{attempt}/{RETRY - 1}）")
            time.sleep(wait)

    raise RuntimeError(str(last)[:300])


def embed_all(client: OpenAI, rows: list[dict], stats: Stats) -> dict[str, list[float]]:
    """按批生成稠密向量，返回 chunk_id → 向量映射。

    参考 settings.embedding_batch_size 划分批次；整批失败时降级为逐条重试，
    避免单条异常文本导致整批被丢弃。维度与配置不符的向量计入失败列表。
    """
    vectors: dict[str, list[float]] = {}
    size = settings.embedding_batch_size
    batches = [rows[i:i + size] for i in range(0, len(rows), size)]

    for i, batch in enumerate(batches, 1):
        texts = [r["text"] for r in batch]
        try:
            vecs, tokens = embed_batch(client, texts)
            stats.tokens += tokens
            for r, v in zip(batch, vecs):
                if len(v) != settings.embedding_dim:
                    stats.failed.append(
                        (r["chunk_id"], f"维度 {len(v)} ≠ 配置 {settings.embedding_dim}"))
                    continue
                vectors[r["chunk_id"]] = v
            print(f"  [{i}/{len(batches)}] {len(batch)} 条，{tokens} token")
        except RuntimeError as e:
            # 整批失败时按单条重试：个别超长或触发内容过滤的文本不应影响同批其他记录
            print(f"  [{i}/{len(batches)}] 整批失败，逐条重试：{str(e)[:80]}")
            for r in batch:
                try:
                    vecs, tokens = embed_batch(client, [r["text"]])
                    stats.tokens += tokens
                    vectors[r["chunk_id"]] = vecs[0]
                except RuntimeError as e1:
                    stats.failed.append((r["chunk_id"], str(e1)[:150]))

    stats.embedded = len(vectors)
    return vectors


# ---------------------------------------------------------------------------
# 3. analyzer 词典
# ---------------------------------------------------------------------------
def _push_analyzer_dict(path: Path, remote: str) -> None:
    """把本地生成的词典推到 Milvus 所在机器的挂载目录。

    使用系统 OpenSSH 客户端的 scp，以 BatchMode 运行：未配置免密时立即失败而不会
    停在密码输入。任何失败都抛 RuntimeError，由调用方在进入建表前中止。
    """
    cmd = [
        "scp", "-q",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        str(path), remote,
    ]
    try:
        subprocess.run(cmd, check=True, timeout=60)
    except FileNotFoundError as exc:
        raise RuntimeError("未找到 scp，请确认系统已安装 OpenSSH 客户端") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"词典推送失败（scp 返回 {exc.returncode}）：{remote}；"
                           "请检查 SSH 免密配置与远端目录权限") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"词典推送超时（60s）：{remote}") from exc


def write_analyzer_dict(rows: list[dict], stats: Stats) -> Path:
    """根据语料生成 jieba 自定义词典，并送到 Milvus analyzer 能读到的位置。

    该步骤为必需步骤，且必须在建表之前执行：analyzer 的 `extra_dict_file`
    指向容器内绝对路径，`create_collection` 时会打开该文件，文件不存在将
    直接抛出 `IOError`。词典缺少店名等实体词时，用户使用简称将无法召回
    （参见 `jieba_dict` 模块说明）。

    先写入本地 `settings.analyzer_dict_path`；若配置了 `settings.analyzer_dict_remote`，
    立即通过 scp 推到 Milvus 所在宿主机的挂载目录（如 Ubuntu 虚拟机的
    `/opt/milvus/volumes/milvus/dicts/voucher_terms.txt`）。推送失败直接抛
    RuntimeError，此时尚未执行建表/drop，旧 collection 与旧词典保持不变。
    """
    path, n = jieba_dict.write(settings.analyzer_dict_path, rows)
    stats.vocab = n
    print(f"  词典 {n} 个词 → {path}")
    if settings.analyzer_dict_remote:
        _push_analyzer_dict(path, settings.analyzer_dict_remote)
        print(f"  已推送至 {settings.analyzer_dict_remote}")
        print(f"  Milvus 读 {settings.milvus_dict_path}（容器内路径，对应推送目标）")
    else:
        print(f"  Milvus 读 {settings.milvus_dict_path}（同一份文件，随写入生效）")
    return path


# ---------------------------------------------------------------------------
# 4. 建表 + 幂等写入
# ---------------------------------------------------------------------------
def build_schema(client: MilvusClient, dim: int):
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=128)
    schema.add_field(VECTOR_FIELD, DataType.FLOAT_VECTOR, dim=dim)
    # 文本字段启用 analyzer，配置与查询侧共用，这是内置 BM25 的关键：
    # 索引与查询使用同一份分词规则，避免两侧词表不一致。
    schema.add_field(TEXT_FIELD, DataType.VARCHAR, max_length=TEXT_MAX_BYTES,
                     enable_analyzer=True,
                     analyzer_params=jieba_dict.analyzer_params(settings.milvus_dict_path))
    # 稀疏向量由 Function 根据 text 生成，客户端不能也不应写入该字段。
    schema.add_field(SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)
    schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
    schema.add_field("shop", DataType.VARCHAR, max_length=64)
    schema.add_field("voucher_name", DataType.VARCHAR, max_length=64)
    schema.add_field("voucher_type", DataType.VARCHAR, max_length=16)
    schema.add_field("form", DataType.VARCHAR, max_length=16)
    schema.add_field("section", DataType.VARCHAR, max_length=64)
    schema.add_field("serial", DataType.VARCHAR, max_length=16)
    # 语料类别：由 raw/ 下的子目录决定，检索时可按类别收窄范围
    schema.add_field("category", DataType.VARCHAR, max_length=32)
    schema.add_field("page", DataType.INT64)
    schema.add_field("chars", DataType.INT64)
    schema.add_function(Function(
        name=BM25_FUNCTION,
        input_field_names=[TEXT_FIELD],
        output_field_names=[SPARSE_FIELD],
        function_type=FunctionType.BM25,
    ))
    return schema


def _fields(client: MilvusClient, name: str) -> dict[str, dict]:
    """字段名 → 字段描述，兼容 dict 和对象两种返回形态。"""
    info = client.describe_collection(name)
    raw = info.get("fields", []) if isinstance(info, dict) else getattr(info, "fields", [])
    out: dict[str, dict] = {}
    for f in raw:
        fd = f if isinstance(f, dict) else vars(f)
        if fd.get("name"):
            out[fd["name"]] = fd
    return out


def existing_dim(client: MilvusClient, name: str) -> int | None:
    """读 collection 里向量字段的实际维度，读不到返回 None。"""
    try:
        fd = _fields(client, name).get(VECTOR_FIELD)
    except Exception:                                # noqa: BLE001
        return None
    if not fd:
        return None
    params = fd.get("params") or {}
    for key in ("dim", "dimension"):
        if params.get(key):
            return int(params[key])
    if fd.get("dim"):
        return int(fd["dim"])
    return None


def _functions(client: MilvusClient, name: str) -> list[dict]:
    """返回 collection 上注册的函数列表（包括 BM25），兼容 dict 与对象两种返回形态。"""
    info = client.describe_collection(name)
    raw = info.get("functions", []) if isinstance(info, dict) else getattr(info, "functions", [])
    out: list[dict] = []
    for f in raw or []:
        fd = f if isinstance(f, dict) else vars(f)
        out.append(fd)
    return out


def _has_bm25(client: MilvusClient, name: str) -> bool | None:
    """判断 collection 是否为内置 BM25 形态。返回 True/False 表示确定结果，None 表示无法读取。

    判定依据：优先检查 `describe_collection` 返回的 `functions` 是否包含 BM25 函数；
    无法读取时回退检查稀疏索引的 metric（内置 BM25 为 `BM25`，旧版应用层稀疏向量为 `IP`）。
    两种依据均无法读取时返回 None，调用方据此允许复用并打印提示，避免将可用表误判为旧表。
    """
    fns = _functions(client, name)
    if fns:
        for fd in fns:
            if "BM25" in str(fd.get("type", "")).upper() \
                    or "bm25" in str(fd.get("name", "")).lower():
                return True
        return False

    try:
        for idx in client.list_indexes(collection_name=name):
            info = client.describe_index(collection_name=name, index_name=idx)
            metric = ""
            if isinstance(info, dict):
                metric = str(info.get("metric_type") or info.get("metric") or "")
            else:
                metric = str(getattr(info, "metric_type", "") or "")
            if metric.upper() == "BM25":
                return True
            if metric.upper() == "IP":
                return False
    except Exception:                                 # noqa: BLE001
        return None
    return None


def ensure_collection(client: MilvusClient, name: str, dim: int, drop: bool) -> str:
    """检查并准备 collection：已存在且结构一致时复用，结构不一致时抛出明确错误，避免检索结果失真。"""
    if drop and client.has_collection(name):
        client.drop_collection(name)
        print(f"  已删除旧 collection {name}")

    if client.has_collection(name):
        fields = _fields(client, name)
        missing = [f for f in (VECTOR_FIELD, SPARSE_FIELD, TEXT_FIELD, "category")
                   if f not in fields]
        if missing:
            raise RuntimeError(
                f"collection `{name}` 缺少字段 {missing}，无法写入。\n"
                f"schema 变了（加 BM25 函数 / 加 category 分派），必须重建一次：\n"
                f"    python src/rag/ingestion/indexer.py --drop\n"
                f"数据源是 chunks.jsonl，重建无损，只是重新调一次 embedding。"
            )
        # 旧版由应用层写入稀疏向量（metric_type=IP、无 BM25 函数）。此类表虽可查询，
        # 但 BM25 分数口径不同，混用会产生不可比的排序结果，只能重建。
        kind = _has_bm25(client, name)
        if kind is False:
            raise RuntimeError(
                f"collection `{name}` 不是内置 BM25 形态（没有 BM25 函数 / 稀疏 metric 是 IP）。\n"
                f"换成内置 BM25 必须重建，旧表里的稀疏向量是应用层算的，不能复用：\n"
                f"    python src/rag/ingestion/indexer.py --drop"
            )
        if kind is None:
            print("  ⚠ 读不出该表是否内置 BM25（describe_index 不可用），按复用继续；"
                  "若检索分数异常请加 --drop 重建")
        actual = existing_dim(client, name)
        if actual is not None and actual != dim:
            raise RuntimeError(
                f"collection `{name}` 现有 {actual} 维，配置是 {dim} 维。\n"
                f"换过 embedding 模型就必须重建，加 --drop 重跑。"
            )
        return f"复用（{actual or '?'} 维 + 内置 BM25）"

    index_params = client.prepare_index_params()
    index_params.add_index(field_name=VECTOR_FIELD,
                           index_type="AUTOINDEX",
                           metric_type="COSINE")
    # 内置 BM25：metric_type 必须为 BM25 而非 IP。稀疏字段值由函数生成，
    # 客户端写入的稀疏向量不会被该类型表接受；k1/b 为索引参数，修改后需重建索引。
    index_params.add_index(field_name=SPARSE_FIELD,
                           index_type="SPARSE_INVERTED_INDEX",
                           metric_type="BM25",
                           params={
                               "inverted_index_algo": "DAAT_MAXSCORE",
                               "bm25_k1": settings.bm25_k1,
                               "bm25_b": settings.bm25_b,
                           })
    client.create_collection(collection_name=name,
                             schema=build_schema(client, dim),
                             index_params=index_params)
    return f"新建（{dim} 维 + 内置 BM25）"


def upsert_chunks(client: MilvusClient, name: str,
                  rows: list[dict], vectors: dict[str, list[float]],
                  stats: Stats) -> None:
    """以 chunk_id 为主键执行 upsert，保证幂等：重复运行覆盖同一条记录，不会产生重复数据。

    稀疏字段不出现在写入数据中，由 BM25 函数根据 `text` 自动生成，客户端传入
    反而会被拒绝。稠密向量仍需在调用前计算，函数仅处理文本字段。
    """
    data = []
    for r in rows:
        vec = vectors.get(r["chunk_id"])
        if vec is None:
            continue
        data.append({
            "chunk_id": r["chunk_id"],
            VECTOR_FIELD: vec,
            TEXT_FIELD: r["text"],
            "doc_id": r["doc_id"],
            "shop": r["shop"],
            "voucher_name": r["voucher_name"],
            "voucher_type": r["voucher_type"],
            "form": r["form"],
            "section": r["section"],
            "serial": r["serial"],
            "category": r.get("category") or "",
            "page": r["page"],
            "chars": r["chars"],
        })

    if not data:
        return

    res = client.upsert(collection_name=name, data=data)
    count = 0
    if isinstance(res, dict):
        count = int(res.get("upsert_count") or res.get("insert_count") or 0)
    stats.upserted = count or len(data)
    client.flush(name)


def ensure_loaded(client: MilvusClient, name: str) -> None:
    """确保 collection 处于已加载状态。Milvus 写入后 collection 处于 unloaded，未加载时检索会报 not loaded。"""
    try:
        state = client.get_load_state(name)
        raw = state.get("state") if isinstance(state, dict) else getattr(state, "state", None)
        if "Loaded" in str(raw):
            return
    except Exception:                                # noqa: BLE001
        pass
    client.load_collection(name)


# ---------------------------------------------------------------------------
# 5. 编排 + 统计
# ---------------------------------------------------------------------------
def report(stats: Stats, collection: str, mode: str) -> int:
    print("\n" + "-" * 62)
    print(f"collection   {collection}（{mode}）")
    print(f"读入有效     {stats.total} 条")
    print(f"稠密向量化   {stats.embedded} 条，{stats.tokens} token")
    print(f"analyzer 词典 {stats.vocab} 个词")
    print(f"写入成功     {stats.upserted} 条")
    print(f"耗时         {stats.elapsed:.1f}s")

    if stats.invalid:
        print(f"\n校验不通过 {len(stats.invalid)} 条（未消耗 API）：")
        for k, v in stats.invalid[:10]:
            print(f"  {k}  {v}")
    if stats.failed:
        print(f"\n向量化失败 {len(stats.failed)} 条：")
        for k, v in stats.failed[:10]:
            print(f"  {k}  {v}")

    # 稀疏向量由 Milvus 在写入时根据 text 生成，不作为应用层的成功/失败统计项；
    # 客户端可校验的仅为 upsert 条数是否等于有效条数。
    ok = (stats.upserted == stats.total and stats.embedded == stats.total
          and not stats.invalid and not stats.failed)
    print("-" * 62)
    print("全部通过" if ok else "存在未入库数据，见上方清单")
    return 0 if ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="chunks.jsonl → Milvus（稠密 + 内置 BM25）")
    ap.add_argument("--input", type=Path, default=settings.chunks_path)
    ap.add_argument("--collection", default=settings.milvus_collection)
    ap.add_argument("--drop", action="store_true",
                    help="先删 collection 再建（改模型/维度/analyzer 时用）")
    args = ap.parse_args()

    t0 = time.time()
    stats = Stats()
    print(f"稠密 {settings.embedding_model} · {settings.embedding_dim} 维 · "
          f"每批 {settings.embedding_batch_size} 条")
    print(f"内置 BM25 k1={settings.bm25_k1} b={settings.bm25_b} · jieba 搜索模式（hmm 关）")
    print(f"来源 {args.input}")

    rows, bad = load_chunks(args.input)
    stats.invalid = bad
    stats.total = len(rows)
    if not rows:
        print("没有可入库的数据，终止")
        return 1

    print(f"\n[1/4] 校验：{len(rows)} 条有效，{len(bad)} 条被拦下")

    # 词典必须早于建表：analyzer 属于 schema 的一部分，create_collection
    # 时会打开 extra_dict_file，文件不存在将抛出 IOError。写入挂载点后
    # 容器即可读取，无需人工复制。
    print("\n[2/4] analyzer 词典")
    try:
        write_analyzer_dict(rows, stats)
    except RuntimeError as e:
        print(f"  {e}")
        print("  未进入建表步骤，collection 与旧词典均未改动")
        return 1

    # 先连接数据库再执行向量化：Milvus 未启动或 schema 不匹配时立即失败，避免无谓消耗 token
    print("\n[3/4] 建表")
    client = MilvusClient(uri=settings.milvus_uri, token=settings.milvus_token)
    mode = ensure_collection(client, args.collection, settings.embedding_dim, args.drop)
    print(f"  {args.collection} {mode}")

    print("\n[4/4] 稠密向量化 + 写入")
    embed_client = get_embed_client()
    vectors = embed_all(embed_client, rows, stats)
    upsert_chunks(client, args.collection, rows, vectors, stats)
    ensure_loaded(client, args.collection)

    stats.elapsed = time.time() - t0
    return report(stats, args.collection, mode)


if __name__ == "__main__":
    raise SystemExit(main())
