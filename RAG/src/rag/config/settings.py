"""环境变量与路径：进程启动配置。

用法：
    from rag.config import settings
    settings.embedding_dim

配置分为两层：本模块管理启动时需要读取的内容（路径、环境变量、Settings 实例）；
分块参数与文档格式表属于语料领域常量，位于 `chunking.py`。职责分离后，修改
分块参数无需在大量数据库与模型配置中定位。
"""
from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# src/rag/config/settings.py 的 parents[3] 为项目根目录。路径不依赖 CWD：
# 在 PyCharm 等环境直接运行脚本时，工作目录可能是脚本所在目录，相对路径会指向
# src/rag/config/ 下而无法读取根目录 .env。该层级依赖当前文件位置，移动文件时
# 需同步调整，否则 .env 会静默读取失败。
ROOT = Path(__file__).resolve().parents[3]

# 数据分层：raw 仅存放原始文件（只新增不修改），build 存放可重算的派生产物。
# 分离后清理时可直接删除整个 build/ 目录，不影响原始文件。
DATA_DIR = ROOT / "src" / "data"
RAW_DIR = DATA_DIR / "raw"
BUILD_DIR = DATA_DIR / "build"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- 向量化（阿里云百炼，OpenAI 兼容接口） ---
    dashscope_api_key: str = ""
    embedding_model: str = "qwen3.7-text-embedding-flash"
    embedding_dim: int = 1024
    embedding_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # 兼容接口限制：单次最多 10 条（不是 32 条），超出会直接报错。
    embedding_batch_size: int = 10

    # --- 向量库（Milvus standalone，当前部署在 Ubuntu 虚拟机，compose 位于 /opt/milvus） ---
    # 具体地址由 .env 的 MILVUS_URI 指定（虚拟机接入方式见 docs/handover.md）。
    milvus_uri: str = "http://localhost:19530"
    milvus_token: str = ""          # 该 compose 未启用鉴权，留空
    milvus_collection: str = "vouchers"

    # --- 券表（本机 MySQL 8.0，独立 rag 库，不与 Milvus compose 混用） ---
    # 以下字段为读取契约：pydantic-settings 仅按声明在 .env 中查找同名键，若移除
    # 声明，.env 中的 DB_* 将不再被读取，访问 settings.db_host 会触发
    # AttributeError。因此这里刻意不设默认值，缺键时启动即报错，避免静默回落到
    # 不可用地址后再排查连接错误。db_password 例外，允许空密码。
    # 与 Milvus 为职责分工而非主备：Milvus 存储 chunk 文本与向量，负责条款语义
    # 召回；本表仅存储券的规范化字段，负责全集统计、条件筛选与排序（如最便宜的券）。
    db_host: str
    db_port: int
    db_user: str
    db_password: str = ""
    db_name: str
    # 短连接，每次查询建立并关闭连接。MySQL 默认 wait_timeout 为 8 小时，会
    # 单方面断开空闲连接；短连接可避免 "MySQL server has gone away"。
    db_timeout: int = 5

    # --- 提问者身份 ---
    # 身份由 Java 侧登录态传入（`POST /chat` 的 `user_id`），本项目不再持有默认
    # 用户：缺失身份时订单类问题一律拒答（未登录，请登录后再查），绝不回退到某个
    # 固定用户——那会以他人身份查询订单。未登录用户仍可询问券规则（不涉及订单）。
    #
    # **不做归属判断。** 查询他人订单与查询不存在订单返回相同结果，均为空；
    # 不区分“不存在”与“不属于当前用户”，因为区分会泄露订单号是否存在。

    # --- 稀疏检索（Milvus 内置 BM25，分词交给 analyzer） ---
    # 分词配置成为 schema 的一部分，索引侧与查询侧共用同一 analyzer，从结构上
    # 避免两侧词表不一致。analyzer 配置见 `ingestion/jieba_dict.py`。
    #
    # analyzer 参数中的三项关键配置：`hmm=False` 避免产生“元减”这类跨词伪词；
    # `mode=search` 补充长词的子词；`regex` 过滤器过滤单字汉字。
    bm25_k1: float = 1.5            # 词频饱和速度，作为索引参数传给 Milvus
    bm25_b: float = 0.75            # 长度归一化强度，短文本语料可调小到 0.5

    # analyzer 自定义词典。indexer 先写入本地 `analyzer_dict_path`；Milvus 部署在
    # 另一台机器（当前为 Ubuntu 虚拟机）时，配置 `analyzer_dict_remote` 指向
    # `user@host:/宿主机上的词典绝对路径`（scp 格式），indexer 写完本地后通过
    # OpenSSH 的 scp 推送过去，推送成功才进入建表。推送失败直接抛异常中止，
    # 此时尚未执行 ensure_collection（可能触发 --drop），不会丢集合或沿用旧词典。
    #
    # 注意区分“本地暂存路径”与“Milvus 能读到的路径”：`analyzer_dict_path` 只是
    # 运行 indexer 的本机上的暂存位置；Milvus 读取的是其所在宿主机的挂载目录
    # （当前虚拟机为 /opt/milvus/volumes/milvus/dicts/voucher_terms.txt），
    # 由下面的 `analyzer_dict_remote` 指定推送目标。两者不指向同一台机器时，
    # 若忘记配置远程目标，词典不会到达容器，建表时 Milvus 读不到文件而失败。
    analyzer_dict_path: Path = Path("dicts/voucher_terms.txt")
    # 远程同步目标，形如 `user@your-milvus-host:/opt/milvus/volumes/milvus/dicts/voucher_terms.txt`。
    # 留空表示不推送（仅 Milvus 与本机共享挂载目录的旧布局适用）。需要免密 SSH
    # （scp 以 BatchMode 模式执行，未配好时立即失败而不是停在密码输入）。
    analyzer_dict_remote: str = ""
    # 容器内绝对路径，写入 analyzer 配置。跨机部署时它是 `analyzer_dict_remote`
    # 目标在容器内的对应路径，两者必须指向同一份文件；与 `analyzer_dict_path`
    # 分别供 Python 写入与 Milvus 读取，不能合并。
    milvus_dict_path: str = "/var/lib/milvus/dicts/voucher_terms.txt"

    # --- 检索 ---
    #   top_k   最终返回条数，同时也是**每路召回条数**。不设独立 recall_k：
    #           召回宽度不通过单跳增大 limit，而是通过重检索（retrieval_max_hops）
    #           多轮累积候选。二者获取的信息不同：增大 limit 得到同一批近邻中排名
    #           更靠后的结果，多轮重检索得到改写查询后新出现的结果。
    #   rrf_k   RRF 平滑常数，公式为 1/(k+rank)。k 越小，不同名次间分差越大，
    #           排序区分度越高；k 越大越平缓，依赖“两路均命中”这一事实。
    #           原论文默认值为 60，适用于大规模候选；小语料如需拉开同路内名次
    #           差距，可降至 10~20。
    #           注意：双路命中的分数约为单路的两倍，属于设计预期。
    top_k: int = 5
    rrf_k: int = 60

    # --- 重检索（sufficiency 循环） ---
    # 检索后由模型阅读已获取资料，判断是否足够回答问题。不足时围绕缺失方面
    # 改写查询再检索，候选**累积**（不清空），最多执行 retrieval_max_hops 轮。
    #
    # 判据使用模型而非分数阈值：RRF 的 score 为 1/(k+rank)，仅具有名次含义；
    # 重排分数集中在 0.7~0.99 且头部较平。负例中无关问题的最高分可达 0.38，
    # 高于部分真实问题。两类分数均不具备“低于 X 即不达标”的语义。
    #
    # 代价：第一跳即足够时仍增加一次模型调用（关闭 thinking，约 1~2s）；不足时
    # 按轮累加，最多 3 轮。重排每轮执行一次，候选来自累积池而非单轮结果。
    retrieval_max_hops: int = 3

    # --- 重排 ---
    # 使用 DashScope 的 rerank 接口，与 embedding 共用同一 key，无需本地下载模型。
    # Cross-Encoder 将 (query, doc) 拼接后输入模型，输出单一相关性分数，两路混合
    # 后的结果可在同一标尺上重排。
    #
    # 默认开启，但属于可选层：调用失败或 key 缺失时静默退回原顺序，不应因重排
    # 故障导致整条检索链不可用。语料规模较小（几十条）时收益有限，如需减少一次
    # API 调用可关闭。
    rerank_enabled: bool = True
    # 使用 qwen3-rerank。qwen3-vl-rerank 的免费额度耗尽后返回
    # 403 AllocationQuota.FreeTierOnly；由于重排失败会静默退回原顺序，该状态下
    # 检索实际未执行重排。qwen3-rerank 在同一端点、同一请求体下可用；
    # qwen3-rerank-plus 不存在（返回 400 Model not exist）。
    rerank_model: str = "qwen3-rerank"
    rerank_max_candidates: int = 20   # 送模型的上限，控制延迟与成本
    rerank_timeout: int = 15

    # --- 对话模型（在线问答：路由 / 生成 / 校验） ---
    # 使用 DeepSeek 官方接口，key 为 DEEPSEEK_API_KEY，与百炼的 DASHSCOPE_API_KEY
    # 不同。embedding 与 rerank 仍在百炼，不受本配置影响。
    #
    # flash 档默认开启 thinking。路由与生成均为短输出任务，需要显式关闭：开启会
    # 增加数倍 token 消耗，延迟上升至两三秒；此外 thinking 模式下 temperature
    # 不生效，导致路由结果不可复现。
    deepseek_api_key: str = ""
    deepseek_base_url: str = "https://api.deepseek.com"
    chat_model: str = "deepseek-flash"
    chat_timeout: int = 30
    chat_temperature: float = 0.0   # 路由结果需可复现，固定为 0

    # --- 生成模型（仅 generate 与 rewrite_answer 使用，预留配置） ---
    # 为生成侧切换更小模型预留的配置：gen_model 为空时回退到 chat_model；
    # gen_base_url / gen_api_key 为空时分别回退到 deepseek_base_url /
    # deepseek_api_key，即不填写这些键时行为与当前保持一致。gen_enable_thinking
    # 为布尔值，无空值状态，默认 False 表示生成侧关闭思考。
    # 注意：当前仅声明配置字段，调用侧尚未接入。
    gen_model: str = ""
    gen_base_url: str = ""
    gen_api_key: str = ""
    gen_enable_thinking: bool = False

    # 路由置信度低于此值判定为“不确定”，统一回落到 SEARCH 安全出口，
    # 由取数节点按实际数据决定查库或检索条款；误判为 CHITCHAT 或 REFUSE 会直接
    # 丢失答案，因此需保持保守阈值。历史 32 条评测中，0.50 档包含两道应检索的
    # 样本（「下午茶券78元那张…」「夜宵套餐98元…」），下调阈值会使这类低置信
    # 判定被直接采纳。0.55 为当前评测下的最优切点。
    route_min_confidence: float = 0.55

    # --- 分块（更换语料时只需调整此处或通过命令行传参，切分逻辑不变） ---
    chunk_size: int = 500           # 单块上限；仅超过时才二次切分
    chunk_overlap: int = 60         # 二次切分时相邻块共享的字符数
    min_chunk: int = 30             # 小于此值的碎片并入相邻块
    # 标题白名单，逗号分隔；留空字符串时所有 ## 均视为标题
    heading_whitelist: str = ("范围,限制,须知,失效,时段,期限,供应,叠加,"
                              "领取,菜品,参数,明细,能买,门槛,核销,说明")
    heading_max_len: int = 16       # 超过此长度的 ## 判定为正文而非标题
    inject_prefix: bool = True      # 是否为每块拼接领域前缀
    chunks_path: Path = BUILD_DIR / "chunks.jsonl"

    # 券号映射：语料原始券号（`V` + 9 位）→ Java 侧 `tb_voucher.id`。由券池导入
    # 脚本写出，`ingestion/splitter.py` 依据它把 chunk 的 `serial` 覆写为 Java 券号，
    # `eval` 的金标归一（`canon_code`）同样读取它。文件缺失时 splitter 保留原券号
    # 并告警——此时券号过滤会全部落空，必须重跑导入与切分。
    voucher_id_map_path: Path = BUILD_DIR / "voucher_id_map.json"

    # --- 语料类别 ---
    # raw/<category>/x.pdf 归为 category；raw 根目录下的文件归入此类。
    default_category: str = "voucher"

    # --- PII 脱敏 ---
    # 切分前对手机号、身份证号、银行卡号、邮箱、固话打码。券规则中的 400 企业
    # 电话不在规则范围内，不会被误处理。
    mask_pii: bool = True

    # --- 文档解析（MinerU） ---
    # 完整模式需要 token（在 https://mineru.net 申请），flash 模式不需要。
    # 完整模式包含版面、公式与表格识别，输出质量明显高于 flash，但速度较慢且有限额。
    mineru_token: str = ""
    mineru_full: bool = True        # False 则退回 flash_extract
    mineru_model: str = "vlm"       # vlm / pipeline / html


settings = Settings()
