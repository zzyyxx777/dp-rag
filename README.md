# 加入了 RAG 智能客服系统的点评项目（dp-rag）

## 项目简介

dp-rag 是一个面向本地生活团购券/代金券客服场景的智能问答系统，在原点评项目的基础上加入了独立的 Python RAG 智能客服系统，实现券规则咨询、个人订单查询、游客问答与拒答兜底。

系统支持用户用自然语言咨询团购券的价格、有效期、预约要求、叠加规则、退款规则、适用门店和套餐明细，也可以查询当前登录用户名下的订单状态与支付情况：

- 游客可以咨询券规则；涉及订单的问题会提示先登录。
- 登录用户的身份由 Java 侧从登录 token 解析得到，再注入 RAG，不信任前端传入的 `user_id`。
- 超出券业务范围的问题（如停车位、发票、加盟等）会拒答并引导联系人工客服。
- RAG 服务不可用时，Java 侧返回「客服暂时不可用」，不影响原业务主流程。

### 系统架构

```text
浏览器（Nginx 静态页面）
        │
        ▼
   Nginx :8080
        │  /api/*
        ▼
 Java Spring Boot :8081
        ├── MySQL :3306（tb_shop / tb_voucher / tb_voucher_order 等）
        ├── Redis :6379（登录态、店铺缓存、秒杀库存与防重）
        ├── RocketMQ :9876（秒杀订单异步消费）
        └── POST /ai/chat
                  │
                  ▼
         Python FastAPI :8000
                  ├── MySQL :3306（与 Java 共用券表、订单表、店铺表）
                  └── Milvus :19530（稠密向量 + 内置 BM25）
```

### 核心功能

#### 1. Java 与 Python 双服务协作

- Java 后端 `dianping` 在原有 Spring Boot 业务接口之外新增 `AiChatController`，对外提供 `POST /ai/chat`，作为前端统一调用的智能客服聚合接口。
- Java 侧通过 `RestTemplate` 调用本机 Python FastAPI RAG 服务，`application.yaml` 中配置连接超时 1 秒、读取超时 8 秒；RAG 异常或不可用时返回「客服暂时不可用，请稍后再试」，不会影响店铺、优惠券、秒杀、笔记等原有业务流程。
- Python RAG 服务只监听 `127.0.0.1:8000`，不直接暴露给浏览器；浏览器请求由 Nginx 通过 `/api` 统一反向代理到 Java `8081`，再由 Java 转发到 Python `8000`。
- Java 与 Python 共用同一份 MySQL 数据库：Java 负责业务写入与登录态，Python 通过 `tb_shop`、`tb_voucher`、`tb_seckill_voucher`、`tb_voucher_order` 读取券、店铺与订单数据，保证两侧券号、订单号和门店信息一致。

#### 2. 用户身份与权限隔离

- 登录、登出、token 续期等账号能力由 Java 侧负责；登录时服务端将用户信息写入 Redis，前端只保存 token。
- `/ai/chat` 不信任前端传入的用户 ID。Java 从请求头 `authorization` 中取 token，经 Redis 解析出 `UserHolder` 后得到当前用户 ID，再以 `user_id` 注入发给 Python RAG 的请求。
- 游客访问 `/ai/chat` 时传入空用户标识：可以正常咨询团购券规则，但涉及「我的订单」「我买的券」等问题时会返回未登录提示，不查询任何订单数据。
- 登录用户查询订单时，Python 工具层强制按服务端注入的 `user_id` 过滤，不接受问题文本里伪造身份；验证码、密码等敏感字段不会传给 RAG。

#### 3. 智能客服 RAG 处理链路

Python 侧使用 LangGraph 编排智能客服流程：

```text
route ──CHITCHAT──▶ generate ──▶ END
      ──REFUSE────▶ reply_refuse ──▶ END
      ──SEARCH────▶ search ──▶ generate ──▶ verify
                                         ├── 通过 ──▶ END
                                         ├── 重写答案 ──▶ verify
                                         ├── 抽取式兜底 ──▶ verify
                                         └── 仍不通过 ──▶ 转人工回复
```

- **路由节点 `route`**：三分类判断用户问题应该走 `CHITCHAT`、`SEARCH` 还是 `REFUSE`，同时抽取门店/券名实体、生成规范化查询，并结合置信度阈值、规则兜底、池内实体覆盖层和路由缓存保证判定稳定。
- **输入护栏**：在调用模型前通过纯函数检测提示词注入、越权身份声明等明显异常请求，命中后直接进入拒答出口；登记过的门店名、券名由数据库动态读取，避免依赖手工维护的问题词表。
- **取数节点 `search`**：优先以低成本查 MySQL 券表和订单表，再判断现有证据是否足以回答；证据不足时进入 Milvus 条款检索。取数结果包含券身份、订单状态、引用编号和检索轨迹，供生成和校验使用。
- **工具化查询**：RAG 提供只读工具 `get_vouchers`、`get_orders`、`search_kb`：前者查询券目录与门店信息，`get_orders` 按当前用户查询订单，`search_kb` 按券号、店名或全库检索条款；身份和查询范围由服务端约束。
- **混合检索**：使用 Milvus standalone 保存 275 个条款切片，稠密路使用 1024 维 `qwen3.7-text-embedding-flash` 向量，稀疏路使用 Milvus 内置 BM25；两路结果经 RRF 融合后用 `qwen3-rerank` 精排。
- **中文分词与数据治理**：稀疏检索使用 jieba 搜索模式关闭 HMM，并把券名、门店名写入自定义词典推送到 Milvus；离线入库流程支持 MinerU 文档解析、切片去重、券号映射、正文编号清理和 PII 脱敏。
- **多跳补检索**：检索层采用 Self-RAG 式充分性判断，证据不足时改写查询继续检索，候选累积，最多执行 3 轮（默认 `top_k=5`、`rrf_k=60`）；对用户点名的券还提供 `run_cover` 保底召回。
- **生成节点 `generate`**：把券身份、订单行、条款原文和检索结果组织成带引用编号的证据块，模型只依据证据回答；有效期、截止日等时效结论由代码根据条款和支付时间计算后写入证据，避免模型自行算日期。
- **校验与修复**：`verify` 先执行非空、引用、反问、金额/时效出处、内部编号等硬规则，再调用独立 LLM Judge 检查说反、编造与关键信息缺失；不通过时依次尝试答案重写、抽取式兜底，仍不通过才转人工话术。
- **会话管理**：FastAPI 层使用内存 `SessionStore` 维护会话，最多保留最近 5 轮问答，支持基于上一轮实体和指代的追问；服务重启后会话丢失属于可接受降级。

#### 4. 点评业务能力

- **店铺模块**：支持店铺类型列表、按类型/距离查询门店、店铺详情与营业时间展示；使用 Redis GEO 做门店距离查询，并配合逻辑过期缓存降低数据库压力。
- **券与秒杀模块**：支持店铺优惠券列表、代金券/套餐券展示、折扣与有效期展示；秒杀券通过 Redis + Lua 脚本原子判断库存与一人一单，Redisson 分布式锁保证并发下单安全，RocketMQ 异步消费创建订单，避免同步下单阻塞。
- **点评社区模块**：支持探店笔记发布、笔记列表/详情、点赞、评论、关注与关注流；用户登录、登出、签到、token 续期和图片上传均可在后端完成。
- **缓存与预热**：店铺详情缓存、秒杀库存、已下单用户集合由 `warmUp` 测试一次性预热，保证 Redis 重启后页面和秒杀链路快速恢复。

#### 5. 前端客服集成

- 在首页右上角增加客服图标，在个人主页退出登录按钮左侧增加客服按钮，点击进入智能客服页面；退出客服时会根据来源返回首页或个人主页。
- 智能客服页面支持展示当前登录昵称与头像，未登录时展示默认头像；用户消息头像与账号头像同步。
- 预设问题使用题库随机抽取，按屏幕宽度动态计算单行可容纳数量，放不下时自动减少展示条数而不换行；用户开始提问后自动收起预设问题。
- 对话页面使用同一套 `Result` 协议适配 Java `/api/ai/chat` 返回，展示回答正文、引用券信息和拒答/登录提示，同时支持游客直接提问。

## 目录结构

```text
dp-rag/
├── dianping/                 # Java Spring Boot 后端（端口 8081）
│   ├── pom.xml
│   └── src/
│       ├── main/java/com/dianping/
│       ├── main/resources/   # application.yaml、Lua 脚本、Mapper、SQL
│       └── test/java/com/dianping/
├── RAG/                      # Python RAG 服务（端口 8000）
│   ├── pyproject.toml
│   ├── uv.lock
│   ├── .env.example
│   ├── src/rag/              # 路由、取数、生成、校验、修复、检索、入库
│   ├── src/data/raw/         # 原始券文档（PDF/HTML）
│   ├── src/data/build/       # chunks.jsonl、voucher_id_map.json
│   ├── eval/                 # 评测脚本与 datasets
│   └── web/                  # RAG 自带调试页面
├── nginx/
│   └── dianping/             # 前端静态页面（部署到 Nginx）
└── .gitignore
```

## 技术栈

- **Java 后端**：JDK 8、Spring Boot 2.7、MyBatis-Plus、MySQL 8.0、Redis、Redisson、RocketMQ、Lua
- **Python RAG**：Python 3.12、FastAPI、LangGraph、Pydantic、Milvus（稠密向量 + 内置 BM25）、jieba、pymysql
- **模型服务**：DeepSeek（对话/路由/校验/修复）、阿里云百炼 DashScope（`qwen3.7-text-embedding-flash`、`qwen3-rerank`）
- **前端与部署**：Vue 2、Element UI、Nginx

## JMeter 秒杀并发测试结果

### 测试条件

- 工具：Apache JMeter 5.6.3
- 测试接口：`POST http://localhost:8080/api/voucher-order/seckill/12`（经 Nginx 转发到 Java）
- 测试券：`voucher_id = 12`，初始库存 `100`
- 并发用户：`300` 个独立用户 / 独立登录 token，每用户 1 次请求，使用 Sync Timer 同时发起
- 测试后已清理测试用户、测试订单和 Redis 测试数据，并恢复库存与秒杀集合

### 测试结果

| 指标 | 结果 |
| --- | --- |
| 总请求数 | 300 |
| HTTP 200 响应 | 300（错误率 0.00%） |
| 成功创建订单 | 100 笔 |
| 库存不足业务拒绝 | 200 笔 |
| 超卖数量 | 0 |
| 成功订单用户去重数 | 100（无重复下单 / 无超卖） |
| 平均响应时间 | 226.55 ms |
| 最小响应时间 | 50 ms |
| P50 响应时间 | 105 ms |
| P90 响应时间 | 562 ms |
| P95 响应时间 | 568 ms |
| P99 响应时间 | 574 ms |
| 最大响应时间 | 577 ms |
| JMeter 汇总吞吐 | 356.7 req/s |

> 说明：接口统一返回 HTTP 200，业务结果由 `Result.success` 区分；本次并发测试中库存精确扣完，没有出现超卖或同一用户重复下单。

## RAG 评测集结果

评测使用固定数据集与固定裁判口径（生成/裁判模型：`deepseek-flash`，评测维度包括检索、路由、答案、端到端四层）。

### 1. 答案评测（273 条）

| 指标 | 结果 |
| --- | --- |
| 总体通过率 | **98.90%**（273 条） |
| 正例通过率 | **98.79%**（247 条） |
| 引用归属正确率 | **99.19%** |
| 金标要点覆盖率 | **98.38%** |
| 说反案例 | **0** |
| 编造 / 无依据案例 | **0** |
| 负例拒答率 | **100.00%**（26 条） |
| 校验修复触发次数 | 0（首答全部通过校验） |

### 2. 意图路由评测（117 条）

| 类别 | 准确率 |
| --- | --- |
| 总体三分类准确率 | **97.44%**（117 条，错判 3 条） |
| `SEARCH` | 100.00%（77 / 77） |
| `CHITCHAT` | 100.00%（17 / 17） |
| `REFUSE` | 86.96%（20 / 23） |
| 模型兜底触发 | 0 |

### 3. 检索评测（247 条）

| 指标 | Hybrid（稠密 + BM25 + RRF + rerank） |
| --- | --- |
| Hit@1 | **99.19%** |
| Hit@3 | **100.00%** |
| R@3 | **100.00%** |
| P@1 | **99.19%** |
| MRR | **0.996** |

说明：当前评测集中大量查询包含券名或门店名，检索集已接近饱和；负例 26 条的 top1 平均检索分数为 0.0248。

### 4. 端到端评测（16 条）

| 指标 | 结果 |
| --- | --- |
| 路由准确率 | **100.00%**（16 / 16） |
| 拒答准确率 | **100.00%**（3 / 3） |
| 答案通过率 | 69.23%（13 条答案题，9 条通过） |
| 关键词命中率 | 66.67%（12 条） |
| 通过校验比例 | 92.31%（13 条） |
| 校验修复触发率 | 0.00% |
| 端到端 P50 | **1534 ms** |
| 端到端 P95 | **1790 ms** |
| 端到端平均耗时 | 1239.7 ms |
| 各节点 P50（route / search / generate / verify） | 3 ms / 519 ms / 570 ms / 392 ms |

## 启动步骤

### 0. 环境准备

需要准备以下服务：

| 组件 | 默认地址 | 说明 |
| --- | --- | --- |
| MySQL 8.0 | `127.0.0.1:3306` | 存放券表、订单表、店铺表等业务数据 |
| Redis | `127.0.0.1:6379` | 登录态、缓存、秒杀库存与防重 |
| RocketMQ NameServer / Broker | `127.0.0.1:9876` | 秒杀订单异步消费 |
| Milvus standalone | `127.0.0.1:19530` | RAG 券条款向量与 BM25 索引 |
| Python | 3.12+ | 运行 RAG 服务，推荐使用 `uv` |
| JDK / Maven | JDK 8 / Maven 3.9+ | 运行 Java 后端 |
| Nginx | `8080` | 托管前端页面并反向代理 `/api` |

### 1. 初始化 MySQL 数据库

先创建数据库并导入初始化脚本：

```bash
mysql -uroot -p -e "CREATE DATABASE IF NOT EXISTS dianping DEFAULT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
mysql -uroot -p --default-character-set=utf8mb4 dianping < dianping/src/main/resources/db/dianping.sql
```

> `dianping.sql` 提供表结构与基础数据。如果要复现完整券池/订单评测结果，请将实际的 `tb_shop`、`tb_voucher`、`tb_seckill_voucher`、`tb_voucher_order` 等业务数据导入 `dianping` 库，或通过环境变量 `DB_NAME` 指向已有数据库。

### 2. 启动基础服务

1. 启动 MySQL、Redis、RocketMQ（NameServer + Broker）和 Milvus standalone。
2. 确认端口可访问：MySQL `3306`、Redis `6379`、RocketMQ `9876`、Milvus `19530`。

RocketMQ 示例（请按本机安装路径调整）：

```bash
mqnamesrv
mqbroker -n 127.0.0.1:9876
```

### 3. 配置并启动 Python RAG 服务

进入 `RAG`：

```bash
cd RAG
```

复制环境配置并填写真实值：

```bash
# Windows PowerShell
Copy-Item .env.example .env

# Linux / macOS
cp .env.example .env
```

至少配置以下项：

- `DASHSCOPE_API_KEY`：阿里云百炼，用于 embedding 与 rerank
- `DEEPSEEK_API_KEY`：DeepSeek，用于路由 / 生成 / 校验
- `MILVUS_URI`：Milvus 地址，例如 `http://127.0.0.1:19530`
- `DB_HOST` / `DB_PORT` / `DB_USER` / `DB_PASSWORD` / `DB_NAME`：与 Java 共用的 MySQL 配置，默认库名为 `dianping`
- `MINERU_TOKEN`：仅重新解析原始 PDF 时需要，运行问答可留空

安装依赖并启动 RAG 服务：

```bash
uv sync

# Windows
.venv\Scripts\python.exe src\rag\api\main.py

# Linux / macOS
.venv/bin/python src/rag/api/main.py
```

服务启动后监听 `127.0.0.1:8000`，可先检查：

```bash
curl http://127.0.0.1:8000/health
```

仓库已附带 `src/data/build/chunks.jsonl` 和 `voucher_id_map.json`，可以直接执行向量入库：

```bash
.venv\Scripts\python.exe src\rag\ingestion\indexer.py --drop
```

如果修改了原始语料，需要依次重新解析、切分、入库：

```bash
.venv\Scripts\python.exe src\rag\ingestion\loader.py --flash
.venv\Scripts\python.exe src\rag\ingestion\splitter.py
.venv\Scripts\python.exe src\rag\ingestion\indexer.py --drop
```

### 4. 配置并启动 Java 后端

`dianping/src/main/resources/application.yaml` 已使用环境变量占位，启动前设置数据库和 Redis 连接信息。PowerShell 示例：

```powershell
$env:DB_HOST = "127.0.0.1"
$env:DB_PORT = "3306"
$env:DB_NAME = "dianping"
$env:DB_USER = "root"
$env:DB_PASSWORD = "your-mysql-password"
$env:REDIS_HOST = "127.0.0.1"
$env:REDIS_PORT = "6379"
$env:REDIS_PASSWORD = "your-redis-password"
```

编译并启动：

```bash
cd dianping
mvn clean package -DskipTests
java -jar target/dianping-0.0.1-SNAPSHOT.jar
```

也可以在 IDEA 中运行主类 `com.dianping.DianpingApplication`，并将上面的环境变量配置到 Run Configuration 中。Java 服务默认监听 `8081`。

启动后建议执行一次缓存预热，把店铺缓存、秒杀库存和已下单集合写入 Redis：

```bash
mvn -Dtest=DianpingApplicationTests#warmUp test
```

也可以在 IDEA 中直接运行 `DianpingApplicationTests#warmUp`。

### 5. 配置并启动 Nginx 前端

将 `nginx/dianping` 目录作为静态站点根目录，并把 `/api` 反向代理到 Java 后端。Nginx 配置示例：

```nginx
server {
    listen 8080;
    server_name localhost;

    location / {
        root /path/to/dp-rag/nginx/dianping;
        index index.html index.htm;
    }

    location /api {
        rewrite /api(/.*) $1 break;
        proxy_pass http://127.0.0.1:8081;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
    }
}
```

检查配置并启动/重载 Nginx：

```bash
nginx -t
nginx -s reload
```

### 6. 启动顺序与访问

推荐启动顺序：

```text
MySQL / Redis / RocketMQ / Milvus
        ↓
Python RAG 服务（8000）
        ↓
Java 后端（8081）→ 可选执行 warmUp 测试
        ↓
Nginx（8080）
```

启动完成后访问：

```text
http://localhost:8080/
```

首页右上角客服图标或个人主页中的「客服」按钮即可进入智能客服页面。接口链路为：

```text
浏览器 → Nginx :8080 → Java /api/ai/chat :8081 → Python /chat :8000 → Milvus / MySQL
```
