# 健康医学常识知识库（RAG 入门项目）

> **项目定位**：这是一个**面向 RAG 初学者的入门项目**。它用一个可以实际运行的健康医学科普问答系统，完整演示「文档导入 → 切片 → 向量化入库 → 检索增强 → 大模型回答」的构建流程，帮助初学者理解 RAG 的基本原理和工程实现。本项目以学习为目的，不是生产级系统。
>
> **学习资料**：流程说明、架构设计、联调记录都在 [`docs/`](docs/) 目录中，建议先读 `docs/FLOWCHARTS.md`。
>
> **免责声明**：系统只做健康医学科普，不提供诊断、不给处方。回答中的联网内容需自行核对，身体不适请及时就医。

---

## 项目截图

| 文档导入 | 知识问答 |
| :---: | :---: |
| ![文档导入页面](data/imgs/import.png) | ![知识问答页面](data/imgs/chat.png) |

左：上传 `.md` 文档并实时查看导入各阶段进度；右：基于知识库的流式问答与阶段进度展示。

---

## 1. 项目简介

这是一个基于 RAG（Retrieval-Augmented Generation，检索增强生成）的健康医学科普问答系统，核心能力有两条：

1. **文档导入（离线建库）**：上传 Markdown 医学文档 → 切分 → 识别医学主题 → 用本地 BGE-M3 生成稠密/稀疏向量 → 写入 Milvus。
2. **知识问答（在线检索）**：用户提问 → 确认医学主题 → 三路并行检索（切片检索 / HyDE / 联网搜索）→ RRF 融合 → Rerank 精排 → 大模型生成答案 → SSE 流式返回。

两个流程通过 Milvus 中的两个集合衔接：

| 集合 | 写入方 | 读取方 | 作用 |
| --- | --- | --- | --- |
| `kb_medical_topics` | 导入流程 | 查询流程（主题确认） | 医学主题词典，用于判断问题属于哪个主题 |
| `kb_medical_chunks` | 导入流程 | 查询流程（切片检索） | 文档切片及向量，真正用于回答问题的内容 |

会话历史保存在 MongoDB 的 `chat_message` 集合中；前端是两个原生 HTML 页面，由后端直接托管。

---

## 2. 技术栈

| 类别 | 选型 |
| --- | --- |
| 语言 / 运行时 | Python 3.12 |
| Web 框架 | FastAPI、Uvicorn（单进程） |
| 工作流编排 | LangGraph |
| LLM 调用 | LangChain + OpenAI 兼容接口（当前配置为 DeepSeek） |
| 向量化 | BGE-M3（FlagEmbedding / Transformers，本地模型） |
| 向量库 | Milvus Lite（`pymilvus`，数据落在 `data/milvus.db`） |
| 会话历史 | MongoDB（`pymongo`） |
| 检索增强 | 百炼联网搜索 MCP、HTTP Rerank 服务 |
| 流式输出 | SSE（Server-Sent Events） |
| 前端 | 原生 HTML + CSS + JavaScript（无构建步骤） |

---

## 3. 目录结构

```text
learn/
├─ README.md
├─ requirements.txt          # 直接依赖清单
├─ .env                      # 本地运行配置（含密钥，禁止提交到仓库）
├─ .gitignore                # 版本管理忽略规则
├─ config/                   # 全局配置
├─ processor/                # LangGraph 工作流（导入 / 查询）
├─ utils/                    # 通用工具（向量、Milvus、Mongo、SSE、重排、任务状态）
├─ tool/                     # 日志工具
├─ web/                      # Web 服务与前端页面
│  ├─ api/                   # FastAPI 路由
│  ├─ page/                  # HTML 页面
│  └─ rag/                   # 上传文件落盘根目录（DATA_BASED_ROOT_DIR）
├─ data/                     # 数据与 Milvus Lite 数据库
├─ models/                   # 本地嵌入模型
├─ docs/                     # 流程 / 架构 / 测试文档
└─ test/                     # 调试脚本
```

### 3.1 `config/` —— 全局配置

| 文件 | 内容 |
| --- | --- |
| `lm_config.py` | 大语言模型配置：API Key、Base URL、模型名、温度，从 `.env` 读取 |
| `milvus_config.py` | 两个 Milvus 集合名：`kb_medical_topics`、`kb_medical_chunks` |
| `reranker_config.py` | Rerank 服务地址、模型名（从 `.env` 读取） |
| `bailian_mcp_config.py` | 百炼联网搜索 MCP 的连接配置 |
| `medical_topic_taxonomy.py` | 文件名 → 医学主题类别的先验规则（如 `药品-xxx.md`） |

### 3.2 `processor/` —— 两条 LangGraph 工作流

#### `processor/import_processor/` —— 文档导入工作流

| 文件 | 内容 |
| --- | --- |
| `main_graph.py` | 导入流程图：组装并编译 LangGraph，`KBImportWorkflow.run()` 是入口 |
| `state.py` | 导入流程的状态结构 `ImportGraphState`（路径、文件信息、切片等） |
| `base.py` | 导入节点基类：统一日志、异常处理，并把节点进度写入 `task_utils` |
| `exceptions.py` | 导入流程自定义异常（如 `ValidationError`、`MilvusError`） |
| `import_config.py` | 切片长度、主题识别上下文长度等参数 |
| `nodes/node_entry.py` | 校验文件存在、后缀必须为 `.md`、提取 `file_title`、按标题查重 |
| `nodes/node_document_split.py` | 按 Markdown 标题初切，超长二次切分，过短合并 |
| `nodes/node_topic_recognition.py` | 用文件名先验 + 前几个切片调用 LLM 识别医学主题，并写入主题词典 |
| `nodes/node_bge_embedding.py` | 调用本地 BGE-M3 为每条切片生成 dense / sparse 向量 |
| `nodes/node_import_milvus.py` | 把带向量的切片批量写入 `kb_medical_chunks`，回填 `chunk_id` |

#### `processor/query_processor/` —— 用户查询工作流

| 文件 | 内容 |
| --- | --- |
| `main_graph.py` | 查询流程图：`MedicalKBQueryWorkflow`（兼容别名 `KBQueryWorkflow`） |
| `state.py` | 查询流程的状态结构 `QueryGraphState`（问题、主题、检索结果、答案等） |
| `base.py` | 查询节点基类：统一日志与异常处理 |
| `nodes/node_topic_confirm.py` | 读历史、保存用户消息、LLM 提取主题并改写问题、主题向量对齐 |
| `nodes/node_search_embedding.py` | 普通向量检索：命中主题时按主题过滤，否则全库检索 |
| `nodes/node_search_embedding_hyde.py` | HyDE：先让 LLM 写一段假设性回答，再一起检索 |
| `nodes/node_web_search_mcp.py` | 百炼联网搜索，失败时返回空结果、不中断流程 |
| `nodes/node_rrf.py` | 对多路检索结果做 RRF 融合、去重 |
| `nodes/node_rerank.py` | 调用 Cross-Encoder 重排，并按来源做截断与取舍 |
| `nodes/node_answer_output.py` | 组装 Prompt、调用 LLM、流式推送、写 Mongo 历史、发送 final 事件 |
| `prompt/topic_recognition.py` | 主题提取与问题改写的提示词 |
| `prompt/search_embedding_hyde.py` | HyDE 假设性文档提示词 |
| `prompt/answer_prompt.py` | 最终回答的提示词（含安全边界） |

### 3.3 `utils/` —— 通用工具

| 文件 | 内容 |
| --- | --- |
| `embedding_utils.py` | 加载 BGE-M3，批量生成稠密 / 稀疏向量 |
| `llm_utils.py` | 创建并复用 LLM 客户端 |
| `milvus_utils.py` | Milvus 客户端单例、混合检索请求构造、`hybrid_search()` |
| `mongo_history_utils.py` | MongoDB 连接、历史消息读写、按会话清空 |
| `reranker_http_utils.py` | 调用 HTTP Rerank 服务 |
| `sse_utils.py` | SSE 队列、事件类型（`ready/progress/delta/final/error`）、流式生成器 |
| `task_utils.py` | **进程内**任务状态与节点进度字典，供导入/查询页面轮询或推送 |

### 3.4 `tool/` —— 日志

| 文件 | 内容 |
| --- | --- |
| `logger.py` | 统一日志器，控制台/文件输出格式 |

### 3.5 `web/` —— Web 服务与前端

#### `web/api/`

| 文件 | 内容 |
| --- | --- |
| `main_service.py` | **当前推荐入口**：把导入、查询两个路由合并到同一个 FastAPI 应用，8000 端口对外 |
| `import_service.py` | 导入接口：`/upload`、`/status/{task_id}`、`/import.html`，以 `APIRouter` 形式提供 |
| `query_service.py` | 查询接口：`/query`、`/stream/{session_id}`、`/history/{session_id}`、`/chat.html`、`/health`，以 `APIRouter` 形式提供 |

> 为什么合并：Milvus Lite 的 `data/milvus.db` 同一时间只允许**一个进程**持有锁。导入、查询如果拆成两个 uvicorn 进程，会互相抢锁（`DataDirLockedError`），所以现在统一由 `main_service` 单进程运行。

#### `web/page/`

| 文件 | 内容 |
| --- | --- |
| `chat.html` | 问答页：流式开关、阶段进度、历史加载、清空对话、图片渲染 |
| `import.html` | 导入页：拖拽/选择 `.md` 文件、上传、轮询任务进度与日志 |

#### `web/rag/`

上传文件的落盘根目录，由 `.env` 的 `DATA_BASED_ROOT_DIR=web/rag` 指定（相对项目根目录）。实际结构为：

```text
web/rag/YYYYMMDD/<task_id>/<原文件名>.md
```

### 3.6 `data/` —— 数据与数据库

| 路径 | 内容 |
| --- | --- |
| `data/medical_md/` | 示例医学 Markdown 文档，命名遵循 `类别-主题.md` |
| `data/imgs/` | README 使用的页面截图：`import.png`、`chat.png` |
| `data/medical_json/` | 早期流程调试产生的中间 JSON（切分结果、Milvus 写入数据等） |
| `data/imported/` | 早期导入测试目录，当前上传流程已改用 `web/rag/` |
| `data/milvus.db/` | **Milvus Lite 数据目录**（不是单个文件），包含集合数据、WAL 和 `LOCK` 文件 |

### 3.7 `models/` —— 本地模型

| 路径 | 内容 |
| --- | --- |
| `models/bge-m3/` | BGE-M3 本地模型权重与配置，约 **2.2 GB**，不参与版本管理 |

**模型来源**

本项目使用 **BGE-M3** 作为向量模型，由北京智源人工智能研究院（BAAI）发布：

- Hugging Face：<https://huggingface.co/BAAI/bge-m3>
- ModelScope 镜像：<https://modelscope.cn/models/BAAI/bge-m3>
- 许可证：MIT

模型文件较大，**不随仓库上传**。拉取代码后，按下面任一方式下载到 `models/bge-m3/`：

```powershell
# 方式一：Hugging Face CLI
huggingface-cli download BAAI/bge-m3 --local-dir models/bge-m3

# 方式二：ModelScope（国内网络更稳）
modelscope download --model BAAI/bge-m3 --local_dir models/bge-m3

# 方式三：git clone（需要 Git LFS）
git clone https://huggingface.co/BAAI/bge-m3 models/bge-m3
```

> 下载完成后，`models/bge-m3/` 下应能看到 `config.json`、`pytorch_model.bin` 等文件。
> 如果目录名或路径不同，请同步修改 `utils/embedding_utils.py` 中的模型路径。

### 3.8 `docs/` —— 项目文档

| 文件 | 内容 |
| --- | --- |
| `FLOWCHARTS.md` | 后端两张核心流程图：文档导入、用户问答，以及代码调用链 |
| `MEDICAL_KB_FLOW.md` | 项目定位、知识源与整体流程说明 |
| `ARCHITECTURE.md` | 架构分层、关键设计决策、参数说明与初学者阅读顺序 |
| `TEST_RESULTS.md` | 后端联调、阈值标定与问题修复记录 |
| `INTERVIEW_GUIDE.md` | 面试口述稿：一分钟介绍、流程要点与常见追问 |

> `docs/` 与当前代码保持一致；如果后续修改了实现，请同步更新对应文档。

### 3.9 `test/` —— 调试脚本

| 文件 | 内容 |
| --- | --- |
| `input_test.py` | 极简的 Python/JSON 编码练习脚本 |
| `milvus_test.py` | 连接 `data/milvus.db`，查看集合数据；**文件里包含删除操作，运行前先确认** |

---

## 4. 整个项目的执行流程

### 4.1 总览

```mermaid
flowchart LR
    subgraph IMPORT["文档导入（离线建库）"]
        A1["Markdown 文档"] --> A2["切片"]
        A2 --> A3["识别医学主题"]
        A3 --> A4["BGE-M3 向量化"]
    end

    A4 --> DB1[("kb_medical_topics<br/>主题词典")]
    A4 --> DB2[("kb_medical_chunks<br/>切片与向量")]

    subgraph QUERY["用户问答（在线检索）"]
        Q1["用户问题"] --> Q2["主题确认"]
        Q2 --> Q3["三路检索"]
        Q3 --> Q4["RRF 融合 / Rerank"]
        Q4 --> Q5["LLM 生成答案"]
    end

    DB1 -. "主题对齐" .-> Q2
    DB2 -. "切片召回" .-> Q3
    Q5 --> OUT["SSE / JSON 返回"]
    Q2 <--> M[("MongoDB<br/>会话历史")]
    Q5 --> M
```

### 4.2 文档导入流程

入口：`POST /upload` → `web/api/import_service.py` → `run_graph_task()` → `processor/import_processor/main_graph.py`

1. **上传与落盘**
   - 前端 `import.html` 只接受 `.md`；
   - 后端为每个文件生成一个 UUID `task_id`；
   - 文件保存到 `web/rag/YYYYMMDD/<task_id>/<文件名>.md`；
   - 标记 `upload_file` 阶段为进行中/已完成。

2. **启动后台任务**
   - 通过 FastAPI `BackgroundTasks` 执行 `run_graph_task()`；
   - 任务状态先置为 `processing`，任何节点异常则置为 `failed`。

3. **LangGraph 逐节点执行**
   - `node_entry`：检查文件存在、后缀必须为 `.md`，提取 `file_title`，按标题查重；重复文件直接结束（幂等）。
   - `node_document_split`：按 Markdown 标题切分，超长再切、过短合并，得到 `chunks[]`。
   - `node_topic_recognition`：结合文件名先验和前几个切片，调用 LLM 识别一个医学主题；主题不存在时写入 `kb_medical_topics`（含主题向量）。
   - `node_bge_embedding`：调用本地 BGE-M3，为每条切片生成 dense（1024 维）和 sparse 向量。
   - `node_import_milvus`：再次检查 `file_title` 是否已入库，然后批量写入 `kb_medical_chunks`。

4. **进度反馈**
   - 每个节点完成后写入 `utils/task_utils.py` 的内存字典；
   - 前端每 2 秒请求 `GET /status/{task_id}`，展示“已完成 / 进行中”节点；
   - 全部完成后状态变为 `completed`。

### 4.3 用户问答流程

入口：`POST /query` 或 `GET /stream/{session_id}` → `web/api/query_service.py` → `run_query_graph()` → `processor/query_processor/main_graph.py`

1. **接收问题**
   - 前端 `chat.html` 提交 `query`、`session_id`、`is_stream`；
   - `session_id` 保存在浏览器 `localStorage`，用于关联 Mongo 历史。

2. **流式模式**
   - 后端创建该 `session_id` 的 SSE 队列并立即返回；
   - 前端用 `EventSource` 连接 `/stream/{session_id}`；
   - 后台任务执行工作流，过程中推送 `ready / progress / delta / final / error` 事件。

3. **主题确认（`node_topic_confirm`）**
   - 读取 MongoDB 最近历史，保存用户原始问题；
   - LLM 提取 `topic_names` 并把问题改写为独立完整的问题；
   - 在 `kb_medical_topics` 做混合检索：
     - 相似度 ≥ 0.75：锁定主题，后续按主题过滤；
     - 0.65 ~ 0.75：只记录候选，仍全库检索；
     - < 0.65：`open_search = true`，全库检索，不拒答。

4. **三路并行检索**
   - `node_search_embedding`：问题向量检索 `kb_medical_chunks`；
   - `node_search_embedding_hyde`：先让 LLM 写假设性回答，再用“问题 + 回答”检索；
   - `node_web_search_mcp`：百炼联网搜索，失败时返回空结果、不中断。

5. **融合与重排**
   - `node_rrf`：RRF 融合多路结果并去重；
   - `node_rerank`：Cross-Encoder 逐条打分，按本地/联网分源截断；
   - 本地结果足够相关时优先使用本地切片，否则以联网结果为主，避免无关切片污染答案。

6. **生成答案（`node_answer_output`）**
   - 把上下文、历史、主题、问题组装成 Prompt（约 12k 字符预算）；
   - 流式模式：逐段推送 `delta`，最后推送 `final`（含完整答案和图片链接）；
   - 非流式模式：在线程池中同步执行，直接返回 `answer`、`done_list`、`error`；
   - 答案写入 MongoDB 历史，供下次提问使用。

### 4.4 两条流程如何衔接

```text
导入：MD 文件 → 切片 → 主题 → 向量 → kb_medical_topics + kb_medical_chunks
查询：问题 → 主题对齐（查 kb_medical_topics）→ 切片召回（查 kb_medical_chunks）
      → 融合/重排 → LLM → 答案 + SSE
```

一句话：**导入负责把文档变成“带主题标签的向量切片”，查询负责把问题对齐主题、召回切片并交给大模型作答。**

---

## 5. 运行方式

### 5.1 环境要求

- Python 3.12（建议使用项目内的 `.venv`）
- MongoDB，默认 `mongodb://localhost:27017`，数据库 `kb001`
- 本地模型目录 `models/bge-m3/`
- 可访问的大模型 API、Rerank 服务、百炼 MCP（在 `.env` 中配置）

### 5.2 安装依赖

```powershell
cd D:\deep\b\od\learn

# 如尚未创建虚拟环境
python -m venv .venv

# 激活虚拟环境
.\.venv\Scripts\Activate.ps1

# 安装依赖（torch 请按本机 CPU/CUDA 环境安装）
pip install -r requirements.txt
```

> BGE-M3 模型不随仓库上传，请按第 3.7 节下载到 `models/bge-m3/`。

### 5.3 配置 `.env`

在项目根目录创建 `.env`，字段见第 7 节。其中：

```ini
DATA_BASED_ROOT_DIR=web/rag
```

这是**相对项目根目录**的路径。请从项目根目录启动服务，最终上传文件会落在 `D:\deep\b\od\learn\web\rag`。

### 5.4 启动服务

当前只启动**一个**合并服务：

```powershell
cd D:\deep\b\od\learn
.\.venv\Scripts\Activate.ps1
uvicorn web.api.main_service:app --host 0.0.0.0 --port 8000 --reload
```

看到下面的日志就表示成功：

```text
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000
```

### 5.5 页面地址

| 页面 | 地址 |
| --- | --- |
| 问答页 | <http://127.0.0.1:8000/> 或 <http://127.0.0.1:8000/chat.html> |
| 导入页 | <http://127.0.0.1:8000/import.html> |
| Swagger 文档 | <http://127.0.0.1:8000/docs> |

---

## 6. API 一览

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| `GET` | `/` | 跳转到问答页 |
| `GET` | `/chat.html` | 问答页面 |
| `GET` | `/import.html` | 文件导入页面 |
| `POST` | `/upload` | 多文件上传（`multipart/form-data`，字段名 `files`），返回 `task_ids` |
| `GET` | `/status/{task_id}` | 查询导入任务状态、已完成/进行中节点 |
| `POST` | `/query` | 问答请求，JSON：`query`、`session_id`、`is_stream` |
| `GET` | `/stream/{session_id}` | SSE 流式输出（`text/event-stream`） |
| `GET` | `/history/{session_id}` | 查询会话历史，可选 `limit`（默认 50） |
| `DELETE` | `/history/{session_id}` | 清空会话历史 |
| `GET` | `/health` | 健康检查 |

SSE 事件类型：

| 事件 | 含义 |
| --- | --- |
| `ready` | 连接建立 |
| `progress` | 节点进度（状态 + 已完成/进行中列表） |
| `delta` | LLM 流式增量文本 |
| `final` | 最终完整答案（含 `image_urls`） |
| `error` | 流程异常 |

---

## 7. 配置项（`.env`）

| 变量 | 用途 |
| --- | --- |
| `OPENAI_API_KEY` | 大模型 API Key |
| `OPENAI_API_BASE` | OpenAI 兼容接口地址（当前为 DeepSeek） |
| `LLM_DEFAULT_MODEL` | 模型名，如 `deepseek-chat` |
| `LLM_DEFAULT_TEMPERATURE` | 生成温度 |
| `MCP_DASHSCOPE_BASE_URL` | 百炼联网搜索 MCP 地址 |
| `MCP_API_KEY` | MCP Key，Rerank 服务也复用 |
| `TEXT_RERANK_URL` | Rerank 服务地址 |
| `TEXT_RERANK_MODEL` | Rerank 模型名 |
| `MONGO_URL` | MongoDB 连接串 |
| `MONGO_DB_NAME` | MongoDB 数据库名 |
| `DATA_BASED_ROOT_DIR` | 上传文件根目录（相对项目根目录，当前为 `web/rag`） |

Milvus 数据路径（`data/milvus.db`）和 BGE-M3 模型路径（`models/bge-m3`）写在代码里，不走环境变量。

---

## 8. 运行注意事项

1. **必须单进程运行**
   - Milvus Lite 同一时间只允许一个进程打开 `data/milvus.db`；
   - 不要使用 `--workers`；
   - 不要同时启动 `import_service:app` 和 `query_service:app`，否则会互相抢锁。

2. **任务状态在内存里**
   - `utils/task_utils.py` 使用进程内字典，因此多 worker 下状态查询会失效，这也是必须单进程的原因之一。

3. **Windows 上端口被占用的排查**

   ```powershell
   netstat -ano | findstr :8000
   ```

   如果出现多行 `LISTENING`，说明有残留进程，按 PID 清理后重启：

   ```powershell
   taskkill /PID <PID> /F
   ```

4. **控制台中文乱码**

   ```powershell
   $env:PYTHONIOENCODING = "utf-8"
   ```

5. **`DATA_BASED_ROOT_DIR` 是相对路径**
   - 相对的是**启动服务时的当前目录**；
   - 建议始终在 `D:\deep\b\od\learn` 下启动 uvicorn。

6. **`test/milvus_test.py` 含删除语句**
   - 它会删除集合中的数据，运行前请确认当前 `data/milvus.db` 不需要保留。

---

## 9. 上库（提交到代码仓库）前请务必注意

当前 `.env` 里有真实的 API Key。提交前一定要排除敏感文件和运行产物，否则密钥会泄露到 Git 历史里。

仓库根目录已经提供了 [`.gitignore`](.gitignore)，上传前请确认它至少覆盖：

- `.env`、`.env.*`（保留 `.env.example` 作为模板）
- `.venv/`、`__pycache__/`、`*.py[cod]`
- `data/milvus.db/`、`web/rag/`（运行产生的数据库和上传文件）
- `models/bge-m3/`（约 2.2 GB，按第 3.7 节自行下载）
- 日志文件与 IDE 目录

另外建议：

- 仓库里只提交 `.env.example`（占位值），不要提交 `.env`；
- 如果密钥曾经被提交或推送到公开仓库，请立即到对应平台**吊销并更换** API Key；
- `docs/` 中的绝对路径（如 `D:\deep\b\od\learn`）是示例环境路径，按本机实际位置调整即可。

---

## 10. 参考文档

- [`docs/FLOWCHARTS.md`](docs/FLOWCHARTS.md)：导入 / 查询两张流程图与调用链（推荐先读）
- [`docs/MEDICAL_KB_FLOW.md`](docs/MEDICAL_KB_FLOW.md)：项目定位与整体流程
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)：架构设计、关键参数与阅读顺序
- [`docs/TEST_RESULTS.md`](docs/TEST_RESULTS.md)：后端联调与阈值标定记录
- [`docs/INTERVIEW_GUIDE.md`](docs/INTERVIEW_GUIDE.md)：面试口述稿与常见追问

> 本项目用于 RAG 学习与技术交流。
