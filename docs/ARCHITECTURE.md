# 健康医学常识知识库　架构与设计说明

> 本文面向第一次接触 RAG 的读者，解释这个项目**为什么这样分层、为什么这样选型**。
> 如果只想先看流程，请读 [`FLOWCHARTS.md`](FLOWCHARTS.md)；如果要运行项目，请读根目录的 [`README.md`](../README.md)。

---

## 1. 这个项目能学到什么

一个最小但完整的 RAG 系统，通常包含两段：

1. **离线建库（Indexing）**：把文档处理成“可检索的知识”，存进向量库；
2. **在线问答（Retrieval + Generation）**：把用户问题变成检索请求，找到相关内容，再交给大模型组织答案。

本项目把这两段都做成 LangGraph 工作流，并配了一个可以实际操作的上传页和问答页。学完可以掌握：

- 文档切分、主题识别、向量化的基本做法；
- 稠密向量 + 稀疏向量的混合检索；
- 多路召回、RRF 融合、Rerank 精排的配合方式；
- 用 SSE 做流式输出、用 MongoDB 做多轮会话；
- FastAPI 如何把工作流包装成可用的服务。

---

## 2. 分层架构

```mermaid
flowchart TB
    subgraph FE["页面层（原生 HTML）"]
        A1["import.html<br/>文档导入"]
        A2["chat.html<br/>问答界面（SSE）"]
    end

    subgraph API["API 层（FastAPI，单进程 :8000）"]
        B0["main_service.py<br/>合并路由"]
        B1["导入接口<br/>POST /upload · GET /status"]
        B2["查询接口<br/>POST /query · GET /stream · /history"]
    end

    subgraph PROC["工作流层（LangGraph）"]
        C1["导入工作流<br/>校验 → 切片 → 主题识别 → 向量化 → 入库"]
        C2["查询工作流<br/>主题确认 → 多路检索 → 融合 → 重排 → 生成"]
    end

    subgraph UTIL["工具层"]
        D1["BGE-M3 向量"]
        D2["Milvus 工具"]
        D3["Reranker"]
        D4["LLM 客户端"]
        D5["Mongo 历史"]
        D6["SSE / 任务状态"]
        D7["百炼 MCP 联网搜索"]
    end

    subgraph DATA["存储层"]
        E1[("Milvus Lite<br/>data/milvus.db<br/>kb_medical_topics<br/>kb_medical_chunks")]
        E2[("MongoDB<br/>chat_message")]
    end

    A1 --> B1
    A2 --> B2
    B0 --> B1 & B2
    B1 --> C1
    B2 --> C2
    C1 --> D1 & D2
    C2 --> D1 & D2 & D3 & D4 & D5 & D7
    D2 --> E1
    D5 --> E2
    D6 --> A2
```

> 为什么只有一个 API 进程：Milvus Lite 的 `data/milvus.db` 同一时间只允许一个进程打开。
> 导入和查询放在同一个进程里，才能共享同一个 Milvus 客户端。详见第 4.8 节。

---

## 3. 两条链路

### 3.1 离线建库

```text
Markdown 文档
  → node_entry            校验文件、提取标题、查重
  → node_document_split   按标题切分，控制长度
  → node_topic_recognition 识别医学主题，写主题词典
  → node_bge_embedding    生成稠密 / 稀疏向量
  → node_import_milvus    写入切片集合
```

### 3.2 在线问答

```text
用户问题 + 会话 ID
  → node_topic_confirm        读历史、提取主题、改写问题、主题对齐
  → 三路并行检索              切片检索 / HyDE / 联网搜索
  → node_rrf                  融合多路结果
  → node_rerank               精排 + 按来源截断
  → node_answer_output        组装 Prompt、调用 LLM、流式返回、写历史
```

### 3.3 两个集合的分工

| 集合 | 写入 | 读取 | 作用 |
| --- | --- | --- | --- |
| `kb_medical_topics` | 导入工作流 | 查询工作流（主题确认） | 主题词典，用来判断问题属于哪个主题 |
| `kb_medical_chunks` | 导入工作流 | 查询工作流（切片检索） | 文档切片及向量，真正用于回答的内容 |

---

## 4. 关键设计决策

### 4.1 为什么把建库和问答分开

建库是一次性的离线过程，耗时在切片、LLM 主题识别和向量化；问答是在线的，要求低延迟。
两者拆成独立工作流后：

- 导入失败不会影响已有问答；
- 问答不需要重复处理文档；
- 新增文档只需要重跑导入，不需要动查询逻辑。

### 4.2 为什么先识别主题

医学问题经常口语化、范围很散。如果直接做向量检索，容易召回“语义相近但主题不对”的切片。
项目先从问题中提取主题（如“高血压”“抗生素”），再到主题词典里对齐：

- 高置信：按主题过滤，提高准确率；
- 中低置信：退回全库检索，避免因为主题没命中而漏掉答案。

导入时也做同一件事：每个文档先确定一个主题，并给它的所有切片打上 `topic_name` 标签。
这样查询侧才能按主题过滤。

### 4.3 为什么同时用稠密向量和稀疏向量

- **稠密向量（dense）**：擅长语义相似，比如“降压药”能召回“高血压用药”；
- **稀疏向量（sparse）**：擅长关键词精确匹配，比如药品名、指标名。

BGE-M3 可以一次生成两种向量，Milvus 支持混合检索 + 加权融合，所以项目直接用了双向量方案。

### 4.4 为什么要三路检索

| 检索路 | 解决的问题 |
| --- | --- |
| 切片向量检索 | 问题和原文表述接近时，精确召回 |
| HyDE | 问题很短、和原文写法差异大时，先让 LLM 写一段“假设性回答”，再用它检索 |
| 联网搜索 MCP | 知识库没有覆盖的内容，补充时效信息 |

三路结果不能直接比较分数，所以先用 **RRF** 按排名融合，再用 **Rerank** 做统一打分。

### 4.5 为什么重排后还要“知识库优先”

Rerank 会同时给本地切片和联网结果打分。
如果直接按分数拼接，联网内容可能压过本地知识库，导致答案偏离已有资料。
项目的规则是：

- 本地切片最高分 ≥ 0.50：本地切片排在前面，联网最多补 2 条；
- 本地切片都不相关：只使用联网结果，避免无关切片污染答案；
- 上下文里用 `[source=local]` / `[source=web]` 标注来源，提示词要求优先引用本地资料。

### 4.6 导入为什么是幂等的

`node_entry` 和 `node_import_milvus` 都会按 `file_title` 检查是否已入库：

- 已存在：直接跳过整篇文档，不删除、不覆盖；
- 不存在：继续切片、向量化、写入。

这样重复上传同一文件不会产生重复切片，调试时也可以放心重跑。

### 4.7 安全边界

系统定位是健康科普，不是医疗诊断。提示词和页面都明确：

- 不做诊断、不开处方、不调整剂量；
- 知识库没有覆盖时，明确说“资料中未提及”，不编造；
- 急危重症优先建议就医或拨打 120；
- 联网内容需要标注来源。

### 4.8 为什么必须单进程

Milvus Lite 用 `data/milvus.db/LOCK` 做进程级文件锁，同一时间只允许一个进程打开。
项目里 `utils/milvus_utils.get_milvus_client()` 还会把客户端缓存为单例，进程活着就一直持锁。
因此：

- 只能单 worker 运行；
- 不能把导入、查询拆成两个 uvicorn 进程；
- 任务状态也存在内存字典里（`utils/task_utils.py`），多进程下会查不到。

如果以后要扩展成多 worker 或多机部署，需要把 Milvus Lite 换成 Milvus standalone，
并把任务状态改存到 Redis 等共享存储。

---

## 5. 关键参数

| 参数 | 默认值 | 位置 | 含义 |
| --- | --- | --- | --- |
| `max_content_length` | 300 | `import_config.py` | 单切片最大长度 |
| `min_content_length` | 50 | `import_config.py` | 低于该长度尝试合并 |
| `topic_name_chunk_k` | 3 | `import_config.py` | 主题识别使用的前 N 个切片 |
| `topic_name_chunk_size` | 2500 | `import_config.py` | 主题识别上下文字符上限 |
| `HIGH_SCORE` | 0.75 | `node_topic_confirm.py` | 主题高置信阈值，锁定主题 |
| `MID_SCORE` | 0.65 | `node_topic_confirm.py` | 中置信阈值，只记录候选 |
| RRF `k` | 60 | `node_rrf.py` | RRF 平滑常数 |
| `RERANK_MAX_TOPK` | 10 | `node_rerank.py` | 重排后最多保留条数 |
| `RERANK_MIN_TOPK` | 2 | `node_rerank.py` | 重排后最少保留条数 |
| `RERANK_GAP_ABS` | 0.5 | `node_rerank.py` | 相邻分差绝对值断崖阈值 |
| `RERANK_GAP_RATIO` | 0.25 | `node_rerank.py` | 相邻分差相对值断崖阈值 |
| `MIN_LOCAL_RELEVANCE` | 0.50 | `node_rerank.py` | 本地切片被认为相关的最低分 |
| 上下文预算 | 12000 字符 | `node_answer_output.py` | Prompt 中参考资料的上限 |

> 阈值是示例数据上的经验值。知识库扩大后，建议用评测集重新标定。

---

## 6. 初学者阅读顺序

建议按下面的顺序读代码，一次只关注一层：

1. `README.md`：项目能做什么、怎么运行；
2. `docs/FLOWCHARTS.md`：两条流程的完整流程图；
3. `processor/import_processor/main_graph.py`：先看导入图怎么组装；
4. `processor/import_processor/nodes/`：按节点顺序看实现；
5. `processor/query_processor/main_graph.py`：再看查询图；
6. `processor/query_processor/nodes/`：重点看主题确认、检索、RRF、Rerank、答案生成；
7. `utils/`：最后看向量、Milvus、Mongo、SSE 这些工具怎么支撑节点；
8. `web/api/main_service.py`：看工作流如何被包装成 HTTP 服务。

---

## 7. 可以继续扩展的方向

1. 主题同义词表，减少“血压高 / 高血压”这类未命中；
2. 主题层级（一级类别 + 二级主题），支持按大类兜底；
3. 用评测集重新标定 Rerank 阈值；
4. 答案中增加引用编号，对应具体文档；
5. 把 Milvus Lite 换成 Milvus standalone，支持多 worker；
6. 把任务状态从内存改为 Redis 存储，支持水平扩展。
