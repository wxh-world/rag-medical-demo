# 后端运行逻辑：两张流程图

> 项目：`D:\deep\b\od\learn`
> 范围：仅后端。数据处理 = 文档导入建库；数据输出 = 用户问答。
> 前置：Milvus Lite（`data/milvus.db`）、MongoDB、BGE-M3 本地模型。
> 本文面向 RAG 初学者：先看两张图建立整体印象，再对照代码逐节点阅读。

---

## 0. 先看一句话版本

```
数据处理：MD 文件 → 切片 → 识别医学主题 → 向量化 → 写 Milvus（主题词典 + 切片）
数据输出：问题 → 确认主题 → 三路检索（切片/HyDE/联网）→ 融合 → 精排 → LLM 生成 → SSE
```

两个流程通过 Milvus 的两张“表”衔接：

| 集合 | 写入方 | 读取方 | 作用 |
| --- | --- | --- | --- |
| `kb_medical_topics` | 导入流程 | 查询流程（主题确认） | 主题词典，用来判断问题属于哪个医学主题 |
| `kb_medical_chunks` | 导入流程 | 查询流程（切片检索） | 文档切片，真正拿来回答问题的内容 |

---

## 1. 数据处理流程（导入建库）

### 1.1 流程图

```mermaid
flowchart TD
    S(["开始：import_file_path"]) --> E1["node_entry<br/>校验文件存在、后缀为 .md<br/>提取 file_title<br/>查重：file_title 是否已入库"]

    E1 -->|"后缀不是 .md"| ERR["抛 ValidationError<br/>流程终止"]
    E1 -->|"file_title 已入库"| SKIP0["标记 is_duplicate_file<br/>主图直接结束"]
    E1 -->|"新文件"| D1["node_document_split<br/>按 Markdown 标题初切<br/>超长章节二次切分<br/>过短章节合并"]

    D1 --> D2["state.chunks[]<br/>title / parent_title / content / file_title"]

    D2 --> T1["node_topic_recognition<br/>识别医学主题"]
    T1 --> T1a["解析文件名线索<br/>药品-维生素的补充 → 用药 / 维生素"]
    T1a --> T1b["取前 3 个切片拼上下文<br/>总长度 ≤ 2500 字"]
    T1b --> T1c["调用 LLM 判定主题<br/>输出一个 topic_name"]

    T1c -->|"LLM 异常 / 返回空"| T1d["兜底：topic_name = file_title"]
    T1c --> T1e["回填每个 chunk.topic_name"]
    T1d --> T1e

    T1e --> T2["主题不存在时才写入 kb_medical_topics<br/>topic_name + dense/sparse 向量<br/>同主题跳过，不覆盖"]
    T1e --> B1["node_bge_embedding<br/>输入 = topic_name + 换行 + content<br/>每批 5 条"]

    B1 --> B2["每条切片得到<br/>dense_vector 1024 维<br/>sparse_vector 稀疏权重"]
    B2 --> M1{"node_import_milvus<br/>file_title 是否已入库？"}
    M1 -->|"是"| SKIP["兜底：跳过整篇文档<br/>不删除、不覆盖"]
    M1 -->|"否"| M2["批量 insert kb_medical_chunks<br/>回填自增 chunk_id"]
    SKIP0 --> END(["结束：文档已可被检索"])
    SKIP --> END
    M2 --> END

    style S fill:#e8f4f8,stroke:#4299e1,stroke-width:2px
    style END fill:#f0f8fb,stroke:#38b2ac,stroke-width:2px
    style ERR fill:#ffe6e6,stroke:#f56565,stroke-width:2px
    style T2 fill:#faf5ff,stroke:#9f7aea,stroke-width:2px
    style M2 fill:#faf5ff,stroke:#9f7aea,stroke-width:2px
```

### 1.2 代码调用链

```
POST /upload                        web/api/import_service.py
  └─ run_graph_task()               后台任务，更新任务状态
      └─ KBImportWorkflow.run()     processor/import_processor/main_graph.py
          ├─ node_entry             nodes/node_entry.py
          ├─ node_document_split    nodes/node_document_split.py
          ├─ node_topic_recognition nodes/node_topic_recognition.py
          ├─ node_bge_embedding     nodes/node_bge_embedding.py
          └─ node_import_milvus     nodes/node_import_milvus.py
```

### 1.3 每一步的数据形态

| 步骤 | 输入 | 输出 | 失败时 |
| --- | --- | --- | --- |
| `node_entry` | 文件路径 | `file_title`、`md_path`、`is_md_read_enabled`、`is_duplicate_file`；新文件才读 `md_content` | 文件不存在/非 MD → 抛异常；`file_title` 已入库 → 标记重复并结束 |
| `node_document_split` | `md_content` | `chunks[]`（title、parent_title、content、file_title） | 无标题 → 整篇作为一个切片 |
| `node_topic_recognition` | `file_title`、`chunks` | `topic_name`；每个 `chunk.topic_name`；主题向量写入 `kb_medical_topics` | LLM 失败 → 用文件名当主题；Milvus 写入失败只告警 |
| `node_bge_embedding` | `chunks`（含 topic_name） | 每个 chunk 增加 `dense_vector`(1024)、`sparse_vector` | 模型异常 → 该节点抛错，流程终止 |
| `node_import_milvus` | 带向量的 chunks | `kb_medical_chunks` 新增数据、回填 `chunk_id` | 连接/插入失败 → 抛 `MilvusError` |

### 1.4 导入侧的关键设计

1. **主题先验**：文件名 `类别-主题.md` 会作为 LLM 提示，失败时还能兜底。
2. **一文档一主题**：同一文档的所有切片共享同一个 `topic_name`，检索时可按主题整篇过滤。
3. **幂等**：`node_entry` 先按 `file_title` 预检查，同名文件直接结束（不跑切片/LLM/向量化）；`node_import_milvus` 再做一次兜底检查。主题词典按 `topic_name` 判断，已存在则跳过。
4. **两处写入**：主题词典用于“确认问题属于哪个主题”，切片表用于“真正回答问题”。

---

## 2. 数据输出流程（用户问答）

### 2.1 流程图

```mermaid
flowchart TD
    S(["用户问题<br/>original_query + session_id"]) --> C1["node_topic_confirm<br/>主题确认"]

    C1 --> C2["读取 Mongo 最近 10 条历史<br/>写入 state.history"]
    C2 --> C3["先保存用户原始消息"]
    C3 --> C4["LLM 提取 topic_names、改写 rewritten_query<br/>做指代消解（这个药/它）"]

    C4 -->|"提取到主题"| C5["主题向量化<br/>kb_medical_topics 混合检索 Top5"]
    C4 -->|"未提取到主题"| OPEN["open_search = true<br/>topic_names = []"]

    C5 --> C6{"最高相似度"}
    C6 -->|"≥ 0.75"| LOCK["锁定主题<br/>open_search = false"]
    C6 -->|"0.65 ~ 0.75"| SOFT["记录候选 topic_candidates<br/>open_search = true"]
    C6 -->|"< 0.65"| OPEN

    LOCK --> MS["node_multi_search<br/>虚拟分叉点"]
    SOFT --> MS
    OPEN --> MS

    MS --> R1["node_search_embedding<br/>问题向量 → kb_medical_chunks<br/>锁定主题：topic_name in [...]<br/>开放检索：全库"]
    MS --> R2["node_search_embedding_hyde<br/>LLM 先写一段假设性科普回答<br/>问题 + 回答一起检索"]
    MS --> R3["node_web_search_mcp<br/>百炼联网搜索 Top5<br/>失败则返回空，不中断"]

    R1 --> J["node_join<br/>虚拟汇合点"]
    R2 --> J
    R3 --> J

    J --> F["node_rrf<br/>RRF 融合：score = Σ 1/(60+rank)<br/>本地两路去重合并"]
    F --> K1["node_rerank<br/>Cross-Encoder 给每条文档打分"]

    K1 --> K2["分源断崖截断<br/>本地：最多 10 条、最少 1 条<br/>联网：最多 10 条、最少 2 条"]
    K2 --> K3{"本地最高分 ≥ 0.50 ?"}
    K3 -->|"是"| K4["本地切片在前<br/>联网最多补 2 条"]
    K3 -->|"否"| K5["只用联网结果<br/>避免无关切片污染"]

    K4 --> A1["node_answer_output<br/>组装 Prompt"]
    K5 --> A1

    A1 --> A2["上下文标注 source=local / web<br/>12k 字符预算<br/>加入历史、主题、问题、安全边界"]
    A2 --> A3["LLM 生成答案<br/>流式：逐字推 SSE DELTA<br/>非流式：写任务结果"]
    A3 --> A4["答案写 Mongo 历史<br/>推送 SSE FINAL"]
    A4 --> END(["返回答案"])

    style S fill:#e8f4f8,stroke:#4299e1,stroke-width:2px
    style END fill:#f0f8fb,stroke:#38b2ac,stroke-width:2px
    style C6 fill:#fff5e6,stroke:#ed8936,stroke-width:2px
    style K3 fill:#fff5e6,stroke:#ed8936,stroke-width:2px
    style LOCK fill:#e6fffa,stroke:#38b2ac,stroke-width:2px
    style OPEN fill:#fff0f0,stroke:#f56565,stroke-width:2px
    style K4 fill:#faf5ff,stroke:#9f7aea,stroke-width:2px
```

### 2.2 代码调用链

```
POST /query 或 GET /stream/{session_id}   web/api/query_service.py
  └─ run_query_graph()
      └─ MedicalKBQueryWorkflow.run()     processor/query_processor/main_graph.py
          ├─ node_topic_confirm           nodes/node_topic_confirm.py
          ├─ node_multi_search            虚拟节点
          ├─ node_search_embedding        nodes/node_search_embedding.py
          ├─ node_search_embedding_hyde   nodes/node_search_embedding_hyde.py
          ├─ node_web_search_mcp          nodes/node_web_search_mcp.py
          ├─ node_join                    虚拟节点
          ├─ node_rrf                     nodes/node_rrf.py
          ├─ node_rerank                  nodes/node_rerank.py
          └─ node_answer_output           nodes/node_answer_output.py
```

### 2.3 每一个判断点在做什么

| 判断点 | 规则 | 目的 |
| --- | --- | --- |
| 是否提取到主题 | `topic_names` 是否为空 | 没主题就不做过滤，直接全库检索 |
| 主题相似度 ≥ 0.75 | 高置信 | 锁定主题，缩小检索范围 |
| 0.65 ~ 0.75 | 中置信 | 保留候选，但仍全库检索，避免误过滤 |
| < 0.65 | 未命中 | 全库检索，绝不拒答 |
| 本地切片最高分 ≥ 0.50 | Rerank 分数 | 本地够相关就以知识库为主 |
| 本地不够相关 | 低于 0.50 | 只用联网结果，避免无关切片污染答案 |
| 是否有本地切片 | `source=local` 是否存在 | 没有时提示模型“知识库未提及” |

### 2.4 每一步的数据形态

| 步骤 | 数据形态 | 关键字段 |
| --- | --- | --- |
| 主题确认 | dict | `topic_names`、`topic_candidates`、`open_search`、`rewritten_query`、`topic_matches`（调试用分数） |
| 切片检索 | `List[dict]` | `entity.chunk_id/content/title/file_title/topic_name` |
| HyDE 检索 | `List[dict]` | 同上，外加 `hyde_doc` |
| 联网检索 | `List[dict]` | `title / url / snippet` |
| RRF | `List[dict]` | `chunk_id / content / title` |
| Rerank | `List[dict]` | 统一格式 + `score` + `source`（local/web） |
| 答案生成 | str | `prompt`、`answer`、`image_urls` |

### 2.5 为什么这样设计

- **先确认主题，但不强制**：医学问题说法太散，主题没命中不代表知识库没有答案。
- **三路并行**：切片检索保证精确命中，HyDE 提升“问法和原文不一致”的召回，联网补时效信息。
- **RRF + Rerank 两段排序**：RRF 解决多路结果不可比，Rerank 用交叉编码器做精排。
- **知识库优先**：这是“知识库内容查询”，本地切片相关时不会被联网结果淹没。
- **安全兜底**：提示词限制诊断/处方，急症提示就医，联网内容必须标注来源。

---

## 3. 两个流程怎么衔接

```mermaid
flowchart LR
    subgraph IMPORT["数据处理（离线）"]
        I1["MD 文档"] --> I2["切片"]
        I2 --> I3["topic_name"]
        I3 --> I4["向量化"]
    end

    I4 --> DB1[("kb_medical_topics<br/>主题词典")]
    I4 --> DB2[("kb_medical_chunks<br/>切片 + 向量")]

    subgraph QUERY["数据输出（在线）"]
        Q1["用户问题"] --> Q2["主题确认"]
        Q2 --> Q3["多路检索"]
        Q3 --> Q4["融合 / 重排"]
        Q4 --> Q5["LLM 生成"]
    end

    DB1 -. "主题对齐" .-> Q2
    DB2 -. "切片召回" .-> Q3
    Q5 --> OUT["答案 / SSE"]
```

> 一句话理解：**导入流程负责把文档拆成“带主题标签的向量切片”存起来；
> 查询流程负责把问题对齐到主题，再把相关切片找出来交给大模型作答。**

---

## 4. 项目结构

```
learn/
├─ README.md                    # 项目说明与运行指南
├─ requirements.txt             # 直接依赖
├─ .env                         # 本地配置（含密钥，不入库）
├─ .gitignore                   # 版本管理忽略规则
├─ config/                      # 全局配置
│  ├─ lm_config.py              # LLM（OpenAI 兼容接口）
│  ├─ milvus_config.py          # 两个集合名
│  ├─ reranker_config.py        # 重排服务
│  ├─ bailian_mcp_config.py     # 联网搜索
│  └─ medical_topic_taxonomy.py # 文件名 → 主题类别
├─ processor/
│  ├─ import_processor/         # 文档导入工作流
│  │  ├─ main_graph.py          # 导入流程图
│  │  ├─ state.py
│  │  ├─ base.py / exceptions.py / import_config.py
│  │  └─ nodes/
│  │     ├─ node_entry.py
│  │     ├─ node_document_split.py
│  │     ├─ node_topic_recognition.py
│  │     ├─ node_bge_embedding.py
│  │     └─ node_import_milvus.py
│  └─ query_processor/          # 用户查询工作流
│     ├─ main_graph.py          # 查询流程图
│     ├─ state.py
│     ├─ base.py
│     ├─ prompt/                # 主题提取 / HyDE / 回答提示词
│     └─ nodes/                 # 查询节点
├─ utils/                       # 向量 / Milvus / Mongo / SSE / 重排 / 任务状态
├─ tool/                        # 日志
├─ web/
│  ├─ api/                      # FastAPI 路由（main_service 合并启动）
│  ├─ page/                     # chat.html / import.html
│  └─ rag/                      # 上传文件落盘目录（DATA_BASED_ROOT_DIR）
├─ data/
│  ├─ medical_md/               # 示例文档
│  ├─ medical_json/             # 调试中间结果
│  └─ milvus.db/                # Milvus Lite 数据目录
├─ models/bge-m3/               # 本地嵌入模型（不入库）
├─ docs/                        # 流程 / 架构 / 测试文档
└─ test/                        # 调试脚本
```

`.env` 只有 11 个变量：

| 分组 | 变量 |
| --- | --- |
| LLM | `OPENAI_API_KEY`、`OPENAI_API_BASE`、`LLM_DEFAULT_MODEL`、`LLM_DEFAULT_TEMPERATURE` |
| 联网 MCP | `MCP_DASHSCOPE_BASE_URL`、`MCP_API_KEY`（Rerank 也复用这个 key） |
| Rerank | `TEXT_RERANK_URL`、`TEXT_RERANK_MODEL` |
| Mongo | `MONGO_URL`、`MONGO_DB_NAME` |
| 导入目录 | `DATA_BASED_ROOT_DIR` |

Milvus 路径、BGE-M3 模型路径现在直接写在代码里，不再走环境变量。

---

## 5. 流程自测入口

两个 `main_graph.py` 末尾各有一个 `if __name__ == "__main__":` 测试块。

```powershell
cd D:\deep\b\od\learn
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONPATH = "."

# 数据处理：导入示例文档，打印主题、切片数、图结构
.\.venv\Scripts\python.exe processor\import_processor\main_graph.py

# 数据输出：三问端到端，打印主题、上下文来源与分数、答案
.\.venv\Scripts\python.exe processor\query_processor\main_graph.py
```

预期输出：

| 入口 | 关键输出 |
| --- | --- |
| 导入 | `识别主题: 抗生素使用`、`切片数量: 24` |
| 查询 | 三问分别得到：主题锁定（仅联网）、主题锁定（本地+联网）、开放检索 |

> Windows 控制台默认 GBK，中文日志可能乱码；设置 `PYTHONIOENCODING=utf-8` 即可。

---

## 6. 学习建议

1. 先把本文两张图和 `README.md` 的第 4 节对照看一遍；
2. 再按 `docs/ARCHITECTURE.md` 第 6 节的阅读顺序读代码；
3. 跑通一次导入和一次问答后，再回头改参数（切片长度、主题阈值、TopK），观察结果变化；
4. 调试时优先看 `done_list` 和日志中的节点名，确认卡在哪个节点。
