# 健康医学常识知识库　项目流程说明

> 项目：`D:\deep\b\od\learn`
> 定位：基于 RAG 的健康医学科普问答系统（不做诊断、不开处方）
> 知识源：`data/medical_md/` 下的示例文档（用药常识、疾病与症状、检查、疫苗、营养、医保等）
> 本文面向 RAG 初学者，说明项目从文档到答案的完整链路；架构取舍见 [`ARCHITECTURE.md`](ARCHITECTURE.md)。

---

## 1. 系统定位

| 维度 | 说明 |
| --- | --- |
| 用户 | 想了解健康常识的普通用户 |
| 输入 | 自然语言问题（可多轮，支持"这个药""它"等指代） |
| 输出 | 基于知识库切片的科普回答（流式 SSE），带来源提示 |
| 不做 | 疾病诊断、处方开具、剂量调整、替代面诊 |
| 知识范围 | 用药常识、疾病/症状、检查指标、疫苗、膳食营养、运动减重、门诊慢性病、基本医保等 |

### 顶层架构

```mermaid
flowchart TB
    subgraph FE["页面层"]
        A1["import.html<br/>文档导入"]
        A2["chat.html<br/>问答界面（SSE）"]
    end

    subgraph API["API 层（FastAPI，单进程 :8000）"]
        B0["main_service.py<br/>合并路由"]
        B1["导入接口<br/>POST /upload · GET /status"]
        B2["查询接口<br/>POST /query · GET /stream · /history"]
    end

    subgraph PROC["工作流层（LangGraph）"]
        C1["导入工作流<br/>入口 → 切片 → 主题识别 → 向量化 → 入库"]
        C2["检索工作流<br/>主题确认 → 多路检索 → 融合 → 重排 → 生成"]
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
        E1[("Milvus Lite<br/>kb_medical_topics<br/>kb_medical_chunks")]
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

---

## 2. 导入流程（离线建库）

```mermaid
flowchart LR
    S([START]) --> N1["node_entry<br/>校验文件 / 仅支持 .md"]
    N1 -->|新文件| N2["node_document_split<br/>按标题切片"]
    N1 -->|已存在| E([END])
    N2 --> N3["node_topic_recognition<br/>LLM 识别医学主题<br/>回填 topic_name"]
    N3 --> N4["node_bge_embedding<br/>topic_name + content → BGE-M3 双向量"]
    N4 --> N5["node_import_milvus<br/>写入 kb_medical_chunks"]
    N5 --> E
```

### 2.1 节点职责

| 节点 | 输入 | 处理 | 输出 |
| --- | --- | --- | --- |
| `node_entry` | `import_file_path` | 校验文件存在、后缀必须为 `.md`，准备目录，按 `file_title` 查重 | `file_title`、路径字段、`is_duplicate_file` |
| `node_document_split` | Markdown | 按标题层级切片，控制长度，超长再切、过短合并 | `chunks[]` |
| `node_topic_recognition` | `file_title`、`chunks` | 解析文件名前缀作为主题线索（`药品-xxx` → 用药 / xxx）→ 取前 3 个切片拼上下文 → LLM 判定医学主题（如"降压药选择"）→ 回填到每个切片 → 主题向量写入 `kb_medical_topics` | `topic_name`、`chunks[].topic_name` |
| `node_bge_embedding` | `chunks[]` | `"主题\n正文"` 批量编码，batch=5 | `dense_vector`(1024)、`sparse_vector` |
| `node_import_milvus` | 带向量的 `chunks` | 按 `file_title` 检查是否已入库；已存在则跳过整篇文档，不删除、不覆盖 | `chunk_id`、入库完成 |

### 2.2 主题识别的兜底策略

- LLM 返回空 → 用 `file_title` 作为主题（保证切片一定有标签）；
- 主题名 > 255 字符 → 告警（Milvus VARCHAR 上限）；
- 同一主题重复导入 → `kb_medical_topics` 已存在则跳过；
- 同一文件重复导入 → `node_entry` / `node_import_milvus` 双重检查，跳过整篇文档。

---

## 3. 检索流程（在线问答）

```mermaid
flowchart LR
    S([START]) --> T["node_topic_confirm<br/>主题识别 + 向量对齐"]

    T -->|"高置信 ≥ 0.75"| M["node_multi_search<br/>（虚拟分叉点）"]
    T -->|"中置信 0.65~0.75 / 未命中"| M

    M --> R1["node_search_embedding<br/>切片混合检索"]
    M --> R2["node_search_embedding_hyde<br/>HyDE 假设性文档检索"]
    M --> R3["node_web_search_mcp<br/>百炼联网搜索 Top5"]

    R1 --> J["node_join<br/>（虚拟合并点）"]
    R2 --> J
    R3 --> J

    J --> F["node_rrf<br/>RRF 融合排序"]
    F --> K["node_rerank<br/>Cross-Encoder 精排 + 断崖截断"]
    K --> G["node_answer_output<br/>提示词组装 + LLM 流式生成"]
    G --> E([END])
```

### 3.1 主题确认节点（核心设计）

```mermaid
flowchart TD
    A([node_topic_confirm]) --> B["1 参数校验 session_id / original_query"]
    B --> C["2 读取 Mongo 最近 10 条历史"]
    C --> D["3 先保存用户原始消息"]
    D --> E["4 LLM：提取医学主题 topic_names + 改写问题 rewritten_query"]
    E --> F{提取到主题?}
    F -->|是| G["5 主题向量化 → kb_medical_topics 混合检索 Top5"]
    G --> H["6 评分对齐"]
    F -->|否| L
    H --> I{对齐结果}
    I -->|"≥ 0.75"| J["锁定主题<br/>open_search=False"]
    I -->|"0.65 ~ 0.75"| K["记录候选<br/>open_search=True"]
    I -->|"< 0.65"| L["open_search=True<br/>topic_names=[]"]
    J --> M["7 回溯补全历史消息的 topic_names"]
    K --> M
    L --> M
    M --> N["8 回写 Mongo：rewritten_query + topic_names"]
    N --> O([进入多路检索])
```

**对齐规则**

| 规则 | 条件 | 动作 |
| --- | --- | --- |
| a | 恰好 1 个匹配 ≥ 0.75 | 确认该主题 |
| b | 多个 ≥ 0.75 | 优先与用户原词相同者，否则取最高分 |
| c | 无 ≥ 0.75，存在 ≥ 0.65 | 取前 3 个作为候选，**开放检索** |
| d | 全部 < 0.65 | 无候选，**开放检索** |

> 阈值 0.75 / 0.65 由示例文档上的实测分数标定，见 5.5 节；词典扩大后需重新标定。
> 设计原则：**主题只是缩小检索范围的手段，不是拒答理由**；任何情况下都继续检索。

### 3.2 三路检索

| 节点 | 查询构造 | 过滤条件 | 返回字段 |
| --- | --- | --- | --- |
| `node_search_embedding` | `rewritten_query` 编码为稠密 + 稀疏 | 高置信时 `topic_name in [...]`，否则无 | `chunk_id, content, title, file_title, topic_name` |
| `node_search_embedding_hyde` | LLM 生成 ≤300 字科普假设回答，与问题拼接后编码 | 同上 | 同上 |
| `node_web_search_mcp` | `rewritten_query` | 无（联网） | `title, url, snippet`（最多 5 条） |

### 3.3 融合与重排

- **RRF**：`score = Σ weight / (60 + rank)`，对"切片检索 + HyDE"两路去重合并；
  网络结果不参与 RRF，留给 Rerank 统一打分。
- **Rerank**：Query + 文档交叉编码打分，降序后做断崖截断：
  - 最多保留 10 条，最少 2 条（本地切片可为 1 条）；
  - 相邻分差 ≥ 0.5（绝对）或 ≥ 25%（相对）即截断；
  - 异常时返回全部候选并置 `score=None`，不中断流程。
- **知识库优先组装**（`_step_3_cutoff_kb_first`）：
  - 本地切片最高分 ≥ 0.50 → 本地在前，联网最多补 2 条；
  - 本地切片不相关 → 只保留联网结果，避免无关切片污染答案；
  - 实测：问"柚子"时本地降压药切片最高仅 0.0004，被正确排除；
    问"感冒抗生素"时本地切片 0.974，排在联网之前。

### 3.4 答案生成

1. 若上游节点已写入 `state.answer`，直接输出，不再检索；
2. 否则按字符预算（12000）拼装上下文：`[序号][source][chunk_id][url][title][score] + 正文`；
3. 组装 `ANSWER_PROMPT`（参考内容 + 历史对话 + 医学主题 + 用户问题 + 安全边界）；
   - 每条上下文带 `[source=local]` 或 `[source=web]`，提示词要求优先用 local，
     并把联网内容标注为"据网络信息"；
   - 若本轮没有任何 local 切片，上下文前会插入"本轮未检索到知识库资料"；
4. 流式：逐 delta 推 SSE `delta`，结束后推 `final`；非流式：写任务结果；
5. 答案写入 Mongo，附带 `topic_names` 与从正文解析到的图片（通常为空）。

---

## 4. 状态契约（`QueryGraphState`）

| 字段 | 类型 | 产生节点 | 用途 |
| --- | --- | --- | --- |
| `session_id` | str | API | 会话隔离、SSE 路由 |
| `original_query` | str | API | 用户原问题 |
| `history` | list | topic_confirm | 上下文与指代消解 |
| `rewritten_query` | str | topic_confirm | 后续所有检索的查询语句 |
| `topic_names` | List[str] | topic_confirm | 主题过滤 / 提示词 |
| `topic_candidates` | List[str] | topic_confirm | 中置信候选（日志/前端提示） |
| `open_search` | bool | topic_confirm | 是否全库检索 |
| `embedding_chunks` | list | search_embedding | 普通向量检索结果 |
| `hyde_embedding_chunks` | list | search_hyde | HyDE 检索结果 |
| `hyde_doc` | str | search_hyde | 假设性文档（调试用） |
| `web_search_docs` | list | web_search_mcp | 联网结果 |
| `rrf_chunks` | list | rrf | RRF 融合后的切片 |
| `reranked_docs` | list | rerank | 最终上下文 |
| `prompt` / `answer` | str | answer_output | 提示词与答案 |
| `is_stream` | bool | API | 流式开关 |

---

## 5. 端到端示例

### 示例 A：主题精确命中

```
问：高血压患者吃降压药，平时饮食要注意什么？
→ LLM 提取 topic_names=["高血压","降压药"]，rewritten_query 保持完整
→ 主题词典命中 0.76 / 0.65 → open_search=False
→ 切片检索 expr: topic_name in ["高血压","降压药"]
→ RRF + Rerank → 生成：限盐、控制体重、规律运动、遵医嘱服药...
```

### 示例 B：只是症状描述（主题不完全命中）

```
问：最近老是头晕想吐，是不是血压高了？
→ LLM 提取 ["头晕","恶心"]（不臆造"高血压"诊断）
→ 主题词典仅有 0.65~0.75 的候选 → topic_candidates=["眩晕","低血压"]
→ open_search=True → 全库检索 + HyDE + 联网
→ Rerank 保留相关切片 → 回答给出可能原因与就医建议（不做诊断）
```

### 示例 C：完全超出知识库

```
问：帮我写一段 Python 快速排序
→ LLM 判定与健康无关 → topic_names=[]
→ open_search=True → 切片检索无相关内容，联网结果也无关
→ Rerank 截断后上下文为空 → 回答："资料中未提及相关内容"，并提示可询问健康问题
```

### 示例 D：多轮指代

```
第 1 轮：幽门螺杆菌阳性需要治疗吗？
第 2 轮：它吃药要吃多久？
→ topic_confirm 读取历史，指代消解为 ["幽门螺杆菌"]
→ rewritten_query="幽门螺杆菌感染根除治疗通常需要吃多久药？"
```

---

### 5.5 示例实测记录（2026-12-02）

导入文档：`药品-5个不伤肾的降高血压药物.md`、`科普-口服抗生素.md`
（主题 2 个，切片 29 条）。用非流式 `workflow.run()` 实跑三问：

| 问题 | 主题分 | 决策 | 上下文来源 | 结果 |
| --- | --- | --- | --- | --- |
| 高血压可以吃柚子吗 | 0.7606 | 锁定主题 | 本地 0.0004（排除）+ 联网 5 | 说明知识库未提及，联网回答 + 遵医嘱提示 |
| 感冒要吃抗生素吗 | 0.8557 | 锁定主题 | 本地 1 条 0.974 + 联网 2 | 核心结论引用 local，联网补充 |
| 体检血脂高怎么办 | 0.7063 | 开放检索 | 联网 5 | 明确知识库未提及，给出生活方式/就医建议 |

> 注意：`血脂高 → 降压药选择` 0.7063 距离阈值 0.75 仅 0.044，
> 当前示例文档的分数分布较拥挤。扩大知识库后务必重新标定，
> 并为主题词典补充"血脂异常 / 高脂血症"等同义主题。

## 6. 运行与配置

### 6.1 依赖服务

| 服务 | 地址/配置 | 说明 |
| --- | --- | --- |
| Milvus Lite | `data/milvus.db` | `utils/milvus_utils.py` 内指定 |
| MongoDB | `.env` 的 `MONGO_URL` / `MONGO_DB_NAME` | 会话历史 |
| BGE-M3 | `models/bge-m3` | 本地嵌入 |
| Reranker | `config/reranker_config.py` | HTTP 服务 |
| LLM | `config/lm_config.py` | OpenAI 兼容接口（默认 DeepSeek） |
| 百炼 MCP | `config/bailian_mcp_config.py` | 联网搜索 |

### 6.2 启动

```powershell
cd D:\deep\b\od\learn
.\.venv\Scripts\Activate.ps1

# 合并服务：导入 + 问答 + 两个页面（单进程）
uvicorn web.api.main_service:app --host 0.0.0.0 --port 8000 --reload
```

页面与接口：

- 问答页：<http://127.0.0.1:8000/>
- 导入页：<http://127.0.0.1:8000/import.html>
- Swagger：<http://127.0.0.1:8000/docs>

流程自测（不启动 Web 服务）：

```powershell
$env:PYTHONPATH = "."
.\.venv\Scripts\python.exe processor\import_processor\main_graph.py   # 导入示例文档
.\.venv\Scripts\python.exe processor\query_processor\main_graph.py    # 三问端到端
```

### 6.3 常用接口

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| POST | `/query` | `{query, session_id?, is_stream}` |
| GET | `/stream/{session_id}` | SSE：`ready` / `progress` / `delta` / `final` / `error` |
| GET | `/history/{session_id}` | 返回含 `topic_names`、`image_urls` 的历史 |
| DELETE | `/history/{session_id}` | 清空会话 |
| POST | `/upload` | 导入 `.md` 文档（同一 8000 端口） |
| GET | `/status/{task_id}` | 查询导入任务进度 |

---

## 7. 安全与合规清单

- [x] 系统提示明确"不做诊断、不开处方、不调剂量"
- [x] 参考内容缺失时回答"资料中未提及"，禁止编造
- [x] 急危重症优先建议就医 / 120
- [x] 前端首屏提示"本助手不做诊断，急症请及时就医"
- [ ] 回答末尾统一附免责声明（建议前端固定展示）
- [ ] 药品说明书/指南类内容标注版本与日期
- [ ] 日志脱敏：不记录用户可识别健康信息（建议后续加）

---

## 8. 后续迭代方向

1. **主题归一化**：维护 `topic_alias` 同义词表（"血压高"→"高血压"），减少开放检索比例。
2. **主题层级**：一级（用药/疾病/检查/营养/医保）+ 二级（具体主题），支持按大类兜底过滤。
3. **Rerank 阈值重标定**：用医学评测集调整断崖参数，避免无关切片进入上下文。
4. **答案溯源**：在回答中输出 `[1][2]` 引用编号，对应切片 `file_title`。
5. **评测集**：≥50 条问题，覆盖用药、症状、检查、营养、医保、超纲六类，回归 Recall@5 与忠实度。
6. **工程扩展**：Milvus Lite 换 standalone、任务状态换 Redis，支持多 worker。
