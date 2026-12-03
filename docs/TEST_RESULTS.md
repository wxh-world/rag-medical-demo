# 健康医学常识知识库　后端联调记录

> 日期：2026-12-02
> 范围：导入工作流 + 查询工作流
> 环境：Milvus Lite `data/milvus.db`、MongoDB `kb001`、BGE-M3 本地模型、DeepSeek LLM、百炼联网 MCP、Rerank HTTP 服务

---

## 1. 测试准备

从一个空的 `data/milvus.db` 开始，由导入流程自动创建两个集合：

| 集合 | 用途 |
| --- | --- |
| `kb_medical_topics` | 医学主题词典 |
| `kb_medical_chunks` | 文档切片与向量 |

MongoDB 使用独立数据库 `kb001`，测试期间产生的新会话记录保留在 `chat_message` 集合中。

---

## 2. 导入测试

| 项 | 值 |
| --- | --- |
| 文档 1 | `药品-5个不伤肾的降高血压药物.md` |
| 文档 2 | `科普-口服抗生素.md` |
| 识别主题 | `降压药选择`、`抗生素使用` |
| 切片数 | 5 + 24 = 29 |
| 集合 | `kb_medical_chunks` 29 行、`kb_medical_topics` 2 行 |
| 耗时 | 两篇合计约 2 秒（模型已缓存、LLM 单次调用） |

导入链路各节点均正常：`node_entry → node_document_split → node_topic_recognition → node_bge_embedding → node_import_milvus`。

> 小问题：`node_document_split` 的调试备份路径写死 `E:/doc/json/`，本机不存在，
> 仅打印错误日志、不影响主流程（文件在 `data/medical_md/` 下）。

---

## 3. 三问端到端结果

调用方式：`MedicalKBQueryWorkflow.run(..., stream=False)`，每次独立 session。

| # | 问题 | 提取主题 | 最高主题分 | 决策 | 上下文 | 回答 |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | 高血压可以吃柚子吗？ | 高血压、柚子 | 0.7606 → `降压药选择` | 锁定主题 | 本地切片最高 0.0004（不相关，排除）；联网 5 条 | 开头说明"知识库资料中未提及"，用网络信息回答柚子与降压药的相互作用，提示遵医嘱 |
| 2 | 感冒要吃抗生素吗？ | 感冒、抗生素 | 0.8557 → `抗生素使用` | 锁定主题 | 本地 1 条（0.974）；联网 2 条 | 核心结论引用 `[source=local]`："抗生素对病毒性感冒无效"；联网补充 |
| 3 | 体检血脂高怎么办？ | 血脂高、高脂血症、血脂 | 0.7063 → `降压药选择` | 开放检索 | 本地切片不相关；联网 5 条 | 明确"知识库资料中未提及该问题"，给出饮食、运动、就医建议 |

三问全部产出答案，无异常中断。

---

## 4. 阈值标定

| 主题对 | 相似度 | 应有决策 |
| --- | --- | --- |
| 高血压 → 降压药选择 | 0.7606 | 命中 |
| 抗生素 → 抗生素使用 | 0.8557 | 命中 |
| 感冒 → 抗生素使用 | 0.6224 | 不命中（主题词不精确，但另一主题词命中） |
| 血脂高 → 降压药选择 | 0.7063 | 不命中 |
| 血脂高 → 抗生素使用 | 0.5872 | 不命中 |

据此调整：

```python
HIGH_SCORE = 0.75   # 初版 0.85
MID_SCORE  = 0.65   # 初版 0.60
```

**风险**：0.7063 与 0.75 仅差 0.044。当前只有 2 个主题，分数分布拥挤；
知识库扩大后必须用评测集重新标定，并为"血脂异常/高脂血症"补充主题词。

---

## 5. 测试中发现并修复的问题

| 问题 | 现象 | 修复 |
| --- | --- | --- |
| 联网结果压过本地知识库 | 首轮答案几乎全部来自网络，本地切片未进入上下文 | `node_rerank` 增加知识库优先组装：本地相关（≥0.5）排前，联网最多补 2 条 |
| 本地切片凑数 | 断崖截断最少保留 2 条，Q2 混入 0.014 的无关切片 | 本地切片允许 `min_topk=1` |
| 无知识库命中时未声明 | Q3 直接给网络建议，未说明知识库没有内容 | 上下文前插入"本轮未检索到知识库资料"；提示词区分 `local/web` |
| 联网失败会中断整链路 | MCP 异常直接抛出 | `node_web_search_mcp` 加 try/except，失败返回空结果 |
| 调试盲区 | 看不到主题相似度，无法调阈值 | state 新增 `topic_matches` 记录原始评分 |

---

## 6. 复现命令

```powershell
cd D:\deep\b\od\learn
$env:PYTHONPATH = "."

# 导入两篇文档
.\.venv\Scripts\python.exe -c @"
from processor.import_processor.main_graph import KBImportWorkflow
wf = KBImportWorkflow()
for f in [r'data\medical_md\药品-5个不伤肾的降高血压药物.md', r'data\medical_md\科普-口服抗生素.md']:
    s = wf.run({'import_file_path': f}, stream=False)
    print(f, '->', s.get('topic_name'), len(s.get('chunks') or []))
"@

# 三问端到端
.\.venv\Scripts\python.exe -c @"
from processor.query_processor.main_graph import MedicalKBQueryWorkflow
wf = MedicalKBQueryWorkflow()
for q in ['高血压可以吃柚子吗？','感冒要吃抗生素吗？','体检血脂高怎么办？']:
    s = wf.run({'session_id':'demo_'+str(abs(hash(q)))[:6], 'original_query': q, 'is_stream': False}, stream=False)
    print(q, '| topics=', s.get('topic_names'), '| open=', s.get('open_search'))
    print(s.get('answer')[:300])
    print('-'*60)
"@
```

---

## 7. 结论

- 从空数据库开始，导入、检索、融合、重排、生成全链路后端跑通。
- 两篇示例文档生成 2 个主题、29 条切片，问答页面可以正常查询。
- 主题阈值按实测从 0.85/0.60 调整为 0.75/0.65，并记录标定依据。
- 剩余工作：扩大文档量后重标定阈值；补充同义主题；补充评测集。
