"""查询流程的状态结构。"""

from typing import List, TypedDict


class QueryGraphState(TypedDict, total=False):
    """查询流程在节点之间传递的数据。

    字段按用途分组：会话标识、问题、主题确认、检索结果、排序结果、生成结果。
    """

    session_id: str  # 会话ID
    message_id: str  # 消息ID

    original_query: str  # 用户原始问题

    # 主题确认阶段
    topic_names: List[str]  # 确认/软确认的医学主题
    topic_candidates: List[str]  # 候选医学主题（0.6 ~ 0.85）
    topic_matches: list  # 主题对齐的原始评分（调阈值用）
    open_search: bool  # 是否全库开放检索（主题词典未命中时为 True）
    rewritten_query: str  # 改写后的问题
    history: list  # 历史对话记录

    # 检索过程中的中间数据
    embedding_chunks: list  # 普通向量检索回来的切片
    hyde_embedding_chunks: list  # HyDE 假设性文档检索切片
    hyde_doc: str  # HyDE 生成的假设性文档
    web_search_docs: list  # 网络搜索回来的文档

    # 排序过程中的数据
    rrf_chunks: list  # RRF 融合排序后的切片
    reranked_docs: list  # 重排序后的最终 Top-K 文档

    # 生成过程中的数据
    prompt: str  # 组装好的 Prompt
    answer: str  # 最终生成的答案

    is_stream: bool  # 是否流式输出
