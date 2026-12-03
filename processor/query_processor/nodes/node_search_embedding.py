"""检索节点：按问题向量在切片集合中做混合检索。"""

import json

from config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)


class NodeSearchEmbedding(NodeBase):
    """
    按问题向量在切片集合中执行稠密 + 稀疏混合检索。

    已确认主题且非开放检索时按 topic_name 过滤；
    否则全库检索，覆盖主题词典未收录的问题。
    """

    name: str = "node_search_embedding"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        检索与问题最相关的切片。

        返回 embedding_chunks：Milvus 命中的切片列表。
        """
        try:
            query = state.get("rewritten_query")
            topic_names = state.get("topic_names") or []
            open_search = state.get("open_search", False)

            if not query:
                logger.warning("rewritten_query 为空，跳过向量检索")
                return {"embedding_chunks": []}

            # 1. 生成向量（Dense + Sparse）
            embeddings = generate_embeddings([query])
            dense_vec = embeddings["dense"][0]
            sparse_vec = embeddings["sparse"][0]

            # 2. 构造主题过滤条件
            expr = None
            if topic_names and not open_search:
                quoted = json.dumps(topic_names, ensure_ascii=False)
                expr = f"topic_name in {quoted}"
                logger.info(f"主题过滤条件: {expr}")
            else:
                logger.info("未指定主题过滤（开放检索），将在全库检索")

            # 3. 构造并执行混合检索
            reqs = create_hybrid_search_requests(
                dense_vector=dense_vec,
                sparse_vector=sparse_vec,
                expr=expr,
                limit=10,
            )

            client = get_milvus_client()
            res = hybrid_search(
                client=client,
                collection_name=milvus_config.chunks_collection(),
                reqs=reqs,
                ranker_weights=(0.8, 0.2),
                output_fields=["chunk_id", "content", "title", "file_title", "topic_name"],
            )

            return {"embedding_chunks": res[0] if res else []}

        except Exception as e:
            logger.exception(f"向量搜索失败: {e}")
            return {"embedding_chunks": []}
