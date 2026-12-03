"""HyDE 检索节点：用假设性回答增强语义召回。"""

import json

from config import milvus_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.search_embedding_hyde import HYDE_PROMPT
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.llm_utils import get_llm_client
from utils.milvus_utils import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)


class NodeSearchEmbeddingHyde(NodeBase):
    """
    HyDE（Hypothetical Document Embedding）检索节点。

    先让 LLM 生成一段假设性科普回答，再把“问题 + 假设回答”向量化，
    在切片集合中做混合检索，提升问法与原文表述不一致时的召回率。
    """

    name: str = "node_search_embedding_hyde"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        生成假设性回答并检索切片。

        参数：
            state["rewritten_query"]：改写后的用户问题
            state["topic_names"]：已确认的医学主题，为空表示不做主题过滤
            state["open_search"]：是否强制全库检索

        返回：
            hyde_embedding_chunks：检索到的切片列表
            hyde_doc：LLM 生成的假设性回答（调试用）
        """
        rewritten_query = state.get("rewritten_query")
        topic_names = state.get("topic_names") or []
        open_search = state.get("open_search", False)

        try:
            hyde_doc = self._step_1_create_hyde_doc(rewritten_query)
            res = self._step_2_search_embedding_hyde(
                rewritten_query=rewritten_query,
                hyde_doc=hyde_doc,
                topic_names=topic_names,
                open_search=open_search,
            )

            return {"hyde_embedding_chunks": res, "hyde_doc": hyde_doc}

        except Exception as e:
            logger.exception(f"假设性文档向量搜索失败: {e}")
            return {"hyde_embedding_chunks": []}

    def _step_1_create_hyde_doc(self, rewritten_query: str) -> str:
        """调用 LLM 生成一段假设性的科普回答。"""
        logger.info("HyDE 步骤1: 开始生成假设性科普文档")
        try:
            llm = get_llm_client()
            hyde_prompt = HYDE_PROMPT.format(rewritten_query=rewritten_query)
            return llm.invoke(hyde_prompt).content
        except Exception as e:
            logger.exception(f"HyDE 步骤1: 生成假设文档失败: {e}")
            raise

    def _step_2_search_embedding_hyde(
        self,
        rewritten_query: str,
        hyde_doc: str,
        topic_names=None,
        open_search: bool = False,
    ):
        """
        用“问题 + 假设回答”生成向量，并在切片集合中执行混合检索。

        主题已确认且非开放检索时按 topic_name 过滤，否则全库检索。
        """
        try:
            combined_text = rewritten_query + " " + hyde_doc

            embeddings = generate_embeddings([combined_text])
            dense_vec = embeddings["dense"][0]
            sparse_vec = embeddings["sparse"][0]

            expr = None
            if topic_names and not open_search:
                quoted = json.dumps(topic_names, ensure_ascii=False)
                expr = f"topic_name in {quoted}"
                logger.info(f"HyDE 步骤2: 主题过滤条件: {expr}")
            else:
                logger.info("HyDE 步骤2: 开放检索（不限制主题）")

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

            return res[0] if res else []

        except Exception as e:
            logger.error(f"HyDE 步骤2: 检索过程发生异常: {e}")
            raise
