"""医学主题识别节点。

流程：
    读取切片 → 用文件名线索和前几个切片让 LLM 判定主题
    → 回填 topic_name 到每个切片 → 主题不存在时写入 kb_medical_topics。
"""

from typing import Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pymilvus import DataType

from config import milvus_config
from config.lm_config import lm_config
from config.medical_topic_taxonomy import suggest_topic_from_filename
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import StateFieldError
from processor.import_processor.state import ImportGraphState
from processor.query_processor.prompt.topic_recognition import (
    TOPIC_RECOGNITION_SYSTEM_PROMPT,
    TOPIC_RECOGNITION_USER_PROMPT_TEMPLATE,
)
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import escape_milvus_string, get_milvus_client


class NodeTopicRecognition(BaseNode):
    """
    医学主题识别节点：主题识别与标签提取。
    """

    name: str = "node_topic_recognition"

    def process(self, state: ImportGraphState) -> ImportGraphState:
        """
        必要参数：task_id、file_title、chunks
        更新参数：topic_name、chunks[].topic_name

        流程：
            1. 提取输入
            2. 构建大模型上下文
            3. 调用大模型识别医学主题
            4. 回填主题到状态和切片
            5. 主题已存在 → 跳过向量生成与写入
            6. 主题不存在 → 生成向量并写入主题词典集合
        """
        file_title, chunks = self._step_1_get_inputs(state)
        context = self._step_2_build_context(chunks)
        topic_name = self._step_3_call_llm(file_title, context)
        self._step_4_update_chunks(state, chunks, topic_name)

        if self._topic_exists(topic_name):
            self.logger.info(f"主题已存在，跳过写入：{topic_name}")
        else:
            dense_vector, sparse_vector = self._step_5_generate_vectors(topic_name)
            self._step_6_save_to_milvus(state, file_title, topic_name, dense_vector, sparse_vector)

        self.logger.info(f"--- 医学主题识别完成: {topic_name} ---")
        return state

    def _step_1_get_inputs(self, state: ImportGraphState) -> Tuple[str, List[Dict]]:
        """校验并取出 file_title 与 chunks。"""
        file_title = state.get("file_title")
        if not file_title:
            raise StateFieldError(field_name="file_title", message="文件标题不能为空", expected_type=str)

        chunks = state.get("chunks")
        if not chunks:
            raise StateFieldError(field_name="chunks", message="chunks不能为空", expected_type=list)
        if not isinstance(chunks, list):
            raise StateFieldError(field_name="chunks", message="chunks数据类型不正确", expected_type=list)

        return file_title, chunks

    def _step_2_build_context(self, chunks: List[Dict]) -> str:
        """取前 k 个切片、限制总字符数，拼成结构化上下文。"""
        parts: List[str] = []
        total_chars = 0

        for idx, chunk in enumerate(chunks[: self.config.topic_name_chunk_k], start=1):
            chunk_title = (chunk.get("title") or "").strip()
            chunk_content = (chunk.get("content") or "").strip()

            piece = f"【切片{idx}】\n标题{chunk_title}\n内容：{chunk_content}"
            parts.append(piece)
            total_chars += len(piece)

            if total_chars > self.config.topic_name_chunk_size:
                self.logger.warning(
                    f"累计字符数{total_chars}已超过限制{self.config.topic_name_chunk_size}，停止拼接"
                )
                break

        return "\n\n".join(parts).strip()[: self.config.topic_name_chunk_size]

    def _step_3_call_llm(self, file_title: str, context: str) -> str:
        """调用大模型识别医学主题；异常时回退为文件名。"""
        if not context:
            return file_title

        try:
            user_prompt = TOPIC_RECOGNITION_USER_PROMPT_TEMPLATE.format(
                file_title=file_title,
                filename_hint=suggest_topic_from_filename(file_title) or "无",
                context=context,
            )

            llm = ChatOpenAI(
                model=lm_config.llm_model,
                api_key=lm_config.api_key,
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
                extra_body={"thinking": {"type": "disabled"}},
            )

            messages = [
                SystemMessage(content=TOPIC_RECOGNITION_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]

            response = llm.invoke(messages)
            topic_name = (response.content or "").replace(" ", "").replace("\n", "")
            topic_name = topic_name.replace("\t", "").replace("\r", "").strip()

            return topic_name or file_title

        except Exception as e:
            self.logger.error(f"大模型调用异常：{e}")
            return file_title

    def _step_4_update_chunks(self, state: ImportGraphState, chunks: List[Dict], topic_name: str):
        """把识别出的主题回填到每个切片和流程状态。"""
        for chunk in chunks:
            chunk["topic_name"] = topic_name

        state["chunks"] = chunks
        state["topic_name"] = topic_name

    def _topic_exists(self, topic_name: str) -> bool:
        """
        判断主题词典中是否已存在同名主题。
        存在则整篇文档的主题写入跳过（不覆盖已有主题向量）。
        """
        if not topic_name:
            return False

        client = get_milvus_client()
        if not client:
            return False

        collection_name = milvus_config.topic_name_collection()
        if not client.has_collection(collection_name):
            return False

        try:
            client.load_collection(collection_name)
            safe_topic_name = escape_milvus_string(topic_name)
            result = client.query(
                collection_name=collection_name,
                filter=f'topic_name=="{safe_topic_name}"',
                output_fields=["topic_name"],
                limit=1,
            )
            return bool(result)
        except Exception as e:
            # 查询失败时按“不存在”处理，保持导入流程可继续
            self.logger.warning(f"主题存在性检查失败，按不存在处理：{e}")
            return False

    def _step_5_generate_vectors(self, topic_name: str) -> Tuple[List, Dict]:
        """为主题名生成 BGE-M3 稠密/稀疏向量。"""
        if not topic_name:
            return None, None

        vectors = generate_embeddings([topic_name])
        return vectors["dense"][0], vectors["sparse"][0]

    def _step_6_save_to_milvus(
        self,
        state: ImportGraphState,
        file_title: str,
        topic_name: str,
        dense_vector,
        sparse_vector,
    ):
        """
        把主题写入 kb_medical_topics。

        主题已存在时跳过，不覆盖已有向量；写入失败只告警，不中断导入。
        """
        try:
            milvus_client = get_milvus_client()
            if not milvus_client:
                self.logger.warning("无法获取 Milvus 客户端（连接失败），跳过主题入库")
                return

            collection_name = milvus_config.topic_name_collection()
            if not milvus_client.has_collection(collection_name):
                self._create_topic_collection(collection_name, milvus_client)
            else:
                self._ensure_topic_varchar_length(collection_name, milvus_client, len(topic_name))

            # 幂等：同主题重复导入时跳过，不覆盖已有主题向量
            safe_topic_name = escape_milvus_string(topic_name)
            milvus_client.load_collection(collection_name)
            existing = milvus_client.query(
                collection_name=collection_name,
                filter=f'topic_name=="{safe_topic_name}"',
                output_fields=["topic_name"],
                limit=1,
            )
            if existing:
                self.logger.info(f"主题已存在，跳过写入：{topic_name}")
                state["topic_name"] = topic_name
                return

            data = {"file_title": file_title, "topic_name": topic_name}
            if dense_vector is not None:
                data["dense_vector"] = dense_vector
            if sparse_vector is not None:
                data["sparse_vector"] = sparse_vector

            milvus_client.insert(collection_name=collection_name, data=[data])
            state["topic_name"] = topic_name

        except Exception as e:
            self.logger.warning(f"主题数据存入 Milvus 失败，原因：{str(e)}", exc_info=True)

    def _ensure_topic_varchar_length(self, collection_name, milvus_client, used_len: int):
        """
        主题名超过 schema 的 VARCHAR 长度时给出明确告警。
        旧 collection 无法原地改字段长度，需要重建集合后重新导入。
        """
        if used_len <= 100:
            return
        self.logger.warning(
            f"主题名长度 {used_len} 超过 kb_medical_topics.topic_name 的 100 字符上限，"
            f"请重建集合或缩短主题名。"
        )

    def _create_topic_collection(self, collection_name, milvus_client):
        """创建主题词典集合（Schema + 稠密/稀疏索引）。"""
        schema = milvus_client.create_schema(auto_id=True, enable_dynamic_field=True)

        schema.add_field(field_name="pk", datatype=DataType.INT64, is_primary=True, auto_id=True)
        schema.add_field(field_name="file_title", datatype=DataType.VARCHAR, max_length=255)
        schema.add_field(field_name="topic_name", datatype=DataType.VARCHAR, max_length=255)
        schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=1024)
        schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)

        milvus_client.create_collection(collection_name=collection_name, schema=schema)

        index_params = milvus_client.prepare_index_params()
        index_params.add_index(
            field_name="dense_vector",
            index_name="dense_vector_index",
            index_type="IVF_FLAT",
            metric_type="COSINE",
            params={"nlist": 128},
        )
        index_params.add_index(
            field_name="sparse_vector",
            index_name="sparse_vector_index",
            index_type="SPARSE_INVERTED_INDEX",
            metric_type="IP",
            params={
                "inverted_index_algo": "DAAT_MAXSCORE",
                "normalize": True,
                "quantization": "none",
            },
        )

        milvus_client.create_index(collection_name=collection_name, index_params=index_params)
