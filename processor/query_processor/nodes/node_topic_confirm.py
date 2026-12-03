"""医学主题确认节点。

职责：
    读取历史 → 提取主题并改写问题 → 用主题词典做向量对齐
    → 决定按主题过滤检索，还是全库开放检索。

该节点不会拒答用户：主题未命中时设置 open_search=True，
由后续检索和重排判断相关性。
"""

import json
from typing import Dict, List, Tuple

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import milvus_config
from config.lm_config import lm_config
from processor.query_processor.base import NodeBase
from processor.query_processor.prompt.topic_recognition import (
    TOPIC_EXTRACT_SYSTEM_PROMPT,
    TOPIC_EXTRACT_TEMPLATE,
)
from processor.query_processor.state import QueryGraphState
from tool.logger import logger
from utils.embedding_utils import generate_embeddings
from utils.milvus_utils import (
    create_hybrid_search_requests,
    get_milvus_client,
    hybrid_search,
)
from utils.mongo_history_utils import (
    get_recent_messages,
    save_chat_message,
    update_message_topic_names,
)


class NodeTopicConfirm(NodeBase):
    """确认用户问题对应的医学主题，并决定检索范围。"""

    name: str = "node_topic_confirm"

    # 主题对齐阈值
    # 说明：小规模主题词典（几十个主题）下，BGE-M3 混合检索的分数分布会被压缩，
    # 实测“高血压 → 降压药选择”约 0.76、“感冒/抗生素 → 抗生素使用”约 0.86，
    # 而无关主题（血脂高 → 降压药选择）约 0.71。因此把高置信阈值调到 0.75。
    # 词典规模扩大后需要重新标定，建议用评测集回归。
    HIGH_SCORE: float = 0.75  # 高置信：直接锁定主题
    MID_SCORE: float = 0.65  # 中置信：作为候选，但仍走开放检索

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        必要参数：session_id、original_query
        更新参数：history、rewritten_query、topic_names、topic_candidates、open_search
        """
        # 步骤1：校验参数
        session_id, original_query = self._step_1_validate_param(state)
        logger.info("步骤1：参数校验通过")

        # 步骤2：读取历史对话
        history = get_recent_messages(session_id)
        logger.info(f"步骤2：获取到 {len(history)} 条历史消息")
        state["history"] = history

        # 步骤3：保存用户消息（先落库，后续回填改写与主题）
        message_id = save_chat_message(session_id, "user", original_query)
        logger.info(f"步骤3：用户消息已初始保存, ID: {message_id}")

        # 步骤4：LLM 提取医学主题 + 改写问题
        extract_res = self._step_4_extract_topics(original_query, history)
        topic_names = extract_res.get("topic_names") or []
        rewritten_query = extract_res.get("rewritten_query") or original_query
        state["rewritten_query"] = rewritten_query
        state["topic_names"] = topic_names

        # 步骤5 & 6：主题向量检索与对齐
        align_result: Dict[str, List[str]] = {"confirmed_topics": [], "options": []}
        if topic_names:
            query_results = self._step_5_vectorize_and_query(topic_names)
            state["topic_matches"] = query_results
            align_result = self._step_6_align_topics(query_results)
        else:
            state["topic_matches"] = []
            logger.info("未提取到医学主题，直接进入开放检索")

        # 步骤7：决定检索范围（不阻断流程）
        state = self._step_7_decide_scope(state, align_result)

        # 步骤8：回写历史
        self._step_8_write_history(state, session_id, rewritten_query, message_id)
        return state

    # ------------------------------------------------------------------ #

    def _step_1_validate_param(self, state: QueryGraphState) -> Tuple[str, str]:
        """校验并返回 session_id 与 original_query。"""
        session_id = state.get("session_id")
        if not session_id:
            raise ValueError("核心参数session_id缺失")

        original_query = state.get("original_query")
        if not original_query:
            raise ValueError("核心参数original_query缺失")

        return session_id, original_query

    def _step_4_extract_topics(self, query: str, history: List[Dict]) -> Dict:
        """
        从当前问题 + 历史对话中提取医学主题，并把问题改写为独立完整的问题。
        返回：{"topic_names": [...], "rewritten_query": "..."}
        """
        try:
            chat_model = ChatOpenAI(
                model=lm_config.llm_model,
                api_key=lm_config.api_key,
                base_url=lm_config.base_url,
                temperature=lm_config.llm_temperature,
                model_kwargs={"response_format": {"type": "json_object"}},
            )

            history_text = ""
            for msg in history:
                history_text += f"{msg.get('role')}: {msg.get('text')}\n"

            user_prompt = TOPIC_EXTRACT_TEMPLATE.format(
                history_text=history_text,
                query=query,
            )

            messages = [
                SystemMessage(content=TOPIC_EXTRACT_SYSTEM_PROMPT),
                HumanMessage(content=user_prompt),
            ]

            response = chat_model.invoke(messages)
            content = response.content.strip()

            if content.startswith("```json"):
                content = content.replace("```json", "").replace("```", "")

            result = json.loads(content)
            result.setdefault("topic_names", [])
            result.setdefault("rewritten_query", query)

            result["topic_names"] = [
                name.replace(" ", "").replace("\n", "").replace("\t", "").replace("\r", "")
                for name in result["topic_names"]
            ]
            return result

        except Exception as e:
            logger.error(f"大模型调用异常：{e}")
            return {"topic_names": [], "rewritten_query": query}

    def _step_5_vectorize_and_query(self, topic_names: List[str]) -> List[Dict]:
        """
        将主题名向量化，在医学主题词典集合中做混合检索。
        返回：[{"extracted_name": ..., "matches": [{"topic_name": ..., "score": ...}]}]
        """
        results: List[Dict] = []
        client = get_milvus_client()
        if not client:
            logger.error("连接 Milvus 失败")
            return results

        collection_name = milvus_config.topic_name_collection()
        embeddings = generate_embeddings(topic_names)

        for i, topic_name in enumerate(topic_names):
            try:
                dense_vector = embeddings["dense"][i]
                sparse_vector = embeddings["sparse"][i]

                reqs = create_hybrid_search_requests(
                    dense_vector=dense_vector,
                    sparse_vector=sparse_vector,
                    limit=5,
                )
                search_res = hybrid_search(
                    client=client,
                    collection_name=collection_name,
                    reqs=reqs,
                    ranker_weights=(0.8, 0.2),
                    limit=5,
                    norm_score=True,
                    output_fields=["topic_name"],
                )

                matches = []
                if search_res and search_res[0]:
                    for hit in search_res[0]:
                        matches.append(
                            {
                                "topic_name": hit.get("entity", {}).get("topic_name"),
                                "score": hit.get("distance"),
                            }
                        )

                results.append({"extracted_name": topic_name, "matches": matches})

            except Exception as e:
                logger.error(f"查询医学主题 '{topic_name}' 时出错: {e}")

        return results

    def _step_6_align_topics(self, query_results: List[Dict]) -> Dict[str, List[str]]:
        """
        根据相似度评分对齐主题：
          a. 唯一 > 0.85 → 确认
          b. 多个 > 0.85 → 优先同名，其次最高分
          c. 无 > 0.85 → 取 >= 0.6 的前 3 个作为候选
          d. 均 < 0.6 → 无候选
        """
        confirmed_topics: List[str] = []
        options: List[str] = []

        logger.info(f"主题对齐原始数据：{query_results}")

        for res in query_results:
            extracted_name = (res.get("extracted_name") or "").strip()
            matches = res.get("matches") or []
            if not matches:
                continue

            high = [m for m in matches if (m.get("score") or 0) > self.HIGH_SCORE]
            mid = [m for m in matches if (m.get("score") or 0) >= self.MID_SCORE]

            if len(high) == 1:
                confirmed_topics.append(high[0].get("topic_name"))
                continue

            if len(high) > 1:
                picked = next(
                    (m for m in high if m.get("topic_name") == extracted_name), high[0]
                )
                confirmed_topics.append(picked.get("topic_name"))
                continue

            if mid:
                for m in mid[:3]:
                    options.append(m.get("topic_name"))

        return {
            "confirmed_topics": list(set(filter(None, confirmed_topics))),
            "options": list(set(filter(None, options))),
        }

    def _step_7_decide_scope(self, state: QueryGraphState, align_result: Dict) -> QueryGraphState:
        """
        决定检索范围，且绝不因“没识别出主题”而中断：
          - 高置信确认 → 按主题过滤检索
          - 仅有候选 / 无候选 → 开放检索（全库）
        """
        confirmed = align_result.get("confirmed_topics", [])
        options = align_result.get("options", [])

        if confirmed:
            # 回溯补全历史记录中缺失的主题标签
            ids_to_update = [
                str(msg.get("_id"))
                for msg in (state.get("history") or [])
                if not msg.get("topic_names") and msg.get("_id")
            ]
            if ids_to_update:
                update_message_topic_names(ids_to_update, confirmed)

            state["topic_names"] = confirmed
            state["topic_candidates"] = confirmed
            state["open_search"] = False
            logger.info(f"主题确认成功：{confirmed}")
            return state

        if options:
            state["topic_candidates"] = options
            logger.info(f"主题仅中置信命中，转开放检索，候选：{options}")
        else:
            state["topic_candidates"] = []
            logger.info("主题词典未命中，转开放检索")

        state["topic_names"] = []
        state["open_search"] = True
        return state

    def _step_8_write_history(
        self, state: QueryGraphState, session_id: str, rewritten_query: str, message_id: str
    ) -> QueryGraphState:
        """把改写后的问题与主题标签回写到 MongoDB 历史记录。"""
        save_chat_message(
            session_id=session_id,
            role="user",
            text=state["original_query"],
            rewritten_query=rewritten_query,
            topic_names=state.get("topic_names", []),
            message_id=message_id,
        )
        return state
