"""答案输出节点：组装提示词、调用 LLM 并推送结果。"""

import re
from typing import List, Dict, Tuple

from processor.query_processor.prompt.answer_prompt import ANSWER_PROMPT
from tool.logger import logger

from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from utils.llm_utils import get_llm_client
from utils.mongo_history_utils import save_chat_message
from utils.sse_utils import push_to_session, SSEEvent
from utils.task_utils import set_task_result

MAX_CONTEXT_CHARS = 12000


class NodeAnswerOutput(NodeBase):
    """
    节点功能: 答案输出（健康医学科普）
    流程: 构建提示词 → LLM 生成 → 写入历史 → 发送结束事件
    """

    name: str = "node_answer_output"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        1 根据 state 中的问题、改写问题、历史对话、医学主题（topic_names）、重排内容组装 Prompt
        2 调用大模型生成答案（流式 / 非流式）
        3 把答案写入 MongoDB 历史
        4 流式模式下发送 final 事件（结束标志 + 完整答案 + 图片 URL）
        """

        # 阶段一：构建 Prompt
        prompt = self._step_1_construct_prompt(state)
        state["prompt"] = prompt

        # 阶段二：调用大模型生成答案
        self._step_2_generate_response(state, prompt)

        # 提取图片URL（医学常识库通常无图，返回空列表；如切片含图片链接可在此解析）
        image_urls = self._extract_images_from_docs(state.get("reranked_docs") or [])

        # 阶段三：把答案写入 MongoDB 历史
        if state.get("answer"):
            logger.info("---写入MongoDB历史记录---")
            self._step_3_write_history(state, image_urls=image_urls)

        # 阶段四：流式输出结束，发送 final 事件（结束标志 + 完整答案 + 图片）
        logger.info(f"---发送 final 事件---图片为：{image_urls}")
        if state.get("is_stream"):
            push_to_session(
                state['session_id'],
                SSEEvent.FINAL,
                {
                    "answer": state["answer"],
                    "status": "completed",
                    "image_urls": image_urls  # 发送图片URL给前端
                }
            )

        logger.info("---node_answer_output 节点处理结束---")
        return state

    def _step_1_construct_prompt(self, state: QueryGraphState) -> str:

        """
        阶段一：构建 Prompt
        根据state中的问题、重新问题、历史对话、医学主题（topic_names）、重排内容 组装 LLM 提示词
        """
        char_budget = MAX_CONTEXT_CHARS

        # 1. 获取问题和医学主题
        # 优先使用重写后的问题
        question = state.get("rewritten_query") or state.get("original_query", "")
        topic_names = state.get("topic_names") or []

        # 2. 格式化上下文文档
        reranked_docs = state.get("reranked_docs") or []
        context_str, char_budget = self._format_reranked_docs(
            reranked_docs, char_budget
        )

        # 2.1 若本轮没有任何本地知识库切片，显式告知模型，避免把联网内容说成知识库内容
        if not any(d.get("source") == "local" for d in reranked_docs):
            context_str = "（本轮未检索到知识库资料，以下仅为联网检索结果）\n" + (context_str or "")

        # 3. 格式化历史对话
        history_str, char_budget = self._format_chat_history(
            state.get("history") or [], char_budget
        )

        # 4. 格式化 Topic Names (医学主题)
        topic_names_str = ", ".join(topic_names) if topic_names else "未指定（开放检索）"

        # 5. 组装提示词
        prompt = ANSWER_PROMPT.format(
            context=context_str or "无参考内容",
            history=history_str if history_str else "暂无历史对话",
            topic_names=topic_names_str,
            question=question,
        )
        logger.info(f"组装后的提示词为：{prompt}")
        return prompt

    def _format_reranked_docs(self, reranked_docs: List[Dict], char_budget: int) -> Tuple[str, int]:
        """格式化重排序文档，带字符预算控制"""
        formatted_lines = []
        used_chars = 0

        # 从重排内容中，提取为资料字符串，不可超过限额
        # 优先使用结构化 reranked_docs（包含 source/chunk_id/url/score），便于约束与引用
        # ---------------------------------------------------------
        # 逻辑解释：
        # 1. 遍历重排序后的文档列表 (reranked_docs)，这些文档已经按相关性从高到低排序。
        # 2. 对每个文档提取关键信息 (text, source, chunk_id, url, title, score)。
        # 3. 构造 "元数据头 + 正文" 格式的字符串，例如：
        #    "[1] [local] [chunk_id=123] [score=0.95] [title=操作手册]
        #     这里是文档的正文内容..."
        # 4. 累加字符长度，如果超过 MAX_CONTEXT_CHARS (如 12000 字符)，则停止添加，
        #    确保 Prompt 长度在 LLM 的处理范围内，避免 Token 溢出。
        # ---------------------------------------------------------
        for idx, doc in enumerate(reranked_docs, start=1):
            content = doc.get("content")
            meta_tags = [f"[{idx}]"]
            for field, template in [
                ("source", "[source={}]"),
                ("chunk_id", "[chunk_id={}]"),
                ("url", "[url={}]"),
                ("title", "[title={}]"),
            ]:
                field_value = str(doc.get(field)).strip()
                if field_value:
                    meta_tags.append(template.format(field_value))

            relevance_score = doc.get("score")
            if relevance_score is not None:
                meta_tags.append(f"[score={float(relevance_score):.4f}]")

            doc_entry = " ".join(meta_tags) + "\n" + content

            if used_chars + len(doc_entry) > char_budget:
                break

            formatted_lines.append(doc_entry)
            used_chars += len(doc_entry) + 2

        return "\n\n".join(formatted_lines), char_budget - used_chars

    def _format_chat_history(self, chat_history: List[Dict], char_budget: int) -> Tuple[str, int]:
        """格式化历史对话"""
        formatted_lines = []
        used_chars = 0

        role_label_map = {"user": "用户", "assistant": "助手"}

        for message in chat_history:
            role = message.get("role", "")
            text = message.get("text", "")
            if not text or role not in role_label_map:
                continue

            formatted_line = f"{role_label_map[role]}: {text}"
            used_chars += len(formatted_line) + 1

            if used_chars > char_budget:
                return "\n".join(formatted_lines), char_budget - used_chars

            formatted_lines.append(formatted_line)

        return "\n".join(formatted_lines), char_budget - used_chars

    def _step_2_generate_response(self, state: QueryGraphState, prompt: str) -> QueryGraphState:
        """
        阶段二：生成回答
        调用llm生成答案，支持流式输出
        """
        logger.info("---Step 3: 开始生成回答 (LLM Generation)---")

        # 获取 LLM 客户端
        # 注意：这里我们使用统一的 get_llm_client 获取实例
        llm = get_llm_client()

        # 判断是否需要流式输出
        # 通常 state 中会注入 stream_queue 用于 SSE 推送
        session_id = state.get("session_id")
        is_stream = state.get("is_stream")

        if is_stream:
            logger.info(f"模式: 流式输出 (Streaming), Session: {session_id}")
            final_text = ""
            try:
                # 使用 stream 方法进行流式生成
                for chunk in llm.stream(prompt):
                    delta = getattr(chunk, "content", "") or ""
                    if delta:
                        final_text += delta
                        # 将增量内容放入队列
                        push_to_session(session_id, SSEEvent.DELTA, {"delta": delta})

                logger.info(f"流式输出完成，总长度: {len(final_text)}")

            except Exception as e:
                logger.error(f"流式生成出错: {e}", exc_info=True)
                # 发生错误时，尝试推送到前端
                push_to_session(session_id, SSEEvent.ERROR, {"error": str(e)})

            state["answer"] = final_text
        else:
            # 非流式直接调用
            logger.info(f"模式: 非流式输出 (Blocking), Session: {session_id}")
            try:
                response = llm.invoke(prompt)
                content = response.content
                state["answer"] = content
                set_task_result(session_id, "answer", content)
                logger.info(f"生成回答完成，长度: {len(content)}")
            except Exception as e:
                logger.error(f"生成回答出错: {e}", exc_info=True)
                state["answer"] = "抱歉，生成回答时出现错误。"

        return state

    def _extract_images_from_docs(self, docs: List[Dict]) -> List[str]:
        """
        从重排文档正文中提取 Markdown 图片链接，用于前端展示。
        医学科普资料通常为纯文本，无图片时返回空列表。
        """
        image_urls: List[str] = []
        pattern = re.compile(r"!\[[^\]]*\]\((https?://[^)\s]+)\)")

        for doc in docs:
            content = doc.get("content") or ""
            for url in pattern.findall(content):
                if url not in image_urls:
                    image_urls.append(url)
                if len(image_urls) >= 3:
                    return image_urls

        return image_urls

    def _step_3_write_history(self, state: QueryGraphState, image_urls=None) -> QueryGraphState:
        """
        阶段三：把本轮答案写入 MongoDB history。
        利用 utils/mongo_history_utils.py 中的 save_chat_messages 方法。
        """
        session_id = state.get("session_id", "default")
        answer = (state.get("answer") or "").strip()
        topic_names = state.get("topic_names") or []

        try:
            if answer:
                save_chat_message(
                    session_id=session_id,
                    role="assistant",
                    text=answer,
                    rewritten_query="",
                    topic_names=topic_names,
                    image_urls=image_urls,
                    message_id=None
                )
        except Exception as e:
            # 写历史失败不应影响主链路
            logger.error(f"写入Mongo历史记录失败: {e}")

        return state
