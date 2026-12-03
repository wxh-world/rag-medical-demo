"""查询工作流：主题确认、多路检索、融合重排与答案生成。"""

import json

from dotenv import load_dotenv
from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.query_processor.nodes.node_answer_output import NodeAnswerOutput
from processor.query_processor.nodes.node_rerank import NodeRerank
from processor.query_processor.nodes.node_rrf import NodeRrf
from processor.query_processor.nodes.node_search_embedding import NodeSearchEmbedding
from processor.query_processor.nodes.node_search_embedding_hyde import NodeSearchEmbeddingHyde
from processor.query_processor.nodes.node_topic_confirm import NodeTopicConfirm
from processor.query_processor.nodes.node_web_search_mcp import NodeWebSearchMcp
from processor.query_processor.state import QueryGraphState

# 初始化环境变量（类加载前执行，保证全局生效）
load_dotenv()


class MedicalKBQueryWorkflow:
    """查询工作流。

    流程：主题确认 → 多路检索（切片 / HyDE / 联网）
          → RRF 融合 → Rerank 重排 → 答案生成。
    """

    def __init__(self):
        """创建状态图并注册节点与路由。"""
        self.workflow = StateGraph(QueryGraphState)
        self._init_nodes()
        self._register_nodes()
        self._setup_routes()
        self._compiled_app = None

    def _init_nodes(self):
        """实例化所有查询节点。"""
        self.node_topic_confirm = NodeTopicConfirm()
        self.node_search_embedding = NodeSearchEmbedding()
        self.node_search_embedding_hyde = NodeSearchEmbeddingHyde()
        self.node_web_search_mcp = NodeWebSearchMcp()
        self.node_rrf = NodeRrf()
        self.node_rerank = NodeRerank()
        self.node_answer_output = NodeAnswerOutput()

    def _register_nodes(self):
        """把节点注册到状态图；两个 lambda 节点只做分叉/汇合。"""
        self.workflow.add_node("node_topic_confirm", self.node_topic_confirm)  # 确认医学主题
        self.workflow.add_node("node_multi_search", lambda x: x)  # 虚拟节点：多路搜索分叉点
        self.workflow.add_node("node_search_embedding", self.node_search_embedding)  # 切片向量搜索
        self.workflow.add_node("node_search_embedding_hyde", self.node_search_embedding_hyde)  # HyDE 搜索
        self.workflow.add_node("node_web_search_mcp", self.node_web_search_mcp)  # 联网搜索
        self.workflow.add_node("node_join", lambda x: {})  # 虚拟节点：多路搜索合并点
        self.workflow.add_node("node_rrf", self.node_rrf)  # RRF 融合
        self.workflow.add_node("node_rerank", self.node_rerank)  # 重排
        self.workflow.add_node("node_answer_output", self.node_answer_output)  # 生成答案

    def _setup_routes(self):
        """设置入口、并发检索与后续顺序边。"""
        # 1. 入口：主题确认
        self.workflow.set_entry_point("node_topic_confirm")

        # 2. 主题确认后无条件进入多路检索（未命中主题时内部走开放检索）
        self.workflow.add_edge("node_topic_confirm", "node_multi_search")
        # self.workflow.add_edge("node_topic_confirm", "node_web_search_mcp")

        # 3. 并发执行三路检索
        self.workflow.add_edge("node_multi_search", "node_search_embedding")
        self.workflow.add_edge("node_multi_search", "node_search_embedding_hyde")
        self.workflow.add_edge("node_multi_search", "node_web_search_mcp")
        #
        # # 4. 多路结果合并
        self.workflow.add_edge("node_search_embedding", "node_join")
        self.workflow.add_edge("node_search_embedding_hyde", "node_join")
        self.workflow.add_edge("node_web_search_mcp", "node_join")
        #
        # # 5. 合并 → 融合 → 重排 → 生成 → 结束
        self.workflow.add_edge("node_join", "node_rrf")
        self.workflow.add_edge("node_rrf", "node_rerank")
        self.workflow.add_edge("node_rerank", "node_answer_output")
        self.workflow.add_edge("node_answer_output", END)
        # self.workflow.add_edge("node_rerank", END)

    def compile(self):
        """编译工作流（懒加载，只编译一次）。"""
        if not self._compiled_app:
            self._compiled_app = self.workflow.compile()
        return self._compiled_app

    def run(self, initial_state: QueryGraphState, stream: bool = False):
        """
        统一执行入口，支持切换 invoke / stream。
        """
        if not self._compiled_app:
            self.compile()
        if stream:
            return self._compiled_app.stream(initial_state)
        return self._compiled_app.invoke(initial_state)


# 兼容旧类名
KBQueryWorkflow = MedicalKBQueryWorkflow


# ===================== 测试入口 =====================
if __name__ == "__main__":
    import uuid

    workflow = MedicalKBQueryWorkflow()

    # 三条覆盖不同分支的问题：
    #   1. 主题命中，但本地资料不覆盖问题细节
    #   2. 主题命中，本地资料可回答
    #   3. 主题未命中，走开放检索
    questions = [
        "高血压可以吃柚子吗？",
        "感冒要吃抗生素吗？",
        "体检血脂高怎么办？",
    ]

    for question in questions:
        session_id = f"test_query_{uuid.uuid4().hex[:8]}"
        state = workflow.run(
            {
                "session_id": session_id,
                "original_query": question,
                "is_stream": False,
            },
            stream=False,
        )

        # docs = state.get("reranked_docs") or []
        print("=" * 70)
        print(f"问题: {question}")
        print("=" * 70)
        print(json.dumps(state, ensure_ascii=False, indent=2))
        break
        # print(f"主题: {state.get('topic_names')} | 候选: {state.get('topic_candidates')}")
        # print(f"开放检索: {state.get('open_search')} | 改写: {state.get('rewritten_query')}")
        # print(f"上下文: {[(d.get('source'), round(d.get('score') or 0, 3)) for d in docs]}")
        # print(f"答案: {(state.get('answer') or '')[:200]}")

    # 打印编译后的图结构
    # print(workflow.compile().get_graph().draw_ascii())
