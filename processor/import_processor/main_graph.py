"""导入工作流：Markdown 切片、主题识别、向量化与入库。"""

import json

from langgraph.constants import END
from langgraph.graph import StateGraph

from processor.import_processor.nodes.node_bge_embedding import NodeBGEEmbedding
from processor.import_processor.nodes.node_document_split import NodeDocumentSplit
from processor.import_processor.nodes.node_entry import NodeEntry
from processor.import_processor.nodes.node_import_milvus import NodeImportMilvus
from processor.import_processor.nodes.node_topic_recognition import NodeTopicRecognition
from processor.import_processor.state import ImportGraphState


class KBImportWorkflow:
    """知识库导入工作流"""

    def __init__(self, config=None):
        """
        初始化工作流
        """
        self.__compiled_graph = None

    @property
    def graph(self):
        """懒加载：只在第一次使用时编译图"""
        if self.__compiled_graph is None:
            self.__compiled_graph = self.build_graph()
        return self.__compiled_graph

    @staticmethod
    def route_after_entry(state: ImportGraphState) -> str:
        """
        入口节点后的条件路由函数
        :param state: 当前状态
        :return: 下一个节点名称
        """
        if state.get("is_duplicate_file"):
            return END
        if state.get("is_md_read_enabled"):
            return "node_document_split"
        else:
            return END

    def build_graph(self):
        """
        创建图结构
        :return: 编译后的图
        """
        # 1. 初始化LangGraph状态图
        graph = StateGraph(ImportGraphState)

        # 2. 注册节点到工作流
        graph.add_node("node_entry", NodeEntry())
        graph.add_node("node_document_split", NodeDocumentSplit())
        graph.add_node("node_topic_recognition", NodeTopicRecognition())
        graph.add_node("node_bge_embedding", NodeBGEEmbedding())
        graph.add_node("node_import_milvus", NodeImportMilvus())

        # 3. 设置入口节点
        graph.set_entry_point("node_entry")

        # 4. 注册条件边
        graph.add_conditional_edges(
            "node_entry",
            self.route_after_entry,
            {
                "node_document_split": "node_document_split",
                END: END
            }
        )

        # 5. 注册顺序边
        graph.add_edge("node_document_split", "node_topic_recognition")
        graph.add_edge("node_topic_recognition", "node_bge_embedding")
        graph.add_edge("node_bge_embedding", "node_import_milvus")
        graph.add_edge("node_import_milvus", END)
        # graph.add_edge("node_import_milvus", END)

        # 6. 编译工作流
        return graph.compile()

    def run(self, state: ImportGraphState, stream: bool = False):
        """
        统一执行入口，支持切换invoke/stream
        :param state: 初始状态
        :param stream: 是否流式输出
        :return: 执行结果
        """
        if stream:
            return self.graph.stream(state)
        else:
            return self.graph.invoke(state)


# ===================== 测试入口 =====================
if __name__ == "__main__":
    from pathlib import Path

    # 用项目内的示例文档跑一遍完整导入流程
    doc_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "medical_md"
        / "药品-5个不伤肾的降高血压药物.md"
    )

    if not doc_path.exists():
        raise FileNotFoundError(f"测试文档不存在: {doc_path}")

    print(f"导入文档: {doc_path}")

    workflow = KBImportWorkflow()
    final_state = workflow.run({"import_file_path": str(doc_path)}, stream=False)
    # print(json.dumps(final_state, ensure_ascii=False, indent=4))

    json_path = (
        Path(__file__).resolve().parents[2]
        / "data"
        / "medical_json"
        / "药品-5个不伤肾的降高血压药物.json"
    )
    with open(json_path, "w", encoding="utf-8") as f:
        f.write(json.dumps(final_state, ensure_ascii=False, indent=4))

    # chunks = final_state.get("chunks") or []
    # print(f"识别主题: {final_state.get('topic_name')}")
    # print(f"切片数量: {len(chunks)}")
    # if chunks:
    #     print(f"首个切片: {chunks[0].get('title')} | {chunks[0].get('content', '')[:40]}")

    # json_path = (
    #     Path(__file__).resolve().parents[2]
    #     / "data"
    #     / "medical_json"
    #     / "科普-口服抗生素.json"
    # )
    # with open(json_path, "w", encoding="utf-8") as f:
    #     json.dumps(final_state, ensure_ascii=False, indent=4)
    # 打印编译后的图结构
    # print(workflow.graph.get_graph().draw_ascii())
