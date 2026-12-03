"""导入流程的状态定义与默认值。"""

import copy
from typing import List, TypedDict


class ImportGraphState(TypedDict, total=False):
    """导入流程在节点之间传递的数据。

    字段按用途分组：任务标识、控制标志、路径、文件信息、中间数据。
    """

    # 任务标识
    task_id: str  # 任务 ID，用于追踪节点进度

    # 控制标志
    is_md_read_enabled: bool  # 是否继续执行 Markdown 导入流程
    is_duplicate_file: bool  # file_title 是否已入库，True 时主图直接结束

    # 路径信息
    import_file_path: str  # 导入文件路径
    file_dir: str  # 导入文件目录
    md_path: str  # Markdown 文件路径

    # 文件信息
    file_title: str  # 文件标题（不含扩展名）
    topic_name: str  # 识别出的医学主题名称

    # 处理中间数据
    md_content: str  # Markdown 文本内容
    chunks: List  # 文档切片列表


GRAPH_DEFAULT_STATE: ImportGraphState = {
    "task_id": "",
    "is_md_read_enabled": False,
    "is_duplicate_file": False,
    "file_dir": "",
    "import_file_path": "",
    "md_path": "",
    "file_title": "",
    "md_content": "",
    "chunks": [],
    "topic_name": "",
}


def create_default_state(**overrides) -> ImportGraphState:
    """创建默认状态，并用传入字段覆盖其中的值。"""
    state = copy.deepcopy(GRAPH_DEFAULT_STATE)
    state.update(overrides)
    return state


def get_default_state() -> ImportGraphState:
    """返回默认状态的副本，避免调用方修改全局常量。"""
    return copy.deepcopy(GRAPH_DEFAULT_STATE)
