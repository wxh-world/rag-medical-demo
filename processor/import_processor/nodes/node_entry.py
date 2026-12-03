"""入口节点：校验文件、提取标题并检查是否重复导入。"""

from pathlib import Path

from config import milvus_config
from processor.import_processor.base import BaseNode
from processor.import_processor.exceptions import FileProcessingError, StateFieldError, ValidationError
from processor.import_processor.state import ImportGraphState
from utils.milvus_utils import escape_milvus_string, get_milvus_client


class NodeEntry(BaseNode):
    """
    入口节点：任务分发
    """

    name = "node_entry"

    def process(self, state: ImportGraphState):
        """
        1.接收状态: 获取 `import_file_path`。
        2.判断类型: 检查文件后缀是否为 `.md`。
        3.设置标记: 更新 state 中的 `is_md_read_enabled/md_path`，供主图路由使用。
        4.提取标题: 从文件名中提取 `file_title`，后续作为元数据。
        5.重复检查: `file_title` 已入库则标记 `is_duplicate_file`，主图直接结束，
                    不再执行切片、主题识别、向量化。
        :param state: `import_file_path`
        :return: `is_md_read_enabled/md_path`、`file_title`、`is_duplicate_file`
        """

        # 1. 从state中获取文件
        import_file_path = state.get("import_file_path")
        # 判断路径是否为空
        if not import_file_path:
            raise StateFieldError(field_name='import_file_path', expected_type=str)

        # 2. 转换Path标准化对象
        import_file_path_obj = Path(import_file_path)
        # 判断文件是否存在
        if not import_file_path_obj.exists():
            raise FileProcessingError(message=f"文件{import_file_path_obj.name}不存在")

        # 3. 检查文件后缀（当前仅支持 Markdown）
        if import_file_path_obj.suffix == ".md":
            state["is_md_read_enabled"] = True
            state["md_path"] = import_file_path
        else:
            raise ValidationError(message=f"该文件的后缀格式{import_file_path_obj.suffix}不支持")

        # 4. 获取上传文件的标题，更新到state中
        file_title = import_file_path_obj.stem
        state["file_title"] = file_title

        # 5. 重复检查：同名文件已入库则直接结束，避免后续 LLM / 向量化开销
        if self._is_duplicate(file_title):
            state["is_duplicate_file"] = True
            self.logger.info(f"file_title 已存在，跳过导入：{file_title}")
            return state

        state["is_duplicate_file"] = False

        with open(import_file_path, "r", encoding="utf-8") as f:
            md_content = f.read()
        if not md_content:
            raise StateFieldError(field_name="md_content", message="文件内容不能为空", expected_type=str)
        state["md_content"] = md_content

        return state

    def _is_duplicate(self, file_title: str) -> bool:
        """
        检查切片集合中是否已存在该 file_title。
        查询失败时返回 False（继续正常流程，最终由 node_import_milvus 再做一次
        fail-closed 的存在性检查）。
        """
        if not file_title:
            return False

        client = get_milvus_client()
        if not client:
            return False

        collection_name = milvus_config.chunks_collection()
        if not client.has_collection(collection_name):
            return False

        try:
            client.load_collection(collection_name)
            safe_file_title = escape_milvus_string(file_title)
            result = client.query(
                collection_name=collection_name,
                filter=f"file_title=='{safe_file_title}'",
                output_fields=["chunk_id"],
                limit=1,
            )
            return bool(result)
        except Exception as e:
            self.logger.warning(f"入口重复检查失败，继续正常导入：{e}")
            return False