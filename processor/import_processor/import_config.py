"""导入流程配置：切片长度与主题识别上下文参数。"""

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ImportConfig:
    """导入流程配置"""

    # 切片
    max_content_length: int = 300  # 单个切片最大长度
    min_content_length: int = 50  # 低于该长度尝试与相邻切片合并

    # 主题识别
    topic_name_chunk_k: int = 3  # 参与主题识别的切片数量
    topic_name_chunk_size: int = 2500  # 参与主题识别的上下文字符上限


_config: Optional[ImportConfig] = None


def get_config() -> ImportConfig:
    """获取配置单例"""
    global _config
    if _config is None:
        _config = ImportConfig()
    return _config
