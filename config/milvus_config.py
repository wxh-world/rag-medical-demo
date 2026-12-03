"""Milvus 集合配置。

- kb_medical_topics：医学主题词典（主题名 + 稠密/稀疏向量）
- kb_medical_chunks：文档切片（正文 + 主题标签 + 稠密/稀疏向量）
"""


def topic_name_collection() -> str:
    """医学主题词典集合名。"""
    return "kb_medical_topics"


def chunks_collection() -> str:
    """医学切片集合名。"""
    return "kb_medical_chunks"
