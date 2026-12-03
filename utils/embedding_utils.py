"""BGE-M3 向量化工具。"""

import json

from FlagEmbedding import BGEM3FlagModel

from processor.import_processor.base import setup_logging

setup_logging()

# 模块级缓存，避免每次调用都重新加载模型
_bge_m3_model = None


def _get_bge_m3_model():
    """加载并缓存 BGE-M3 模型（首次调用时初始化）。"""
    global _bge_m3_model
    if _bge_m3_model is None:
        _bge_m3_model = BGEM3FlagModel(
            r"D:\deep\b\od\learn\models\bge-m3",
            use_fp16=True,
        )
    return _bge_m3_model


def generate_embeddings(texts):
    """
    为文本生成 BGE-M3 稠密 + 稀疏向量。
    :param texts: 文本或文本列表
    :return: {"dense": List[List[float]], "sparse": List[Dict[int, float]]}
    """
    if isinstance(texts, str):
        texts = [texts]

    model = _get_bge_m3_model()
    output = model.encode(
        texts,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )

    # 稠密向量：numpy array -> list
    dense_list = [vec.tolist() for vec in output["dense_vecs"]]

    # 稀疏向量：lexical_weights 的键需要转为 int
    sparse_list = []
    for weights in output["lexical_weights"]:
        if isinstance(weights, str):
            weights = json.loads(weights)
        sparse_list.append({int(k): float(v) for k, v in weights.items()})

    return {"dense": dense_list, "sparse": sparse_list}
