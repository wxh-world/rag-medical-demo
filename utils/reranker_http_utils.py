"""重排序 HTTP 客户端。"""

from collections import defaultdict

import requests
from dotenv import load_dotenv

from config.reranker_config import reranker_config

load_dotenv()


def rerank_documents(query: str, documents: list[str]) -> list[float]:
    """
    调用重排序服务，为每个文档打相关性分数。

    返回列表与 documents 一一对应；重复文本会按出现顺序依次分配分数。
    """
    headers = {
        "Authorization": f"Bearer {reranker_config.text_rerank_api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": reranker_config.text_rerank_model,
        "query": query,
        "documents": documents,
        "return_documents": True,
    }

    response = requests.post(
        reranker_config.text_rerank_url,
        headers=headers,
        json=payload,
        timeout=30,
    )
    response.raise_for_status()
    results = response.json()["results"]

    # 文档文本 -> 原始下标（处理重复文本）
    positions = defaultdict(list)
    for index, document in enumerate(documents):
        positions[document].append(index)

    scores = [0.0] * len(documents)
    for item in results:
        indexes = positions.get(item["document"], [])
        if indexes:
            scores[indexes.pop(0)] = float(item["relevance_score"])

    return scores
