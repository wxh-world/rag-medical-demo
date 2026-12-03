"""重排序服务配置。"""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class RerankerConfig:
    """重排序服务的连接参数。"""

    text_rerank_api_key: str  # 接口密钥（与联网 MCP 共用 MCP_API_KEY）
    text_rerank_model: str  # 重排序模型名称
    text_rerank_url: str  # 接口地址


reranker_config = RerankerConfig(
    text_rerank_api_key=os.getenv("MCP_API_KEY"),
    text_rerank_model=os.getenv("TEXT_RERANK_MODEL"),
    text_rerank_url=os.getenv("TEXT_RERANK_URL")
)
