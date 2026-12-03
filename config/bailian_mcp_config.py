"""百炼联网搜索 MCP 的连接配置。"""

from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()


@dataclass
class McpConfig:
    """联网搜索 MCP 的连接参数。"""

    mcp_base_url: str  # MCP 服务地址
    api_key: str  # 接口密钥


mcp_config = McpConfig(
    mcp_base_url=os.getenv("MCP_DASHSCOPE_BASE_URL"),
    api_key=os.getenv("MCP_API_KEY")
)
