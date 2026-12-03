"""联网检索节点：调用百炼 MCP 补充实时信息。"""

import asyncio
import json

import httpx2
from mcp.client.session import ClientSession
from mcp.client.streamable_http import streamable_http_client

from config.bailian_mcp_config import mcp_config
from processor.query_processor.base import NodeBase
from processor.query_processor.state import QueryGraphState
from tool.logger import logger


class NodeWebSearchMcp(NodeBase):
    """通过百炼 MCP 联网搜索，为问答补充知识库之外的信息。"""

    name: str = "node_web_search_mcp"

    def process(self, state: QueryGraphState) -> QueryGraphState:
        """
        用改写后的问题联网搜索 Top5。

        返回 web_search_docs：[{"title", "url", "snippet"}]。
        联网属于增强能力，失败时返回空列表，不中断主流程。
        """
        query = state.get("rewritten_query", "")
        docs = []

        if query:
            try:
                result = asyncio.run(self._call_mcp_search(query))
            except Exception as e:
                logger.warning(f"联网搜索失败，跳过该路召回: {e}")
                return {"web_search_docs": []}

            if result:
                pages = json.loads(result.content[0].text) or []
                if not isinstance(pages, list):
                    pages = json.loads(pages)

                for item in pages[:5]:
                    snippet = (item.get("content") or item.get("snippet") or "").strip()
                    url = (item.get("link") or "").strip()
                    title = (item.get("title") or "").strip()
                    if snippet:
                        docs.append({"title": title, "url": url, "snippet": snippet})

        if docs:
            return {"web_search_docs": docs}
        return {}

    async def _call_mcp_search(self, query: str):
        """调用 MCP 的 web_search_prime 工具。"""
        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {mcp_config.api_key}"},
            timeout=httpx2.Timeout(10, read=60),
        ) as http_client:
            transport = streamable_http_client(mcp_config.mcp_base_url, http_client=http_client)
            async with transport as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await session.call_tool(
                        "web_search_prime",
                        arguments={"search_query": query, "count": 5},
                    )
