"""大语言模型（OpenAI 兼容接口）配置。"""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass
class LmConfig:
    """大语言模型连接参数。"""

    llm_model: str  # 模型名称
    api_key: str  # 接口密钥
    base_url: str  # OpenAI 兼容接口地址
    llm_temperature: str  # 采样温度


lm_config = LmConfig(
    llm_model=os.getenv("LLM_DEFAULT_MODEL", ""),
    api_key=os.getenv("OPENAI_API_KEY", ""),
    base_url=os.getenv("OPENAI_API_BASE", ""),
    llm_temperature=os.getenv("LLM_DEFAULT_TEMPERATURE", "")
)
