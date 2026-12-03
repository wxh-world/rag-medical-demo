"""查询流程节点基类。"""

from abc import ABC, abstractmethod
from typing import TypeVar

from tool.logger import logger

T = TypeVar("T")  # 状态类型


class NodeBase(ABC):
    """查询节点基类：统一日志与异常处理，子类实现 process。"""

    name: str = "base_node"  # 节点名称，子类覆盖

    def __call__(self, state: T) -> T:
        """执行节点，并在开始/结束/异常时记录日志。"""
        try:
            logger.info(f"--- {self.name} 开始 ---")
            result = self.process(state)
            logger.info(f"--- {self.name} 完成 ---")
            return result
        except Exception as e:
            logger.error(f"{self.name} 执行失败: {e}")
            raise

    @abstractmethod
    def process(self, state: T) -> T:
        """节点核心逻辑，返回更新后的状态。"""
        pass
