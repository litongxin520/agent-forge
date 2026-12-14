"""agent-forge：零依赖 AI 智能体框架。

核心组件：
- :class:`ReActAgent` —— Thought/Action/Observation 循环智能体
- :class:`ToolRegistry` —— 工具注册与安全调用
- :class:`ShortTermMemory` / :class:`LongTermMemory` —— 短期记忆与 TF-IDF 长期检索
- :class:`Orchestrator` —— 规划者/执行者/评审者多智能体编排
- :class:`MockLLM` / :class:`OpenAICompatibleClient` —— LLM 抽象层
- :class:`TaskQueue` —— 带重试的优先级任务队列
"""

from .agent import AgentResult, ReActAgent, Step
from .llm import LLMClient, LLMError, Message, MockLLM, OpenAICompatibleClient
from .memory import LongTermMemory, MemoryRecord, ShortTermMemory
from .orchestration import Executor, Orchestrator, Planner, Reviewer
from .tasks import Task, TaskQueue, TaskStatus
from .tools import Tool, ToolRegistry, ToolResult, default_registry

__version__ = "0.1.0"

__all__ = [
    "AgentResult", "Executor", "LLMClient", "LLMError", "LongTermMemory",
    "MemoryRecord", "Message", "MockLLM", "OpenAICompatibleClient",
    "Orchestrator", "Planner", "ReActAgent", "Reviewer", "ShortTermMemory",
    "Step", "Task", "TaskQueue", "TaskStatus", "Tool", "ToolRegistry",
    "ToolResult", "default_registry", "__version__",
]
