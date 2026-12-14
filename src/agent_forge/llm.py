"""LLM 接口抽象层。

设计目标：
- 业务代码只依赖 :class:`LLMClient` 抽象，不绑定任何厂商 SDK；
- :class:`MockLLM` 保证离线、零密钥、确定性地跑通全流程（测试与演示）；
- :class:`OpenAICompatibleClient` 用标准库 ``urllib`` 调用任何
  OpenAI 兼容的 ``/chat/completions`` 接口（OpenAI、DeepSeek、通义、
  本地 vLLM / Ollama 兼容层等），无需安装第三方包。
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Message:
    """一条对话消息。"""

    role: str  # system / user / assistant / tool
    content: str


@dataclass
class LLMResponse:
    """LLM 的一次回复。"""

    content: str
    model: str = "mock"
    usage: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    """LLM 调用失败。"""


class LLMClient(ABC):
    """所有 LLM 客户端的统一接口。"""

    @abstractmethod
    def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        """发送对话并返回回复。"""

    def complete(self, prompt: str, system: str | None = None, **kwargs) -> str:
        """便捷方法：单轮补全，直接返回文本。"""
        messages: list[Message] = []
        if system:
            messages.append(Message("system", system))
        messages.append(Message("user", prompt))
        return self.chat(messages, **kwargs).content


class MockLLM(LLMClient):
    """离线 Mock LLM，两种工作模式：

    1. 脚本模式：传入 ``responses`` 列表，按顺序逐条返回，适合单元测试
       精确控制 ReAct 每一步的输出；
    2. 规则模式：不传脚本时，用简单规则根据提示词生成回复，能驱动
       演示任务（规划 -> 调工具 -> 汇总）完整跑通。
    """

    def __init__(self, responses: list[str] | None = None, model: str = "mock-1"):
        self._responses = list(responses) if responses else None
        self.model = model
        self.calls: list[list[Message]] = []

    def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        self.calls.append(list(messages))
        if self._responses is not None:
            if not self._responses:
                raise LLMError("MockLLM 脚本回复已用完")
            return LLMResponse(self._responses.pop(0), model=self.model)
        return LLMResponse(self._rule_based(messages), model=self.model)

    # -- 规则模式 ---------------------------------------------------------
    def _rule_based(self, messages: list[Message]) -> str:
        text = "\n".join(m.content for m in messages)
        last = messages[-1].content if messages else ""

        # 规划者：要求输出编号步骤
        if "拆解为" in text and "步骤" in text and "Observation" not in last:
            return (
                "1. 收集与任务相关的关键信息\n"
                "2. 使用工具完成核心计算或处理\n"
                "3. 汇总结果并给出结论"
            )
        # 评审者：要求给出通过/不通过
        if "评审" in text and ("通过" in text):
            if "结论" in text or "结果" in text:
                return "通过：结果完整，逻辑清晰，满足任务要求。"
            return "不通过：缺少明确结论，请补充。"

        # ReAct 循环：根据已观察到的 Observation 决定下一步
        # 只看 user 消息里真正的 Observation，避开系统提示词中的格式示例
        observations = [
            m.content[len("Observation:"):].strip()
            for m in messages
            if m.role == "user" and m.content.startswith("Observation:")
        ]
        if not observations:
            # 只从用户任务里提取表达式，避开系统提示词中的示例
            user_text = "\n".join(m.content for m in messages if m.role == "user")
            expr = self._extract_expression(user_text)
            if expr:
                return (
                    f"Thought: 先用计算器算出表达式的值。\n"
                    f"Action: calculator\n"
                    f"Action Input: {expr}"
                )
            return (
                "Thought: 先统计一下任务文本的基本信息。\n"
                "Action: text_stats\n"
                f"Action Input: {last[:80]}"
            )
        return (
            "Thought: 已拿到工具结果，可以汇总了。\n"
            f"Final Answer: 任务完成。工具返回结果为：{observations[-1].strip()}。"
            "结论：以上结果即为本任务的最终答案。"
        )

    @staticmethod
    def _extract_expression(text: str) -> str | None:
        m = re.search(
            r"(\([\d\s.+\-*/x×]+\)\s*[-+*/x×]\s*\d+(?:\.\d+)?"
            r"|\d+(?:\.\d+)?\s*[-+*/x×]\s*\d+(?:\.\d+)?(?:\s*[-+*/x×]\s*\d+(?:\.\d+)?)*)",
            text,
        )
        if not m:
            return None
        return m.group(1).replace("x", "*").replace("×", "*").replace(" ", "")


class OpenAICompatibleClient(LLMClient):
    """OpenAI 兼容接口客户端（标准库实现，零依赖）。

    用法::

        client = OpenAICompatibleClient(
            base_url="https://api.openai.com/v1",
            api_key=os.environ["OPENAI_API_KEY"],
            model="gpt-4o-mini",
        )

    密钥默认从环境变量 ``OPENAI_API_KEY`` 读取，绝不硬编码。
    """

    def __init__(
        self,
        base_url: str = "https://api.openai.com/v1",
        api_key: str | None = None,
        model: str = "gpt-4o-mini",
        timeout: float = 60.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.model = model
        self.timeout = timeout

    def chat(self, messages: list[Message], **kwargs) -> LLMResponse:
        if not self.api_key:
            raise LLMError("缺少 API 密钥：请设置环境变量 OPENAI_API_KEY 或传入 api_key")
        payload = {
            "model": kwargs.get("model", self.model),
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": kwargs.get("temperature", 0.2),
        }
        request = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:  # 网络/HTTP 错误统一包装
            raise LLMError(f"LLM 接口调用失败: {exc}") from exc
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"LLM 接口返回格式异常: {data!r:.200}") from exc
        return LLMResponse(content=content, model=payload["model"], usage=data.get("usage", {}))
