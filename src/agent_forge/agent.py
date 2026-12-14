"""ReAct 智能体：Thought -> Action -> Observation 循环。

协议（纯文本，兼容任何 LLM）::

    Thought: 我先算一下
    Action: calculator
    Action Input: (3+4)*5

    （系统回喂）Observation: 35

    Thought: 算完了
    Final Answer: 结果是 35

解析容错：大小写不敏感、允许中英文冒号、Final Answer 优先判定。
超过 ``max_steps`` 仍未给出最终答案时，返回已收集的观察并标注未完成，
绝不无限循环。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .llm import LLMClient, Message
from .logging_utils import get_logger, log_event
from .memory import LongTermMemory, ShortTermMemory
from .tools import ToolRegistry, default_registry

logger = get_logger("agent_forge.agent")

SYSTEM_PROMPT = """你是一个会使用工具的智能体。请严格按以下格式思考与行动：

Thought: 你的思考
Action: 工具名
Action Input: 传给工具的参数

系统会返回 Observation: 工具执行结果。
拿到足够信息后，用以下格式给出最终答案：

Thought: 你的思考
Final Answer: 最终答案

可用工具：
{tools}
"""

_ACTION_RE = re.compile(r"Action\s*[:：]\s*([A-Za-z0-9_\-]+)", re.IGNORECASE)
_INPUT_RE = re.compile(r"Action Input\s*[:：]\s*(.+)", re.IGNORECASE | re.DOTALL)
_FINAL_RE = re.compile(r"Final Answer\s*[:：]\s*(.+)", re.IGNORECASE | re.DOTALL)


@dataclass
class Step:
    """ReAct 循环中的一步记录。"""

    thought: str
    action: str | None = None
    action_input: str = ""
    observation: str = ""


@dataclass
class AgentResult:
    """智能体一次运行的结果。"""

    answer: str
    steps: list[Step] = field(default_factory=list)
    finished: bool = True


def parse_response(text: str) -> tuple[str, str | None, str, str | None]:
    """解析 LLM 回复，返回 (thought, action, action_input, final_answer)。"""
    final = _FINAL_RE.search(text)
    if final:
        thought = text[: final.start()].strip()
        return thought, None, "", final.group(1).strip()
    action_match = _ACTION_RE.search(text)
    if not action_match:
        # 没有动作也没有最终答案：把整段当作最终答案，避免卡死
        return "", None, "", text.strip()
    input_match = _INPUT_RE.search(text)
    action_input = ""
    if input_match:
        action_input = input_match.group(1).strip().splitlines()[0].strip()
    thought = text[: action_match.start()].strip()
    return thought, action_match.group(1), action_input, None


class ReActAgent:
    """带工具与记忆的 ReAct 智能体。"""

    def __init__(
        self,
        llm: LLMClient,
        tools: ToolRegistry | None = None,
        max_steps: int = 8,
        short_term: ShortTermMemory | None = None,
        long_term: LongTermMemory | None = None,
    ):
        self.llm = llm
        self.tools = tools or default_registry()
        self.max_steps = max_steps
        self.short_term = short_term or ShortTermMemory()
        self.long_term = long_term

    def run(self, task: str) -> AgentResult:
        """执行一个任务，返回最终答案与完整步骤轨迹。"""
        system = SYSTEM_PROMPT.format(tools=self.tools.describe())
        context = ""
        if self.long_term is not None:
            context = self.long_term.recall_context(task)
        user_prompt = f"{context}\n\n任务：{task}" if context else f"任务：{task}"

        messages = [Message("system", system), Message("user", user_prompt)]
        steps: list[Step] = []
        log_event(logger, "agent_start", task=task[:120])

        for _ in range(self.max_steps):
            reply = self.llm.chat(messages).content
            thought, action, action_input, final = parse_response(reply)
            if final is not None:
                steps.append(Step(thought=thought))
                self._remember(task, final)
                log_event(logger, "agent_finish", steps=len(steps))
                return AgentResult(answer=final, steps=steps, finished=True)

            result = self.tools.call(action or "", action_input)
            steps.append(Step(thought, action, action_input, result.output))
            log_event(logger, "tool_call", tool=action, ok=result.ok)
            messages.append(Message("assistant", reply))
            messages.append(Message("user", f"Observation: {result.output}"))

        observations = "; ".join(s.observation for s in steps if s.observation)
        answer = f"（达到最大步数 {self.max_steps}，任务未完全完成）已收集信息：{observations}"
        log_event(logger, "agent_max_steps", steps=len(steps))
        return AgentResult(answer=answer, steps=steps, finished=False)

    def _remember(self, task: str, answer: str) -> None:
        self.short_term.add("user", task)
        self.short_term.add("assistant", answer)
        if self.long_term is not None:
            self.long_term.add(f"任务：{task}；结论：{answer}")
