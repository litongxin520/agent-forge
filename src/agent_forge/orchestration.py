"""多智能体编排：规划者 / 执行者 / 评审者。

流水线::

    任务 -> Planner 拆解步骤 -> Executor 逐步执行（ReAct + 工具）
         -> Reviewer 评审 -> 不通过则带反馈重做（有限轮次）-> 最终结果

每个角色都是独立对象，可替换实现（例如换成真实 LLM 驱动的规划者），
编排器只负责流程与轮次控制。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .agent import ReActAgent
from .llm import LLMClient
from .logging_utils import get_logger, log_event

logger = get_logger("agent_forge.orchestration")


@dataclass
class ReviewVerdict:
    passed: bool
    feedback: str


@dataclass
class OrchestrationResult:
    task: str
    plan: list[str]
    step_results: list[str]
    verdict: ReviewVerdict
    rounds: int
    final_answer: str


class Planner:
    """规划者：把任务拆解为有序步骤。"""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def plan(self, task: str) -> list[str]:
        prompt = (
            f"请把下面的任务拆解为 2-5 个可执行的步骤，"
            f"每行一个步骤，用编号开头，不要多余解释。\n任务：{task}"
        )
        text = self.llm.complete(prompt)
        steps = []
        for line in text.splitlines():
            cleaned = re.sub(r"^\s*\d+\s*[.、)]\s*", "", line).strip()
            if cleaned:
                steps.append(cleaned)
        return steps or [task]


class Executor:
    """执行者：用 ReAct 智能体逐步执行计划。"""

    def __init__(self, agent: ReActAgent):
        self.agent = agent

    def execute(self, task: str, plan: list[str], feedback: str = "") -> list[str]:
        results = []
        for index, step in enumerate(plan, start=1):
            prompt = f"总任务：{task}\n当前步骤 {index}/{len(plan)}：{step}"
            if feedback:
                prompt += f"\n评审反馈（请针对性改进）：{feedback}"
            result = self.agent.run(prompt)
            results.append(result.answer)
            log_event(logger, "step_done", step=index, finished=result.finished)
        return results


class Reviewer:
    """评审者：检查执行结果是否满足任务要求。"""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def review(self, task: str, step_results: list[str]) -> ReviewVerdict:
        joined = "\n".join(f"- {r}" for r in step_results)
        prompt = (
            f"你是评审者。任务：{task}\n执行结果：\n{joined}\n"
            f"请评审结果是否完整满足任务要求。先写「通过」或「不通过」，"
            f"再用一句话说明理由。"
        )
        text = self.llm.complete(prompt).strip()
        passed = text.startswith("通过") and not text.startswith("不通过")
        return ReviewVerdict(passed=passed, feedback=text)


@dataclass
class Orchestrator:
    """编排器：串联规划、执行、评审，评审不通过则重做。"""

    planner: Planner
    executor: Executor
    reviewer: Reviewer
    max_rounds: int = 2
    history: list[OrchestrationResult] = field(default_factory=list)

    def run(self, task: str) -> OrchestrationResult:
        plan = self.planner.plan(task)
        log_event(logger, "plan_ready", steps=len(plan))
        feedback = ""
        verdict = ReviewVerdict(False, "")
        step_results: list[str] = []
        rounds = 0
        for rounds in range(1, self.max_rounds + 1):
            step_results = self.executor.execute(task, plan, feedback)
            verdict = self.reviewer.review(task, step_results)
            log_event(logger, "review_done", round=rounds, passed=verdict.passed)
            if verdict.passed:
                break
            feedback = verdict.feedback
        final = step_results[-1] if step_results else ""
        result = OrchestrationResult(
            task=task, plan=plan, step_results=step_results,
            verdict=verdict, rounds=rounds, final_answer=final,
        )
        self.history.append(result)
        return result
