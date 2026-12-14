"""命令行入口：离线跑通一个完整的多智能体任务。

用法::

    python -m agent_forge.cli demo
    python -m agent_forge.cli run "计算 (128+256)*3 并说明结果"
    python -m agent_forge.cli run "你的任务" --real   # 用真实 LLM（需 OPENAI_API_KEY）
"""

from __future__ import annotations

import argparse
import os
import sys

from .agent import ReActAgent
from .llm import MockLLM, OpenAICompatibleClient
from .memory import LongTermMemory
from .orchestration import Executor, Orchestrator, Planner, Reviewer
from .tasks import TaskQueue
from .tools import default_registry

DEMO_TASK = "计算 (128+256)*3 的结果，并给出结论"


def build_orchestrator(real: bool = False) -> Orchestrator:
    """组装编排器：默认 Mock LLM 离线运行，``real=True`` 用真实接口。"""
    if real:
        llm = OpenAICompatibleClient(
            base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
        )
    else:
        llm = MockLLM()
    memory = LongTermMemory()
    memory.add("agent-forge 是一个零依赖的 AI 智能体框架，包含 ReAct、记忆与多智能体编排。")
    memory.add("计算任务应优先使用 calculator 工具，避免心算出错。")
    agent = ReActAgent(llm=llm, tools=default_registry(), long_term=memory)
    return Orchestrator(planner=Planner(llm), executor=Executor(agent), reviewer=Reviewer(llm))


def run_task(task: str, real: bool = False) -> int:
    orchestrator = build_orchestrator(real=real)
    queue = TaskQueue(sleep=lambda _: None)
    queue.add("orchestrated-task", lambda: orchestrator.run(task), priority=1)
    done = queue.run_all()
    task_record = done[0]
    if task_record.status.value != "succeeded":
        print(f"任务失败：{task_record.error}", file=sys.stderr)
        return 1
    result = task_record.result
    print(f"任务：{result.task}")
    print("计划：")
    for i, step in enumerate(result.plan, start=1):
        print(f"  {i}. {step}")
    print("执行结果：")
    for i, output in enumerate(result.step_results, start=1):
        print(f"  步骤 {i}: {output}")
    print(f"评审：{'通过' if result.verdict.passed else '未通过'}（共 {result.rounds} 轮）")
    print(f"最终答案：{result.final_answer}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agent-forge", description="零依赖 AI 智能体框架")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="离线运行演示任务（Mock LLM）")
    run_parser = sub.add_parser("run", help="运行自定义任务")
    run_parser.add_argument("task", help="任务描述")
    run_parser.add_argument("--real", action="store_true",
                            help="使用真实 LLM（需设置 OPENAI_API_KEY）")
    args = parser.parse_args(argv)
    if args.command == "demo":
        return run_task(DEMO_TASK, real=False)
    return run_task(args.task, real=args.real)


if __name__ == "__main__":
    raise SystemExit(main())
