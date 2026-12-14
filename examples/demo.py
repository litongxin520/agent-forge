"""agent-forge 使用示例：自定义工具 + 记忆 + ReAct，离线运行。

运行：PYTHONPATH=src python3 examples/demo.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_forge import LongTermMemory, MockLLM, ReActAgent, default_registry  # noqa: E402


def main() -> None:
    registry = default_registry()

    @registry.tool("weather", "查询城市天气（示例数据）", {"city": "城市名"})
    def weather(city: str) -> str:
        return f"{city}：晴，22°C"

    memory = LongTermMemory()
    memory.add("计算任务应优先使用 calculator 工具，避免心算出错。")
    print("记忆检索：", memory.recall_context("计算时用什么工具"))

    agent = ReActAgent(llm=MockLLM(), tools=registry, long_term=memory)
    result = agent.run("计算 (128+256)*3 并给出结论")
    print("最终答案：", result.answer)
    for step in result.steps:
        if step.action:
            print(f"  {step.action}({step.action_input}) -> {step.observation}")


if __name__ == "__main__":
    main()
