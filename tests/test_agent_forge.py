import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from agent_forge import (  # noqa: E402
    Executor, LongTermMemory, MockLLM, Orchestrator, Planner, ReActAgent,
    Reviewer, ShortTermMemory, TaskQueue, TaskStatus, default_registry,
)
from agent_forge.agent import parse_response  # noqa: E402
from agent_forge.tools import ToolRegistry, calculator  # noqa: E402


class TestTools(unittest.TestCase):
    def test_calculator(self):
        self.assertEqual(calculator("(3+4)*5"), "35")
        self.assertEqual(calculator("10/4"), "2.5")
        with self.assertRaises(Exception):
            calculator("__import__('os').system('echo hi')")

    def test_registry_call_and_unknown(self):
        registry = default_registry()
        result = registry.call("calculator", "2+3")
        self.assertTrue(result.ok)
        self.assertEqual(result.output, "5")
        bad = registry.call("no_such_tool", "x")
        self.assertFalse(bad.ok)
        self.assertIn("未知工具", bad.output)

    def test_registry_decorator_and_json_args(self):
        registry = ToolRegistry()

        @registry.tool("greet", "打招呼", {"name": "名字"})
        def greet(name: str) -> str:
            return f"你好，{name}"

        self.assertEqual(registry.call("greet", '{"name": "小李子"}').output, "你好，小李子")
        self.assertIn("greet", registry.describe())
        self.assertEqual(registry.schemas()[0]["function"]["name"], "greet")


class TestMemory(unittest.TestCase):
    def test_short_term_eviction(self):
        memory = ShortTermMemory(capacity=2)
        for i in range(3):
            memory.add("user", f"m{i}")
        self.assertEqual([m.content for m in memory.messages()], ["m1", "m2"])

    def test_long_term_tfidf_search(self):
        memory = LongTermMemory()
        memory.add("Python 是一种编程语言，适合写智能体框架")
        memory.add("今天天气晴朗，适合去公园散步")
        memory.add("量化回测需要防未来函数和样本外验证")
        hits = memory.search("智能体框架用什么语言", top_k=1)
        self.assertEqual(len(hits), 1)
        self.assertIn("Python", hits[0].text)
        self.assertGreater(hits[0].score, 0)
        self.assertEqual(memory.search("不存在的词xyz", top_k=3), [])


class TestReActAgent(unittest.TestCase):
    def test_parse_response(self):
        thought, action, arg, final = parse_response(
            "Thought: 先算\nAction: calculator\nAction Input: 2+3")
        self.assertEqual((action, arg, final), ("calculator", "2+3", None))
        _, action, _, final = parse_response("Thought: 完成\nFinal Answer: 5")
        self.assertIsNone(action)
        self.assertEqual(final, "5")

    def test_scripted_run(self):
        llm = MockLLM(responses=[
            "Thought: 计算\nAction: calculator\nAction Input: (128+256)*3",
            "Thought: 完成\nFinal Answer: 结果是 1152",
        ])
        agent = ReActAgent(llm=llm)
        result = agent.run("计算 (128+256)*3")
        self.assertTrue(result.finished)
        self.assertEqual(result.answer, "结果是 1152")
        self.assertEqual(result.steps[0].observation, "1152")

    def test_max_steps_guard(self):
        llm = MockLLM(responses=["Action: calculator\nAction Input: 1+1"] * 5)
        agent = ReActAgent(llm=llm, max_steps=3)
        result = agent.run("一直算")
        self.assertFalse(result.finished)
        self.assertEqual(len(result.steps), 3)

    def test_rule_based_mock_offline(self):
        agent = ReActAgent(llm=MockLLM(), long_term=LongTermMemory())
        result = agent.run("计算 12*9 并给出结论")
        self.assertTrue(result.finished)
        self.assertIn("108", result.answer)


class TestOrchestration(unittest.TestCase):
    def test_full_pipeline_offline(self):
        llm = MockLLM()
        orchestrator = Orchestrator(
            planner=Planner(llm),
            executor=Executor(ReActAgent(llm=llm)),
            reviewer=Reviewer(llm),
        )
        result = orchestrator.run("计算 (128+256)*3 的结果，并给出结论")
        self.assertGreaterEqual(len(result.plan), 2)
        self.assertTrue(result.verdict.passed)
        self.assertIn("1152", result.final_answer)


class TestTaskQueue(unittest.TestCase):
    def test_priority_and_retry(self):
        queue = TaskQueue(sleep=lambda _: None)
        order = []
        queue.add("low", lambda: order.append("low"), priority=9)
        queue.add("high", lambda: order.append("high"), priority=1)
        attempts = {"n": 0}

        def flaky():
            attempts["n"] += 1
            if attempts["n"] < 3:
                raise RuntimeError("临时失败")
            return "ok"

        queue.add("flaky", flaky, priority=5, max_retries=2)
        done = queue.run_all()
        self.assertEqual(order, ["high", "low"])
        flaky_task = [t for t in done if t.name == "flaky"][0]
        self.assertEqual(flaky_task.status, TaskStatus.SUCCEEDED)
        self.assertEqual(flaky_task.attempts, 3)

    def test_permanent_failure(self):
        queue = TaskQueue(sleep=lambda _: None)
        queue.add("bad", lambda: 1 / 0, max_retries=1)
        done = queue.run_all()
        self.assertEqual(done[0].status, TaskStatus.FAILED)
        self.assertEqual(done[0].attempts, 2)
        self.assertIn("ZeroDivisionError", done[0].error)


if __name__ == "__main__":
    unittest.main()
