# agent-forge

[中文](README.md) | [English](README.en.md)

[![CI](https://github.com/litongxin520/agent-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/litongxin520/agent-forge/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![GitHub stars](https://img.shields.io/github/stars/litongxin520/agent-forge?style=social)](https://github.com/litongxin520/agent-forge/stargazers)

![agent-forge offline demo](docs/demo.png)


零依赖 AI 智能体框架：纯 Python 标准库实现，开箱离线可跑，换上真实 LLM 即可投入使用。

## 特性

- **工具注册与调用**：装饰器注册、JSON Schema 描述、安全调用（异常回喂 LLM 自我纠正），内置计算器（AST 白名单求值，绝不 `eval`）、文本统计、词频统计
- **ReAct 循环**：Thought → Action → Observation 协议，解析容错，最大步数保护，完整步骤轨迹
- **记忆模块**：短期滑动窗口记忆 + 长期记忆（纯 Python TF-IDF 向量化与余弦相似度检索，中英文混合分词）
- **多智能体编排**：规划者拆解任务、执行者逐步执行、评审者把关，不通过自动带反馈重做
- **LLM 抽象层**：`MockLLM` 离线确定性运行（脚本模式 + 规则模式）；`OpenAICompatibleClient` 用标准库调用任何 OpenAI 兼容接口
- **任务队列与重试**：优先级队列、指数退避重试、结构化 JSON 日志

## 架构

```mermaid
flowchart TD
    U[用户任务] --> Q[TaskQueue 任务队列<br/>优先级 + 重试]
    Q --> O[Orchestrator 编排器]
    O --> P[Planner 规划者]
    P --> E[Executor 执行者]
    E --> A[ReActAgent<br/>Thought/Action/Observation]
    A --> T[ToolRegistry 工具注册中心]
    A --> M1[ShortTermMemory 短期记忆]
    A --> M2[LongTermMemory 长期记忆<br/>TF-IDF 检索]
    E --> R[Reviewer 评审者]
    R -->|不通过，带反馈重做| E
    R -->|通过| F[最终答案]
    P -.-> L[LLMClient 抽象层]
    A -.-> L
    R -.-> L
    L --> Mock[MockLLM 离线]
    L --> Real[OpenAICompatibleClient]
```

## 安装

要求 Python ≥ 3.10，无第三方依赖。

```bash
git clone <仓库地址>
cd agent-forge
# 方式一：直接用 PYTHONPATH 运行（零安装）
PYTHONPATH=src python3 -m agent_forge.cli demo
# 方式二：安装为包
pip install -e .
agent-forge demo
```

## 运行

```bash
# 离线演示：规划 -> 执行（调计算器）-> 评审 -> 最终答案
PYTHONPATH=src python3 -m agent_forge.cli demo

# 自定义任务（离线 Mock）
PYTHONPATH=src python3 -m agent_forge.cli run "计算 12*9 并给出结论"

# 真实 LLM（任何 OpenAI 兼容接口）
export OPENAI_API_KEY=你的密钥
export OPENAI_BASE_URL=https://api.openai.com/v1   # 可选
export OPENAI_MODEL=gpt-4o-mini                    # 可选
PYTHONPATH=src python3 -m agent_forge.cli run "你的任务" --real
```

演示输出：

```text
任务：计算 (128+256)*3 的结果，并给出结论
计划：
  1. 收集与任务相关的关键信息
  2. 使用工具完成核心计算或处理
  3. 汇总结果并给出结论
执行结果：
  步骤 1: 任务完成。工具返回结果为：1152。结论：以上结果即为本任务的最终答案。
  ...
评审：通过（共 1 轮）
最终答案：任务完成。工具返回结果为：1152。结论：以上结果即为本任务的最终答案。
```

结构化日志以 JSON 行输出到 stderr，便于采集：

```json
{"ts": "2026-12-14T09:10:29", "level": "INFO", "logger": "agent_forge.agent", "message": "tool_call", "tool": "calculator", "ok": true}
```

## 代码示例

```python
from agent_forge import MockLLM, ReActAgent, default_registry

registry = default_registry()

@registry.tool("weather", "查询城市天气（示例）", {"city": "城市名"})
def weather(city: str) -> str:
    return f"{city}：晴，22°C"

agent = ReActAgent(llm=MockLLM(), tools=registry)
result = agent.run("计算 (128+256)*3 并给出结论")
print(result.answer)
for step in result.steps:
    print(step.action, step.action_input, "->", step.observation)
```

## 测试

```bash
python3 -m unittest discover -s tests -v
```

## 扩展指南

- **加工具**：用 `@registry.tool(...)` 装饰任意函数即可，参数说明会生成给 LLM 的工具清单与 JSON Schema
- **换模型**：实现 `LLMClient.chat()` 接口，或直接用 `OpenAICompatibleClient` 指向 DeepSeek / 通义 / 本地 vLLM 等兼容接口
- **换记忆后端**：`LongTermMemory` 接口只有 `add/search/recall_context`，可替换为向量数据库实现
- **自定义角色**：`Planner/Executor/Reviewer` 均为独立类，可单独替换提示词或实现后注入 `Orchestrator`
- **并发执行**：`TaskQueue` 当前为单线程确定性执行；需要并发时可在其上层用线程池分发不同队列

## 项目结构

```text
agent-forge/
├── src/agent_forge/
│   ├── llm.py            # LLM 抽象层：Mock + OpenAI 兼容客户端
│   ├── tools.py          # 工具注册与调用、内置工具
│   ├── memory.py         # 短期记忆 + TF-IDF 长期记忆
│   ├── agent.py          # ReAct 智能体
│   ├── orchestration.py  # 规划者/执行者/评审者编排
│   ├── tasks.py          # 任务队列与重试
│   ├── logging_utils.py  # 结构化 JSON 日志
│   └── cli.py            # 命令行入口
├── tests/                # unittest 测试
├── examples/             # 使用示例
└── .github/workflows/    # GitHub Actions CI
```

## 许可证

MIT，见 [LICENSE](LICENSE)。
