# agent-forge

[中文](README.md) | [English](README.en.md)

[![CI](https://github.com/litongxin520/agent-forge/actions/workflows/ci.yml/badge.svg)](https://github.com/litongxin520/agent-forge/actions/workflows/ci.yml) [![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE) [![GitHub stars](https://img.shields.io/github/stars/litongxin520/agent-forge?style=social)](https://github.com/litongxin520/agent-forge/stargazers)

![agent-forge offline demo](docs/demo.png)

A zero-dependency AI agent framework in pure Python stdlib. Runs offline out of the box with a deterministic mock LLM; plug in any OpenAI-compatible API to go live.

## Features

- **Tool registry & calling**: decorator registration, JSON-Schema descriptions, safe invocation (errors fed back to the LLM for self-correction); built-in calculator (AST whitelist, never `eval`), text stats, word frequency
- **ReAct loop**: Thought → Action → Observation protocol, tolerant parsing, max-step guard, full step trace
- **Memory**: short-term sliding window + long-term memory (pure-Python TF-IDF vectors & cosine retrieval, mixed Chinese/English tokenization)
- **Multi-agent orchestration**: Planner decomposes, Executor runs ReAct per step, Reviewer gates quality and sends work back with feedback
- **LLM abstraction**: `MockLLM` for deterministic offline runs (scripted + rule modes); `OpenAICompatibleClient` via stdlib `urllib`
- **Task queue & retries**: priority queue, exponential backoff, structured JSON logging

## Quick Start

```bash
git clone https://github.com/litongxin520/agent-forge.git
cd agent-forge
PYTHONPATH=src python3 -m agent_forge.cli demo
PYTHONPATH=src python3 -m agent_forge.cli run "compute 12*9 and conclude"
python3 -m unittest discover -s tests -v
# real LLM: export OPENAI_API_KEY=... and add --real
```

## Architecture

```mermaid
flowchart TD
    U[User task] --> Q[TaskQueue: priority + retry]
    Q --> O[Orchestrator]
    O --> P[Planner]
    O --> E[Executor: ReAct loop]
    O --> R[Reviewer]
    E --> T[Tool registry]
    E --> M[Memory: short + long term]
    P & E & R --> L[LLM layer: Mock / OpenAI-compatible]
```

## Examples

```bash
$ python -m agent_forge.cli demo
Task: compute (128+256)*3 and conclude
[Planner]  3 steps: gather -> compute -> summarize
[Executor] calculator("(128+256)*3") -> 1152
[Reviewer] passed (1 round)
Final answer: 1152
```

More in [`examples/demo.py`](examples/demo.py).

## Contributing

Issues and PRs are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
