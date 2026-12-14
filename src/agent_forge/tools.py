"""工具注册与调用。

工具就是带名字、描述和参数说明的普通 Python 函数。注册中心负责：
- 注册/注销/查询工具；
- 生成给 LLM 看的工具清单（文本或 JSON Schema 风格）；
- 安全调用：未知工具、参数错误、工具内部异常都转成结构化结果，
  而不是让整个智能体崩溃——异常信息会作为 Observation 回喂给 LLM，
  让它有机会自我纠正。
"""

from __future__ import annotations

import ast
import json
import operator
import re
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class Tool:
    """一个可被智能体调用的工具。"""

    name: str
    description: str
    func: Callable[..., Any]
    parameters: dict = field(default_factory=dict)  # 参数名 -> 说明

    def schema(self) -> dict:
        """JSON Schema 风格的工具描述，可直接喂给支持 function calling 的模型。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        name: {"type": "string", "description": desc}
                        for name, desc in self.parameters.items()
                    },
                },
            },
        }


@dataclass
class ToolResult:
    """工具调用结果。``ok=False`` 时 ``output`` 是错误说明。"""

    ok: bool
    output: str


class ToolRegistry:
    """工具注册中心。"""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        if tool.name in self._tools:
            raise ValueError(f"工具已注册: {tool.name}")
        self._tools[tool.name] = tool
        return tool

    def tool(self, name: str, description: str, parameters: dict | None = None):
        """装饰器写法::

            @registry.tool("echo", "原样返回输入", {"text": "要返回的文本"})
            def echo(text: str) -> str: ...
        """

        def decorator(func: Callable) -> Callable:
            self.register(Tool(name, description, func, parameters or {}))
            return func

        return decorator

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def names(self) -> list[str]:
        return sorted(self._tools)

    def describe(self) -> str:
        """生成给 LLM 阅读的工具清单文本。"""
        lines = []
        for name in self.names():
            tool = self._tools[name]
            params = ", ".join(f"{k}: {v}" for k, v in tool.parameters.items())
            lines.append(f"- {tool.name}({params}): {tool.description}")
        return "\n".join(lines) if lines else "（无可用工具）"

    def schemas(self) -> list[dict]:
        return [self._tools[name].schema() for name in self.names()]

    def call(self, name: str, argument: str = "") -> ToolResult:
        """调用工具。``argument`` 是 LLM 给出的原始字符串：

        - 若工具只有一个参数，直接把字符串传进去；
        - 若是 JSON 对象字符串，按键展开为关键字参数；
        - 否则把整个字符串作为第一个参数。
        """
        tool = self._tools.get(name)
        if tool is None:
            return ToolResult(False, f"未知工具: {name}。可用工具: {', '.join(self.names())}")
        try:
            kwargs = self._parse_argument(tool, argument)
            result = tool.func(**kwargs)
        except Exception as exc:  # 工具异常回喂给 LLM 自我纠正
            return ToolResult(False, f"工具 {name} 执行失败: {type(exc).__name__}: {exc}")
        if isinstance(result, str):
            return ToolResult(True, result)
        return ToolResult(True, json.dumps(result, ensure_ascii=False, default=str))

    @staticmethod
    def _parse_argument(tool: Tool, argument: str) -> dict:
        argument = (argument or "").strip()
        if argument.startswith("{"):
            try:
                data = json.loads(argument)
                if isinstance(data, dict):
                    return data
            except json.JSONDecodeError:
                pass
        if len(tool.parameters) == 1:
            return {next(iter(tool.parameters)): argument}
        if not tool.parameters:
            return {}
        return {next(iter(tool.parameters)): argument}


# ---------------------------------------------------------------------------
# 内置工具
# ---------------------------------------------------------------------------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    """用 AST 白名单求值算术表达式，绝不使用 eval。"""
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError(f"不支持的表达式成分: {ast.dump(node)}")


def calculator(expression: str) -> str:
    """安全计算算术表达式，如 ``(3+4)*5``。"""
    tree = ast.parse(expression, mode="eval")
    value = _safe_eval(tree)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value)


def text_stats(text: str) -> dict:
    """统计文本的字符数、词数与行数（中英文混合友好）。"""
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    words = len(re.findall(r"[A-Za-z0-9]+", text))
    return {"chars": len(text), "cjk_chars": cjk, "words": words, "lines": text.count("\n") + 1}


def word_frequency(text: str) -> dict:
    """统计英文单词与中文单字出现频次，返回前 10。"""
    tokens = re.findall(r"[A-Za-z]+|[\u4e00-\u9fff]", text.lower())
    freq: dict[str, int] = {}
    for tok in tokens:
        freq[tok] = freq.get(tok, 0) + 1
    return dict(sorted(freq.items(), key=lambda kv: -kv[1])[:10])


def default_registry() -> ToolRegistry:
    """带内置工具的注册中心，开箱即用。"""
    registry = ToolRegistry()
    registry.register(Tool("calculator", "计算算术表达式", calculator, {"expression": "如 (3+4)*5"}))
    registry.register(Tool("text_stats", "统计文本字符/词/行数", text_stats, {"text": "待统计文本"}))
    registry.register(Tool("word_frequency", "统计词频前十", word_frequency, {"text": "待统计文本"}))
    return registry
