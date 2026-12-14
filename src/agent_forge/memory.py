"""记忆模块：短期记忆 + 长期向量检索（纯 Python TF-IDF）。

- :class:`ShortTermMemory`：滑动窗口保存最近 N 条对话，超出自动淘汰；
- :class:`LongTermMemory`：把文本存成文档，用纯 Python 实现的 TF-IDF
  向量化 + 余弦相似度做语义检索，不依赖 numpy / 向量数据库。
  分词对中英文友好：英文按单词，中文按单字 + 双字组合（bigram）。
"""

from __future__ import annotations

import math
import re
from collections import Counter, deque
from dataclasses import dataclass, field

from .llm import Message


def tokenize(text: str) -> list[str]:
    """中英文混合分词：英文单词小写化，中文取单字与相邻双字。"""
    text = text.lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.extend(cjk)
    tokens.extend(a + b for a, b in zip(cjk, cjk[1:]))
    return tokens


class ShortTermMemory:
    """短期记忆：只保留最近 ``capacity`` 条消息。"""

    def __init__(self, capacity: int = 20):
        if capacity <= 0:
            raise ValueError("capacity 必须为正整数")
        self.capacity = capacity
        self._messages: deque[Message] = deque(maxlen=capacity)

    def add(self, role: str, content: str) -> None:
        self._messages.append(Message(role, content))

    def messages(self) -> list[Message]:
        return list(self._messages)

    def clear(self) -> None:
        self._messages.clear()

    def __len__(self) -> int:
        return len(self._messages)


@dataclass
class MemoryRecord:
    """长期记忆中的一条记录。"""

    text: str
    metadata: dict = field(default_factory=dict)
    score: float = 0.0  # 检索时填充的相似度


class LongTermMemory:
    """长期记忆：TF-IDF 向量检索。

    文档写入时只存原文与词频；检索时现场计算 IDF 与余弦相似度。
    数据量在万级以内时性能足够，且实现完全透明、可调试。
    """

    def __init__(self) -> None:
        self._records: list[MemoryRecord] = []
        self._term_freqs: list[Counter] = []

    def add(self, text: str, metadata: dict | None = None) -> int:
        """写入一条记忆，返回其下标。"""
        self._records.append(MemoryRecord(text, metadata or {}))
        self._term_freqs.append(Counter(tokenize(text)))
        return len(self._records) - 1

    def __len__(self) -> int:
        return len(self._records)

    def _idf(self) -> dict[str, float]:
        n = len(self._records)
        doc_freq: Counter = Counter()
        for tf in self._term_freqs:
            doc_freq.update(tf.keys())
        # 平滑 IDF，避免除零，未见词也有合理权重
        return {term: math.log((1 + n) / (1 + df)) + 1.0 for term, df in doc_freq.items()}

    @staticmethod
    def _vector(tf: Counter, idf: dict[str, float]) -> dict[str, float]:
        total = sum(tf.values()) or 1
        return {term: (count / total) * idf.get(term, 1.0) for term, count in tf.items()}

    @staticmethod
    def _cosine(a: dict[str, float], b: dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(value * b.get(term, 0.0) for term, value in a.items())
        norm_a = math.sqrt(sum(v * v for v in a.values()))
        norm_b = math.sqrt(sum(v * v for v in b.values()))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 3) -> list[MemoryRecord]:
        """按语义相似度检索最相关的 ``top_k`` 条记忆。"""
        if not self._records:
            return []
        idf = self._idf()
        query_vec = self._vector(Counter(tokenize(query)), idf)
        scored = []
        for record, tf in zip(self._records, self._term_freqs):
            score = self._cosine(query_vec, self._vector(tf, idf))
            scored.append(MemoryRecord(record.text, dict(record.metadata), score))
        scored.sort(key=lambda r: -r.score)
        return [r for r in scored[:top_k] if r.score > 0]

    def recall_context(self, query: str, top_k: int = 3) -> str:
        """把检索结果拼成可直接塞进提示词的上下文文本。"""
        hits = self.search(query, top_k=top_k)
        if not hits:
            return ""
        lines = [f"- {hit.text}" for hit in hits]
        return "相关记忆：\n" + "\n".join(lines)
