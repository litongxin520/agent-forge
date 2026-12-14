"""任务队列与重试。

- :class:`TaskQueue`：优先级队列（数字越小越优先），同优先级先来先服务；
- 每个任务可配置最大重试次数与指数退避，失败自动重试；
- ``sleep`` 可注入，测试时传 ``lambda _: None`` 即可瞬间跑完。
"""

from __future__ import annotations

import heapq
import itertools
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from .logging_utils import get_logger, log_event

logger = get_logger("agent_forge.tasks")


class TaskStatus(Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"


@dataclass
class Task:
    """一个待执行任务。"""

    name: str
    func: Callable[[], Any]
    priority: int = 5
    max_retries: int = 2
    status: TaskStatus = TaskStatus.PENDING
    attempts: int = 0
    result: Any = None
    error: str | None = None


@dataclass(order=True)
class _QueueItem:
    priority: int
    seq: int
    task: Task = field(compare=False)


class TaskQueue:
    """带重试的优先级任务队列（单线程顺序执行，确定性强、易调试）。"""

    def __init__(self, backoff_base: float = 0.5, sleep: Callable[[float], None] = time.sleep):
        self._heap: list[_QueueItem] = []
        self._counter = itertools.count()
        self.backoff_base = backoff_base
        self._sleep = sleep
        self.history: list[Task] = []

    def submit(self, task: Task) -> Task:
        heapq.heappush(self._heap, _QueueItem(task.priority, next(self._counter), task))
        return task

    def add(self, name: str, func: Callable[[], Any], priority: int = 5, max_retries: int = 2) -> Task:
        return self.submit(Task(name=name, func=func, priority=priority, max_retries=max_retries))

    def __len__(self) -> int:
        return len(self._heap)

    def run_next(self) -> Task | None:
        """执行队列中优先级最高的一个任务（含重试）。"""
        if not self._heap:
            return None
        task = heapq.heappop(self._heap).task
        task.status = TaskStatus.RUNNING
        while True:
            task.attempts += 1
            try:
                task.result = task.func()
                task.status = TaskStatus.SUCCEEDED
                task.error = None
                log_event(logger, "task_succeeded", task=task.name, attempts=task.attempts)
                break
            except Exception as exc:
                task.error = f"{type(exc).__name__}: {exc}"
                if task.attempts > task.max_retries:
                    task.status = TaskStatus.FAILED
                    log_event(logger, "task_failed", task=task.name,
                              attempts=task.attempts, error=task.error)
                    break
                delay = self.backoff_base * (2 ** (task.attempts - 1))
                log_event(logger, "task_retry", task=task.name,
                          attempt=task.attempts, delay=delay, error=task.error)
                self._sleep(delay)
        self.history.append(task)
        return task

    def run_all(self) -> list[Task]:
        """依次执行全部任务，返回按执行顺序排列的任务列表。"""
        done = []
        while self._heap:
            task = self.run_next()
            if task is not None:
                done.append(task)
        return done
