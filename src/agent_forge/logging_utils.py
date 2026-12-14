"""结构化日志：每条日志是一行 JSON，便于采集与检索。"""

from __future__ import annotations

import json
import logging
import sys
import time


class JsonFormatter(logging.Formatter):
    """把日志记录格式化为单行 JSON，附带结构化字段。"""

    def format(self, record: logging.LogRecord) -> str:
        payload = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created)),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra = getattr(record, "extra_fields", None)
        if isinstance(extra, dict):
            payload.update(extra)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def get_logger(name: str = "agent_forge", level: int = logging.INFO) -> logging.Logger:
    """获取带 JSON 格式化的 logger（重复调用不会重复加 handler）。"""
    logger = logging.getLogger(name)
    if not any(isinstance(h.formatter, JsonFormatter) for h in logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    return logger


def log_event(logger: logging.Logger, message: str, level: int = logging.INFO, **fields) -> None:
    """记录一条带结构化字段的事件，如 ``log_event(log, "tool_call", tool="calculator")``。"""
    logger.log(level, message, extra={"extra_fields": fields})
