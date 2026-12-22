from __future__ import annotations

from .base import BaseTask
from .intent import IntentTask
from .refund import RefundTask

_TASKS: dict[str, type[BaseTask]] = {
    "refund": RefundTask,
    "intent": IntentTask,
}


def get_task(name: str) -> BaseTask:
    if name not in _TASKS:
        raise KeyError(f"unknown task {name!r}; available: {sorted(_TASKS)}")
    return _TASKS[name]()


__all__ = ["BaseTask", "IntentTask", "RefundTask", "get_task"]
