from __future__ import annotations

from .base import BaseTask
from .dialogue import DialogueTask
from .intent import IntentTask
from .toolflow import ToolflowTask
from .refund import RefundTask

_TASKS: dict[str, type[BaseTask]] = {
    "refund": RefundTask,
    "intent": IntentTask,
    "dialogue": DialogueTask,
    "toolflow": ToolflowTask,
}


def get_task(name: str) -> BaseTask:
    if name not in _TASKS:
        raise KeyError(f"unknown task {name!r}; available: {sorted(_TASKS)}")
    return _TASKS[name]()


__all__ = ["BaseTask", "DialogueTask", "IntentTask", "RefundTask", "ToolflowTask", "get_task"]
