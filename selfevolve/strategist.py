from __future__ import annotations

import json

from .llm import Backend, LLMError, extract_json
from .promptdoc import BLOCK_ORDER

STRATEGIST_SYSTEM = """你是自进化 agent 的进化策略规划器。根据当前运行状态，决定下一轮如何进化系统提示词与工具描述。
可选动作：
- parent_id：选择父节点（必须是已接受的版本 id）
- mode：full（完整重写提示词并可选更新工具描述）、tools（只改工具描述）、compress（压缩提示词）、或单个提示词块 role/rules/examples/format/safety（只改该块）
- focus：可选，本轮重点修复的错误类型
- stop：如果 val 已饱和、连续无提升或继续进化收益不大，可提前停止
只输出 JSON：{"parent_id": 0, "mode": "full", "focus": null, "stop": false, "reason": "..."}"""


def choose_strategy(task, backend: Backend, state: dict) -> dict | None:
    """Ask the LLM to pick parent / edit mode / focus / stop; return None to fall back."""
    messages = [
        {"role": "system", "content": STRATEGIST_SYSTEM},
        {
            "role": "user",
            "content": (
                "## 当前运行状态\n"
                + json.dumps(state, ensure_ascii=False, indent=2)
                + "\n\n请输出本轮进化策略 JSON。"
            ),
        },
    ]
    allowed = {"full", "compress", "tools", *BLOCK_ORDER}
    for attempt in range(2):
        try:
            raw = backend.chat(
                messages, temperature=0.2 + 0.1 * attempt, max_tokens=800,
                reasoning_effort="none",
            )
        except LLMError:
            continue
        data = extract_json(raw) or {}
        if not isinstance(data, dict):
            continue
        try:
            parent_id = int(data.get("parent_id"))
        except (TypeError, ValueError):
            continue
        if parent_id not in state.get("accepted_ids", []):
            continue
        mode = str(data.get("mode") or "full").strip()
        if mode not in allowed:
            mode = "full"
        focus = data.get("focus")
        focus = str(focus).strip() if focus not in (None, "") else None
        return {
            "parent_id": parent_id,
            "mode": mode,
            "focus": focus,
            "stop": bool(data.get("stop")),
            "reason": str(data.get("reason") or "").strip(),
        }
    return None
