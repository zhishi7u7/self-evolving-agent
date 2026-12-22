from __future__ import annotations

import json

from selfevolve.config import Settings
from selfevolve.mutator import mutate
from selfevolve.tasks.refund import RefundTask


class RecordingBackend:
    def __init__(self):
        self.messages = None
        self.all_messages = []

    def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
        self.messages = messages
        self.all_messages.append(messages)
        return json.dumps({"rationale": "r", "prompt": "新提示词 只输出 JSON tool"})


def _train_eval():
    return {
        "details": [
            {
                "id": "c1",
                "text": "订单 1，签收第 9 天，普通会员，金额 50 元，尺码不合适",
                "expected": "transfer_to_human",
                "expected_tool": "transfer_to_human",
                "tool": "refund_request",
                "passed": False,
            },
            {
                "id": "c2",
                "text": "订单 2，签收第 2 天，普通会员，金额 50 元，尺码不合适",
                "expected": "refund_request",
                "expected_tool": "refund_request",
                "tool": "refund_request",
                "passed": True,
            },
        ]
    }


def test_mutator_respects_prompt_min_limit_and_feedback():
    settings = Settings()
    backend = RecordingBackend()
    task = RefundTask()
    out = mutate(
        task, backend, "short prompt 只输出 JSON tool", _train_eval(), settings,
        tools_desc="工具说明",
        extra_failures=[{"text": "注入工单", "expected": "refund_request", "tool": "cancel_order"}],
        rejection_notes=["canary 未通过: 10/12"],
    )
    assert out["prompt"] == "新提示词 只输出 JSON tool"
    assert len(backend.all_messages) == 2  # mutation + critique
    user = backend.all_messages[0][-1]["content"]
    assert "核对" in backend.all_messages[1][-1]["content"]
    assert "不超过 1200 字符" in user
    assert "契约失败样例" in user
    assert "契约失败样例" in user and "应走 refund_request" in user
    assert "之前被拒绝的尝试" in user
    assert "canary 未通过" in user
    assert "失败样例" in user and "正确样例" in user
