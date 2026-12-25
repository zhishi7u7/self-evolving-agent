from __future__ import annotations

import json

from selfevolve.strategist import choose_strategy


class Scripted:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.i = 0
        self.messages = []

    def chat(self, messages, **kwargs):
        self.messages.append(messages)
        out = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        return out


def test_strategy_valid():
    b = Scripted([json.dumps({"parent_id": 1, "mode": "tools", "focus": "f", "stop": False, "reason": "r"})])
    s = choose_strategy(None, b, {"accepted_ids": [0, 1]})
    assert s == {"parent_id": 1, "mode": "tools", "focus": "f", "stop": False, "reason": "r"}
    assert "accepted_ids" in b.messages[0][-1]["content"]


def test_strategy_invalid_parent_retries_and_mode_falls_back():
    b = Scripted([
        json.dumps({"parent_id": 9, "mode": "full"}),
        json.dumps({"parent_id": 0, "mode": "bogus", "focus": ""}),
    ])
    s = choose_strategy(None, b, {"accepted_ids": [0]})
    assert s["parent_id"] == 0 and s["mode"] == "full" and s["focus"] is None


def test_strategy_garbage_returns_none():
    assert choose_strategy(None, Scripted(["not json"]), {"accepted_ids": [0]}) is None
