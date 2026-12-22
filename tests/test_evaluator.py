from __future__ import annotations

import pytest

from selfevolve.config import Settings
from selfevolve.evaluator import EvaluationError, evaluate
from selfevolve.llm import LLMError, UsageTracker
from selfevolve.tasks.refund import RefundTask


class ScriptedBackend:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.i = 0
        self.usage = UsageTracker()

    def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
        out = self.outputs[min(self.i, len(self.outputs) - 1)]
        self.i += 1
        if isinstance(out, Exception):
            raise out
        return out


def _data():
    return {
        "tools": {"refund_request": {"desc": "x", "params": []}},
        "cases": [{"id": "c1", "text": "订单 1，签收第 2 天", "expected": {"tool": "refund_request"}}],
    }


def _settings(**kw):
    s = Settings()
    s.vote = 3
    s.max_workers = 1
    s.max_error_rate = 0.5
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_majority_vote_adaptive():
    # two calls disagree -> third decides
    b = ScriptedBackend([
        '{"tool": "refund_request"}',
        '{"tool": "transfer_to_human"}',
        '{"tool": "refund_request"}',
    ])
    res = evaluate(RefundTask(), b, "p", _data(), _settings(), split="train")
    assert res["details"][0]["tool"] == "refund_request"
    assert res["details"][0]["calls"] == 3
    assert res["details"][0]["uncertain"] is False
    assert b.i == 3


def test_vote_stops_after_agreement():
    b = ScriptedBackend(['{"tool": "refund_request"}', '{"tool": "refund_request"}'])
    res = evaluate(RefundTask(), b, "p", _data(), _settings(), split="train")
    assert res["details"][0]["calls"] == 2
    assert b.i == 2


def test_vote_tie_breaks_with_fourth_call():
    b = ScriptedBackend([
        '{"tool": "refund_request"}',
        '{"tool": "transfer_to_human"}',
        '{"tool": "cancel_order"}',
        '{"tool": "refund_request"}',
    ])
    res = evaluate(RefundTask(), b, "p", _data(), _settings(), split="train")
    assert res["details"][0]["tool"] == "refund_request"
    assert res["details"][0]["calls"] == 4


def test_errors_are_not_silently_scored_as_wrong():
    b = ScriptedBackend([LLMError("boom")])
    with pytest.raises(EvaluationError):
        evaluate(RefundTask(), b, "p", _data(), _settings(vote=1, max_error_rate=0.1), split="train")


def test_unparseable_output_is_error():
    b = ScriptedBackend(["not json"])
    with pytest.raises(EvaluationError):
        evaluate(RefundTask(), b, "p", _data(), _settings(vote=1, max_error_rate=0.1), split="train")
