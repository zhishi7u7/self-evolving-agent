from __future__ import annotations

from selfevolve.llm import extract_json


def test_plain_json():
    assert extract_json('{"tool": "refund_request"}') == {"tool": "refund_request"}


def test_fenced_json():
    assert extract_json('```json\n{"tool": "cancel_order"}\n```') == {"tool": "cancel_order"}


def test_prose_wrapped_json():
    assert extract_json('好的，结果是：{"tool": "transfer_to_human"} 希望有帮助') == {
        "tool": "transfer_to_human"
    }


def test_invalid_returns_none():
    assert extract_json("not json at all") is None
    assert extract_json("") is None
    assert extract_json("[1,2,3]") is None
