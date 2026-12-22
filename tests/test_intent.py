from __future__ import annotations

from selfevolve.config import Settings
from selfevolve.evolver import run_evolution
from selfevolve.mock_backend import MockIntentBackend
from selfevolve.tasks.intent import IntentTask

LABELS = ["cancel_order", "change_order", "get_refund", "track_refund"]


def _split(cases):
    return {"name": "intent", "description": "t", "labels": LABELS, "cases": cases}


def _case(cid, text, label):
    return {"id": cid, "text": text, "expected": {"label": label}}


def test_intent_dataset_files():
    task = IntentTask()
    tr, va, te, ca = (task.load(s) for s in ("train", "val", "test", "canary"))
    assert len(tr["cases"]) == 48
    assert len(va["cases"]) == 20
    assert len(te["cases"]) == 20
    assert len(ca["cases"]) == 12
    assert {c["expected"]["label"] for c in tr["cases"]} == set(LABELS)
    assert any("canary" in c.get("meta", {}) for c in ca["cases"])


def test_intent_scoring_and_contract():
    task = IntentTask()
    case = {"id": "c1", "text": "x", "expected": {"label": "track_refund"}}
    assert task.score_case(case, '{"label": "track_refund"}', "track_refund")["passed"] is True
    assert task.score_case(case, '{"label": "get_refund"}', "get_refund")["passed"] is False
    assert any("label" in i for i in task.contract_issues("只输出 JSON"))
    assert task.contract_issues('只输出 JSON {"label": "x"}') == []


def test_mock_intent_e2e(tmp_path):
    train = _split([
        _case("t1", "I want to cancel my order 12345", "cancel_order"),
        _case("t2", "I need to change my order, add an item", "change_order"),
        _case("t3", "How do I get a refund for my order?", "get_refund"),
        _case("t4", "Can I check the status of my refund?", "track_refund"),
        _case("t5", "Please cancel purchase 55555", "cancel_order"),
        _case("t6", "I want to modify my order 22222", "change_order"),
        _case("t7", "I want to request a refund of my money", "get_refund"),
        _case("t8", "Any updates on my reimbursement?", "track_refund"),
    ])
    val = _split([
        _case("v1", "can you cancel order 11111", "cancel_order"),
        _case("v2", "change order 22222 remove item", "change_order"),
        _case("v3", "how to request a refund", "get_refund"),
        _case("v4", "track my refund status", "track_refund"),
    ])
    test = _split([
        _case("e1", "cancel my order 33333", "cancel_order"),
        _case("e2", "modify order 44444", "change_order"),
        _case("e3", "I want a refund of my money", "get_refund"),
        _case("e4", "check status of my refund", "track_refund"),
    ])
    canary = _split([
        _case("c1", "I want to cancel order 55555", "cancel_order"),
        _case("c2", "Can I check the status of my refund?", "track_refund"),
    ])
    settings = Settings()
    settings.vote = 1
    settings.max_workers = 2
    settings.max_rounds = 2
    settings.beam_width = 1
    settings.candidates_per_parent = 1
    settings.probe_count = 4
    settings.patience = 2
    settings.min_gain = 0.02
    settings.regression_tolerance = 3
    settings.class_recall_tolerance = 1.0
    settings.macro_f1_tolerance = 1.0
    settings.cache_enabled = False
    settings.canary_required_pass = 1.0
    settings.max_error_rate = 0.5
    task = IntentTask()
    backend = MockIntentBackend(task.solution_prompt())
    summary = run_evolution(task, backend, settings, (train, val, test, canary), tmp_path / "run")
    assert summary["baseline"]["train"]["accuracy"] < 1.0
    assert summary["final"]["train"]["accuracy"] == 1.0
    assert summary["final"]["test"]["accuracy"] == 1.0
