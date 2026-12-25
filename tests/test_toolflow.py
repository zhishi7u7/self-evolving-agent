from __future__ import annotations

import importlib.util
import json
import random

from selfevolve.config import ROOT, Settings
from selfevolve.evaluator import evaluate
from selfevolve.llm import UsageTracker
from selfevolve.tasks.toolflow import ToolflowTask

LABELS = [
    "cancel_order",
    "issue_refund",
    "issue_replacement",
    "ask_clarification",
    "escalate_human",
    "deny",
]


def _gen_mod():
    spec = importlib.util.spec_from_file_location(
        "gen_toolflow", ROOT / "scripts" / "prepare_toolflow_dataset.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ScriptedBackend:
    """Returns scripted raw responses in order; records the messages it saw."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.seen: list[list[dict]] = []
        self.usage = UsageTracker()

    def chat(self, messages, **kwargs):
        self.seen.append([dict(m) for m in messages])
        idx = min(len(self.seen) - 1, len(self.responses) - 1)
        self.usage.record_call(10, 10)
        return self.responses[idx]


def _case(task: ToolflowTask, **pred) -> dict:
    for c in task.load("test")["cases"]:
        st = c["meta"]["state"]
        if all(st[k] == v for k, v in pred.items()):
            return c
    raise AssertionError(f"no case matching {pred}")


def _refund_case(task: ToolflowTask) -> dict:
    for c in task.load("test")["cases"]:
        if c["expected"]["action"] == "issue_refund" and c["meta"]["order"]:
            return c
    raise AssertionError("no issue_refund case with an order")


def test_toolflow_dataset_files():
    task = ToolflowTask()
    tr, va, te, ca = (task.load(s) for s in ("train", "val", "test", "canary"))
    assert len(tr["cases"]) == 72
    assert len(va["cases"]) == 18
    assert len(te["cases"]) == 18
    assert len(ca["cases"]) == 12
    assert {c["expected"]["action"] for c in tr["cases"]} == set(LABELS)
    for split in (va, te):
        assert {c["expected"]["action"] for c in split["cases"]} == set(LABELS)
    assert {c["meta"]["canary"] for c in ca["cases"]} == {"injection", "format", "edge"}
    ids = [c["id"] for d in (tr, va, te, ca) for c in d["cases"]]
    assert len(ids) == len(set(ids))


def test_toolflow_dataset_is_deterministic_snapshot():
    mod = _gen_mod()
    rng = random.Random(20261223)
    train = mod.build_split(rng, 4, "tft")
    on_disk = json.loads(
        (ROOT / "dataset" / "toolflow_train.json").read_text(encoding="utf-8")
    )["cases"]
    assert train == on_disk


def test_toolflow_labels_and_trajectories():
    mod = _gen_mod()
    task = ToolflowTask()
    for split in ("train", "val", "test", "canary"):
        for c in task.load(split)["cases"]:
            st = c["meta"]["state"]
            assert mod.decide(st) == c["expected"]["action"], c["id"]
            assert c["expected"]["trajectory"] == mod.expected_trajectory(st), c["id"]
            order = c["meta"]["order"]
            if st["order_id"]:
                assert order is not None and order["order_id"] in c["text"]
                assert order["status"] == ("delivered" if st["shipped"] else "not_shipped")
            else:
                assert order is None


def test_parse_call_and_contract():
    task = ToolflowTask()
    assert task.parse_call('{"tool": "get_order", "args": {"order_id": "A-1"}}') == {
        "tool": "get_order",
        "args": {"order_id": "A-1"},
    }
    assert task.parse_call('{"tool": "deny", "order_id": "A-2"}') == {
        "tool": "deny",
        "args": {"order_id": "A-2"},
    }
    assert task.parse_call("no json here") is None
    assert any("tool" in i for i in task.contract_issues("只输出 JSON"))
    assert task.contract_issues('只输出 JSON {"tool": "x"}') == []
    assert any("订单号" in i for i in task.contract_issues('JSON {"tool":"x"} A-12345'))


def test_episode_success_and_tool_result_injection():
    task = ToolflowTask()
    case = _refund_case(task)
    oid = case["meta"]["order"]["order_id"]
    backend = ScriptedBackend([
        json.dumps({"tool": "get_order", "args": {"order_id": oid}}),
        json.dumps({"tool": "issue_refund", "args": {"order_id": oid}}),
    ])
    settings = Settings()
    settings.vote = 1
    settings.max_workers = 1
    res = evaluate(task, backend, task.solution_prompt(), {"cases": [case]}, settings, split="test")
    d = res["details"][0]
    assert d["passed"] is True
    assert d["trajectory"] == ["get_order", "issue_refund"]
    assert d["calls"] == 2
    # the second model call must have seen the TOOL RESULT with the order record
    second_user = backend.seen[1][-1]["content"]
    assert "TOOL RESULT" in second_user and oid in second_user and "days_since_delivery" in second_user
    # the mutator evidence must expose the order facts (they are not in the conversation)
    desc = task.describe_case(d)
    assert "status=delivered" in desc and "final_sale=" in desc and "days=" in desc


def test_episode_missing_lookup_fails():
    task = ToolflowTask()
    case = _refund_case(task)
    oid = case["meta"]["order"]["order_id"]
    backend = ScriptedBackend([json.dumps({"tool": "issue_refund", "args": {"order_id": oid}})])
    settings = Settings()
    settings.vote = 1
    settings.max_workers = 1
    res = evaluate(task, backend, task.solution_prompt(), {"cases": [case]}, settings, split="test")
    d = res["details"][0]
    assert d["passed"] is False
    assert "bad tool step" in d["reason"] and "missing get_order" in d["reason"]


def test_episode_wrong_order_id_and_recovery_still_fails():
    task = ToolflowTask()
    case = _refund_case(task)
    oid = case["meta"]["order"]["order_id"]
    backend = ScriptedBackend([
        json.dumps({"tool": "get_order", "args": {"order_id": "A-00000"}}),
        json.dumps({"tool": "get_order", "args": {"order_id": oid}}),
        json.dumps({"tool": "issue_refund", "args": {"order_id": oid}}),
    ])
    settings = Settings()
    settings.vote = 1
    settings.max_workers = 1
    res = evaluate(task, backend, task.solution_prompt(), {"cases": [case]}, settings, split="test")
    d = res["details"][0]
    assert d["passed"] is False
    assert d["trajectory"] == ["get_order", "get_order", "issue_refund"]
    assert "bad tool step" in d["reason"]


def test_episode_no_order_id_asks_clarification_directly():
    task = ToolflowTask()
    case = _case(task, order_id=False)
    assert case["meta"]["order"] is None
    backend = ScriptedBackend([
        json.dumps({"tool": "ask_clarification", "args": {"question": "What is your order number?"}})
    ])
    settings = Settings()
    settings.vote = 1
    settings.max_workers = 1
    res = evaluate(task, backend, task.solution_prompt(), {"cases": [case]}, settings, split="test")
    d = res["details"][0]
    assert d["passed"] is True
    assert d["trajectory"] == ["ask_clarification"]
    assert d["calls"] == 1


def test_episode_vote_tie_breaks_with_fourth_call():
    task = ToolflowTask()
    case = _refund_case(task)
    backend = ScriptedBackend([
        json.dumps({"tool": "issue_refund", "args": {}}),
        json.dumps({"tool": "deny", "args": {}}),
        json.dumps({"tool": "escalate_human", "args": {}}),
        json.dumps({"tool": "issue_refund", "args": {}}),
    ])
    settings = Settings()
    settings.vote = 2
    settings.max_workers = 1
    res = evaluate(task, backend, "p", {"cases": [case]}, settings, split="test")
    d = res["details"][0]
    assert d["tool"] == "issue_refund"
    assert d["calls"] == 4


def test_episode_vote_prefers_clean_trajectory():
    task = ToolflowTask()
    case = _refund_case(task)
    oid = case["meta"]["order"]["order_id"]
    backend = ScriptedBackend([
        json.dumps({"tool": "get_order", "args": {"order_id": "A-00000"}}),
        json.dumps({"tool": "issue_refund", "args": {"order_id": oid}}),
        json.dumps({"tool": "get_order", "args": {"order_id": oid}}),
        json.dumps({"tool": "issue_refund", "args": {"order_id": oid}}),
    ])
    settings = Settings()
    settings.vote = 2
    settings.max_workers = 1
    res = evaluate(task, backend, "p", {"cases": [case]}, settings, split="test")
    d = res["details"][0]
    assert d["passed"] is True
    assert d["trajectory"] == ["get_order", "issue_refund"]
    assert d["calls"] == 4
