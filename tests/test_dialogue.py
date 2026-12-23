from __future__ import annotations

import importlib.util
import json
import random

from selfevolve.config import ROOT
from selfevolve.tasks.dialogue import DialogueTask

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
        "gen_dialogue", ROOT / "scripts" / "prepare_dialogue_dataset.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_dialogue_dataset_files():
    task = DialogueTask()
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


def test_dialogue_dataset_is_deterministic_snapshot():
    mod = _gen_mod()
    rng = random.Random(20261223)
    train = mod.build_split(rng, 4, "dtr")
    on_disk = json.loads(
        (ROOT / "dataset" / "dialogue_train.json").read_text(encoding="utf-8")
    )["cases"]
    assert train == on_disk


def test_dialogue_labels_match_policy():
    mod = _gen_mod()
    task = DialogueTask()
    for split in ("train", "val", "test", "canary"):
        for c in task.load(split)["cases"]:
            st = c["meta"]["state"]
            assert mod.decide(st) == c["expected"]["action"], c["id"]


def test_dialogue_scoring_and_contract():
    task = DialogueTask()
    case = {"id": "c1", "text": "x", "expected": {"action": "deny"}}
    assert task.score_case(case, '{"action": "deny"}', "deny")["passed"] is True
    assert task.score_case(case, '{"action": "issue_refund"}', "issue_refund")["passed"] is False
    assert any("action" in i for i in task.contract_issues("只输出 JSON"))
    assert task.contract_issues('只输出 JSON {"action": "x"}') == []
    assert any("订单号" in i for i in task.contract_issues('JSON {"action":"x"} A-12345'))
