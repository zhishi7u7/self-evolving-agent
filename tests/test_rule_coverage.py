from __future__ import annotations

from selfevolve.tasks.dialogue import DialogueTask
from selfevolve.tasks.toolflow import ToolflowTask


def _states(task_cls):
    task = task_cls()
    out = []
    for split in ("train", "val", "test"):
        out.extend((split, c) for c in task.load(split)["cases"])
    return out


def _count(cases, pred):
    return sum(1 for c in cases if pred(c["meta"]["state"]))


def test_rule_branches_have_isolated_train_evidence():
    """Every policy branch must be isolatable from >= 2 training examples."""
    for task_cls in (DialogueTask, ToolflowTask):
        task = task_cls()
        train = task.load("train")["cases"]
        s = lambda c: c["meta"]["state"]
        # isolating predicates: the named rule is the only reason for the label
        checks = {
            "abuse->escalate": (lambda x: x["abuse"], "escalate_human"),
            "missing_id->ask": (lambda x: not x["order_id"], "ask_clarification"),
            "unshipped_cancel->cancel": (
                lambda x: not x["shipped"] and x["req"] == "cancel" and x["order_id"] and not x["abuse"],
                "cancel_order",
            ),
            "unshipped_refund->refund": (
                lambda x: not x["shipped"] and x["req"] == "refund" and x["order_id"] and not x["abuse"],
                "issue_refund",
            ),
            "damaged_old->escalate": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "damaged" and x["days"] > 30 and not x["abuse"],
                "escalate_human",
            ),
            "damaged_no_photo->ask": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "damaged" and x["days"] <= 30
                and not x["photo"] and not x["abuse"],
                "ask_clarification",
            ),
            "damaged_refund_high->escalate": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "damaged" and x["days"] <= 30 and x["photo"]
                and x["req"] == "refund" and x["amount"] > 200 and not x["final_sale"] and not x["abuse"],
                "escalate_human",
            ),
            "damaged_refund_final_sale->deny": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "damaged" and x["days"] <= 30 and x["photo"]
                and x["req"] == "refund" and x["amount"] <= 200 and x["final_sale"] and not x["abuse"],
                "deny",
            ),
            "damaged_refund->refund": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "damaged" and x["days"] <= 30 and x["photo"]
                and x["req"] == "refund" and x["amount"] <= 200 and not x["final_sale"] and not x["abuse"],
                "issue_refund",
            ),
            "damaged_replacement->replace": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "damaged" and x["days"] <= 30 and x["photo"]
                and x["req"] == "replacement" and not x["abuse"],
                "issue_replacement",
            ),
            "not_wanted_used->deny": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "not_wanted" and x["used"] and x["days"] <= 30
                and not x["final_sale"] and not x["abuse"],
                "deny",
            ),
            "not_wanted_old->deny": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "not_wanted" and not x["used"] and x["days"] > 30
                and not x["final_sale"] and not x["abuse"],
                "deny",
            ),
            "not_wanted_final_sale->deny": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "not_wanted" and not x["used"] and x["days"] <= 30
                and x["final_sale"] and not x["abuse"],
                "deny",
            ),
            "not_wanted_refund->refund": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "not_wanted" and not x["used"] and x["days"] <= 30
                and not x["final_sale"] and x["req"] == "refund" and x["amount"] <= 200 and not x["abuse"],
                "issue_refund",
            ),
            "not_wanted_replacement->replace": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "not_wanted" and not x["used"] and x["days"] <= 30
                and not x["final_sale"] and x["req"] == "replacement" and not x["abuse"],
                "issue_replacement",
            ),
            "not_wanted_refund_high->escalate": (
                lambda x: x["shipped"] and x["order_id"] and x["issue"] == "not_wanted" and not x["used"] and x["days"] <= 30
                and not x["final_sale"] and x["req"] == "refund" and x["amount"] > 200 and not x["abuse"],
                "escalate_human",
            ),
            "other->escalate": (
                lambda x: x["issue"] == "other" and not x["abuse"],
                "escalate_human",
            ),
            "unshipped_replacement->escalate": (
                lambda x: not x["shipped"] and x["req"] == "replacement" and x["order_id"] and not x["abuse"],
                "escalate_human",
            ),
        }
        for name, (pred, expected) in checks.items():
            hits = [c for c in train if pred(c["meta"]["state"])]
            assert len(hits) >= 2, f"{task.name}: {name} has only {len(hits)} train examples"
            for c in hits:
                assert c["expected"]["action"] == expected, f"{task.name}: {name} label mismatch in {c['id']}"


def test_no_rule_leaks_through_text_only():
    """Toolflow order facts (days/amount/final_sale) must not be in the conversation text."""
    task = ToolflowTask()
    for split in ("train", "val", "test"):
        for c in task.load(split)["cases"]:
            order = c["meta"]["order"]
            text = c["text"].lower()
            assert "final sale" not in text and "clearance" not in text, c["id"]
            assert "$" not in text and "days ago" not in text, c["id"]
            if order:
                assert order["order_id"] in c["text"]
