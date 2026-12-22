from __future__ import annotations

from selfevolve.metrics import compute_metrics, mcnemar_exact, wilson_ci


def _d(expected, tool, passed):
    return {"id": f"{expected}-{tool}-{passed}", "expected_tool": expected, "tool": tool, "passed": passed}


def test_compute_metrics_per_class():
    details = [
        _d("refund_request", "refund_request", True),
        _d("refund_request", "transfer_to_human", False),
        _d("transfer_to_human", "transfer_to_human", True),
        _d("cancel_order", "transfer_to_human", False),
        _d("cancel_order", "cancel_order", True),
    ]
    m = compute_metrics(details)
    assert m["total"] == 5
    assert m["passed"] == 3
    assert m["accuracy"] == 0.6
    pc = m["per_class"]
    assert pc["refund_request"]["recall"] == 0.5
    assert pc["transfer_to_human"]["recall"] == 1.0
    assert pc["cancel_order"]["recall"] == 0.5
    assert m["balanced_accuracy"] == round((0.5 + 1.0 + 0.5) / 3, 4)
    assert m["confusion"]["cancel_order"] == {"transfer_to_human": 1, "cancel_order": 1}


def test_mcnemar():
    assert mcnemar_exact(0, 0) == 1.0
    # b=5, c=0: 2*(C(5,0))/2^5 = 0.0625
    assert abs(mcnemar_exact(5, 0) - 0.0625) < 1e-9
    assert mcnemar_exact(10, 0) < 0.01
    assert mcnemar_exact(3, 3) == 1.0


def test_wilson_ci():
    lo, hi = wilson_ci(20, 20)
    assert 0.0 < lo < 1.0 and hi > 0.99
    lo, hi = wilson_ci(10, 20)
    assert lo < 0.5 < hi
    assert wilson_ci(0, 0) == (0.0, 0.0)
    m = compute_metrics([{"expected_tool": "a", "tool": "a", "passed": True}])
    assert len(m["accuracy_ci"]) == 2
