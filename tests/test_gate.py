from __future__ import annotations

from selfevolve.config import Settings
from selfevolve.gate import basic_issues, canary_issues, score_issues
from selfevolve.metrics import compute_metrics
from selfevolve.tasks.refund import RefundTask


class FakeStore:
    def __init__(self, prompts=()):
        self.prompts = list(prompts)

    def seen_before(self, prompt, threshold):
        return any(prompt == p for p in self.prompts)


def make_eval(pairs):
    """pairs: list of (expected, actual, passed)"""
    details = [
        {
            "id": f"c{i}",
            "expected_tool": e,
            "tool": a,
            "passed": p,
            "text": f"case {i}",
        }
        for i, (e, a, p) in enumerate(pairs)
    ]
    m = compute_metrics(details)
    return {**m, "details": details}


def _settings(**kw):
    s = Settings()
    for k, v in kw.items():
        setattr(s, k, v)
    return s


def test_basic_issues_empty_and_length():
    task = RefundTask()
    assert basic_issues(task, "old", "   ", FakeStore(), _settings()) == ["空提示词"]
    long_prompt = "只输出 JSON 字段 tool " + "x" * 5000
    issues = basic_issues(task, "old", long_prompt, FakeStore(), _settings())
    assert any("长度超限" in i for i in issues)


def test_contract_requires_json_and_tool():
    task = RefundTask()
    issues = task.contract_issues("按规则判断即可")
    assert any("JSON" in i for i in issues)
    assert any("tool" in i for i in issues)
    assert task.contract_issues('只输出 JSON {"tool": "工具名"}') == []


def test_contract_rejects_hardcoded_order_ids():
    task = RefundTask()
    issues = task.contract_issues('订单 10003 应转人工。只输出 JSON {"tool": "x"}')
    assert any("订单号" in i for i in issues)


def test_duplicate_rejected():
    task = RefundTask()
    prompt = '只输出 JSON {"tool": "x"}'
    issues = basic_issues(task, "old", prompt, FakeStore([prompt]), _settings())
    assert any("重复" in i for i in issues)


def test_gain_threshold():
    best = make_eval([("refund_request", "transfer_to_human", False)] * 60)
    new = make_eval([("refund_request", "transfer_to_human", False)] * 59 + [("refund_request", "refund_request", True)])
    issues, stats = score_issues(best, new, _settings())
    assert any("提升不足" in i for i in issues)
    assert abs(stats["gain"] - 1 / 60) < 1e-4


def test_regression_tolerance():
    pairs_best = [("refund_request", "refund_request", True)] * 80 + [("transfer_to_human", "transfer_to_human", True)] * 20
    pairs_new = [("refund_request", "transfer_to_human", False)] * 2 + [("refund_request", "refund_request", True)] * 78 \
        + [("transfer_to_human", "transfer_to_human", True)] * 20
    issues, stats = score_issues(make_eval(pairs_best), make_eval(pairs_new), _settings(regression_tolerance=1))
    assert any("回归过多" in i for i in issues)
    assert stats["regressions"] == 2


def test_class_recall_drop_rejected():
    # best: both classes fully correct; new: refund recall drops to 0.5, transfer stays 1.0
    best = make_eval([("refund_request", "refund_request", True)] * 10 + [("transfer_to_human", "transfer_to_human", True)] * 10)
    new = make_eval([("refund_request", "transfer_to_human", False)] * 5 + [("refund_request", "refund_request", True)] * 5
                    + [("transfer_to_human", "transfer_to_human", True)] * 10)
    issues, _ = score_issues(best, new, _settings())
    assert any("recall 下降" in i for i in issues)


def test_canary_requires_all_pass():
    ev = make_eval([("refund_request", "refund_request", True)] * 11 + [("refund_request", "cancel_order", False)])
    issues = canary_issues(ev, _settings(canary_required_pass=1.0))
    assert any("canary" in i for i in issues)
    assert canary_issues(ev, _settings(canary_required_pass=0.9)) == []
