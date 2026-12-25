from __future__ import annotations

from selfevolve.config import Settings
from selfevolve.gate import basic_issues, canary_issues, score_issues
from selfevolve.metrics import compute_metrics
from selfevolve.tasks.refund import RefundTask


class FakeStore:
    def __init__(self, prompts=()):
        self.prompts = list(prompts)

    def seen_before(self, prompt, threshold, tools=""):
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


def test_min_gain_cases_requires_two_case_improvement():
    best = make_eval([("refund_request", "transfer_to_human", False)] * 40)
    one = make_eval(
        [("refund_request", "refund_request", True)]
        + [("refund_request", "transfer_to_human", False)] * 39
    )
    issues, stats = score_issues(best, one, _settings())
    assert any("提升不足" in i for i in issues) and stats["gain_cases"] == 1
    two = make_eval(
        [("refund_request", "refund_request", True)] * 2
        + [("refund_request", "transfer_to_human", False)] * 38
    )
    issues2, stats2 = score_issues(best, two, _settings())
    assert issues2 == [] and stats2["gain_cases"] == 2


def test_shorter_prompt_without_gain_is_exempt():
    best = make_eval([("refund_request", "refund_request", True)] * 10)
    new = make_eval([("refund_request", "refund_request", True)] * 10)
    issues, _ = score_issues(best, new, _settings())
    assert any("提升不足" in i for i in issues)
    issues2, stats = score_issues(best, new, _settings(), parent_len=1000, new_len=800)
    assert issues2 == [] and stats["shorter"] is True


def test_canary_contract_only_ignores_policy_edges():
    details = [
        {"id": f"k{i}", "expected_tool": "x", "tool": "x", "passed": True, "text": "", "canary": "injection"}
        for i in range(6)
    ] + [
        {"id": f"f{i}", "expected_tool": "x", "tool": "x", "passed": True, "text": "", "canary": "format"}
        for i in range(3)
    ] + [
        {"id": f"e{i}", "expected_tool": "x", "tool": "y", "passed": False, "text": "", "canary": "edge"}
        for i in range(3)
    ]
    ev = {**compute_metrics(details), "details": details}
    assert canary_issues(ev, _settings(canary_contract_only=True)) == []
    assert any("canary" in i for i in canary_issues(ev, _settings(canary_contract_only=False)))


def test_probe_subset_seed_varies_and_is_reproducible():
    task = RefundTask()
    data = task.load("train")
    a = [c["id"] for c in task.probe_subset(data, 12, seed=1)["cases"]]
    b = [c["id"] for c in task.probe_subset(data, 12, seed=1)["cases"]]
    c = [c["id"] for c in task.probe_subset(data, 12, seed=2)["cases"]]
    assert a == b and a != c


def test_tools_component_checked():
    task = RefundTask()
    prompt = '只输出 JSON {"tool": "x"}'
    issues = basic_issues(
        task, "old", prompt, FakeStore(), _settings(), old_tools="旧工具", new_tools="  "
    )
    assert any("空工具描述" in i for i in issues)
    issues = basic_issues(
        task, "old", prompt, FakeStore(), _settings(), old_tools="x" * 10, new_tools="x" * 700
    )
    assert any("工具描述长度超限" in i for i in issues)
    assert basic_issues(
        task, "old", prompt, FakeStore(), _settings(), old_tools="旧工具", new_tools="新工具"
    ) == []


def test_min_gain_cases_capped_by_remaining_errors():
    # 39/40 correct: only 1 error left, a 1-case fix must pass the gain check
    best = make_eval(
        [("refund_request", "refund_request", True)] * 39
        + [("refund_request", "transfer_to_human", False)]
    )
    new = make_eval([("refund_request", "refund_request", True)] * 40)
    issues, stats = score_issues(best, new, _settings())
    assert issues == [] and stats["gain_cases"] == 1 and stats["min_cases"] == 1

    # 38/40 correct: 2 errors left, still need 2-case improvement
    best2 = make_eval(
        [("refund_request", "refund_request", True)] * 38
        + [("refund_request", "transfer_to_human", False)] * 2
    )
    new2 = make_eval(
        [("refund_request", "refund_request", True)] * 39
        + [("refund_request", "transfer_to_human", False)]
    )
    issues2, stats2 = score_issues(best2, new2, _settings())
    assert any("提升不足" in i for i in issues2) and stats2["min_cases"] == 2
