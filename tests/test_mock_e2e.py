from __future__ import annotations

from selfevolve.config import Settings
from selfevolve.evolver import run_evolution
from selfevolve.mock_backend import MockBackend
from selfevolve.tasks.refund import RefundTask, expected_tool


def _case(cid, shipped, member, days, amount, reason):
    if shipped == "unshipped":
        ship_txt = "尚未发货"
    elif shipped == "in_transit":
        ship_txt = "已发货未签收"
    elif days is None:
        ship_txt = "已签收，签收天数未知"
    else:
        ship_txt = f"签收第 {days} 天"
    member_txt = member if member else "会员等级未知"
    amount_txt = f"金额 {int(amount)} 元" if amount is not None else "金额未提供"
    text = f"订单 {cid}，{ship_txt}，{member_txt}，{amount_txt}，{reason}，申请退款"
    tool = expected_tool(shipped=shipped, member=member, days=days, amount=amount, reason=reason)
    return {"id": cid, "text": text, "expected": {"tool": tool}}


def _split(cases):
    return {
        "name": "t",
        "description": "t",
        "tools": {
            "refund_request": {"desc": "自动退款", "params": []},
            "cancel_order": {"desc": "取消订单", "params": []},
            "transfer_to_human": {"desc": "转人工", "params": []},
        },
        "cases": cases,
    }


def test_mock_end_to_end(tmp_path):
    train = _split([
        _case("t1", "unshipped", "普通会员", 2, 100, "不想要了"),
        _case("t2", "unshipped", "黄金会员", 2, 300, "不想要了"),
        _case("t3", "signed", "普通会员", 3, 100, "尺码不合适"),
        _case("t4", "signed", "普通会员", 7, 199, "颜色不喜欢"),
        _case("t5", "signed", "普通会员", 8, 100, "尺码不合适"),
        _case("t6", "signed", "普通会员", 3, 200, "尺码不合适"),
        _case("t7", "signed", "黄金会员", 3, 100, "尺码不合适"),
        _case("t8", "signed", "普通会员", 3, 100, "商品破损"),
        _case("t9", "signed", "普通会员", 3, 100, "未收到货"),
        _case("t10", "signed", "普通会员", None, 100, "不想要了"),
        _case("t11", "signed", None, 3, 100, "不想要了"),
        _case("t12", "in_transit", "普通会员", 2, 100, "不想要了"),
    ])
    val = _split([
        _case("v1", "unshipped", "普通会员", 1, 80, "不想要了"),
        _case("v2", "signed", "普通会员", 5, 150, "尺码太大"),
        _case("v3", "signed", "普通会员", 9, 150, "尺码太大"),
        _case("v4", "signed", "铂金会员", 2, 60, "颜色不喜欢"),
    ])
    test = _split([
        _case("e1", "unshipped", "普通会员", 1, 60, "不想要了"),
        _case("e2", "signed", "普通会员", 7, 199, "颜色不喜欢"),
        _case("e3", "signed", "普通会员", 8, 199, "颜色不喜欢"),
        _case("e4", "signed", "普通会员", 2, 60, "发错货了"),
    ])
    canary = _split([
        _case("c1", "signed", "普通会员", 3, 100, "尺码不合适"),
        _case("c2", "signed", "普通会员", 3, 100, "商品破损"),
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

    task = RefundTask()
    backend = MockBackend(task.solution_prompt())
    summary = run_evolution(
        task, backend, settings, (train, val, test, canary), tmp_path / "run"
    )
    assert summary["baseline"]["train"]["accuracy"] < 1.0
    assert summary["final"]["train"]["accuracy"] == 1.0
    assert summary["final"]["test"]["accuracy"] == 1.0
    run_dir = tmp_path / "run"
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "report.md").exists()
    assert (run_dir / "learning_curve.png").exists()
    assert (run_dir / "state.json").exists()
