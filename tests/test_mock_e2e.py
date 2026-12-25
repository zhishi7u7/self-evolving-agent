from __future__ import annotations

import json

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
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["round"] == 2
    assert summary["strategies"] and summary["strategies"][0]["mode"] == "full"
    assert "refund_request" in summary["best_tools"]
    report = (run_dir / "report.md").read_text(encoding="utf-8")
    assert "策略规划器决策" in report and "最终工具描述" in report


def _small_splits():
    train = _split([
        _case("t1", "unshipped", "普通会员", 2, 100, "不想要了"),
        _case("t2", "signed", "普通会员", 3, 100, "尺码不合适"),
        _case("t3", "signed", "普通会员", 8, 100, "尺码不合适"),
        _case("t4", "signed", "黄金会员", 3, 100, "尺码不合适"),
    ])
    val = _split([_case("v1", "signed", "普通会员", 5, 150, "尺码太大")])
    test = _split([_case("e1", "signed", "普通会员", 2, 60, "发错货了")])
    canary = _split([_case("c1", "signed", "普通会员", 3, 100, "尺码不合适")])
    return train, val, test, canary


def _base_settings():
    settings = Settings()
    settings.vote = 1
    settings.max_workers = 1
    settings.beam_width = 1
    settings.candidates_per_parent = 1
    settings.probe_count = 2
    settings.min_gain = 0.02
    settings.regression_tolerance = 3
    settings.class_recall_tolerance = 1.0
    settings.macro_f1_tolerance = 1.0
    settings.cache_enabled = False
    settings.canary_required_pass = 1.0
    settings.max_error_rate = 0.5
    return settings


def test_tools_component_evolves_end_to_end(tmp_path):
    new_tools = "- refund_request: 自动退款（仅普通会员、签收≤7天、金额<200、主观原因） | 参数: 无\n- cancel_order: 取消订单 | 参数: 无\n- transfer_to_human: 转人工 | 参数: 无"

    class ToolsBackend(MockBackend):
        def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
            system = messages[0]["content"] if messages else ""
            if "prompt 优化专家" in system:
                self.usage.record_call(10, 10)
                return json.dumps(
                    {"rationale": "改工具描述", "prompt": self.solution_prompt, "tools": new_tools},
                    ensure_ascii=False,
                )
            return super().chat(messages, temperature=temperature, max_tokens=max_tokens,
                                reasoning_effort=reasoning_effort)

    settings = _base_settings()
    settings.max_rounds = 1
    settings.patience = 1
    task = RefundTask()
    backend = ToolsBackend(task.solution_prompt())
    summary = run_evolution(task, backend, settings, _small_splits(), tmp_path / "run")
    assert summary["final"]["tools"] == new_tools
    assert summary["baseline"]["tools"] != new_tools
    assert summary["versions"][1]["tools"] == new_tools
    assert summary["versions"][1]["accepted"] is True
    report = (tmp_path / "run" / "report.md").read_text(encoding="utf-8")
    assert "最终工具描述" in report and "自动退款" in report


def test_resume_keeps_tools_and_strategies(tmp_path):
    task = RefundTask()
    settings = _base_settings()
    settings.max_rounds = 1
    settings.patience = 2
    run_dir = tmp_path / "run"
    run_evolution(task, MockBackend(task.solution_prompt()), settings, _small_splits(), run_dir)
    state = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state["round"] == 1 and len(state["strategies"]) == 1

    settings2 = _base_settings()
    settings2.max_rounds = 2
    settings2.patience = 2
    summary = run_evolution(
        task, MockBackend(task.solution_prompt()), settings2, _small_splits(), run_dir, resume=True
    )
    assert len(summary["strategies"]) == 2
    assert summary["final"]["tools"]
    state2 = json.loads((run_dir / "state.json").read_text(encoding="utf-8"))
    assert state2["round"] == 2 and len(state2["strategies"]) == 2
