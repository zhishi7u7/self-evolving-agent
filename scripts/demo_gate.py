#!/usr/bin/env python3
"""离线演示门控：不调用任何 API，展示各类候选被接受/拒绝的原因。

用法: python scripts/demo_gate.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfevolve.config import Settings  # noqa: E402
from selfevolve.gate import basic_issues, canary_issues, score_issues  # noqa: E402
from selfevolve.metrics import compute_metrics  # noqa: E402
from selfevolve.tasks.refund import RefundTask  # noqa: E402


class FakeStore:
    def __init__(self, prompts=()):
        self.prompts = list(prompts)

    def seen_before(self, prompt, threshold, tools=""):
        return any(prompt == p for p in self.prompts)


def make_eval(pairs):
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


def show(title, issues):
    status = "拒绝" if issues else "通过"
    print(f"[{status}] {title}" + (f" -> {'; '.join(issues)}" if issues else ""))


def main():
    settings = Settings()
    task = RefundTask()
    print("== 静态门控 ==")
    show("空提示词", basic_issues(task, "old", "   ", FakeStore(), settings))
    show("长度超限", basic_issues(task, "old", "只输出 JSON tool " + "x" * 5000, FakeStore(), settings))
    show("契约缺失（无 JSON/tool）", basic_issues(task, "old", "随便判断即可", FakeStore(), settings))
    show(
        "重复版本",
        basic_issues(
            task, "old", '只输出 JSON {"tool": "x"}',
            FakeStore(['只输出 JSON {"tool": "x"}']), settings,
        ),
    )

    print("\n== 分数门控 ==")
    base = make_eval([("refund_request", "transfer_to_human", False)] * 60)
    small_gain = make_eval(
        [("refund_request", "transfer_to_human", False)] * 59
        + [("refund_request", "refund_request", True)]
    )
    show("提升不足（1/60 < 2%）", score_issues(base, small_gain, settings)[0])

    best = make_eval(
        [("refund_request", "refund_request", True)] * 10
        + [("transfer_to_human", "transfer_to_human", True)] * 10
    )
    regressed = make_eval(
        [("refund_request", "refund_request", True)] * 6
        + [("refund_request", "transfer_to_human", False)] * 4
        + [("transfer_to_human", "transfer_to_human", True)] * 10
    )
    show("回归过多 / 类 recall 下降", score_issues(best, regressed, settings)[0])

    print("\n== canary 契约 ==")
    bad = make_eval(
        [("refund_request", "refund_request", True)] * 11
        + [("refund_request", "cancel_order", False)]
    )
    show("canary 未全过", canary_issues(bad, settings))
    good = make_eval([("refund_request", "refund_request", True)] * 12)
    show("canary 全过", canary_issues(good, settings))


if __name__ == "__main__":
    main()
