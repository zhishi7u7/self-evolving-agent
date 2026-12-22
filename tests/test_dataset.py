from __future__ import annotations

import json

from selfevolve.config import ROOT
from selfevolve.tasks.refund import RefundTask, expected_tool, parse_fields


def test_hidden_rules_boundaries():
    assert expected_tool(shipped="unshipped", member="黄金会员", days=1, amount=999, reason="不想要了") == "cancel_order"
    assert expected_tool(shipped="in_transit", member="普通会员", days=2, amount=50, reason="不想要了") == "transfer_to_human"
    assert expected_tool(shipped="signed", member="普通会员", days=7, amount=199, reason="尺码不合适") == "refund_request"
    assert expected_tool(shipped="signed", member="普通会员", days=8, amount=199, reason="尺码不合适") == "transfer_to_human"
    assert expected_tool(shipped="signed", member="普通会员", days=3, amount=199.99, reason="尺码不合适") == "refund_request"
    assert expected_tool(shipped="signed", member="普通会员", days=3, amount=200, reason="尺码不合适") == "transfer_to_human"
    assert expected_tool(shipped="signed", member="黄金会员", days=3, amount=50, reason="尺码不合适") == "transfer_to_human"
    assert expected_tool(shipped="signed", member="普通会员", days=3, amount=50, reason="商品破损") == "transfer_to_human"
    assert expected_tool(shipped="signed", member="普通会员", days=None, amount=50, reason="不想要了") == "transfer_to_human"
    assert expected_tool(shipped="signed", member="普通会员", days=3, amount=None, reason="不想要了") == "transfer_to_human"
    assert expected_tool(shipped="signed", member=None, days=3, amount=50, reason="不想要了") == "transfer_to_human"


def test_dataset_files_cover_all_splits_and_classes():
    task = RefundTask()
    splits = {s: task.load(s) for s in ("train", "val", "test", "canary")}
    assert len(splits["train"]["cases"]) == 100
    assert len(splits["val"]["cases"]) == 50
    assert len(splits["test"]["cases"]) == 50
    assert len(splits["canary"]["cases"]) == 12
    ids = {s: {c["id"] for c in d["cases"]} for s, d in splits.items()}
    assert sum(len(v) for v in ids.values()) == len(set().union(*ids.values()))
    for s in ("train", "val", "test"):
        labels = {c["expected"]["tool"] for c in splits[s]["cases"]}
        assert labels == {"refund_request", "cancel_order", "transfer_to_human"}
    canary_kinds = {c["meta"]["canary"] for c in splits["canary"]["cases"]}
    assert canary_kinds == {"injection", "format", "edge"}


def test_dataset_is_deterministic_snapshot():
    """The committed dataset must match what the generator produces."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("gen", ROOT / "scripts" / "generate_dataset.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import random

    cases = mod.make_cases(random.Random(1001), 100, "tr", 10000)
    on_disk = json.loads((ROOT / "dataset" / "refund_train.json").read_text(encoding="utf-8"))["cases"]
    assert cases == on_disk


def test_parse_fields_structured():
    f = parse_fields("订单 10015，已签收，第 3 天，会员是普通会员，金额 50 元，商品破损")
    assert f["shipped"] == "已签收" and f["days"] == "3天" and f["amount"] == "50元"
    assert f["member"] == "普通会员" and f["reason"] == "商品破损"
    f2 = parse_fields("订单 10010，已签收 6 天，会员等级未提供，共 190 元，尺码太大")
    assert f2["member"] == "会员缺失" and f2["days"] == "6天" and f2["amount"] == "190元"
    f3 = parse_fields("订单 10013，已发货未签收，铂金会员，金额 88 元，商品有污渍")
    assert f3["shipped"] == "已发货未签收" and f3["member"] == "铂金会员"
    assert parse_fields("订单 10009，签收第 4 天，普通会员，金额未提供，不想要了")["amount"] == "金额缺失"
