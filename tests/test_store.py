from __future__ import annotations

from selfevolve.store import RunStore


def _entry(i, prompt, accepted=True):
    return {"id": i, "prompt": prompt, "hash": f"h{i}", "accepted": accepted}


def test_record_and_reload(tmp_path):
    store = RunStore(tmp_path / "run", "refund", {"model": "m"})
    store.record(_entry(0, "prompt zero"), {"train": {"accuracy": 0.5}})
    store.record(_entry(1, "prompt one", accepted=False))
    assert (tmp_path / "run" / "prompts" / "v000.txt").read_text(encoding="utf-8") == "prompt zero"
    assert (tmp_path / "run" / "evals" / "v000_train.json").exists()

    store2 = RunStore(tmp_path / "run", "refund", {"model": "m"})
    assert store2.load() is True
    assert [v["id"] for v in store2.versions] == [0, 1]
    assert store2.load_details(0, "train")["accuracy"] == 0.5


def test_seen_before_exact_and_similar(tmp_path):
    store = RunStore(tmp_path / "run", "refund", {})
    store.record(_entry(0, "你是客服助手，只输出 JSON"))
    assert store.seen_before("你是客服助手，只输出 JSON", 0.95) is True
    assert store.seen_before("完全不同的提示词", 0.95) is False


def test_seen_before_distinguishes_tools_component(tmp_path):
    store = RunStore(tmp_path / "run", "refund", {})
    store.record({"id": 0, "prompt": "同一提示词", "tools": "旧工具描述", "hash": "h0"})
    assert store.seen_before("同一提示词", 0.95, "旧工具描述") is True
    assert store.seen_before("同一提示词", 0.95, "新工具描述") is False
