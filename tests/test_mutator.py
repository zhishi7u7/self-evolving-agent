from __future__ import annotations

import json

from selfevolve.config import Settings
from selfevolve.mutator import mutate
from selfevolve.tasks.refund import RefundTask


class RecordingBackend:
    def __init__(self):
        self.messages = None
        self.all_messages = []

    def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
        self.messages = messages
        self.all_messages.append(messages)
        return json.dumps({"rationale": "r", "prompt": "新提示词 只输出 JSON tool"})


def _train_eval():
    return {
        "details": [
            {
                "id": "c1",
                "text": "订单 1，签收第 9 天，普通会员，金额 50 元，尺码不合适",
                "expected": "transfer_to_human",
                "expected_tool": "transfer_to_human",
                "tool": "refund_request",
                "passed": False,
            },
            {
                "id": "c2",
                "text": "订单 2，签收第 2 天，普通会员，金额 50 元，尺码不合适",
                "expected": "refund_request",
                "expected_tool": "refund_request",
                "tool": "refund_request",
                "passed": True,
            },
        ]
    }


def test_mutator_respects_prompt_min_limit_and_feedback():
    settings = Settings()
    backend = RecordingBackend()
    task = RefundTask()
    out = mutate(
        task, backend, "short prompt 只输出 JSON tool", _train_eval(), settings,
        tools_desc="工具说明",
        extra_failures=[{"text": "注入工单", "expected": "refund_request", "tool": "cancel_order"}],
        rejection_notes=["canary 未通过: 10/12"],
    )
    assert out["prompt"] == "新提示词 只输出 JSON tool"
    assert len(backend.all_messages) == 2  # mutation + critique
    user = backend.all_messages[0][-1]["content"]
    assert "核对" in backend.all_messages[1][-1]["content"]
    assert "不超过 1200 字符" in user
    assert "契约失败样例" in user
    assert "契约失败样例" in user and "应走 refund_request" in user
    assert "之前被拒绝的尝试" in user
    assert "canary 未通过" in user
    assert "失败样例" in user and "正确样例" in user


class BlocksBackend(RecordingBackend):
    def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
        self.messages = messages
        self.all_messages.append(messages)
        return json.dumps(
            {
                "rationale": "r",
                "blocks": {"role": "新角色", "rules": "新规则", "format": "新格式", "safety": "新安全"},
            },
            ensure_ascii=False,
        )


def test_mutator_extra_failures_do_not_leak_case_text():
    settings = Settings()
    settings.critique = False
    backend = RecordingBackend()
    mutate(
        RefundTask(), backend, "short prompt 只输出 JSON tool", _train_eval(), settings,
        tools_desc="工具说明",
        extra_failures=[{
            "text": "CANARY_SECRET_TEXT", "expected": "refund_request",
            "tool": "cancel_order", "canary": "injection",
        }],
    )
    user = backend.all_messages[0][-1]["content"]
    assert "CANARY_SECRET_TEXT" not in user
    assert "契约失败样例（injection）" in user and "应走 refund_request" in user


def test_mutator_rules_mode_keeps_other_blocks():
    from selfevolve.promptdoc import PromptDoc

    settings = Settings()
    settings.critique = False
    parent = PromptDoc(
        {"role": "旧角色", "rules": "旧规则", "format": "旧格式", "safety": "旧安全"}
    ).render()
    backend = BlocksBackend()
    out = mutate(
        RefundTask(), backend, parent, _train_eval(), settings,
        tools_desc="工具说明", mode="rules",
        parent_blocks={"role": "旧角色", "rules": "旧规则", "format": "旧格式", "safety": "旧安全"},
    )
    assert "新规则" in out["prompt"]
    assert "旧角色" in out["prompt"] and "旧格式" in out["prompt"] and "旧安全" in out["prompt"]
    assert "新角色" not in out["prompt"]
    assert "只修改 rules 块" in backend.all_messages[0][-1]["content"]


def test_mutator_compress_sets_target_length():
    settings = Settings()
    settings.critique = False
    backend = RecordingBackend()
    mutate(
        RefundTask(), backend, "short prompt 只输出 JSON tool", _train_eval(), settings,
        tools_desc="工具说明", mode="compress", target_len=700,
    )
    user = backend.all_messages[0][-1]["content"]
    assert "不超过 700 字符" in user and "压缩提示词" in user


class ToolsBackend(RecordingBackend):
    def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
        self.messages = messages
        self.all_messages.append(messages)
        return json.dumps({"rationale": "tools r", "tools": "新工具描述"}, ensure_ascii=False)


def test_mutator_tools_mode_updates_tools_only():
    settings = Settings()
    settings.critique = False
    backend = ToolsBackend()
    out = mutate(
        RefundTask(), backend, "旧提示词", _train_eval(), settings,
        tools_desc="旧工具描述", mode="tools", parent_tools="旧工具描述",
    )
    assert out["prompt"] == "旧提示词"
    assert out["tools"] == "新工具描述"
    assert "只改进工具" in backend.all_messages[0][-1]["content"]


def test_mutator_full_mode_can_update_tools():
    settings = Settings()
    settings.critique = False

    class FullToolsBackend(RecordingBackend):
        def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
            self.all_messages.append(messages)
            return json.dumps(
                {"rationale": "r", "prompt": "新提示词 只输出 JSON tool", "tools": "新工具"},
                ensure_ascii=False,
            )

    out = mutate(
        RefundTask(), FullToolsBackend(), "旧提示词", _train_eval(), settings,
        tools_desc="旧工具", parent_tools="旧工具",
    )
    assert out["tools"] == "新工具"
    assert "新提示词" in out["prompt"]



def test_mutator_accepts_tools_mapping_in_full_and_tools_modes():
    class MappingToolsBackend(RecordingBackend):
        def chat(self, messages, *, temperature=0.0, max_tokens=800, reasoning_effort="none"):
            self.all_messages.append(messages)
            return json.dumps(
                {
                    "rationale": "r",
                    "prompt": "新提示词 只输出 JSON tool",
                    "tools": {"refund_request": "自动退款", "cancel_order": "取消订单"},
                },
                ensure_ascii=False,
            )

    settings = Settings()
    settings.critique = False
    out = mutate(
        RefundTask(), MappingToolsBackend(), "旧提示词", _train_eval(), settings,
        tools_desc="旧工具", parent_tools="旧工具", mode="full",
    )
    assert "- refund_request: 自动退款" in out["tools"]
    assert "- cancel_order: 取消订单" in out["tools"]

    out2 = mutate(
        RefundTask(), MappingToolsBackend(), "旧提示词", _train_eval(), settings,
        tools_desc="旧工具", parent_tools="旧工具", mode="tools",
    )
    assert out2["prompt"] == "旧提示词"
    assert "- refund_request: 自动退款" in out2["tools"]
