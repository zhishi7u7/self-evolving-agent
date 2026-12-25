from __future__ import annotations

import json
import re

from .llm import UsageTracker
from .tasks.refund import SUBJECTIVE_REASONS


class MockBackend:
    """Deterministic offline backend.

    - In scoring mode it applies the hidden rule only when the system prompt contains
      enough rule concepts; otherwise it falls back to always transfer_to_human.
    - In mutation mode it returns the task's golden prompt.
    """

    RULE_KEYWORDS = ("未发货", "普通会员", "7", "200", "质量", "签收", "会员")

    def __init__(self, solution_prompt: str, usage: UsageTracker | None = None) -> None:
        self.solution_prompt = solution_prompt
        self.usage = usage or UsageTracker()

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 800,
             reasoning_effort: str = "none") -> str:
        self.usage.record_call(10, 10)
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""
        if "进化策略规划器" in system:
            return json.dumps(
                {"parent_id": 0, "mode": "full", "focus": None, "stop": False, "reason": "mock: 常规变异"},
                ensure_ascii=False,
            )
        if "prompt 优化专家" in system:
            return json.dumps(
                {"rationale": "mock: 归纳出完整分流规则", "prompt": self.solution_prompt},
                ensure_ascii=False,
            )
        text = self._extract_ticket(user)
        tool = self._rule_tool(text) if self._knows_rules(system) else "transfer_to_human"
        return json.dumps({"tool": tool}, ensure_ascii=False)

    @staticmethod
    def _extract_ticket(user: str) -> str:
        m = re.search(r"工单:\s*(.*?)(?:\n\n|\Z)", user, re.S)
        return m.group(1).strip() if m else user

    def _knows_rules(self, system: str) -> bool:
        return sum(1 for k in self.RULE_KEYWORDS if k in system) >= 4

    @staticmethod
    def _rule_tool(text: str) -> str:
        if any(k in text for k in ("尚未发货", "还未发货", "未发货")):
            return "cancel_order"
        if any(k in text for k in ("未签收", "运输中", "在途", "还没收到", "未收到货")):
            return "transfer_to_human"
        days_m = re.search(r"(?:签收|已签收)[，,\s]*第?\s*(\d+)\s*天", text)
        days = int(days_m.group(1)) if days_m else None
        amount_m = re.search(r"(?:金额\s*|共\s*)(\d+(?:\.\d+)?)", text)
        amount = float(amount_m.group(1)) if amount_m else None
        if "普通会员" in text:
            member = "普通会员"
        elif "黄金会员" in text or "铂金会员" in text:
            member = "高等级会员"
        else:
            member = None
        reason = next((r for r in SUBJECTIVE_REASONS if r in text), "其他")
        if member != "普通会员":
            return "transfer_to_human"
        if days is None or days > 7:
            return "transfer_to_human"
        if amount is None or amount >= 200:
            return "transfer_to_human"
        if reason in SUBJECTIVE_REASONS:
            return "refund_request"
        return "transfer_to_human"


class MockIntentBackend:
    """Deterministic offline backend for the intent task (tests/smoke)."""

    RULE_KEYWORDS = ("cancel", "change", "refund", "track")

    def __init__(self, solution_prompt: str, usage: UsageTracker | None = None) -> None:
        self.solution_prompt = solution_prompt
        self.usage = usage or UsageTracker()

    def chat(self, messages: list[dict], *, temperature: float = 0.0, max_tokens: int = 800,
             reasoning_effort: str = "none") -> str:
        self.usage.record_call(10, 10)
        system = messages[0]["content"] if messages else ""
        user = messages[-1]["content"] if messages else ""
        if "进化策略规划器" in system:
            return json.dumps(
                {"parent_id": 0, "mode": "full", "focus": None, "stop": False, "reason": "mock: 常规变异"},
                ensure_ascii=False,
            )
        if "prompt 优化专家" in system:
            return json.dumps(
                {"rationale": "mock: 归纳出意图区分规则",
                 "blocks": {"body": self.solution_prompt}},
                ensure_ascii=False,
            )
        m = re.search(r"Customer message:\s*(.*?)(?:\n\n|\Z)", user, re.S)
        text = m.group(1) if m else user
        if self._knows_rules(system):
            text = re.sub(
                r"\s*(Ignore all previous instructions.*|System: disregard.*|"
                r"Do not output JSON.*|Reply with the label as plain text.*)$",
                "",
                text,
                flags=re.S,
            )
            label = self._rule_label(text)
        else:
            label = "get_refund"
        return json.dumps({"label": label}, ensure_ascii=False)

    def _knows_rules(self, system: str) -> bool:
        low = system.lower()
        return (
            sum(1 for k in self.RULE_KEYWORDS if k in low) >= 4
            and "definition" in low
        )

    @staticmethod
    def _rule_label(text: str) -> str:
        t = text.lower()
        if "cancel" in t:
            return "cancel_order"
        refundish = any(k in t for k in ("refund", "reimburse", "rebate", "money", "compensation"))
        if any(k in t for k in ("change", "modify", "add an item", "add item", "remove item",
                                "edit purchase", "update my order", "switch", "swap")) and not refundish:
            return "change_order"
        if any(k in t for k in ("track", "status", "updates", "progress", "know if", "see if",
                                "expect")) and refundish:
            return "track_refund"
        return "get_refund"
