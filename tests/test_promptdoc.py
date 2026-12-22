from __future__ import annotations

import random

from selfevolve.promptdoc import PromptDoc, crossover


def test_render_blocks():
    doc = PromptDoc({"role": "角色", "rules": "规则A", "format": "只输出 JSON tool"})
    out = doc.render()
    assert "## 角色" in out and "规则A" in out and "## 输出格式" in out


def test_from_json_prompt_fallback():
    doc = PromptDoc.from_json({"prompt": "只有一段"})
    assert doc.render() == "只有一段"
    assert doc.is_structured() is False


def test_from_json_blocks():
    doc = PromptDoc.from_json({"blocks": {"role": "r", "rules": "x"}})
    assert doc.is_structured() is True
    assert doc.blocks["rules"] == "x"


def test_crossover_deterministic():
    a = PromptDoc({"role": "A角色", "rules": "A规则", "format": "F"})
    b = PromptDoc({"role": "B角色", "rules": "B规则", "format": "F"})
    c1 = crossover(a, b, random.Random(0))
    c2 = crossover(a, b, random.Random(0))
    assert c1.render() == c2.render()
    assert set(c1.blocks) == {"role", "rules", "format"}
    assert c1.blocks["role"] in ("A角色", "B角色")
    assert c1.blocks["format"] == "F"
