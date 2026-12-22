from __future__ import annotations

import random
from dataclasses import dataclass, field

BLOCK_ORDER = ("role", "rules", "examples", "format", "safety")
BLOCK_TITLES = {
    "role": "角色",
    "rules": "规则",
    "examples": "示例",
    "format": "输出格式",
    "safety": "安全约束",
}


@dataclass
class PromptDoc:
    """A prompt as editable blocks, so mutations and crossover can work at block level."""

    blocks: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_prompt(cls, prompt: str) -> "PromptDoc":
        return cls({"body": (prompt or "").strip()})

    @classmethod
    def from_json(cls, data: dict) -> "PromptDoc":
        blocks = data.get("blocks")
        if isinstance(blocks, dict) and blocks:
            clean = {str(k): str(v).strip() for k, v in blocks.items() if str(v).strip()}
            if clean:
                return cls(clean)
        return cls.from_prompt(str(data.get("prompt", "")))

    @classmethod
    def from_blocks(cls, blocks: dict | None, prompt: str = "") -> "PromptDoc":
        if blocks:
            clean = {str(k): str(v).strip() for k, v in blocks.items() if str(v).strip()}
            if clean:
                return cls(clean)
        return cls.from_prompt(prompt)

    def render(self) -> str:
        body = (self.blocks.get("body") or "").strip()
        sections: list[str] = []
        for name in BLOCK_ORDER:
            text = (self.blocks.get(name) or "").strip()
            if text:
                sections.append(f"## {BLOCK_TITLES.get(name, name)}\n{text}")
        for name, text in self.blocks.items():
            if name in BLOCK_ORDER or name == "body":
                continue
            text = (text or "").strip()
            if text:
                sections.append(f"## {name}\n{text}")
        if not sections:
            return body
        if body:
            sections.insert(0, body)
        return "\n\n".join(sections).strip()

    def is_structured(self) -> bool:
        return any(k != "body" for k in self.blocks)

    def to_json(self) -> dict:
        return {"blocks": dict(self.blocks)}


def crossover(a: PromptDoc, b: PromptDoc, rng: random.Random) -> PromptDoc:
    """Recombine blocks from two prompts. Shared blocks are taken from a or b at random;
    blocks unique to one side are kept. Body-only docs fall back to picking one whole body."""
    a_blocks = {k: v for k, v in a.blocks.items() if v.strip()}
    b_blocks = {k: v for k, v in b.blocks.items() if v.strip()}
    if not a_blocks or not b_blocks:
        return PromptDoc(dict(a_blocks or b_blocks))
    keys: list[str] = []
    for k in list(a_blocks) + list(b_blocks):
        if k not in keys:
            keys.append(k)
    if keys == ["body"]:
        return PromptDoc({"body": rng.choice([a_blocks["body"], b_blocks["body"]])})
    out: dict[str, str] = {}
    for k in keys:
        if k in a_blocks and k in b_blocks:
            out[k] = rng.choice([a_blocks[k], b_blocks[k]])
        elif k in a_blocks:
            out[k] = a_blocks[k]
        else:
            out[k] = b_blocks[k]
    return PromptDoc(out)
