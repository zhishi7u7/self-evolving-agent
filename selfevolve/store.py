from __future__ import annotations

import json
import time
from pathlib import Path

from .util import digest, similarity, unified_diff


class RunStore:
    """Run directory persistence: history, prompts, eval details, state for resume."""

    def __init__(self, run_dir: Path, task_name: str, config_snapshot: dict) -> None:
        self.dir = Path(run_dir)
        self.task_name = task_name
        (self.dir / "prompts").mkdir(parents=True, exist_ok=True)
        (self.dir / "evals").mkdir(parents=True, exist_ok=True)
        self.history_path = self.dir / "history.json"
        self.state_path = self.dir / "state.json"
        self.config_path = self.dir / "config.json"
        self.versions: list[dict] = []
        if not self.config_path.exists():
            self.config_path.write_text(
                json.dumps(
                    {
                        "task": task_name,
                        "settings": config_snapshot,
                        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )

    def seen_before(self, prompt: str, threshold: float, tools: str = "") -> bool:
        h = digest(prompt + "\n" + (tools or ""))
        for v in self.versions:
            if v.get("hash") == h:
                return True
            if similarity(prompt, v.get("prompt") or "") > threshold and \
                    (tools or "") == (v.get("tools") or ""):
                return True
        return False

    def record(self, entry: dict, evals: dict | None = None) -> None:
        vid = entry["id"]
        (self.dir / "prompts" / f"v{vid:03d}.txt").write_text(
            entry.get("prompt", ""), encoding="utf-8"
        )
        for split, res in (evals or {}).items():
            if res is not None:
                self.save_details(f"v{vid:03d}_{split}", res)
        self.versions.append(entry)
        self._save_history()

    def save_details(self, name: str, res: dict) -> None:
        (self.dir / "evals" / f"{name}.json").write_text(
            json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load_details(self, vid: int, split: str) -> dict | None:
        path = self.dir / "evals" / f"v{vid:03d}_{split}.json"
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _save_history(self) -> None:
        self.history_path.write_text(
            json.dumps({"versions": self.versions}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self) -> bool:
        if not self.history_path.exists():
            return False
        data = json.loads(self.history_path.read_text(encoding="utf-8"))
        self.versions = data.get("versions", [])
        return bool(self.versions)

    def save_state(self, state: dict) -> None:
        self.state_path.write_text(
            json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def load_state(self) -> dict | None:
        if not self.state_path.exists():
            return None
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def diff(self, old_prompt: str, new_prompt: str) -> str:
        return unified_diff(old_prompt, new_prompt)
