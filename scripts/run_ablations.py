#!/usr/bin/env python3
"""串行跑消融实验，汇总到 results/ablations.md。"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

ABLATIONS = {
    "full": {"env": {}, "args": []},
    "no_score_gate": {
        "env": {
            "EVOLVE_MIN_GAIN": "-1",
            "EVOLVE_MIN_GAIN_CASES": "0",
            "EVOLVE_REGRESSION_TOLERANCE": "999",
            "EVOLVE_CLASS_RECALL_TOLERANCE": "1.0",
            "EVOLVE_MACRO_F1_TOLERANCE": "1.0",
            "EVOLVE_PROBE_TOLERANCE": "999",
        },
        "args": [],
    },
    "no_canary": {"env": {"EVOLVE_CANARY_REQUIRED_PASS": "0"}, "args": []},
    "no_audit": {"env": {"EVOLVE_CRITIQUE": "0"}, "args": []},
    "vote1": {"env": {}, "args": ["--vote", "1"]},
}


def run_one(name: str, spec: dict) -> dict:
    run_dir = RUNS / f"ablation_{name}"
    if (run_dir / "summary.json").exists():
        print(f"[skip] {name} already has summary.json")
        return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["EVOLVE_CACHE_DIR"] = str(run_dir / "cache")  # fresh cache per ablation, no cross-run reuse
    env.update(spec["env"])
    cmd = [
        sys.executable, "-u", "-m", "selfevolve.evolver",
        "--task", "intent", "--backend", "openai", "--quick",
        "--run-dir", str(run_dir), "--budget-calls", "600",
        *spec["args"],
    ]
    print(f"[run] {name}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def fmt(x) -> str:
    return "-" if x is None else f"{x * 100:.1f}%"


def main() -> None:
    rows = []
    for name, spec in ABLATIONS.items():
        s = run_one(name, spec)
        accepted = sum(1 for v in s["versions"] if v["accepted"])
        rows.append({
            "name": name,
            "baseline_test": s["baseline"]["test"]["accuracy"],
            "final_test": s["final"]["test"]["accuracy"],
            "baseline_train": s["baseline"]["train"]["accuracy"],
            "final_train": s["final"]["train"]["accuracy"],
            "final_val": s["final"]["val"]["accuracy"],
            "final_canary": s["final"]["canary"]["accuracy"],
            "accepted": accepted,
            "versions": len(s["versions"]),
            "rounds": max(v["round"] for v in s["versions"]),
            "calls": s["usage"].get("calls", 0),
        })

    lines = [
        "# 消融实验（intent 任务，40/20/20 + 12 canary，quick 预设）",
        "",
        "| 配置 | baseline test | final test | final train | final val | final canary | 接受/版本 | 轮数 | 实际调用 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {fmt(r['baseline_test'])} | {fmt(r['final_test'])} | "
            f"{fmt(r['final_train'])} | {fmt(r['final_val'])} | {fmt(r['final_canary'])} | "
            f"{r['accepted']}/{r['versions']} | {r['rounds']} | {r['calls']} |"
        )
    lines.append("")
    (RESULTS / "ablations.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
