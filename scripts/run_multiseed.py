#!/usr/bin/env python3
"""Run evolution across multiple dataset seeds and write results/multiseed.md.

Each seed has its own dataset files (suffix `_s2`, `_s3`, ...) produced by
prepare_dialogue_dataset.py / prepare_toolflow_dataset.py with `--test-mult 3`.
The quick protocol is kept: train 40 / val 18 / test 54 (all test cases), vote=1.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"

PLAN = [
    ("dialogue", "_s2", "s2"),
    ("dialogue", "_s3", "s3"),
    ("toolflow", "_s2", "s2"),
    ("toolflow", "_s3", "s3"),
]


def run_one(task: str, suffix: str, tag: str, rounds: int) -> dict:
    run_dir = RUNS / f"{task}_{tag}"
    if (run_dir / "summary.json").exists():
        print(f"[skip] {task} {tag} has summary.json", flush=True)
        return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    env = os.environ.copy()
    env["EVOLVE_DATA_SUFFIX"] = suffix
    env["EVOLVE_PATIENCE"] = "2"
    env["EVOLVE_CACHE_DIR"] = str(run_dir / "cache")
    if task == "toolflow":
        env["EVOLVE_PROMPT_MIN_LIMIT"] = "1800"
    cmd = [
        sys.executable, "-u", "-m", "selfevolve.evolver",
        "--task", task, "--backend", "openai", "--quick",
        "--rounds", str(rounds), "--vote", "1",
        "--run-dir", str(run_dir), "--test-size", "54", "--val-size", "18",
        "--budget-calls", "1200",
    ]
    print(f"[run] {task} {tag}: {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, cwd=str(ROOT), env=env, check=True)
    return json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))


def main() -> None:
    rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 2
    rows = []
    for task, suffix, tag in PLAN:
        try:
            s = run_one(task, suffix, tag, rounds)
        except Exception as e:  # noqa: BLE001
            print(f"[fail] {task} {tag}: {e}", flush=True)
            continue
        acc = lambda sp: (s["final"][sp]["passed"], s["final"][sp]["total"]) if s.get("final", {}).get(sp) else (None, None)
        base = s["baseline"]["test"]
        fin = s["final"]["test"]
        rows.append({
            "task": task, "seed": tag,
            "baseline_test": base["accuracy"], "final_test": fin["accuracy"],
            "baseline_test_n": f"{base['passed']}/{base['total']}",
            "final_test_n": f"{fin['passed']}/{fin['total']}",
            "final_train": (s["final"]["train"]["passed"], s["final"]["train"]["total"]),
            "final_val": (s["final"]["val"]["passed"], s["final"]["val"]["total"]) if s["final"].get("val") else None,
            "final_canary": (s["final"]["canary"]["passed"], s["final"]["canary"]["total"]),
            "accepted": sum(1 for v in s["versions"] if v["accepted"]),
            "versions": len(s["versions"]),
            "calls": s["usage"].get("calls", 0),
        })

    lines = [
        "# 多种子实验（dialogue / toolflow，quick 协议：train 40 / val 18 / test 54，vote=1）",
        "",
        "| 任务 | seed | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ft = r["final_train"]
        fv = r["final_val"] or (None, None)
        fc = r["final_canary"]
        fv_s = f"{fv[0]}/{fv[1]}" if fv[0] is not None else "-"
        lines.append(
            f"| {r['task']} | {r['seed']} | {r['baseline_test']*100:.1f}% ({r['baseline_test_n']}) | "
            f"**{r['final_test']*100:.1f}%** ({r['final_test_n']}) | {ft[0]}/{ft[1]} | {fv_s} | "
            f"{fc[0]}/{fc[1]} | {r['accepted']}/{r['versions']} | {r['calls']} |"
        )
    # summary per task
    lines.append("")
    for task in ("dialogue", "toolflow"):
        rs = [r for r in rows if r["task"] == task]
        if not rs:
            continue
        n = len(rs)
        b = sum(r["baseline_test"] for r in rs) / n
        f = sum(r["final_test"] for r in rs) / n
        bsd = (sum((r["baseline_test"] - b) ** 2 for r in rs) / max(1, n - 1)) ** 0.5 if n > 1 else 0.0
        fsd = (sum((r["final_test"] - f) ** 2 for r in rs) / max(1, n - 1)) ** 0.5 if n > 1 else 0.0
        lines.append(f"- {task}: baseline test {b*100:.1f}% ± {bsd*100:.1f}%，final test {f*100:.1f}% ± {fsd*100:.1f}%（n={n}）")
    out = RESULTS / "multiseed.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
