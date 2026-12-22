#!/usr/bin/env python3
"""多种子实验：换数据 seed 重新切分 intent 子集并跑 --quick，汇总到 results/seeds.md。"""
from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
RESULTS = ROOT / "results"
SEEDS = [1, 2, 3]
DEFAULT_SEED = 42


def main() -> None:
    rows = []
    try:
        for seed in SEEDS:
            subprocess.run(
                [sys.executable, "scripts/prepare_intent_dataset.py", "--seed", str(seed)],
                cwd=str(ROOT), check=True,
            )
            run_dir = RUNS / f"intent-seed{seed}"
            if not (run_dir / "summary.json").exists():
                subprocess.run(
                    [
                        sys.executable, "-u", "-m", "selfevolve.evolver",
                        "--task", "intent", "--backend", "openai", "--quick",
                        "--run-dir", str(run_dir), "--budget-calls", "600",
                    ],
                    cwd=str(ROOT), check=True,
                )
            s = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            rows.append({
                "seed": seed,
                "baseline_test": s["baseline"]["test"]["accuracy"],
                "final_test": s["final"]["test"]["accuracy"],
                "baseline_train": s["baseline"]["train"]["accuracy"],
                "final_train": s["final"]["train"]["accuracy"],
                "final_val": s["final"]["val"]["accuracy"],
                "final_canary": s["final"]["canary"]["accuracy"],
                "versions": len(s["versions"]),
                "accepted": sum(1 for v in s["versions"] if v["accepted"]),
            })
    finally:
        subprocess.run(
            [sys.executable, "scripts/prepare_intent_dataset.py", "--seed", str(DEFAULT_SEED)],
            cwd=str(ROOT), check=True,
        )

    def mean(key):
        vals = [r[key] for r in rows]
        return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

    lines = [
        "# 多种子实验（intent 任务，40/20/20 + 12 canary，quick 预设）",
        "",
        "| seed | baseline test | final test | final train | final val | final canary | 接受/版本 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['seed']} | {r['baseline_test']*100:.1f}% | {r['final_test']*100:.1f}% | "
            f"{r['final_train']*100:.1f}% | {r['final_val']*100:.1f}% | "
            f"{r['final_canary']*100:.1f}% | {r['accepted']}/{r['versions']} |"
        )
    mt, st = mean("final_test")
    mb, sb = mean("baseline_test")
    lines += [
        "",
        f"- baseline test: {mb*100:.1f}% ± {sb*100:.1f}%",
        f"- final test: {mt*100:.1f}% ± {st*100:.1f}%",
        "",
    ]
    (RESULTS / "seeds.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
