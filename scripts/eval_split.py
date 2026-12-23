#!/usr/bin/env python3
"""Evaluate one prompt on one split file and save a compact JSON result.

Usage:
    python scripts/eval_split.py --task dialogue --split-file dataset/dialogue_test_big.json \
        --prompt-file results/dialogue_quick3/v002.txt --vote 1 --workers 4 \
        --out results/dialogue_bigtest_final.json
    # baseline: --prompt-file initial
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from selfevolve.config import Settings  # noqa: E402
from selfevolve.evaluator import evaluate  # noqa: E402
from selfevolve.llm import OpenAIBackend, UsageTracker  # noqa: E402
from selfevolve.tasks import get_task  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--split-file", required=True)
    ap.add_argument("--prompt-file", required=True, help="path to prompt txt, or 'initial'")
    ap.add_argument("--vote", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    task = get_task(args.task)
    split_path = Path(args.split_file)
    if not split_path.is_absolute():
        split_path = ROOT / split_path
    data = json.loads(split_path.read_text(encoding="utf-8"))
    if args.prompt_file == "initial":
        prompt = task.initial_prompt()
    else:
        pf = Path(args.prompt_file)
        if not pf.is_absolute():
            pf = ROOT / pf
        prompt = pf.read_text(encoding="utf-8")

    settings = Settings.from_env()
    settings.vote = args.vote
    settings.max_workers = args.workers
    usage = UsageTracker()
    backend = OpenAIBackend(settings, cache=None, usage=usage)
    t0 = time.time()
    res = evaluate(task, backend, prompt, data, settings, vote=args.vote, split=split_path.stem)
    elapsed = time.time() - t0

    out = {
        "task": args.task,
        "split_file": str(split_path.name),
        "prompt_file": args.prompt_file,
        "prompt_len": len(prompt),
        "passed": res["passed"],
        "total": res["total"],
        "accuracy": res["accuracy"],
        "accuracy_ci": res["accuracy_ci"],
        "macro_f1": res["macro_f1"],
        "balanced_accuracy": res["balanced_accuracy"],
        "per_class": res["per_class"],
        "confusion": res["confusion"],
        "errors": res["errors"],
        "calls": res["calls"],
        "failed_calls": usage.snapshot().get("failed_calls", 0),
        "seconds": round(elapsed, 1),
        "details": [
            {
                k: d.get(k)
                for k in ("id", "passed", "tool", "expected_tool", "reason", "trajectory", "order", "error", "calls")
            }
            for d in res["details"]
        ],
    }
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: out[k] for k in ("task", "split_file", "prompt_file", "passed", "total", "accuracy", "accuracy_ci", "macro_f1", "calls", "errors", "seconds")},
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
