#!/usr/bin/env python3
"""DSPy GEPA baseline on the same task / splits / metric as selfevolve.

Compares a standard prompt optimizer (GEPA) against the self-evolving agent:
same model, same train/val/test splits, same accuracy metric, same starting
instruction (the task's INITIAL_PROMPT).  Only the instruction is optimized.

Usage:
    python scripts/gepa_baseline.py --task intent --max-calls 250 --threads 2
    python scripts/gepa_baseline.py --task dialogue --max-calls 250 --threads 2
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import dspy  # noqa: E402

from selfevolve.config import Settings  # noqa: E402
from selfevolve.tasks import get_task  # noqa: E402

FIELD = {
    "intent": ("customer_message", "label", "one of: cancel_order, change_order, get_refund, track_refund"),
    "dialogue": ("conversation", "action", "one of: cancel_order, issue_refund, issue_replacement, ask_clarification, escalate_human, deny"),
}
PATTERN = {
    "intent": r"(cancel_order|change_order|get_refund|track_refund)",
    "dialogue": r"(cancel_order|issue_refund|issue_replacement|ask_clarification|escalate_human|deny)",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="intent", choices=sorted(FIELD))
    ap.add_argument("--max-calls", type=int, default=250)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    in_field, out_field, out_desc = FIELD[args.task]
    pat = PATTERN[args.task]

    def norm(label: str) -> str:
        s = str(label or "").strip().lower()
        m = re.search(pat, s)
        return m.group(1) if m else s

    settings = Settings.from_env()
    api_key = settings.require_api_key()
    task = get_task(args.task)

    train = task.load("train")
    val = task.load("val")
    test = task.load("test")

    dspy.configure_cache(enable_disk_cache=False, enable_memory_cache=False)

    calls = {"n": 0, "fail": 0}

    class CountingLM(dspy.LM):
        def __call__(self, *a, **kw):
            last = None
            for attempt in range(5):
                try:
                    calls["n"] += 1
                    return super().__call__(*a, **kw)
                except Exception as e:  # rate limit / transient error -> backoff
                    last = e
                    calls["fail"] += 1
                    time.sleep(3.0 * (attempt + 1))
            raise last

    def make_lm(temp: float) -> CountingLM:
        return CountingLM(
            model="openai/" + settings.model,
            model_type="chat",
            api_base=settings.base_url,
            api_key=api_key,
            temperature=temp,
            max_tokens=4000,
            cache=False,
            num_retries=3,
        )

    lm = make_lm(0.0)
    reflection_lm = make_lm(1.0)
    if args.task == "dialogue":
        # transcripts + "JSON only" prompt: the JSON adapter matches the task format
        dspy.configure(lm=lm, adapter=dspy.JSONAdapter())
    else:
        dspy.configure(lm=lm)

    initial = task.initial_prompt()

    # build a signature with the right field names
    sig = dspy.make_signature(
        {in_field: dspy.InputField(desc="task input"), out_field: dspy.OutputField(desc=out_desc)},
        instructions=initial,
    )

    class Program(dspy.Module):
        def __init__(self):
            super().__init__()
            self.classify = dspy.Predict(sig)

        def forward(self, **kwargs):
            last = None
            for attempt in range(3):
                try:
                    return self.classify(**kwargs)
                except Exception as e:  # intermittent empty/tool-call responses
                    last = e
                    time.sleep(1.0)
            return dspy.Prediction(**{out_field: ""})

    def to_examples(split: dict) -> list:
        out = []
        for c in split["cases"]:
            expected = c["expected"].get(out_field) or c["expected"].get("label") or c["expected"].get("action")
            ex = dspy.Example(**{in_field: c["text"], out_field: expected}).with_inputs(in_field)
            out.append(ex)
        return out

    trainset = to_examples(train)
    valset = to_examples(val)

    def metric(gold, pred, trace=None, pred_name=None, pred_trace=None):
        got = norm(getattr(pred, out_field, ""))
        want = norm(getattr(gold, out_field, ""))
        ok = got == want
        if pred_name is not None:
            feedback = "Correct." if ok else f"Wrong: expected {want}, got {got or '?'}."
            return dspy.Prediction(score=1.0 if ok else 0.0, feedback=feedback)
        return 1.0 if ok else 0.0

    student = Program()

    def eval_test(program) -> float:
        correct = 0
        for c in test["cases"]:
            try:
                out = program(**{in_field: c["text"]})
                got = norm(getattr(out, out_field, ""))
            except Exception:
                got = ""
            want = c["expected"].get(out_field) or c["expected"].get("label") or c["expected"].get("action")
            correct += int(got == norm(want))
        return correct / len(test["cases"])

    t0 = time.time()
    base_test = eval_test(student)
    print(f"[{args.task}] baseline test = {base_test:.3f}", flush=True)

    log_dir = ROOT / "runs" / f"gepa_{args.task}"
    gepa = dspy.GEPA(
        metric=metric,
        max_metric_calls=args.max_calls,
        reflection_lm=reflection_lm,
        num_threads=args.threads,
        track_stats=True,
        log_dir=str(log_dir),
    )
    compiled = gepa.compile(student, trainset=trainset, valset=valset)

    final_test = eval_test(compiled)
    elapsed = time.time() - t0

    instruction = ""
    try:
        instruction = compiled.classify.signature.instructions
    except Exception:
        pass

    out_path = Path(args.out) if args.out else ROOT / "results" / f"gepa_{args.task}.json"
    result = {
        "task": args.task,
        "baseline_test": base_test,
        "final_test": final_test,
        "calls": calls["n"],
        "failed_calls": calls["fail"],
        "seconds": round(elapsed, 1),
        "max_calls": args.max_calls,
        "threads": args.threads,
        "final_instruction": instruction,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "final_instruction"}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
