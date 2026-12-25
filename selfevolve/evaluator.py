from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .llm import Backend, LLMError
from .metrics import compute_metrics
from .util import digest


class EvaluationError(RuntimeError):
    """Too many failed calls in an evaluation; the round must be retried or voided."""


def _one_call(task, backend: Backend, messages: list[dict]) -> dict:
    raw = ""
    err = ""
    for _ in range(3):
        try:
            raw = backend.chat(messages, temperature=0.0, max_tokens=3000, reasoning_effort="none")
        except LLMError as e:
            err = str(e)
            raw = ""
            continue
        tool = task.parse_tool(raw)
        if tool:
            return {"raw": raw, "ok": True, "tool": tool, "error": ""}
        err = "unparseable"
    return {"raw": raw, "ok": False, "tool": "", "error": err}


def _decide(task, backend: Backend, messages: list[dict], votes: int) -> dict:
    """Adaptive majority vote: 2 calls agree -> stop; disagreement/failure -> 3rd (and 4th on tie)."""
    votes = max(1, votes)
    results: list[dict] = []

    def add() -> None:
        results.append(_one_call(task, backend, messages))

    if votes == 1:
        add()
    else:
        add()
        add()
        ok = [r for r in results if r["ok"]]
        agreed = len(ok) == 2 and ok[0]["tool"] == ok[1]["tool"]
        if not agreed:
            add()
            counts = Counter(r["tool"] for r in results if r["ok"])
            if counts:
                top = counts.most_common(2)
                if len(top) > 1 and top[0][1] == top[1][1]:
                    add()

    ok = [r for r in results if r["ok"]]
    uncertain = False
    if not ok:
        last = results[-1] if results else {"raw": "", "error": "no result"}
        return {
            "ok": False,
            "tool": "",
            "raw": last.get("raw", ""),
            "calls": len(results),
            "uncertain": False,
            "error": last.get("error", ""),
        }

    counts = Counter(r["tool"] for r in ok)
    best_count = max(counts.values())
    tied = [t for t, c in counts.items() if c == best_count]
    if len(tied) > 1:
        uncertain = True
    winner = tied[0]
    rep = next(r["raw"] for r in ok if r["tool"] == winner)
    return {
        "ok": True,
        "tool": winner,
        "raw": rep,
        "calls": len(results),
        "uncertain": uncertain,
        "error": "",
    }


def _episode(task, backend: Backend, prompt: str, tools_desc: str, case: dict, max_steps: int) -> dict:
    """Run one multi-step tool-calling episode for a case.

    The task supplies build_messages / parse_call / step / is_final.  The loop appends the
    assistant's tool call and a TOOL RESULT user message, until a final action tool is called
    or max_steps is reached.
    """
    messages = task.build_messages(prompt, tools_desc, case["text"])
    ctx: dict = {}
    trajectory: list[str] = []
    steps: list[dict] = []
    calls = 0
    raw = ""
    final = ""
    error = ""
    bad = False
    for _ in range(max_steps):
        call = None
        for _attempt in range(3):
            try:
                raw = backend.chat(messages, temperature=0.0, max_tokens=2000, reasoning_effort="none")
                calls += 1
            except LLMError as e:
                error = str(e)
                calls += 1
                continue
            call = task.parse_call(raw)
            if call:
                error = ""
                break
            error = "unparseable"
        if not call:
            break
        name = call["tool"]
        result = task.step(case, call, ctx)
        trajectory.append(name)
        steps.append({"tool": name, "args": call.get("args") or {}, "result": result})
        if not result.get("ok", True):
            bad = True
        if task.is_final(name):
            final = name
            break
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": "TOOL RESULT: " + json.dumps(result, ensure_ascii=False)})
    else:
        error = error or "max steps exceeded"
    if not final and not error:
        error = "no final action"
    return {
        "ok": bool(final) and not error,
        "tool": final,
        "raw": raw,
        "calls": calls,
        "trajectory": trajectory,
        "steps": steps,
        "bad": bad,
        "error": error,
    }


def _decide_episode(task, backend: Backend, prompt: str, tools_desc: str, case: dict, votes: int) -> dict:
    """Adaptive majority vote over episodes, keyed on the final action tool."""
    votes = max(1, votes)
    max_steps = int(getattr(task, "max_steps", 5))
    results: list[dict] = []

    def add() -> None:
        results.append(_episode(task, backend, prompt, tools_desc, case, max_steps))

    if votes == 1:
        add()
    else:
        add()
        add()
        ok = [r for r in results if r["ok"]]
        agreed = len(ok) == 2 and ok[0]["tool"] == ok[1]["tool"]
        if not agreed:
            add()
            counts = Counter(r["tool"] for r in results if r["ok"])
            if counts:
                top = counts.most_common(2)
                if len(top) > 1 and top[0][1] == top[1][1]:
                    add()
    ok = [r for r in results if r["ok"]]
    if not ok:
        last = results[-1]
        return {
            **last,
            "ok": False,
            "tool": "",
            "calls": sum(r["calls"] for r in results),
            "uncertain": False,
        }
    counts = Counter(r["tool"] for r in ok)
    best = max(counts.values())
    tied = [t for t, c in counts.items() if c == best]
    winner = tied[0]
    cands = [r for r in ok if r["tool"] == winner]
    rep = next((r for r in cands if not r.get("bad")), cands[0])
    return {
        **rep,
        "calls": sum(r["calls"] for r in results),
        "uncertain": len(tied) > 1,
    }


def _budget_exhausted(settings, backend: Backend) -> bool:
    usage = getattr(backend, "usage", None)
    if usage is None:
        return False
    u = usage.snapshot()
    if settings.budget_calls and u["calls"] >= settings.budget_calls:
        return True
    if settings.budget_tokens and u["total_tokens"] >= settings.budget_tokens:
        return True
    return False


def evaluate(task, backend: Backend, prompt: str, data: dict, settings, vote: int | None = None,
             split: str = "", tools_desc: str | None = None) -> dict:
    votes = settings.vote if vote is None else vote
    tools_desc = task.tools_description(data) if tools_desc is None else tools_desc
    multi_step = bool(getattr(task, "multi_step", False))

    def run(case: dict) -> dict:
        # final test runs once at the end: let it finish even if the budget is already spent
        if split != "test" and _budget_exhausted(settings, backend):
            raise EvaluationError("预算用尽")
        if multi_step:
            dec = _decide_episode(task, backend, prompt, tools_desc, case, votes)
            d = task.score_episode(case, dec)
            d["error"] = not dec["ok"]
            d["uncertain"] = dec["uncertain"]
            d["calls"] = dec["calls"]
            d["raw"] = (dec["raw"] or "")[:500]
            d["trajectory"] = dec["trajectory"]
            return d
        messages = task.build_messages(prompt, tools_desc, case["text"])
        dec = _decide(task, backend, messages, votes)
        d = task.score_case(case, dec["raw"], dec["tool"])
        d["error"] = not dec["ok"]
        d["uncertain"] = dec["uncertain"]
        d["calls"] = dec["calls"]
        d["raw"] = (dec["raw"] or "")[:500]
        return d

    with ThreadPoolExecutor(max_workers=settings.max_workers) as ex:
        details = list(ex.map(run, data["cases"]))

    errors = sum(1 for d in details if d["error"])
    metrics = compute_metrics(details)
    result = {
        "prompt_hash": digest(prompt),
        "split": split,
        "vote": votes,
        "errors": errors,
        "uncertain": sum(1 for d in details if d["uncertain"]),
        "calls": sum(d["calls"] for d in details),
        **metrics,
        "details": details,
    }
    if errors / max(1, len(details)) > settings.max_error_rate:
        raise EvaluationError(
            f"{errors}/{len(details)} 次评测调用失败，超过阈值 {settings.max_error_rate:.0%}"
        )
    return result
