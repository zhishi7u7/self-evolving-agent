from __future__ import annotations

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


def evaluate(task, backend: Backend, prompt: str, data: dict, settings, vote: int | None = None,
             split: str = "") -> dict:
    votes = settings.vote if vote is None else vote
    tools_desc = task.tools_description(data)

    def run(case: dict) -> dict:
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
