from __future__ import annotations


def objective_vector(entry: dict) -> tuple:
    """Maximise val accuracy, val macro-F1, train accuracy; minimise prompt length."""
    val = entry.get("val") or {}
    train = entry.get("train") or {}
    return (
        float(val.get("accuracy") or 0.0),
        float(val.get("macro_f1") or 0.0),
        float(train.get("accuracy") or 0.0),
        -float(entry.get("length") or 0),
    )


def dominates(a: tuple, b: tuple) -> bool:
    return all(x >= y for x, y in zip(a, b)) and any(x > y for x, y in zip(a, b))


def pareto_front(entries: list[dict]) -> list[dict]:
    vectors = [(e, objective_vector(e)) for e in entries]
    front = []
    for e, v in vectors:
        if any(
            dominates(v2, v)
            for e2, v2 in vectors
            if e2.get("id") != e.get("id")
        ):
            continue
        front.append(e)
    return front
