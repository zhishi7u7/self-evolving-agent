from __future__ import annotations

import math
from collections import Counter


def wilson_ci(passed: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = passed / total
    denom = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def compute_metrics(details: list[dict]) -> dict:
    """Compute accuracy, per-class precision/recall/F1, macro-F1, balanced accuracy, confusion."""
    total = len(details)
    passed = sum(1 for d in details if d["passed"])
    labels = sorted({d["expected_tool"] for d in details})
    per_class: dict[str, dict] = {}
    for label in labels:
        tp = sum(1 for d in details if d["expected_tool"] == label and d["tool"] == label)
        fp = sum(1 for d in details if d["expected_tool"] != label and d["tool"] == label)
        fn = sum(1 for d in details if d["expected_tool"] == label and d["tool"] != label)
        support = tp + fn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
            "predicted": tp + fp,
        }
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(per_class) if per_class else 0.0
    balanced_acc = sum(v["recall"] for v in per_class.values()) / len(per_class) if per_class else 0.0
    confusion = {
        label: dict(Counter(d["tool"] or "<empty>" for d in details if d["expected_tool"] == label))
        for label in labels
    }
    lo, hi = wilson_ci(passed, total)
    return {
        "total": total,
        "passed": passed,
        "accuracy": round(passed / total, 4) if total else 0.0,
        "accuracy_ci": [round(lo, 4), round(hi, 4)],
        "macro_f1": round(macro_f1, 4),
        "balanced_accuracy": round(balanced_acc, 4),
        "per_class": per_class,
        "confusion": confusion,
    }


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value from discordant pair counts (b = new right/old wrong, c = new wrong/old right)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, p)
