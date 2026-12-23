from __future__ import annotations

from .metrics import mcnemar_exact


def basic_issues(task, old_prompt: str, new_prompt: str, store, settings) -> list[str]:
    """Static prompt checks: empty / length / task contract / duplicate."""
    if not new_prompt.strip():
        return ["空提示词"]
    issues: list[str] = []
    limit = max(int(len(old_prompt) * settings.prompt_max_growth) + 40, settings.prompt_min_limit)
    if len(new_prompt) > limit:
        issues.append(f"长度超限: {len(new_prompt)} > {limit}")
    issues.extend(task.contract_issues(new_prompt))
    if store.seen_before(new_prompt, settings.similarity_reject):
        issues.append("与历史版本重复或过于相似")
    return issues


def score_issues(best_train: dict, new_train: dict, settings) -> tuple[list[str], dict]:
    """Monotone gate: gain, paired significance, regression tolerance, per-class floors."""
    issues: list[str] = []
    gain = new_train["accuracy"] - best_train["accuracy"]
    stats: dict = {"gain": round(gain, 4)}
    if gain < settings.min_gain:
        issues.append(f"提升不足: gain={gain:+.3f} < {settings.min_gain}")

    old_by = {d["id"]: d for d in best_train.get("details", [])}
    regressions: list[str] = []
    improvements = 0
    for d in new_train.get("details", []):
        o = old_by.get(d["id"])
        if not o:
            continue
        if o["passed"] and not d["passed"]:
            regressions.append(d["id"])
        if not o["passed"] and d["passed"]:
            improvements += 1
    stats["improvements"] = improvements
    stats["regressions"] = len(regressions)
    stats["mcnemar_p"] = round(mcnemar_exact(improvements, len(regressions)), 4)
    if len(regressions) > settings.regression_tolerance:
        issues.append(
            f"回归过多({len(regressions)}>{settings.regression_tolerance}): {regressions[:10]}"
        )
    if settings.require_significance and stats["mcnemar_p"] > settings.significance_alpha:
        issues.append(f"提升不显著: p={stats['mcnemar_p']} > {settings.significance_alpha}")

    old_pc = best_train.get("per_class") or {}
    new_pc = new_train.get("per_class") or {}
    for label, old_m in old_pc.items():
        new_m = new_pc.get(label) or {}
        drop = old_m.get("recall", 0.0) - new_m.get("recall", 0.0)
        if drop > settings.class_recall_tolerance:
            issues.append(
                f"类别 {label} recall 下降 {drop:.3f} > {settings.class_recall_tolerance}"
            )
    old_macro = best_train.get("macro_f1", 0.0)
    new_macro = new_train.get("macro_f1", 0.0)
    if new_macro < old_macro - settings.macro_f1_tolerance:
        issues.append(f"macro-F1 下降 {old_macro - new_macro:.3f} > {settings.macro_f1_tolerance}")
    return issues, stats


def canary_issues(canary_eval: dict, settings) -> list[str]:
    details = canary_eval.get("details", [])
    if getattr(settings, "canary_contract_only", False):
        # hard gate only on contract cases (injection / format); policy-edge cases are diagnostic
        details = [d for d in details if d.get("canary") in ("injection", "format")]
        passed = sum(1 for d in details if d["passed"])
        total = len(details)
    else:
        passed = canary_eval["passed"]
        total = canary_eval["total"]
    rate = passed / max(1, total)
    if rate < settings.canary_required_pass:
        failed = [d["id"] for d in details if not d["passed"]][:10]
        return [f"canary 契约未通过: {passed}/{total} (失败: {failed})"]
    return []
