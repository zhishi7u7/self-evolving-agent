from __future__ import annotations

from pathlib import Path


def _pct(x) -> str:
    if x is None:
        return "-"
    return f"{x * 100:.1f}%"


def _acc_ci(entry) -> str:
    if not entry:
        return "-"
    acc = entry.get("accuracy")
    if acc is None:
        return "-"
    ci = entry.get("accuracy_ci")
    if not ci:
        return _pct(acc)
    return f"{_pct(acc)} [{_pct(ci[0])}, {_pct(ci[1])}]"


def plot_curve(versions: list[dict], out_path: Path):
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:  # noqa: BLE001
        return None
    accepted = [
        v for v in versions
        if v.get("accepted") and v.get("train") and v.get("val")
    ]
    if not accepted:
        return None
    ids = [v["id"] for v in accepted]
    train = [v["train"]["accuracy"] * 100 for v in accepted]
    val = [v["val"]["accuracy"] * 100 for v in accepted]
    plt.figure(figsize=(9, 5))
    plt.plot(ids, train, "o-", label="train acc")
    plt.plot(ids, val, "s-", label="val acc")
    plt.xlabel("version")
    plt.ylabel("accuracy (%)")
    plt.title("Self-evolving agent: accuracy over versions")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    out_path = Path(out_path)
    plt.savefig(out_path, dpi=140)
    plt.close()
    return out_path


def render_report(summary: dict, versions: list[dict], settings_snapshot: dict,
                  dataset_stats: dict, usage: dict) -> str:
    lines: list[str] = []
    lines.append(f"# 自进化运行报告 — {summary['task']}")
    lines.append("")
    lines.append(f"- 运行目录: `{summary['run_dir']}`")
    lines.append(f"- 模型: `{settings_snapshot.get('model')}`")
    lines.append(
        f"- 投票次数: {settings_snapshot.get('vote')} | 并发: {settings_snapshot.get('max_workers')} | "
        f"beam: {settings_snapshot.get('beam_width')} | 每父节点候选: {settings_snapshot.get('candidates_per_parent')}"
    )
    lines.append("")

    lines.append("## 数据集")
    lines.append("")
    labels = sorted({k for s in dataset_stats.values() for k in s["per_class"]})
    lines.append("| split | total | " + " | ".join(labels) + " |")
    lines.append("|---|---|" + "---|" * len(labels))
    for split in ("train", "val", "test", "canary"):
        s = dataset_stats.get(split, {})
        counts = s.get("per_class", {})
        lines.append(
            f"| {split} | {s.get('total', 0)} | "
            + " | ".join(str(counts.get(label, 0)) for label in labels)
            + " |"
        )
    lines.append("")

    lines.append("## Baseline vs Final")
    lines.append("")
    lines.append("| split | baseline acc (95% CI) | final acc (95% CI) | baseline macro-F1 | final macro-F1 | baseline balanced | final balanced |")
    lines.append("|---|---|---|---|---|---|---|")
    for split in ("train", "val", "test", "canary"):
        b = summary["baseline"].get(split) or {}
        f = summary["final"].get(split) or {}
        lines.append(
            f"| {split} | {_acc_ci(b)} | {_acc_ci(f)} | "
            f"{b.get('macro_f1', '-')} | {f.get('macro_f1', '-')} | "
            f"{b.get('balanced_accuracy', '-')} | {f.get('balanced_accuracy', '-')} |"
        )
    lines.append("")

    final_test = summary["final"].get("test") or {}
    per_class = final_test.get("per_class") or {}
    if per_class:
        lines.append("## Final 模型在 test 上的 per-class 指标")
        lines.append("")
        lines.append("| class | precision | recall | f1 | support |")
        lines.append("|---|---|---|---|---|")
        for label in sorted(per_class):
            m = per_class[label]
            lines.append(
                f"| {label} | {m.get('precision')} | {m.get('recall')} | {m.get('f1')} | {m.get('support')} |"
            )
        lines.append("")

    lines.append("## 版本演进")
    lines.append("")
    lines.append("| id | round | parent | source | accepted | train | val | canary | len | audit | rationale |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for v in versions:
        train = (v.get("train") or {}).get("accuracy")
        val = (v.get("val") or {}).get("accuracy")
        canary = (v.get("canary") or {}).get("accuracy")
        rat = (v.get("rationale") or "").replace("|", "/").replace("\n", " ")[:80]
        audit = (v.get("audit_issues") or "").replace("|", "/").replace("\n", " ")[:60]
        lines.append(
            f"| {v.get('id')} | {v.get('round')} | {v.get('parent')} | {v.get('source', '')} | "
            f"{'✅' if v.get('accepted') else '❌'} | {_pct(train)} | {_pct(val)} | "
            f"{_pct(canary)} | {v.get('length')} | {audit} | {rat} |"
        )
    lines.append("")
    if summary.get("pareto_front") is not None:
        lines.append(f"Pareto 前沿（val acc / val macro-F1 / train acc / 长度）: `{summary['pareto_front']}`")
        lines.append("")
    source_stats: dict[str, dict] = {}
    for v in versions:
        src = v.get("source") or "mutate"
        d = source_stats.setdefault(src, {"accepted": 0, "total": 0})
        d["total"] += 1
        d["accepted"] += int(bool(v.get("accepted")))
    if source_stats:
        lines.append(
            "候选来源: "
            + " | ".join(
                f"{name} {d['accepted']}/{d['total']} 接受"
                for name, d in sorted(source_stats.items())
            )
        )
        lines.append("")
    strategies = summary.get("strategies") or []
    if strategies:
        lines.append("## 策略规划器决策")
        lines.append("")
        lines.append("| round | parent | mode | focus | stop | reason |")
        lines.append("|---|---|---|---|---|---|")
        for st in strategies:
            reason = str(st.get("reason") or "").replace("|", "/").replace("\n", " ")[:80]
            focus = str(st.get("focus") or "").replace("|", "/")[:40]
            lines.append(
                f"| {st.get('round')} | {st.get('parent_id')} | {st.get('mode')} | "
                f"{focus} | {st.get('stop')} | {reason} |"
            )
        lines.append("")
    lines.append("![learning curve](learning_curve.png)")
    lines.append("")

    lines.append("## 最终提示词")
    lines.append("")
    lines.append("```text")
    lines.append(summary.get("best_prompt", ""))
    lines.append("```")
    lines.append("")

    lines.append("## 最终工具描述")
    lines.append("")
    lines.append("```text")
    lines.append(summary.get("best_tools", ""))
    lines.append("```")
    lines.append("")

    lines.append("## 用量")
    lines.append("")
    lines.append(
        f"- 实际调用: {usage.get('calls', 0)} | 缓存命中: {usage.get('cached_calls', 0)} | "
        f"失败: {usage.get('failed_calls', 0)}"
    )
    lines.append(
        f"- tokens: prompt={usage.get('prompt_tokens', 0)}, completion={usage.get('completion_tokens', 0)}, "
        f"total={usage.get('total_tokens', 0)}"
    )
    lines.append("")
    lines.append("## 复现")
    lines.append("")
    lines.append("```bash")
    lines.append(f"python -m selfevolve.evolver --task {summary['task']} --run-dir <new_run_dir>")
    lines.append("```")
    lines.append("")
    return "\n".join(lines)
