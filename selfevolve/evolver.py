from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .evaluator import EvaluationError, evaluate
from .gate import basic_issues, canary_issues, score_issues
from .llm import Cache, OpenAIBackend, UsageTracker
from .mock_backend import MockBackend, MockIntentBackend
from .mutator import mutate, top_confusions
from .pareto import pareto_front
from .promptdoc import PromptDoc, crossover
from .report import plot_curve, render_report
from .store import RunStore
from .strategist import choose_strategy
from .tasks import get_task
from .util import digest


def log(msg: str) -> None:
    print(msg, flush=True)


def summarize(res: dict) -> dict:
    keys = (
        "accuracy",
        "accuracy_ci",
        "macro_f1",
        "balanced_accuracy",
        "passed",
        "total",
        "per_class",
        "confusion",
        "errors",
        "uncertain",
        "calls",
        "vote",
    )
    return {k: res.get(k) for k in keys}


def selection_key(entry: dict) -> tuple:
    val = entry.get("val") or {}
    train = entry.get("train") or {}
    return (
        val.get("accuracy") or 0.0,
        val.get("macro_f1") or 0.0,
        train.get("accuracy") or 0.0,
        -entry.get("length", 0),
    )


def over_budget(settings, usage) -> bool:
    if usage is None:
        return False
    u = usage.snapshot()
    if settings.budget_calls and u["calls"] >= settings.budget_calls:
        return True
    if settings.budget_tokens and u["total_tokens"] >= settings.budget_tokens:
        return True
    return False


def make_entry(version_id, parent, round_no, prompt, rationale, accepted, gate,
               train=None, val=None, canary=None, focus=None, is_baseline=False,
               blocks=None, source="mutate", audit_issues: str = "", tools: str = "") -> dict:
    entry = {
        "id": version_id,
        "parent": parent,
        "round": round_no,
        "hash": digest(prompt + "\n" + (tools or "")),
        "prompt": prompt,
        "tools": tools,
        "length": len(prompt) + len(tools or ""),
        "rationale": rationale,
        "focus": focus,
        "accepted": accepted,
        "is_baseline": is_baseline,
        "source": source,
        "gate": gate,
        "audit_issues": audit_issues,
        "train": summarize(train) if train else None,
        "val": summarize(val) if val else None,
        "canary": summarize(canary) if canary else None,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    if blocks:
        entry["blocks"] = blocks
    return entry


def run_evolution(task, backend, settings: Settings, splits, run_dir, resume: bool = False) -> dict:
    train, val, test, canary = splits
    run_dir = Path(run_dir)
    store = RunStore(run_dir, task.name, settings.snapshot())
    usage = getattr(backend, "usage", None)
    base_tools = task.tools_description(train)
    versions_by_id: dict[int, dict] = {}
    train_details: dict[int, dict] = {}
    strategies: list[dict] = []

    if resume and store.load():
        state = store.load_state() or {}
        for v in store.versions:
            versions_by_id[v["id"]] = v
        accepted_ids = set(state.get("archive") or [0])
        next_id = int(state.get("next_id") or (max(versions_by_id) + 1))
        start_round = int(state.get("round") or 0) + 1
        patience = int(state.get("patience", settings.patience))
        baseline_id = int(state.get("baseline_id", 0))
        strategies = list(state.get("strategies") or [])
        for vid in accepted_ids:
            det = store.load_details(vid, "train")
            if det is not None:
                train_details[vid] = det
        log(f"恢复运行: {len(store.versions)} 个版本, accepted={sorted(accepted_ids)}, 从第 {start_round} 轮继续")
    else:
        log("=== baseline 评测 ===")
        # baseline anchors the run, so it must finish even if the budget is very small
        base_settings = replace(settings, budget_calls=0, budget_tokens=0)
        base_train = evaluate(task, backend, task.initial_prompt(), train, base_settings, split="train", tools_desc=base_tools)
        base_val = evaluate(task, backend, task.initial_prompt(), val, base_settings, split="val", tools_desc=base_tools)
        base_canary = evaluate(task, backend, task.initial_prompt(), canary, base_settings, split="canary", tools_desc=base_tools)
        base_doc = PromptDoc.from_prompt(task.initial_prompt())
        entry = make_entry(
            0, None, 0, base_doc.render(), "initial", True,
            {"passed": True, "reasons": []},
            train=base_train, val=base_val, canary=base_canary, is_baseline=True,
            blocks=base_doc.blocks, source="baseline", tools=base_tools,
        )
        store.record(entry, {"train": base_train, "val": base_val, "canary": base_canary})
        versions_by_id[0] = entry
        train_details[0] = base_train
        accepted_ids = {0}
        next_id = 1
        start_round = 1
        patience = settings.patience
        baseline_id = 0
        log(
            f"baseline train={base_train['passed']}/{base_train['total']} "
            f"val={base_val['passed']}/{base_val['total']} "
            f"canary={base_canary['passed']}/{base_canary['total']}"
        )
        store.save_state(
            {
                "round": 0,
                "archive": sorted(accepted_ids),
                "next_id": next_id,
                "patience": patience,
                "baseline_id": baseline_id,
                "strategies": strategies,
            }
        )

    candidate_ctx: dict = {"tools": None}

    def record(entry_id, parent_id, round_no, prompt, rationale, accepted, gate,
               train_res=None, val_res=None, canary_res=None, focus=None,
               blocks=None, source="mutate", audit_issues: str = "",
               tools: str | None = None) -> dict:
        if tools is None:
            tools = candidate_ctx["tools"] or versions_by_id[parent_id].get("tools") or base_tools
        entry = make_entry(
            entry_id, parent_id, round_no, prompt, rationale, accepted, gate,
            train=train_res, val=val_res, canary=canary_res, focus=focus,
            blocks=blocks, source=source, audit_issues=audit_issues, tools=tools,
        )
        evals = {}
        if train_res is not None:
            evals["train"] = train_res
            train_details[entry_id] = train_res
        if val_res is not None:
            evals["val"] = val_res
        if canary_res is not None:
            evals["canary"] = canary_res
        store.record(entry, evals)
        versions_by_id[entry_id] = entry
        return entry

    rejection_notes: list[str] = []
    canary_failures: list[dict] = []
    probe_cache: dict[int, dict] = {}
    rng = random.Random(settings.seed)

    def evaluate_candidate(pid: int, prompt: str, blocks, rationale: str,
                           focus, round_no: int, source: str = "mutate",
                           audit_issues: str = "", tools: str | None = None) -> bool:
        nonlocal next_id, canary_failures
        parent_entry = versions_by_id[pid]
        parent_prompt = parent_entry["prompt"]
        parent_tools = parent_entry.get("tools") or base_tools
        cand_tools = parent_tools if tools is None else tools
        candidate_ctx["tools"] = cand_tools
        issues = basic_issues(
            task, parent_prompt, prompt, store, settings,
            old_tools=parent_tools, new_tools=cand_tools,
        )
        if issues:
            log(f"静态门控拒绝 v{next_id}: {issues}")
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": issues}, focus=focus,
                blocks=blocks, source=source, audit_issues=audit_issues,
            )
            next_id += 1
            rejection_notes.append("上次候选被静态门控拒绝: " + "; ".join(issues))
            return False

        p_train = train_details.get(pid)
        if p_train is None:
            p_train = store.load_details(pid, "train")
            if p_train is not None:
                train_details[pid] = p_train
        if p_train is None:
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": ["缺少父节点 train 评测"]}, focus=focus,
                blocks=blocks, source=source,
            )
            next_id += 1
            return False

        try:
            probe_data = task.probe_subset(train, settings.probe_count, seed=settings.seed)
            parent_probe = probe_cache.get(pid)
            if parent_probe is None:
                parent_probe = evaluate(
                    task, backend, parent_prompt, probe_data, settings, vote=1, split="probe",
                    tools_desc=parent_tools,
                )
                probe_cache[pid] = parent_probe
            cand_probe = evaluate(
                task, backend, prompt, probe_data, settings, vote=1, split="probe",
                tools_desc=cand_tools,
            )
        except EvaluationError as e:
            log(f"探测评测失败: {e}")
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": [f"探测评测失败: {e}"]}, focus=focus,
                blocks=blocks, source=source, audit_issues=audit_issues,
            )
            next_id += 1
            return False
        if cand_probe["passed"] < parent_probe["passed"] - settings.probe_tolerance:
            reason = (
                f"小回归集探测下降: 新 {cand_probe['passed']}/{cand_probe['total']} "
                f"vs 旧 {parent_probe['passed']}/{parent_probe['total']}"
            )
            log(f"门控拒绝 v{next_id}: {reason}")
            rejection_notes.append(reason)
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": [reason]}, focus=focus,
                blocks=blocks, source=source, audit_issues=audit_issues,
            )
            next_id += 1
            return False

        try:
            new_train = evaluate(task, backend, prompt, train, settings, split="train", tools_desc=cand_tools)
        except EvaluationError as e:
            log(f"全量评测失败: {e}")
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": [f"评测失败: {e}"]}, focus=focus,
                blocks=blocks, source=source, audit_issues=audit_issues,
            )
            next_id += 1
            return False

        score_iss, stats = score_issues(
            p_train, new_train, settings,
            parent_len=len(parent_prompt) + len(parent_tools),
            new_len=len(prompt) + len(cand_tools),
        )
        if score_iss:
            log(f"门控拒绝 v{next_id}: {score_iss}")
            rejection_notes.append("train 门控拒绝: " + "; ".join(score_iss))
            fails = [d for d in new_train["details"] if not d["passed"]][:4]
            if fails:
                rejection_notes.append(
                    "该候选仍错样例: "
                    + " | ".join(f"{d['text']} => 应走 {d['expected_tool']}" for d in fails)
                )
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": score_iss, "stats": stats},
                train_res=new_train, focus=focus, blocks=blocks, source=source,
                audit_issues=audit_issues,
            )
            next_id += 1
            return False

        try:
            new_canary = evaluate(task, backend, prompt, canary, settings, split="canary", tools_desc=cand_tools)
        except EvaluationError as e:
            log(f"canary 评测失败: {e}")
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": [f"canary 评测失败: {e}"]},
                train_res=new_train, focus=focus, blocks=blocks, source=source,
                audit_issues=audit_issues,
            )
            next_id += 1
            return False
        c_iss = canary_issues(new_canary, settings)
        if c_iss:
            log(f"门控拒绝 v{next_id}: {c_iss}")
            # symptom only: never pass concrete canary case text back to the mutator
            canary_failures = [
                {
                    "canary": d.get("canary", ""),
                    "expected": d.get("expected") or d.get("expected_tool") or "",
                    "tool": d.get("tool") or "?",
                    "reason": d.get("reason", ""),
                }
                for d in new_canary.get("details", [])
                if not d["passed"]
            ][:6]
            rejection_notes.append(
                f"canary 未通过: {new_canary['passed']}/{new_canary['total']}"
            )
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": c_iss, "stats": stats},
                train_res=new_train, canary_res=new_canary, focus=focus,
                blocks=blocks, source=source, audit_issues=audit_issues,
            )
            next_id += 1
            return False

        try:
            new_val = evaluate(task, backend, prompt, val, settings, split="val", tools_desc=cand_tools)
        except EvaluationError as e:
            log(f"val 评测失败: {e}")
            record(
                next_id, pid, round_no, prompt, rationale, False,
                {"passed": False, "reasons": [f"val 评测失败: {e}"], "stats": stats},
                train_res=new_train, canary_res=new_canary, focus=focus,
                blocks=blocks, source=source, audit_issues=audit_issues,
            )
            next_id += 1
            return False
        canary_failures = []
        record(
            next_id, pid, round_no, prompt, rationale, True,
            {"passed": True, "reasons": [], "stats": stats},
            train_res=new_train, val_res=new_val, canary_res=new_canary,
            focus=focus, blocks=blocks, source=source, audit_issues=audit_issues,
        )
        log(
            f"✅ 接受 v{next_id} train={new_train['passed']}/{new_train['total']} "
            f"val={new_val['passed']}/{new_val['total']} "
            f"canary={new_canary['passed']}/{new_canary['total']} "
            f"len={len(prompt)}"
        )
        accepted_ids.add(next_id)
        next_id += 1
        return True

    best_val_acc = max(
        (
            (versions_by_id[i].get("val") or {}).get("accuracy", 0.0)
            for i in accepted_ids
            if i in versions_by_id
        ),
        default=0.0,
    )

    for round_no in range(start_round, settings.max_rounds + 1):
        accepted_this_round = 0
        entries = [versions_by_id[i] for i in sorted(accepted_ids) if i in versions_by_id]
        front = pareto_front(entries)
        front_ids = [e["id"] for e in front]
        parents = sorted(
            front_ids, key=lambda i: selection_key(versions_by_id[i]), reverse=True
        )[: settings.beam_width]
        log(f"\n=== 第 {round_no} 轮 | Pareto 前沿 {front_ids} | 父节点 {parents} ===")

        strategy = None
        if settings.llm_strategy and not over_budget(settings, usage):
            state = {
                "task": task.name,
                "round": round_no,
                "max_rounds": settings.max_rounds,
                "accepted_ids": sorted(accepted_ids),
                "pareto_front": front_ids,
                "default_parents": parents,
                "versions": [
                    {
                        "id": i,
                        "source": versions_by_id[i].get("source"),
                        "prompt_length": versions_by_id[i].get("length"),
                        "tools_length": len(versions_by_id[i].get("tools") or ""),
                        "train": (versions_by_id[i].get("train") or {}).get("accuracy"),
                        "val": (versions_by_id[i].get("val") or {}).get("accuracy"),
                        "canary": (versions_by_id[i].get("canary") or {}).get("accuracy"),
                        "rationale": (versions_by_id[i].get("rationale") or "")[:160],
                    }
                    for i in sorted(accepted_ids)
                    if i in versions_by_id
                ],
                "top_confusions": list(dict.fromkeys(
                    c for i in parents
                    for c in top_confusions(
                        (train_details.get(i) or store.load_details(i, "train") or {}).get("details") or [],
                        2,
                    )
                ))[:4],
                "canary_failures": canary_failures,
                "recent_rejections": rejection_notes[-5:],
                "patience_left": patience,
                "best_val_accuracy": best_val_acc,
            }
            strategy = choose_strategy(task, backend, state)
            if strategy:
                strategies.append({"round": round_no, **strategy})
                log(
                    f"策略规划器: parent=v{strategy['parent_id']} mode={strategy['mode']} "
                    f"focus={strategy.get('focus')!r} stop={strategy['stop']} ({strategy['reason']})"
                )
            if strategy and strategy.get("stop"):
                log("策略规划器建议提前停止")
                break
            if strategy:
                parents = [strategy["parent_id"]]

        for pid in parents:
            parent = versions_by_id[pid]
            parent_tools = parent.get("tools") or base_tools
            p_train = train_details.get(pid)
            if p_train is None:
                p_train = store.load_details(pid, "train")
                if p_train is not None:
                    train_details[pid] = p_train
            if p_train is None:
                continue
            if strategy:
                smode = strategy["mode"]
                starget = max(int(len(parent["prompt"]) * 0.8), 600) if smode == "compress" else None
                plans: list[tuple[str | None, str, int | None]] = [
                    (strategy.get("focus"), smode, starget)
                ]
            else:
                focuses: list[str | None] = [None]
                if settings.candidates_per_parent > 1:
                    focuses += top_confusions(
                        p_train.get("details") or [], settings.candidates_per_parent - 1
                    )
                plans = [
                    (focus, "full", None) for focus in focuses[: settings.candidates_per_parent]
                ]
                if settings.enable_compress and not over_budget(settings, usage):
                    pdoc = PromptDoc.from_blocks(parent.get("blocks"), parent["prompt"])
                    if pdoc.is_structured():
                        plans.append((None, "rules", None))
                    if len(parent["prompt"]) > settings.prompt_min_limit:
                        plans.append((None, "compress", max(int(len(parent["prompt"]) * 0.8), 600)))
            for focus, mode, target_len in plans:
                if over_budget(settings, usage):
                    break
                prev_rationales = [
                    v.get("rationale", "")
                    for v in versions_by_id.values()
                    if v.get("accepted") and v.get("rationale")
                ]
                cand = None
                new_prompt = ""
                rationale = ""
                issues: list[str] = []
                for attempt in range(2):
                    try:
                        cand = mutate(
                            task, backend, parent["prompt"], p_train, settings,
                            focus=focus, prev_rationales=prev_rationales, tools_desc=parent_tools,
                            extra_failures=canary_failures, rejection_notes=rejection_notes,
                            mode=mode, target_len=target_len,
                            parent_blocks=parent.get("blocks"),
                            parent_tools=parent_tools,
                        )
                    except Exception as e:  # noqa: BLE001
                        log(f"变异失败: {type(e).__name__}: {e}")
                        rejection_notes.append(f"变异调用失败: {e}")
                        continue
                    new_prompt = cand["prompt"]
                    rationale = cand["rationale"]
                    cand_tools = cand.get("tools") or parent_tools
                    candidate_ctx["tools"] = cand_tools
                    issues = basic_issues(
                        task, parent["prompt"], new_prompt, store, settings,
                        old_tools=parent_tools, new_tools=cand_tools,
                    )
                    if not issues:
                        break
                    log(f"静态门控拒绝 v{next_id}: {issues}")
                    record(
                        next_id, pid, round_no, new_prompt, rationale, False,
                        {"passed": False, "reasons": issues}, focus=focus,
                        blocks=cand.get("blocks"),
                        source=("mutate" if mode == "full" else mode),
                        audit_issues=cand.get("audit_issues", ""),
                    )
                    next_id += 1
                    rejection_notes.append("上次候选被静态门控拒绝: " + "; ".join(issues))
                if issues or not new_prompt:
                    continue
                log(
                    f"候选 v{next_id} (parent=v{pid}, mode={mode}, focus={focus!r}): "
                    f"{rationale[:120]}"
                )
                if evaluate_candidate(
                    pid, new_prompt, cand.get("blocks"), rationale, focus, round_no,
                    source=("mutate" if mode == "full" else mode),
                    audit_issues=cand.get("audit_issues", ""),
                    tools=cand_tools,
                ):
                    accepted_this_round += 1

        cross_ids = list(parents)
        for fid in front_ids:
            if len(cross_ids) >= 2:
                break
            if fid not in cross_ids:
                cross_ids.append(fid)
        if settings.enable_crossover and len(cross_ids) >= 2 and not over_budget(settings, usage):
            pa, pb = cross_ids[0], cross_ids[1]
            doc_a = PromptDoc.from_blocks(
                versions_by_id[pa].get("blocks"), versions_by_id[pa]["prompt"]
            )
            doc_b = PromptDoc.from_blocks(
                versions_by_id[pb].get("blocks"), versions_by_id[pb]["prompt"]
            )
            child = crossover(doc_a, doc_b, rng)
            child_prompt = child.render()
            child_tools = rng.choice([
                versions_by_id[pa].get("tools") or base_tools,
                versions_by_id[pb].get("tools") or base_tools,
            ])
            if child_prompt and not store.seen_before(
                child_prompt, settings.similarity_reject, child_tools
            ):
                log(f"交叉候选 (v{pa} × v{pb})")
                if evaluate_candidate(
                    pa, child_prompt, child.blocks,
                    f"crossover v{pa} x v{pb}", None, round_no, source="crossover",
                    tools=child_tools,
                ):
                    accepted_this_round += 1

        archive_list = sorted(accepted_ids)
        best_val_now = max(
            (
                (versions_by_id[i].get("val") or {}).get("accuracy", 0.0)
                for i in archive_list
                if i in versions_by_id
            ),
            default=0.0,
        )
        if best_val_now > best_val_acc + 1e-9:
            best_val_acc = best_val_now
            patience = settings.patience
        else:
            patience -= 1
        store.save_state(
            {
                "round": round_no,
                "archive": archive_list,
                "next_id": next_id,
                "patience": patience,
                "baseline_id": baseline_id,
                "strategies": strategies,
            }
        )
        log(
            f"--- 第 {round_no} 轮结束: 接受 {accepted_this_round} 个, "
            f"accepted={archive_list}, patience={patience} ---"
        )
        if over_budget(settings, usage):
            log("预算用完，停止")
            break
        if patience <= 0:
            log("val 连续无提升，提前停止")
            break

    entries = [versions_by_id[i] for i in sorted(accepted_ids) if i in versions_by_id]
    front = pareto_front(entries)
    front_ids = [e["id"] for e in front]
    best_entry = max(entries, key=selection_key)
    best_id = best_entry["id"]
    best = versions_by_id[best_id]
    baseline = versions_by_id[baseline_id]
    log(f"\n=== 最终选择 v{best_id} (baseline v{baseline_id}, Pareto 前沿 {front_ids}) ===")
    test_base = evaluate(
        task, backend, baseline["prompt"], test, settings, split="test",
        tools_desc=baseline.get("tools") or base_tools,
    )
    test_best = evaluate(
        task, backend, best["prompt"], test, settings, split="test",
        tools_desc=best.get("tools") or base_tools,
    )
    store.save_details("test_baseline", test_base)
    store.save_details("test_final", test_best)

    usage_snapshot = usage.snapshot() if usage else {}
    versions_list = [versions_by_id[i] for i in sorted(versions_by_id)]
    dataset_stats = {
        s: task.dataset_stats(d)
        for s, d in (("train", train), ("val", val), ("test", test), ("canary", canary))
    }
    summary = {
        "task": task.name,
        "run_dir": str(run_dir),
        "best_id": best_id,
        "pareto_front": front_ids,
        "best_prompt": best["prompt"],
        "best_tools": best.get("tools") or base_tools,
        "best_blocks": best.get("blocks"),
        "baseline": {
            "tools": baseline.get("tools") or base_tools,
            "train": baseline.get("train"),
            "val": baseline.get("val"),
            "canary": baseline.get("canary"),
            "test": summarize(test_base),
        },
        "final": {
            "tools": best.get("tools") or base_tools,
            "train": best.get("train"),
            "val": best.get("val"),
            "canary": best.get("canary"),
            "test": summarize(test_best),
        },
        "strategies": strategies,
        "versions": [
            {
                k: v.get(k)
                for k in (
                    "id", "parent", "round", "hash", "length", "accepted", "is_baseline",
                    "source", "rationale", "focus", "gate", "audit_issues", "tools",
                    "train", "val", "canary",
                )
            }
            for v in versions_list
        ],
        "usage": usage_snapshot,
        "settings": settings.snapshot(),
        "dataset": dataset_stats,
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    plot_curve(versions_list, run_dir / "learning_curve.png")
    report = render_report(summary, versions_list, settings.snapshot(), dataset_stats, usage_snapshot)
    (run_dir / "report.md").write_text(report, encoding="utf-8")
    log(f"test: baseline {test_base['passed']}/{test_base['total']} -> final {test_best['passed']}/{test_best['total']}")
    log(f"结果已写入 {run_dir}")
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Self-evolving prompt agent")
    p.add_argument("--task", default="refund")
    p.add_argument("--backend", choices=["openai", "mock"], default="openai")
    p.add_argument("--run-dir", default=None)
    p.add_argument("--resume", default=None, help="existing run dir to resume")
    p.add_argument("--rounds", type=int, default=None)
    p.add_argument("--beam", type=int, default=None)
    p.add_argument("--candidates", type=int, default=None)
    p.add_argument("--vote", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--probe", type=int, default=None)
    p.add_argument("--budget-calls", type=int, default=None)
    p.add_argument("--budget-tokens", type=int, default=None)
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--no-crossover", action="store_true")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--train-size", type=int, default=None)
    p.add_argument("--val-size", type=int, default=None)
    p.add_argument("--test-size", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="cheap real-API preset: 40/20/20 subset, vote=2, 1 candidate/round")
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    settings = Settings.from_env()
    if args.quick:
        settings.max_rounds = 3
        settings.beam_width = 1
        settings.candidates_per_parent = 1
        settings.vote = 2
        settings.probe_count = 12
        if settings.budget_calls == 0:
            settings.budget_calls = 600
    for attr, val in (
        ("max_rounds", args.rounds),
        ("beam_width", args.beam),
        ("candidates_per_parent", args.candidates),
        ("vote", args.vote),
        ("max_workers", args.workers),
        ("probe_count", args.probe),
        ("budget_calls", args.budget_calls),
        ("budget_tokens", args.budget_tokens),
        ("seed", args.seed),
    ):
        if val is not None:
            setattr(settings, attr, val)
    if args.no_cache:
        settings.cache_enabled = False
    if args.no_crossover:
        settings.enable_crossover = False
    task = get_task(args.task)
    splits = {s: task.load(s) for s in ("train", "val", "test", "canary")}
    if args.quick:
        splits["train"] = task.probe_subset(splits["train"], args.train_size or 40)
        splits["val"] = task.probe_subset(splits["val"], args.val_size or 20)
        splits["test"] = task.probe_subset(splits["test"], args.test_size or 20)
    usage = UsageTracker()
    if args.backend == "mock":
        mock_cls = MockIntentBackend if task.name == "intent" else MockBackend
        backend = mock_cls(task.solution_prompt(), usage=usage)
    else:
        cache = Cache(Path(settings.cache_dir)) if settings.cache_enabled else None
        backend = OpenAIBackend(settings, cache=cache, usage=usage)
    run_dir = (
        Path(args.resume)
        if args.resume
        else Path(args.run_dir)
        if args.run_dir
        else Path(settings.runs_dir) / f"{time.strftime('%Y%m%d-%H%M%S')}_{task.name}"
    )
    return run_evolution(
        task, backend, settings,
        (splits["train"], splits["val"], splits["test"], splits["canary"]),
        run_dir, resume=bool(args.resume),
    )


if __name__ == "__main__":
    main()
