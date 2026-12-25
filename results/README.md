# 实验结果索引

本目录保存已提交的实验报告、最终 prompt、汇总表与评测 JSON；原始运行目录在 `runs/`（gitignored），可由脚本按 README 的命令复现。

## 汇总表

| 文件 | 内容 |
|---|---|
| [ablations.md](ablations.md) | intent 任务 5 组消融（full / no_score_gate / no_canary / no_audit / vote1） |
| [seeds.md](seeds.md) | intent 任务 3 个 seed 的多种子结果 |
| [multiseed.md](multiseed.md) | dialogue / toolflow 各 3 个 seed 的多种子结果 + canary 拆分对照 |

## 各任务代表运行

新默认配置（canary 仅契约硬门、`MIN_GAIN_CASES=2`、val 停止、LLM 策略规划器、compress/rules 自动候选），阿里云 MaaS 端点：

| 目录 | 任务 | 说明 |
|---|---|---|
| [v2_refund/](v2_refund/) | refund | test 14/20 → 20/20，canary 7/12 → 12/12，243 次调用 |
| [v2_intent/](v2_intent/) | intent | baseline test 已 20/20；候选全部因长度超限被拒，最终 v0，102 次调用 |
| [v2_dialogue/](v2_dialogue/) | dialogue | test 10/18 → 16/18，canary 9/12 → 12/12，377 次调用 |
| [v2_toolflow/](v2_toolflow/) | toolflow | test 7/18 → 17/18，canary 9/12 → 12/12，573 次调用 |

旧默认配置下的历史代表运行：

| 目录 | 任务 | 说明 |
|---|---|---|
| [real-quick5/](real-quick5/) | refund | 真实 API 首次运行，test 55% → 100% |
| [intent-quick2/](intent-quick2/) | intent | Bitext 4 意图子集，test 85% → 100% |
| [dialogue_quick3/](dialogue_quick3/) | dialogue | 规则场景均衡版，test 44.4% → 88.9% |
| [toolflow_quick3/](toolflow_quick3/) | toolflow | 多步工具调用，test 50.0% → 94.4% |

每个目录含 `report.md`（学习曲线、per-class 指标、版本演进、用量）、`summary.json`、`learning_curve.png` 和最终 `vNNN.txt` prompt。

## 扩大 test 复核（54 条，新 seed）

| 文件 | 内容 |
|---|---|
| [dialogue_bigtest_baseline.json](dialogue_bigtest_baseline.json) | dialogue 初始 prompt，20/54 = 37.0% |
| [dialogue_bigtest_final.json](dialogue_bigtest_final.json) | dialogue 进化后，48/54 = 88.9% |
| [toolflow_bigtest_baseline.json](toolflow_bigtest_baseline.json) | toolflow 初始 prompt，22/54 = 40.7% |
| [toolflow_bigtest_final.json](toolflow_bigtest_final.json) | toolflow 进化后，49/54 = 90.7% |

## 总览图

`docs/overview.png`：四任务提升、多种子稳定性与消融对照。
