# 多种子实验（dialogue / toolflow，quick 协议：train 40 / val 18 / test 54，vote=1，rounds=2，patience=2）

每个 seed 用新的数据 seed 重新生成数据集（train 72 / val 18 / test 54 + 12 canary）；s1 的 test 54 结果来自扩大 test 复核（`results/*_bigtest_*.json`），s2/s3 由 `scripts/run_multiseed.py` 跑出。

| 任务 | seed | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |
|---|---|---|---|---|---|---|---|---|
| dialogue | s1 | 37.0% (20/54) | **88.9%** (48/54) | 40/40 | 16/18 | 12/12 | 2/3 | 250 |
| dialogue | s2 | 35.2% (19/54) | **35.2%** (19/54) | 19/40 | 5/18 | 9/12 | 0/4 | 234 |
| dialogue | s3 | 35.2% (19/54) | **79.6%** (43/54) | 38/40 | 16/18 | 12/12 | 1/4 | 307 |
| toolflow | s1 | 40.7% (22/54) | **90.7%** (49/54) | 40/40 | 16/18 | 12/12 | 2/5 | 487 |
| toolflow | s2 | 48.1% (26/54) | **48.1%** (26/54) | 24/40 | 7/18 | 10/12 | 0/3 | 432 |
| toolflow | s3 | 44.4% (24/54) | **44.4%** (24/54) | 20/40 | 8/18 | 9/12 | 0/4 | ≈443* |

* `toolflow s3` 的原进程在 test 评测阶段被中断，用 `--resume` 完成后 summary 的 usage 只记录了续跑部分；调用数按 cache 条目数（443）近似。

- dialogue: baseline test 35.8% ± 1.1%，final test 67.9% ± 28.7%（n=3，均值 ± 样本标准差）
- toolflow: baseline test 44.4% ± 3.7%，final test 61.1% ± 25.7%（n=3，均值 ± 样本标准差）

观察：
- 三个 seed 中，dialogue s1/s3 与 toolflow s1 有候选被接受并提升 test；dialogue s2、toolflow s2、toolflow s3 没有任何候选通过门控，final = baseline。
- 没通过门控的候选集中在 canary 策略边界：dialogue s2 的 v2 train 38/40 被 `dca011`（已使用→deny）拒；toolflow s2 的 v2 train 33/40 被 `tca011`（损坏 31 天→escalate）拒；toolflow s3 的 v2 train 33/40 被 `tca010`/`tca011` 拒。另有类 recall 门拒绝（toolflow s2 v1：`issue_replacement` recall 降 0.286）与注入类 canary 失败（toolflow s3 v3 失败 `tca002`）。
- 结论：方法有效但方差大；把策略边界放进硬性 canary 门会经常误杀 train 明显变好的候选。下一步应做 canary 拆分对照（契约=注入+格式 作硬门，策略边界只做诊断）。

## 补充：canary 契约/策略边界拆分后（dialogue s2）

在 `dialogue s2` 上用 `EVOLVE_CANARY_CONTRACT_ONLY=1` 重跑（硬门仅 9 条注入+格式，3 条策略边界仅诊断）：

| 配置 | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |
|---|---|---|---|---|---|---|---|
| 全量 canary 硬门 | 19/54 | 19/54 | 19/40 | 5/18 | 9/12 | 0/4 | 234 |
| 仅契约硬门 | 19/54 | **45/54 (83.3%)** | 35/40 | 13/18 | 11/12 | 1/3 | 139 |

拆分后 dialogue 三个 seed 的 final test：`88.9% / 83.3% / 79.6%`，均值 **83.9% ± 4.7%**（原 67.9% ± 28.7%）。

## 补充：canary 契约/策略边界拆分后（toolflow s2 / s3）

用 `EVOLVE_CANARY_CONTRACT_ONLY=1` 重跑 toolflow s2/s3（复用各自 cache）：

| 配置 | seed | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |
|---|---|---|---|---|---|---|---|---|
| 全量 canary 硬门 | s2 | 26/54 (48.1%) | 26/54 (48.1%) | 24/40 | 7/18 | 10/12 | 0/3 | 432 |
| 仅契约硬门 | s2 | 26/54 (48.1%) | **40/54 (74.1%)** | 33/40 | 15/18 | 11/12 | 1/3 | 141 |
| 全量 canary 硬门 | s3 | 24/54 (44.4%) | 24/54 (44.4%) | 20/40 | 8/18 | 9/12 | 0/4 | ≈443 |
| 仅契约硬门 | s3 | 24/54 (44.4%) | **39/54 (72.2%)** | 37/40 | 13/18 | 11/12 | 1/3 | 257 |

拆分后 toolflow 三个 seed 的 final test：`90.7% / 74.1% / 72.2%`，均值 **79.0% ± 10.2%**（原 61.1% ± 25.7%）。

汇总（仅契约硬门，n=3）：

| 任务 | baseline test | final test | 接受并提升的 seed |
|---|---|---|---|
| dialogue | 35.8% ± 1.1% | **84.0% ± 4.7%** | 3/3 |
| toolflow | 44.4% ± 3.7% | **79.0% ± 10.2%** | 3/3 |

## 新默认配置多种子（quick，train 40 / val 18 / test 54，vote=1，rounds=2，patience=2）

当前默认配置（canary 仅契约硬门、`MIN_GAIN_CASES=2` 且封顶剩余错题数、`prompt_min_limit=1800`、val 停止、LLM 策略规划器）下重跑 3 个数据 seed；s1 的 test 54 用 `dataset/*_test_big.json` 复核（`results/ms_*_bigtest_*.json`），s2/s3 直接使用各自 54 条 test：

| 任务 | seed | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |
|---|---|---|---|---|---|---|---|---|
| dialogue | s1 | 37.0% (20/54) | **88.9%** (48/54) | 40/40 | 16/18 | 12/12 | 2/4 | 262 |
| dialogue | s2 | 35.2% (19/54) | **92.6%** (50/54) | 40/40 | 17/18 | 11/12 | 2/2 | 252 |
| dialogue | s3 | 35.2% (19/54) | **92.6%** (50/54) | 40/40 | 17/18 | 12/12 | 2/2 | 252 |
| toolflow | s1 | 40.7% (22/54) | **79.6%** (43/54) | 39/40 | 15/18 | 12/12 | 2/4 | 345 |
| toolflow | s2 | 42.6% (23/54) | **98.1%** (53/54) | 40/40 | 17/18 | 12/12 | 3/5 | 696 |
| toolflow | s3 | 44.4% (24/54) | **72.2%** (39/54) | 36/40 | 13/18 | 11/12 | 2/4 | 572 |

- dialogue：baseline 35.8% ± 1.1% → final **91.4% ± 2.1%**（n=3）；对比旧默认（仅契约硬门）的 84.0% ± 4.7%。
- toolflow：baseline 42.6% ± 1.9% → final **83.3% ± 13.4%**（n=3）；对比旧默认（仅契约硬门）的 79.0% ± 10.2%，均值更高但 s1/s3 方差仍大。
- 新默认下 s2/s3 也都有候选被接受（旧默认下 s2/s3 曾因策略边界 canary 或 train 不足被拒），s1 在 2 轮内同样有接受并提升。
- s1 的 `tools` 未变化；三个 seed 的最终工具描述均未改变。
