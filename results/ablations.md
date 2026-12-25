# 消融实验（intent 任务，40/20/20 + 12 canary，quick 预设）

| 配置 | baseline test | final test | final train | final val | final canary | 接受/版本 | 轮数 | 实际调用 |
|---|---|---|---|---|---|---|---|---|
| full | 90.0% | 100.0% | 97.5% | 95.0% | 100.0% | 3/5 | 3 | 304 |
| no_score_gate | 95.0% | 100.0% | 100.0% | 90.0% | 100.0% | 2/2 | 1 | 186 |
| no_canary | 95.0% | 100.0% | 100.0% | 95.0% | 91.7% | 2/5 | 3 | 272 |
| no_audit | 95.0% | 100.0% | 100.0% | 95.0% | 100.0% | 2/3 | 1 | 186 |
| vote1 | 95.0% | 100.0% | 100.0% | 95.0% | 100.0% | 3/4 | 2 | 262 |

## 策略规划器 / compress 消融（intent / dialogue / toolflow，quick，独立缓存）

当前默认配置（canary 仅契约硬门、`MIN_GAIN_CASES=2` 且封顶剩余错题数、`prompt_min_limit=1800`、val 停止）下，对三个任务比较默认（LLM 策略规划器 + rules/compress 自动候选）、`EVOLVE_LLM_STRATEGY=0`、以及 `EVOLVE_LLM_STRATEGY=0 EVOLVE_COMPRESS=0`（每组独立缓存，阿里云 MaaS 端点）：

| 任务 | 配置 | baseline test | final test | final train | final val | final canary | 接受/版本 | 实际调用 | tools 变化 |
|---|---|---|---|---|---|---|---|---|---|
| intent | default | 95.0% (19/20) | **100.0%** | 40/40 | 19/20 | 12/12 | 2/7 | 277 | 否 |
| intent | no_strategy | 100.0% (20/20) | **100.0%** | 40/40 | 19/20 | 12/12 | 2/7 | 356 | 否 |
| intent | no_strategy_no_compress | 95.0% (19/20) | **100.0%** | 40/40 | 19/20 | 12/12 | 2/4 | 270 | 否 |
| dialogue | default | 55.6% (10/18) | **88.9%** (16/18) | 40/40 | 16/18 | 12/12 | 4/7 | 448 | 否 |
| dialogue | no_strategy | 55.6% (10/18) | **88.9%** (16/18) | 40/40 | 16/18 | 12/12 | 2/9 | 322 | 否 |
| dialogue | no_strategy_no_compress | 50.0% (9/18) | **88.9%** (16/18) | 40/40 | 16/18 | 12/12 | 3/7 | 296 | 否 |
| toolflow | default | 44.4% (8/18) | **94.4%** (17/18) | 40/40 | 17/18 | 12/12 | 2/7 | 500 | **是**（491→534） |
| toolflow | no_strategy | 38.9% (7/18) | 83.3% (15/18) | 39/40 | 14/18 | 12/12 | 2/10 | 474 | 是（491→488） |
| toolflow | no_strategy_no_compress | 44.4% (8/18) | 88.9% (16/18) | 40/40 | 16/18 | 12/12 | 2/6 | 570 | 否 |

- intent 与 dialogue 三组 final test 都到 20/20 与 16/18，差异主要体现在调用量与版本数：dialogue 默认组接受 4 个版本（含 1 个 `rules`），no_strategy 组 9 个版本只接受 2 个。
- toolflow 上默认组 final test 17/18，高于 no_strategy 的 15/18 与 no_strategy_no_compress 的 16/18；默认组与 no_strategy 组的首轮 `full` 候选都自然更新了工具描述（`tools` 491→534 / 491→488 字符）并被接受，说明多组件进化在完整流程中已能触发。
- 每组单次运行（test 18–20 条），供方向性参考。
