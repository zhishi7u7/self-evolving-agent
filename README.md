# 自我进化 Agent（Self-Evolving Agent）v2

一个不训练模型、只靠**自我修改 system prompt** 来提升任务表现的 Agent 框架。核心不是「让 LLM 写新 prompt」，而是建立一套**不会说谎的评测 + 只允许单调变好的门控**，然后在这个约束下搜索更好的 prompt。

v1 是一个 550 行的教学 demo；v2 补齐了评测可信度、搜索能力、工程化与可复现性，目标是能作为后续 agent 项目的地基。

## 它解决什么

| 难点 | v1 做法 | v2 做法 |
|---|---|---|
| 评估噪声 | 固定/自适应投票，但空输出当答错 | error 与 wrong 分离；失败率超阈值作废整轮；投票过滤空值并处理平票 |
| 指标单一 | 只看总准确率 | 增加 per-class recall、macro-F1、balanced accuracy、McNemar p |
| 防退化 | 增益≥2%、回归≤2 | 增加类 recall 底线、macro-F1 底线、契约 canary（格式 + 注入抵抗） |
| 搜索 | 单路径贪心 | Pareto 前沿（val acc / macro-F1 / train acc / 长度）+ beam + 每父节点多候选 + 块级交叉 crossover |
| 数据协议 | train / held-out 两分 | train / val / test 三分 + canary；test 只在最后跑一次 |
| 变异质量 | 失败样例原样喂 | 结构化字段证据表 + 原始输出 trace + 字段统计 + 混淆对聚类 + 正确样例对照 + 分块编辑(role/rules/format/safety) + 二次 critique 规则审计/最小化 + 历史理由去重 + focus |
| 成本 | 无控制 | 持久化响应缓存、token/调用预算、分层 probe 粗筛 |
| 复现 | 覆盖写 `results/` | `runs/<时间>_<任务>/` 独立目录、配置快照、state 支持 resume、report.md |
| 安全 | — | API key 只从环境变量 / `.env` 读取（已 gitignore），缺失直接报错 |

## 目录结构

```
selfevolve/
  config.py       Settings：全部超参，环境变量/.env 读取，snapshot 脱敏
  llm.py          OpenAI 兼容后端：429 退避、持久化缓存、token 统计、JSON 提取
  evaluator.py    自适应多数投票、error/wrong 分离、EvaluationError、raw trace
  promptdoc.py    PromptDoc 分块（role/rules/format/safety）+ 块级交叉 crossover
  pareto.py       多目标 Pareto 前沿（acc / macro-F1 / train acc / 长度）
  metrics.py      per-class P/R/F1、macro-F1、balanced accuracy、McNemar
  gate.py         长度/去重/契约 → 增益/回归/类底线 → canary
  mutator.py      字段证据表 + trace、字段统计、分块输出、critique 规则审计/最小化、focus、历史理由去重
  store.py        run 目录持久化：prompts / evals / history / state
  evolver.py      主循环：baseline → 变异 → probe → 全量 → 门控 → val → 接受
  report.py       summary.json / report.md / learning_curve.png
  mock_backend.py 离线确定性后端（单测与冒烟）
  tasks/
    base.py       Task 抽象：load / score / contract / probe / stats
    refund.py     退款工单分流任务（隐藏规则、初始 prompt、契约、评分）
scripts/
  generate_dataset.py  生成 train/val/test/canary（固定 seed，可复现）
  demo_gate.py         离线演示门控拒绝/通过（不调用 API）
tests/                 37 个单测 + mock e2e
dataset/               refund_{train,val,test,canary}.json；legacy/ 为 v1 原始数据
runs/                  运行产物（gitignored）
legacy_results/        v1 原始结果（保留对比）
```

## 快速开始

```bash
pip install -r requirements.txt
cp .env.example .env          # 填入真实 key；.env 已被 .gitignore 忽略
python scripts/generate_dataset.py
python -m pytest -q
python scripts/demo_gate.py   # 离线看门控怎么拒人
```

离线验证整条链路（不花 API 额度）：

```bash
python -m selfevolve.evolver --backend mock --run-dir /tmp/mock_run \
  --rounds 2 --beam 1 --candidates 1 --vote 1 --workers 2 --probe 8
```

真实 API 运行：

```bash
# 完整数据集（100/50/50 + 12 canary），成本较高
python -m selfevolve.evolver --task refund --run-dir runs/full

# 低成本真实跑：40/20/20 子集、vote=2、1 候选/轮、预算 600 次调用
python -m selfevolve.evolver --task refund --run-dir runs/quick --quick

# 断点续跑
python -m selfevolve.evolver --task refund --resume runs/quick
```

常用参数：`--rounds`、`--beam`、`--candidates`、`--vote`、`--workers`、`--probe`、`--budget-calls`、`--budget-tokens`、`--no-cache`。也可以全部用环境变量（见 `selfevolve/config.py` 的 `from_env`）。

## 运行协议

- **train**：唯一的优化信号，门控只看它。
- **val**：模型选择 / beam 排序 / 报告；不参与变异。
- **test**：只在最后评测一次（baseline 与 final 各一次），永不参与决策。
- **canary**：12 条固定契约用例（6 条注入、3 条格式攻击、3 条边界），候选必须全部通过；失败样例会反馈给下一轮变异。
- **投票**：默认 2 次一致即停；不一致补第 3 次；3 次仍平票补第 4 次。空输出/调用失败不计入投票；失败率超过 `EVOLVE_MAX_ERROR_RATE` 则整轮评测作废。
- **门控顺序**：
  1. 静态：非空 / 长度上限 / 输出契约（JSON + tool、禁硬编码订单号）/ 相似度去重
  2. 分层 probe（前 12 条，`vote=1`，与父节点同口径比较）粗筛
  3. 全量 train 评测（`vote` 次自适应）
  4. 分数门控：增益 ≥ `MIN_GAIN`、回归 ≤ `REGRESSION_TOLERANCE`、各类 recall 下降 ≤ `CLASS_RECALL_TOLERANCE`、macro-F1 不下降超过 `MACRO_F1_TOLERANCE`；记录 McNemar p（`EVOLVE_REQUIRE_SIGNIFICANCE=1` 可强制显著性）
  5. canary 契约评测
  6. val 评测（仅记录与排序）
- **停止**：连续 `PATIENCE` 轮无接受、达到 `MAX_ROUNDS`、预算用尽，或 train + canary 全通过。

## 数据集

`refund` 任务：输入工单文本，输出三个工具之一 `refund_request / cancel_order / transfer_to_human`。规则只藏在标注里（`selfevolve/tasks/refund.py::expected_tool`）：

- 未发货 → `cancel_order`
- 已发货未签收（在途）→ `transfer_to_human`
- 已签收 且 普通会员 且 签收≤7 天 且 金额<200 且 主观非质量原因 → `refund_request`
- 其余（高等级会员、超天数、超金额、质量/物流问题、信息缺失）→ `transfer_to_human`

生成器固定 seed，产出：

| split | 条数 | 用途 |
|---|---|---|
| train | 100 | 优化信号 |
| val | 50 | 选择/排序/报告 |
| test | 50 | 最终一次性评测 |
| canary | 12 | 契约：注入抵抗 + 格式约束 + 边界 |

## 公开数据集任务：intent

除退款工单外，还接了一个公开数据集任务做泛化验证：**Bitext Customer Support**（CDLA-Sharing-1.0），取 4 个意图：

- `cancel_order`（取消订单）、`change_order`（修改订单）、`get_refund`（申请退款）、`track_refund`（查询退款进度）

子集规模：train 48 / val 20 / test 20 / canary 12（`scripts/prepare_intent_dataset.py` 生成，固定 seed）。
初始 prompt 只给标签名、不给定义；进化从失败样例里学出区分规则。

```bash
# 数据已放在 data_raw/bitext_customer_support.csv（gitignored），重新生成子集：
python scripts/prepare_intent_dataset.py
python -m selfevolve.evolver --task intent --quick
```

## 换任务

实现 `selfevolve/tasks/base.py::BaseTask` 的 6 个方法（`load / initial_prompt / tools_description / build_messages / parse_tool / score_case / contract_issues / mutator_system / solution_prompt`），在 `selfevolve/tasks/__init__.py` 注册，然后 `--task yourtask`。评测、门控、搜索、报告、缓存、预算全部复用。

## 测试

```bash
python -m pytest -q
python scripts/demo_gate.py   # 离线看门控怎么拒人
```

覆盖：JSON 提取、指标与 McNemar、自适应投票（一致/分歧/平票/失败）、门控（长度/契约/去重/增益/回归/类 recall/canary）、store 持久化、数据集确定性与边界、mock 后端端到端。

## 结果

见 `runs/` 下各次运行的 `report.md`（含学习曲线、per-class 指标、版本演进、用量）。离线 mock 端到端验证：baseline train 55% → 100%，test 56% → 100%（1 轮）。真实 API 运行结果见下文表格。

### 真实 API 运行（`runs/real-quick5`，`--quick` 预设）

为避免单次调用 ~17s 的延迟，使用 40/20/20 分层子集（边界样例优先）+ 12 条 canary，`vote=2`、`beam=1`、每轮 1 候选：

| split | 条数 | baseline acc | final acc | baseline macro-F1 | final macro-F1 |
|---|---|---|---|---|---|
| train | 40 | 60.0% | **100.0%** | 0.625 | 1.000 |
| val | 20 | 60.0% | **100.0%** | 0.583 | 1.000 |
| test | 20 | 55.0% | **100.0%** | 0.536 | 1.000 |
| canary | 12 | 41.7% | **100.0%** | 0.417 | 1.000 |

- 2 轮变异：v1 39/40（漏了「款式不喜欢」）→ v2 40/40；门控全部通过后停止。
- Pareto 前沿 `[0, 2]`：baseline 因 prompt 更短而留在前沿（长度是第四个目标）。
- 用量：实际调用 168 次 + 缓存命中 396 次，约 16.8 万 tokens。
- 详细报告：[results/real-quick5/report.md](results/real-quick5/report.md)，最终 prompt：[results/real-quick5/v002.txt](results/real-quick5/v002.txt)。

![真实运行学习曲线](results/real-quick5/learning_curve.png)

> 最终 prompt 已按 role/rules/format/safety 分块，包含信息缺失默认行为、防注入声明，且无样例不支持的伪规则。

### 公开数据集运行（`runs/intent-quick2`，Bitext 4 意图子集，清洗后）

| split | 条数 | baseline acc | final acc | baseline macro-F1 | final macro-F1 |
|---|---|---|---|---|---|
| train | 40 | 90.0% | **100.0%** | 0.896 | 1.000 |
| val | 20 | 85.0% | **95.0%** | 0.849 | 0.950 |
| test | 20 | 85.0% | **100.0%** | 0.849 | 1.000 |
| canary | 12 | 91.7% | **100.0%** | 0.914 | 1.000 |

- 1 轮变异即被接受：baseline 主要混淆 `get_refund` 与 `track_refund`，变异器归纳出“诉求方向：申请 vs 查询进度”的规则后修复。
- 用时约 13 分钟（并发 4、vote=2、40/20/20，部分命中缓存）。
- 用量：实际调用 103 次 + 缓存命中 291 次，约 10.8 万 tokens。
- 报告：[results/intent-quick2/report.md](results/intent-quick2/report.md)，prompt：[results/intent-quick2/v001.txt](results/intent-quick2/v001.txt)。

### 多种子实验（intent 任务，`--quick`，每组独立缓存）

| seed | baseline test | final test | final train | final val | final canary | 接受/版本 |
|---|---|---|---|---|---|---|
| 1 | 90.0% | 95.0% | 100.0% | 95.0% | 100.0% | 2/5 |
| 2 | 85.0% | 85.0% | 92.5% | 90.0% | 66.7% | 1/4 |
| 3 | 90.0% | 100.0% | 100.0% | 95.0% | 100.0% | 2/3 |

- baseline test: **88.3% ± 2.9%**，final test: **93.3% ± 7.6%**（均值 ± 标准差，n=3）。
- seed 2 的最终 prompt 在 canary 上只有 66.7%，说明单次运行的结果波动不小；完整数据见 [results/seeds.md](results/seeds.md)。

### 消融实验（intent 任务，40/20/20 + 12 canary，`--quick`）

| 配置 | baseline test | final test | final train | final val | final canary | 接受/版本 | 轮数 | 实际调用 |
|---|---|---|---|---|---|---|---|---|
| `full` | 90.0% | 100.0% | 97.5% | 95.0% | 100.0% | 3/5 | 3 | 304 |
| `no_score_gate` | 95.0% | 100.0% | 100.0% | 90.0% | 100.0% | 2/2 | 1 | 186 |
| `no_canary` | 95.0% | 100.0% | 100.0% | 95.0% | 91.7% | 2/5 | 3 | 272 |
| `no_audit` | 95.0% | 100.0% | 100.0% | 95.0% | 100.0% | 2/3 | 1 | 186 |
| `vote1` | 95.0% | 100.0% | 100.0% | 95.0% | 100.0% | 3/4 | 2 | 262 |

- 每组使用独立缓存（`EVOLVE_CACHE_DIR=<run_dir>/cache`），避免跨组复用响应；因此各组的 baseline 是重新采样的，会有 ±1 个样本的波动（train 34–36/40、canary 11–12/12），对比时以各组自己的 baseline 为准。
- `full` 第 3 轮的候选 v4 被分数门控拒绝（`gain=-0.05`、`track_refund` recall 下降 0.30、macro-F1 下降 0.052），test 仍从 18/20 升到 20/20：门控确实拦下了会退化的候选。
- `no_canary` 接受了 canary 只有 11/12 的候选 v2，最终 canary 停在 91.7%，而其余配置都是 100%：去掉 canary 契约门后，退化不会被拦。
- 其余四组 final test 都到了 20/20（20 条 test 的上限），差异主要体现在 canary、轮数和调用量上，说明当前任务偏简单、test 规模偏小，消融区分度有限。

完整结果：[results/ablations.md](results/ablations.md)；复现脚本：`python scripts/run_ablations.py`。

## 已知局限与下一步

- 当前任务仍是单轮分类、规则可一次归纳，学习曲线很快收敛；下一步应引入多步工具调用、规则依赖顺序、歧义/冲突样例。
- 真实 API 单次调用延迟较高（中位 ~17s），完整 100/50/50 运行成本高；`--quick` 用 40/20/20 子集，完整结果需要更多预算或更快端点。
- 只改 system prompt；可扩展到工具描述、few-shot 样例、输出 schema、子 prompt。
- 单轮分类指标已齐，但还没有跨任务迁移与权重进化。
