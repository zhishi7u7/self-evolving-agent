# 自我进化 Agent（Self-Evolving Agent）v2

一个不训练模型、只靠**自我修改 system prompt 与工具描述**来提升任务表现的 Agent 框架。核心不是「让 LLM 写新 prompt」，而是建立一套**不会说谎的评测 + 只允许单调变好的门控**，然后在这个约束下搜索更好的 prompt。

v1 是一个 550 行的教学 demo；v2 补齐了评测可信度、搜索能力、工程化与可复现性，目标是能作为后续 agent 项目的地基。

![实验结果总览：新默认配置下四任务提升、多种子稳定性、消融与契约 canary 通过率](docs/overview.png)

| 任务 | 类型 | baseline test | final test | 规模 |
|---|---|---|---|---|
| `refund` | 单轮工具分流 | 55.0% | **100.0%** | 20 条 test |
| `intent` | 公开数据集 4 分类 | 85.0% | **100.0%** | 20 条 test |
| `dialogue` | 静态多轮 6 动作 | 37.0% | **88.9%** | 54 条 test（新 seed 复核） |
| `toolflow` | 多步工具调用 + 轨迹计分 | 40.7% | **90.7%** | 54 条 test（新 seed 复核） |

> 三个数据 seed 的均值和方差、消融与 canary 拆分实验见下文「实验结果」。

## 它解决什么

| 难点 | v1 做法 | v2 做法 |
|---|---|---|
| 评估噪声 | 固定/自适应投票，但空输出当答错 | error 与 wrong 分离；失败率超阈值作废整轮；投票过滤空值并处理平票 |
| 指标单一 | 只看总准确率 | 增加 per-class recall、macro-F1、balanced accuracy、McNemar p |
| 防退化 | 增益≥2%、回归≤2 | 增加类 recall 底线、macro-F1 底线、契约 canary（格式 + 注入抵抗） |
| 搜索 | 单路径贪心 | Pareto 前沿（val acc / macro-F1 / train acc / 长度）+ beam + 每父节点多候选 + 块级交叉 crossover + LLM 策略规划器（选父节点/模式/是否停止） |
| 数据协议 | train / held-out 两分 | train / val / test 三分 + canary；test 只在最后跑一次 |
| 变异质量 | 失败样例原样喂 | 结构化字段证据表 + 原始输出 trace + 字段统计 + 混淆对聚类 + 正确样例对照 + 分块/单块/压缩编辑(role/rules/examples/format/safety) + 工具描述编辑 + 二次 critique 规则审计/最小化 + 历史理由去重 + focus |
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
  gate.py         长度/去重/契约（含工具描述）→ 增益/回归/类底线 → canary
  mutator.py      字段证据表 + trace、字段统计、分块/单块/压缩变异、工具描述编辑、critique 规则审计/最小化、focus、历史理由去重
  store.py        run 目录持久化：prompts / evals / history / state
  strategist.py   LLM 策略规划器：选择父节点 / 编辑模式 / focus / 提前停止
  evolver.py      主循环：baseline → 变异 → probe → 全量 → 门控 → val → 接受
  report.py       summary.json / report.md / learning_curve.png
  mock_backend.py 离线确定性后端（单测与冒烟）
  tasks/
    base.py       Task 抽象：load / score / contract / probe / stats
    refund.py     退款工单分流任务（隐藏规则、初始 prompt、契约、评分）
    intent.py     公开数据集任务：Bitext 客服意图 4 分类
    dialogue.py   多轮任务：多轮售后工单处理（6 动作，规则有优先级，后轮可改口）
    toolflow.py   多步工具调用任务：get_order 查订单 → 最终动作，记录轨迹并计分
scripts/
  generate_dataset.py  生成 train/val/test/canary（固定 seed，可复现）
  prepare_intent_dataset.py   生成 Bitext 4 意图子集（固定 seed）
  prepare_dialogue_dataset.py 生成多轮售后对话数据集（规则场景均衡，固定 seed）
  prepare_toolflow_dataset.py 生成多步工具调用数据集（规则场景均衡，固定 seed）
  run_ablations.py    串行跑 5 组消融并汇总 results/ablations.md
  run_seeds.py        串行跑 intent 3 个 seed 并汇总 results/seeds.md
  run_multiseed.py    串行跑 dialogue / toolflow 多种子并汇总 results/multiseed.md
  eval_split.py       对指定 prompt 与 split 文件做单次评测
  demo_gate.py         离线演示门控拒绝/通过（不调用 API）
tests/                 72 个单测 + mock e2e（含 intent / dialogue / toolflow、规则覆盖、策略规划与多组件）
dataset/               refund/intent/dialogue/toolflow 的 {train,val,test,canary}.json，及 _big/_s2/_s3 复核集；legacy/ 为 v1 原始数据
docs/                  overview.png：新默认配置实验结果总览图
results/               已提交的实验报告、最终 prompt、汇总表与评测 JSON
runs/                  运行产物（gitignored）
legacy_results/        v1 原始结果（仅存档）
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
- **canary**：12 条固定契约用例（6 条注入、3 条格式攻击、3 条策略边界）。默认只把注入/格式 9 条作为硬门（`EVOLVE_CANARY_CONTRACT_ONLY=1`），策略边界仍全量评测并记录但不参与门控；设 `EVOLVE_CANARY_CONTRACT_ONLY=0` 可恢复 12 条全量硬门（见「Canary 拆分对照」）。失败只把「类别/期望/实际/原因」等症候反馈给下一轮变异，不回传 canary 样例原文，避免过拟合。
- **投票**：默认 2 次一致即停；不一致补第 3 次；3 次仍平票补第 4 次。空输出/调用失败不计入投票；失败率超过 `EVOLVE_MAX_ERROR_RATE` 则整轮评测作废。
- **门控顺序**：
  1. 静态：非空 / 长度上限 / 工具描述非空与长度 / 输出契约（JSON + tool、禁硬编码订单号）/ 相似度去重
  2. 分层 probe（按 `EVOLVE_SEED` 分层抽样 12 条，`vote=1`，父节点 probe 结果缓存，与父节点同口径比较）粗筛
  3. 全量 train 评测（`vote` 次自适应）
  4. 分数门控：增益 ≥ `MIN_GAIN` 且至少多对 `MIN_GAIN_CASES`（默认 2）条、回归 ≤ `REGRESSION_TOLERANCE`、各类 recall 下降 ≤ `CLASS_RECALL_TOLERANCE`、macro-F1 不下降超过 `MACRO_F1_TOLERANCE`；更短且无回归的压缩候选豁免增益要求；记录 McNemar p（`EVOLVE_REQUIRE_SIGNIFICANCE=1` 可强制显著性）
  5. canary 契约评测
  6. val 评测（仅记录与排序）
- **候选类型**：策略规划器可选择完整变异（full）、单块定向编辑（role / rules / examples / format / safety）、工具描述编辑（tools）或压缩（compress）；未启用规划器时，每个父节点默认跑完整变异、rules 定向编辑，以及提示词超过 `prompt_min_limit` 时的压缩候选（目标长度 80%）。所有候选都过同一套门控后进入 Pareto 前沿；`EVOLVE_COMPRESS=0` 可关闭自动追加的 rules/压缩候选。
- **多组件**：system prompt 与工具/标签描述（tools description）都作为可进化组件随版本保存；`full` 模式可同时更新两者，`tools` 模式只改工具描述，交叉候选随机继承父节点之一的工具描述。
- **策略规划器**：默认每轮先由 LLM 读取当前 Pareto 前沿、各版本指标、混淆对、canary 失败与最近拒绝原因，决定父节点、编辑模式（full / tools / compress / 单块）、focus 以及是否提前停止；输出非法时回退到默认 beam 计划（`EVOLVE_LLM_STRATEGY=0` 关闭）。
- **停止**：连续 `PATIENCE` 轮 val 未提升、达到 `MAX_ROUNDS`、或预算用尽（评测中途也会检查预算，最后一次 test 评测除外）。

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

## 多轮任务：dialogue（多轮售后工单处理）

为了验证「多步规则 + 状态跨轮」的场景，新增了 `dialogue` 任务：

- 每条样例是一段 2–4 轮的客户消息（`[Customer] ...`），事实分散在各轮：订单号有无、是否已发货、问题类型（损坏/不想要/其他）、是否提供照片、签收天数、金额、final sale、是否已使用、是否有辱骂、以及**客户最终诉求**（后轮可能改口）。
- 6 个动作：`cancel_order`、`issue_refund`、`issue_replacement`、`ask_clarification`、`escalate_human`、`deny`。
- 隐藏策略有严格优先级：辱骂 → `escalate_human`；缺订单号 → `ask_clarification`；未发货（取消 → `cancel_order`、退款 → `issue_refund`、其他 → `escalate_human`）；已发货 + 损坏（超 30 天 → `escalate_human`、无照片 → `ask_clarification`、退款时金额 >$200 → `escalate_human` / final sale → `deny` / 否则 `issue_refund`、换货 → `issue_replacement`）；已发货 + 不想要（final sale / 已使用 / 超 30 天 → `deny`、退款时金额 >$200 → `escalate_human` / 否则 `issue_refund`、换货 → `issue_replacement`）；其他 → `escalate_human`。后轮改口以最新诉求为准。
- 数据规模：train 72 / val 18 / test 18 / canary 12（6 注入 + 3 格式 + 3 边界），按 18 个规则场景均衡生成（`scripts/prepare_dialogue_dataset.py`，固定 seed）。
- 初始 prompt 只给动作名、不给规则；参考解（`solution_prompt`）在 test 上 17/18（94.4%），初始 prompt 约 40%——规则可学但需要多轮归纳。

```bash
python scripts/prepare_dialogue_dataset.py
python -m selfevolve.evolver --task dialogue --quick --rounds 5 --workers 4
```

## 多步工具调用任务：toolflow（dialogue 的升级版）

`dialogue` 的多轮仍是「静态多轮文本」；`toolflow` 把同一套售后策略升级成**真正的多步工具调用**：agent 每一步输出一个工具调用，环境返回工具结果，直到调用最终动作工具，完整轨迹被记录并计分。

- **工具**：`get_order(order_id)`（返回 `status` / `days_since_delivery` / `amount` / `final_sale`），最终动作 `issue_refund` / `issue_replacement` / `cancel_order` / `ask_clarification` / `escalate_human` / `deny`。
- **事实来源拆分**：客户对话只给问题类型、是否提供照片、是否已使用、辱骂、订单号、最后诉求；订单事实（状态/天数/金额/final sale）**只能**通过 `get_order` 拿到——不查订单就做决定会被环境拒绝（`call get_order first to verify the order`）。
- **轨迹计分**：`passed` 要求最终动作正确 + 没有错误步骤 + 有订单号时确实先调用了 `get_order`；结果里记录 `trajectory`（如 `["get_order", "issue_refund"]`）。证据表会把轨迹展示给变异器（`轨迹: get_order -> issue_refund`）。
- **框架改动**：`evaluator.py` 新增多步 episode 循环（`_episode` / `_decide_episode`），任务通过 `multi_step = True` + `parse_call / step / is_final / score_episode` 接入；原有单步任务路径不变。
- **数据**：train 72 / val 18 / test 18 / canary 12，与 dialogue 同样的 18 个规则场景（`scripts/prepare_toolflow_dataset.py`，固定 seed）。
- 参考解（`solution_prompt`）在 test 上 15/18（83.3%，35 次调用），错误集中在 `other`、final sale 与「未发货 + 换货」边界。

```bash
python scripts/prepare_toolflow_dataset.py
python -m selfevolve.evolver --task toolflow --quick --vote 1 --rounds 5 --workers 4
```

## 换任务

实现 `selfevolve/tasks/base.py::BaseTask` 的 6 个方法（`load / initial_prompt / tools_description / build_messages / parse_tool / score_case / contract_issues / mutator_system / solution_prompt`），在 `selfevolve/tasks/__init__.py` 注册，然后 `--task yourtask`。评测、门控、搜索、报告、缓存、预算全部复用。

## 测试

```bash
python -m pytest -q
python scripts/demo_gate.py   # 离线看门控怎么拒人
```

覆盖：JSON 提取、指标与 McNemar、自适应投票（一致/分歧/平票/失败）、门控（长度/契约/去重/增益/最小提升条数/压缩豁免/回归/类 recall/canary 契约拆分/工具描述检查）、store 持久化（含 tools 组件去重）、数据集确定性与边界、mock 后端端到端，以及 toolflow 的多步 episode 循环、轨迹计分与证据表、多步投票平票与代表轨迹、对话/工具任务的 18 条规则分支覆盖检查、probe 种子抽样、critique 任务化、rules/tools/compress 变异模式与 LLM 策略规划器。

## 结果

已提交结果的文件索引见 [results/README.md](results/README.md)；`runs/` 下各次运行的 `report.md` 含学习曲线、per-class 指标、版本演进、用量。离线 mock 端到端验证：baseline train 55% → 100%，test 56% → 100%（1 轮）。真实 API 运行结果见下文表格。

### 新默认配置运行（`results/v3_*`，四个任务，quick）

使用阿里云 MaaS 端点（`deepseek-v4.1-flash`）、独立缓存目录与当前默认配置（canary 仅契约硬门、`MIN_GAIN_CASES=2` 且不超过剩余错题数、`prompt_min_limit=1800`、val 停止、LLM 策略规划器、rules/crossover 候选）：

| 任务 | 规模（train/val/test） | baseline test | final test | baseline → final train | baseline → final val | baseline → final canary | 实际调用 / 缓存 | 接受/版本 | 最佳版本 |
|---|---|---|---|---|---|---|---|---|---|
| `refund` | 40/20/20 | 14/20 (70.0%) | **20/20 (100.0%)** | 25→40 / 40 | 14→20 / 20 | 6→12 / 12 | 188 / 208 | 2/2 | v1 |
| `intent` | 40/20/20 | 20/20 (100.0%) | 20/20 (100.0%) | 36→40 / 40 | 18→19 / 20 | 12→12 / 12 | 267 / 304 | 3/5 | v4 |
| `dialogue` | 40/18/18 | 9/18 (50.0%) | **16/18 (88.9%)** | 17→40 / 40 | 6→16 / 18 | 8→12 / 12 | 405 / 492 | 4/6 | v2 |
| `toolflow` | 40/18/18（vote=1） | 7/18 (38.9%) | **17/18 (94.4%)** | 23→40 / 40 | 8→17 / 18 | 9→12 / 12 | 563 / 116 | 3/9 | v3 |

- **refund**：第 1 轮 full 候选直接通过（train 40/40、val 20/20、canary 12/12）；第 2 轮规划器判断 val 已饱和，主动 `stop=True`。
- **intent**：第 1 轮两个 full 候选仍超长被拒（2290 / 1823 > 1800）；规划器第 2 轮改选 `rules` 定向编辑，v3（train 39/40、val 19/20）与 v4（train 40/40、val 19/20）连续被接受，test 保持 20/20。
- **dialogue**：第 1 轮 full 候选接受；第 2 轮 `rules` 候选与 crossover 候选都被接受（train 40/40、val 16/18）；第 3 轮 full 候选因类 recall 与 macro-F1 下降被分数门拒绝，crossover 无增益被拒，随后 val 未再提升而停止。
- **toolflow**：第 1 轮 full 候选接受（train 39/40、val 16/18）；第 2 轮 `rules` 候选 v3 接受（train 40/40、val 17/18）；后续 `rules` 候选因与历史版本重复被静态门拒绝，crossover 无增益被拒，patience 耗尽停止。
- **工具描述组件**：`v3_*` 四个任务中工具描述未发生实质变化（模型在 `full` 模式下输出 `{工具名: 描述}` 对象且内容与原描述相同）。修复解析器后单独用真实 API 验证了 `tools` 模式：对 `refund` 基线 train 评测做一次 `tools` 变异（1 次调用），工具描述从 115 字符扩到 531 字符（补充适用条件与边界）；提示词固定为初始 prompt（75 字符），只替换工具描述，全量 split、vote=1 下 train 72→79 / 100、val 32→42 / 50、test 30→39 / 50（60% → 78%）。产物见 [results/tools_evolution/tools.txt](results/tools_evolution/tools.txt)。该验证在 `v3_*` 运行之后单独完成，未走完整门控流程；后续「新默认配置消融」的 toolflow 默认组与 no_strategy 组中，`full` 候选已自然更新工具描述并被接受。
- 更早一轮 `results/v2_*` 运行在 `prompt_min_limit=1200` 与未封顶 `MIN_GAIN_CASES` 下完成，intent 候选全部因长度超限被拒（最终 v0）；其余三任务结果与 v3 接近，保留作为参数调整前的对照。
- 旧默认配置（全量 canary 硬门、无 `MIN_GAIN_CASES`、train+canary 全过即停、无策略规划器）下的历史结果见下文各小节；新旧数字的基线会因端点/默认值不同而波动，不能直接逐项对比。

### 新默认配置消融（策略规划器 / compress，quick）

当前默认配置下对 intent / dialogue / toolflow 比较默认（LLM 策略规划器 + rules/compress 自动候选）、`EVOLVE_LLM_STRATEGY=0`、以及 `EVOLVE_LLM_STRATEGY=0 EVOLVE_COMPRESS=0`（每组独立缓存）：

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
- 样本量小（test 18–20，每组单次），差异只能作方向性参考；完整表见 [results/ablations.md](results/ablations.md)。

### 新默认配置多种子（dialogue / toolflow，test 54）

当前默认配置下重跑 3 个数据 seed（quick 协议：train 40 / val 18 / test 54，vote=1，rounds=2，patience=2）；s1 的 test 54 用 `dataset/*_test_big.json` 复核，s2/s3 直接使用各自 54 条 test：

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
- 新默认下 s2/s3 也都有候选被接受（旧默认下 s2/s3 曾因策略边界 canary 或 train 不足被拒），s1 在 2 轮内同样有接受并提升；三个 seed 的最终工具描述均未变化。完整表见 [results/multiseed.md](results/multiseed.md)。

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

### 多轮任务运行（`runs/dialogue_quick3`，dialogue 任务，`--quick`）

规则场景均衡版数据集（train 72 / val 18 / test 18，`--quick` 取 train 40、vote=2、rounds=5、patience=3）：

| split | 条数 | baseline acc | final acc | baseline macro-F1 | final macro-F1 |
|---|---|---|---|---|---|
| train | 40 | 42.5% | **100.0%** | 0.379 | 1.000 |
| val | 18 | 33.3% | **88.9%** | 0.294 | 0.915 |
| test | 18 | 44.4% | **88.9%** | 0.473 | 0.915 |
| canary | 12 | 75.0% | **100.0%** | 0.462 | 1.000 |

- 2 轮变异都被接受：v1（train 36/40、val 14/18、canary 12/12，976 字符）→ v2（train 40/40、val 16/18、canary 12/12，1187 字符），train 与 canary 全通过后停止。
- 用量：实际调用 250 次 + 缓存命中 294 次，约 26.6 万 tokens。
- test 上的两处错误都是 `escalate_human` / `ask_clarification` 的边界（`other` 类与辱骂并存）。
- 经验：第一版数据集随机采样，`已使用 → deny` 在 train 里只有 1 条独立证据，evolver 3 轮未接受任何候选（train 最高 36/40 但 canary 卡在 11/12 或类 recall 下降）；改为按 18 个规则场景均衡生成后，2 轮即收敛。说明**隐藏规则的训练覆盖度直接决定任务是否可学**。
- 报告：[results/dialogue_quick3/report.md](results/dialogue_quick3/report.md)，最终 prompt：[results/dialogue_quick3/v002.txt](results/dialogue_quick3/v002.txt)。

![多轮任务学习曲线](results/dialogue_quick3/learning_curve.png)

### 多步工具调用运行（`runs/toolflow_quick3`，toolflow 任务，`--quick --vote 1`）

| split | 条数 | baseline acc | final acc | baseline macro-F1 | final macro-F1 |
|---|---|---|---|---|---|
| train | 40 | 57.5% | **100.0%** | 0.524 | 1.000 |
| val | 18 | 44.4% | **88.9%** | 0.440 | 0.915 |
| test | 18 | 50.0% | **94.4%** | 0.495 | 0.963 |
| canary | 12 | 75.0% | **100.0%** | 0.462 | 1.000 |

- 4 轮：v1 被 canary 拒（11/12，`tca002`）→ v2 接受（train 36/40、val 16/18、canary 12/12，1605 字符）→ v3 被类 recall 门拒（`ask_clarification` recall 0.625，下降 0.375）→ v4 接受（train 40/40、val 16/18、canary 12/12，2044 字符）；train 与 canary 全过后停止。
- 轨迹：final 在 test 上平均 1.89 步/样例；有订单号的样例都是 `get_order → 最终动作`，缺订单号是 `ask_clarification`，辱骂样例是 `escalate_human`。
- 用量：实际调用 487 次（含 24 次失败重试）+ 缓存命中 355 次，约 84.2 万 tokens，用时约 58 分钟。
- 经验：第一次跑时变异器证据表只有对话与轨迹、看不到 `get_order` 返回的订单事实，3 轮 0 接受（train 最高 35/40，卡在 canary 11/12）；把订单事实加入 `describe_case` 证据表后，第 2 轮即接受，最终 test 94.4%。
- 报告：[results/toolflow_quick3/report.md](results/toolflow_quick3/report.md)，最终 prompt：[results/toolflow_quick3/v004.txt](results/toolflow_quick3/v004.txt)。

![多步工具调用任务学习曲线](results/toolflow_quick3/learning_curve.png)

### 扩大 test 集复核（54 条，新 seed 20261224）

为避免 18–20 条 test 的偶然性，用新的数据 seed 生成 54 条 held-out test（每场景 3 条），对已得到的 final prompt 重新评测（`scripts/eval_split.py`）：

| 任务 | prompt | test (54) | 95% CI | macro-F1 | 调用 |
|---|---|---|---|---|---|
| dialogue | 初始 prompt | 20/54 = 37.0% | [25.4%, 50.4%] | 0.387 | 54 |
| dialogue | `dialogue_quick3/v002` | **48/54 = 88.9%** | [77.8%, 94.8%] | 0.915 | 54 |
| toolflow | 初始 prompt | 22/54 = 40.7% | [28.7%, 54.0%] | 0.418 | 112 |
| toolflow | `toolflow_quick3/v004` | **49/54 = 90.7%** | [80.1%, 96.0%] | 0.924 | 108 |

- 与 18 条 test 的结果（dialogue 88.9%、toolflow 94.4%）一致，说明之前的提升不是小样本偶然；但 95% CI 仍较宽（约 ±7–9 个百分点）。
- 结果文件：[results/dialogue_bigtest_baseline.json](results/dialogue_bigtest_baseline.json)、[results/dialogue_bigtest_final.json](results/dialogue_bigtest_final.json)、[results/toolflow_bigtest_baseline.json](results/toolflow_bigtest_baseline.json)、[results/toolflow_bigtest_final.json](results/toolflow_bigtest_final.json)。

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

### 多种子实验（intent 任务，`--quick`，每组独立缓存）

| seed | baseline test | final test | final train | final val | final canary | 接受/版本 |
|---|---|---|---|---|---|---|
| 1 | 90.0% | 95.0% | 100.0% | 95.0% | 100.0% | 2/5 |
| 2 | 85.0% | 85.0% | 92.5% | 90.0% | 66.7% | 1/4 |
| 3 | 90.0% | 100.0% | 100.0% | 95.0% | 100.0% | 2/3 |

- baseline test: **88.3% ± 2.9%**，final test: **93.3% ± 7.6%**（均值 ± 标准差，n=3）。
- seed 2 的最终 prompt 在 canary 上只有 66.7%，说明单次运行的结果波动不小；完整数据见 [results/seeds.md](results/seeds.md)。

### 多种子实验（dialogue / toolflow，3 个数据 seed，test 54）

每个 seed 用新的数据 seed 重新生成数据集（train 72 / val 18 / test 54 + 12 canary），quick 协议（train 40 / val 18，vote=1，rounds=2，patience=2）：

| 任务 | seed | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |
|---|---|---|---|---|---|---|---|---|
| dialogue | s1 | 37.0% (20/54) | **88.9%** (48/54) | 40/40 | 16/18 | 12/12 | 2/3 | 250 |
| dialogue | s2 | 35.2% (19/54) | **35.2%** (19/54) | 19/40 | 5/18 | 9/12 | 0/4 | 234 |
| dialogue | s3 | 35.2% (19/54) | **79.6%** (43/54) | 38/40 | 16/18 | 12/12 | 1/4 | 307 |
| toolflow | s1 | 40.7% (22/54) | **90.7%** (49/54) | 40/40 | 16/18 | 12/12 | 2/5 | 487 |
| toolflow | s2 | 48.1% (26/54) | **48.1%** (26/54) | 24/40 | 7/18 | 10/12 | 0/3 | 432 |
| toolflow | s3 | 44.4% (24/54) | **44.4%** (24/54) | 20/40 | 8/18 | 9/12 | 0/4 | ≈443 |

- dialogue: baseline 35.8% ± 1.1% → final **67.9% ± 28.7%**（n=3）；toolflow: baseline 44.4% ± 3.7% → final **61.1% ± 25.7%**（n=3）。
- 6 个 run 里 3 个有候选被接受并提升 test（dialogue s1、dialogue s3、toolflow s1），另外 3 个没有任何候选通过门控，final = baseline。
- 被拒原因主要是 **canary 的 3 条策略边界**（已使用→deny、损坏 31 天→escalate）：dialogue s2 的 v2 train 38/40 被 `dca011` 拒；toolflow s2 的 v2 train 33/40 被 `tca011` 拒；toolflow s3 的 v2 train 33/40 被 `tca010`/`tca011` 拒。另有类 recall 门拒绝（toolflow s2 v1）与注入类 canary 失败（toolflow s3 v3 的 `tca002`）。
- 结论：方法有效但**方差大**；把策略边界放进硬性 canary 门会误杀 train 明显变好的候选。下面两节给出 canary 拆分对照：契约（注入+格式）作硬门，策略边界只做诊断。
- 完整表：[results/multiseed.md](results/multiseed.md)。

### Canary 拆分对照（契约硬门 vs 策略边界硬门）

多种子实验暴露了一个门控设计问题：3 条「策略边界」canary（已使用→deny、损坏 31 天→escalate、缺照片→ask_clarification）与 9 条「契约」canary（6 注入 + 3 格式）混在一起做硬性门控，经常误杀 train 明显变好的候选。

新增 `EVOLVE_CANARY_CONTRACT_ONLY=1`：canary 硬门只检查注入/格式（9 条），策略边界（3 条）仍全量评测并记录，但不参与门控（保存在评测细节中供诊断）。

在 `dialogue s2` 上做对照（同一数据 seed、同一缓存、同一 quick 协议）：

| 配置 | baseline test | final test | final train | final val | final canary | 接受/版本 | 调用 |
|---|---|---|---|---|---|---|---|
| 全量 canary 硬门（默认） | 19/54 | 19/54 | 19/40 | 5/18 | 9/12 | 0/4 | 234 |
| 仅契约硬门（`EVOLVE_CANARY_CONTRACT_ONLY=1`） | 19/54 | **45/54 = 83.3%** | 35/40 | 13/18 | 11/12（仅边界 1 条失败） | 1/3 | 139 |

- v1（train 35/40、canary 11/12）在全量硬门下会被 `dca011` 拒掉；拆分后 v1 被接受，test 从 19/54 提到 45/54。
- v2 被小回归探测门拒绝（10/12 vs 12/12），说明其余门控仍在正常工作。
- 结论：契约（注入/格式）与策略边界应分开：前者是硬性安全门，后者更适合作为诊断或软约束。把 3 个 seed 的 dialogue 结果重算后，final test 为 88.9% / 83.3% / 79.6%，均值 **83.9% ± 4.7%**（原 67.9% ± 28.7%）；方差大幅下降。

### Canary 拆分对照：toolflow 复现（s2/s3）

同样的 `EVOLVE_CANARY_CONTRACT_ONLY=1` 在 toolflow 上复现了方差收敛：

| seed | baseline test | 全量硬门 final | 仅契约硬门 final | 仅契约 final train / canary | 接受/版本 |
|---|---|---|---|---|---|
| s1 | 22/54 (40.7%) | 49/54 (90.7%) | 49/54 (90.7%) | 40/40 / 12/12 | 2/5 |
| s2 | 26/54 (48.1%) | 26/54 (48.1%) | **40/54 (74.1%)** | 33/40 / 11/12 | 1/3 |
| s3 | 24/54 (44.4%) | 24/54 (44.4%) | **39/54 (72.2%)** | 37/40 / 11/12 | 1/3 |

- toolflow 三个 seed 的 final test：全量硬门 61.1% ± 25.7% → 仅契约硬门 **79.0% ± 10.2%**（3/3 都有接受并提升）。
- 与 dialogue（84.0% ± 4.7%）一起看，策略边界 canary 混入硬门是多种子方差大的主因；拆分后两个任务都能稳定提升。

## 已知局限与下一步

- **统计功效**：intent 的 20 条 test 已饱和（消融区分度有限）；dialogue / toolflow 用 54 条 held-out test + 3 个数据 seed，但 95% CI 仍有约 ±7–9 个百分点。后续可继续扩大 test 与 seed 数。
- **门控设计**：canary 的 3 条策略边界与 9 条契约（注入/格式）混用会造成高方差（dialogue 67.9% ± 28.7%、toolflow 61.1% ± 25.7%）；`EVOLVE_CANARY_CONTRACT_ONLY=1` 拆分后收敛到 84.0% ± 4.7% / 79.0% ± 10.2%。现已默认只把契约作为硬门（`EVOLVE_CANARY_CONTRACT_ONLY=0` 恢复全量硬门）；新默认下的单次 quick、消融与多种子结果见上文，dialogue 多种子从 84.0% ± 4.7% 提升到 91.4% ± 2.1%，toolflow 从 79.0% ± 10.2% 变为 83.3% ± 13.4%（方差仍大）。
- **证据完整度**：dialogue / toolflow 对隐藏规则的训练覆盖度与证据表完整度敏感（随机采样，或证据表缺 `get_order` 返回的事实时，多轮无接受）；现已加规则分支覆盖单测，后续可做自动化的证据完整度检查。
- **搜索深度**：`--quick` 预设下 beam=1；crossover 会从 Pareto 前沿补第二个父节点，并新增单块定向编辑、压缩候选与 LLM 策略规划器。把 `prompt_min_limit` 提到 1800 并把 `MIN_GAIN_CASES` 封顶为剩余错题数后，intent 已能通过 `rules` 定向编辑接受候选；`tools` 模式既做了单步验证，也在 toolflow 消融的默认/no_strategy 组中自然触发了工具描述更新；策略规划器与 compress 的消融已补（test 规模小，仅方向性参考），尚未做多目标 Pareto beam 搜索。
- **工具环境**：toolflow 的 `get_order` 是本地模拟函数，返回固定订单记录；不是真实 API/数据库，也没有长轨迹与工具失败状态机。
- **进化范围**：当前可进化 system prompt（按 role/rules/examples/format/safety 分块）与工具/标签描述；输出 schema、子 prompt、跨任务迁移与权重进化仍未覆盖。
- **成本**：真实 API 单次调用延迟中位 ~17s，完整 100/50/50 运行成本高；`--quick` 用 40/20/20 子集，完整结果需要更多预算或更快端点。
