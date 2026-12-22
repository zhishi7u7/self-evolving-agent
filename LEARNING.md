> **v2 说明**：本文是 v1（550 行教学版）的逐模块学习笔记，模块路径已从 `src/` 迁移到 `selfevolve/`，行为也有增强（见 README.md 的 v2 变更表）。原理部分仍然适用；最新实现请以 `selfevolve/` 为准。

# 自我进化 Agent 学习笔记

> 配合代码阅读：[src/](src/) 下 9 个文件，约 550 行。
> 建议阅读顺序：本文第 1~2 节建立直觉 → 读 `evolver.py` → 再看其他模块。

---

## 1. 一句话原理

**自我进化 = 一个搜索循环：让 LLM 改自己的 prompt → 在评测集上打分 → 只有严格变好才保留。**

不训练模型权重，只改「外部状态」（这里是系统提示词）。关键不在"让模型写新 prompt"（这很容易），而在**怎么判断改了确实更好**——所以 60% 的代码都在做评测和门控。

```
        ┌──────────────────────────────────────────────┐
        │                                              │
        ▼                                              │
   当前最佳 prompt ──► 评测 train 集 ──► 挑出失败样例     │
                                             │         │
                                             ▼         │
                                    变异器 LLM 改写 prompt│
                                             │         │
                                             ▼         │
                                   门控1: 长度 / 去重     │
                                             │         │
                                             ▼         │
                              小回归集探测（前 8 条，便宜）  │
                                             │         │
                                             ▼         │
                                 全量 train 评测 + 门控2  │
                                             │         │
                              ┌──────────────┴───────┐ │
                              ▼                      ▼ │
                         变好 → 接受             没变好 → 丢弃
                              │                      │
                              ▼                      │
                        held-out 验证（只记录，不参与决策）│
                              └──────────────────────┘
```

---

## 2. 任务为什么这样设计

任务是「退款工单分流」：输入工单文本，输出三个动作之一。

| 工具 | 含义 |
|---|---|
| `refund_request` | 自动退款 |
| `cancel_order` | 取消订单 |
| `transfer_to_human` | 转人工 |

**真正决定分流结果的规则不在 prompt 里，只藏在标注数据里**（这是整个项目能成立的关键设计）：

- 未发货 → `cancel_order`
- 已发货 且 普通会员 且 签收 ≤ 7 天 且 金额 < 200 元 且 问题是非质量类（不合身/颜色不喜欢等）→ `refund_request`
- 其余（高等级会员、超天数、超金额、质量问题/破损/发错货）→ `transfer_to_human`

初始 prompt 只有 75 个字符，什么规则都没写。于是 baseline 只有 17/30。Agent 必须从失败样例里**归纳出规则**并写进 prompt 才能提升——这就是"进化"发生的空间。

> 反面教材：如果规则直接写在工具描述或 prompt 里，baseline 就是 100%，进化无从谈起。做自我进化实验，任务必须留有「可学会但没告诉它」的东西。

---

## 3. 目录与模块职责

```
self-evolving-agent/
├── dataset/
│   ├── train.json      30 条训练样例（进化用）
│   └── heldout.json    15 条留出样例（泛化验证，永不参与接受决策）
├── src/
│   ├── config.py       所有超参集中在这里
│   ├── llm.py          模型调用：429 退避重试 + JSON 提取
│   ├── dataset.py      加载数据、生成工具描述文本
│   ├── evaluator.py    评测：跑样例 + 打分 + 多数投票
│   ├── mutator.py      变异器：失败/正确样例 → 新 prompt
│   ├── gate.py         门控：长度、去重、分数、回归检查
│   ├── store.py        版本快照、diff、历史落盘
│   ├── evolver.py      主循环，串起以上所有
│   └── plot.py         画学习曲线
└── results/            运行时产出：history.json / prompts/ / summary.json / learning_curve.png
```

依赖方向是一条直线，没有循环依赖：

```
evolver ──► evaluator ──► llm / dataset
   │
   ├──► mutator ──► llm
   ├──► gate    ──► config
   └──► store
```

---

## 4. 逐个模块讲清楚

### 4.1 `llm.py` — 调模型的两个坑

**坑1：429 限流。** 这个 API 有并发上限，12 个并发会大量失败。解法：
- `config.py` 把 `MAX_WORKERS` 降到 4
- `chat()` 里识别 429/rate_limit 错误，做指数退避 + 随机抖动重试 6 次

**坑2：reasoning 吃光 token。** 这个模型默认带思考过程，思考也会消耗 `max_tokens`。预算给小了就返回空字符串。解法：

```python
extra = {"reasoning_effort": reasoning_effort} if reasoning_effort else {}
...
r = client().chat.completions.create(model=MODEL, messages=..., **extra)
```

`reasoning_effort="none"` 直接关闭思考。对比：同一请求 max_tokens=200 时，默认模式耗尽 147 个 completion token（其中 136 是 reasoning）；关闭后只用了 8 个 token，且输出稳定。

**JSON 提取 `extract_json()`**：模型偶尔会包 ```json 代码块或前后带废话。依次尝试三种候选：原文 → 去代码块 → 首尾花括号之间。

---

### 4.2 `evaluator.py` — 评测与降噪

评测函数 `evaluate(prompt, data, vote)` 做四件事：

1. **拼消息**：system 是当前 prompt，user 是「工具描述 + 工单 + 输出格式」
2. **调用并解析**：取 `tool` 字段
3. **打分 `score_case`**：工具名精确匹配即通过（`param_match` 还支持可选参数校验）
4. **并发**：`ThreadPoolExecutor(MAX_WORKERS)`

**核心难点：模型输出有噪声。** 实测同一个 prompt、temperature=0 连跑两次，个别样例结果会翻转（有 1~2 条抖动）。这种噪声会让门控把「没变好」误判成「变好」，整个进化就变成随机游走。

**解法：自适应多数投票 `_decide()`**

```python
raws = [_one_call(messages) for _ in range(2)]       # 先跑 2 次
tools = [parse_tool(r) for r in raws]
if votes >= 3 and len(set(tools)) > 1:                # 不一致才补第 3 次
    raws.append(_one_call(messages))
winner = Counter(tools).most_common(1)[0][0]          # 取多数
```

为什么不固定跑 3 次？因为实测大多数工单前两次就一致，少跑一次省 ~1/3 时间和 token。实测 5 条样例在投票后两次评测结果完全一致。

`_one_call()` 里还有一层：如果解析不出 `tool`（空输出），最多重试 3 次，避免空响应污染分数。

---

### 4.3 `mutator.py` — 让模型归纳规则

输入：当前 prompt、失败样例、**正确样例**、历史修改理由。
输出：`{"rationale": "修改理由", "prompt": "完整新提示词"}`。

**这里有个踩过的大坑：只给失败样例，模型会推伪相关。**

只看到失败样例时，变异器总结出「签收 3~7 天」这种假规则——因为碰巧多数失败样例的天数分布。它写进 prompt 后 train 从 19→24 涨了，却在 2 条原本对的样例上出现回归。

**解法：同时喂正确样例做对照。** 正确样例告诉模型「这些边界不能动」。prompt 里明确写：

```
## 失败样例（当前判错）
...
## 正确样例（当前已判对，用于对照边界，不要改坏）
...
```

同时给历史修改理由（`prev_mutations[-6:]`），避免每轮重复同样的修改。

变异器输出为空时最多重试 3 次（同一个稳定性问题）。

---

### 4.4 `gate.py` — 单调门控（防退化）

所有候选 prompt 要过四道关，任意一道不过就丢弃：

| 检查 | 函数 | 规则 |
|---|---|---|
| 非空 / 长度 | `check_length` | 非空；`len(new) ≤ max(len(old)×2.0+40, 1200)` |
| 去重 | `check_duplicate` | 与历史版本相似度 > 0.95 或哈希相同 → 拒 |
| 分数提升 | `check_score` | `new_score - best_score ≥ MIN_GAIN (0.02)` |
| 回归容忍 | `check_score` | 原本通过的样例里，变失败的条数 ≤ 2 |

**两个参数是踩坑后调出来的：**

1. **长度上限下限 1200**：最初是 `len(old) * 1.25 + 40`，而初始 prompt 只有 109 字符，上限才 133——变异器想补规则根本写不下，连续 3 轮被拒导致提前停止。后来把 `PROMPT_MIN_LIMIT` 设成 1200，才开始正常进化。
2. **回归容忍 2 条**：最初严格「有一条回归就否决」。但净提升 +5 条却因 2 条翻转被整轮否决，进化卡死。改成「净提升达标（≥2%）时容忍 ≤2 条回归，超过才拒」。

---

### 4.5 `store.py` — 版本记忆

`Store` 维护 `versions` 列表。每个版本记录：

```python
{
  "index": 0, "hash": "5094c4877b", "prompt": "...", "length": 75,
  "train_score": 0.567, "train_passed": 17,
  "heldout_score": 0.4,  "heldout_passed": 6,
  "rationale": "initial", "accepted": True, "parent": None,
  "timestamp": "...", "diff": "unified diff 文本"
}
```

- 每次 `add()` 自动落盘 `results/history.json` 和 `results/prompts/vNN.txt`（可回滚的完整快照）
- `diff` 是父版本到本版本的 unified diff，方便事后看每轮改了什么
- `best_index` 指向当前最佳版本；`best()` 返回它。停止时选的是 **best 而不是最后一个版本**（最后几轮可能变差）
- 被拒的版本也会记录（`accepted=False`，分数可为 `None`），保留完整尝试历史

`seen_before()` 用 `difflib.SequenceMatcher` 算相似度，防止来回震荡改回旧版本。

---

### 4.6 `evolver.py` — 主循环

核心循环（简化版）：

```python
base_train = evaluate(INITIAL_PROMPT, train_data)
store.add(INITIAL_PROMPT, base_train, base_held, rationale="initial", accepted=True)

for round_no in range(1, MAX_ROUNDS + 1):
    failures = [d for d in best_train["details"] if not d["passed"]]
    if not failures:
        break                                    # 全对，停止

    cand = mutate(best_prompt, ..., failures, passes, max_len, history)
    if Gate.check_length(...) or Gate.check_duplicate(store, ...):
        patience_left -= 1; continue             # 门控1

    quick = probe(new_prompt, train_data, 8)      # 小回归集探测（vote=1，便宜）
    if quick["passed"] < quick_old - 1:
        patience_left -= 1; continue             # 探测明显下降，跳过全量

    new_train = evaluate(new_prompt, train_data)   # 全量 train
    if Gate.check_score(best_score, new_train, ...):
        patience_left -= 1; continue             # 门控2

    new_held = evaluate(new_prompt, held_data)     # 只验证，不参与决策
    store.add(new_prompt, new_train, new_held, accepted=True)
    best_prompt, best_train = new_prompt, new_train
    patience_left = PATIENCE
```

**四个值得注意的设计：**

1. **小回归集探测在 `probe` 用的是 `vote=1`**（不投票）：它只用来做「明显变差就跳过」的粗筛，省时间；全量评测才用完整投票。
2. **`held-out` 永远不参与接受决策**，只在接受后记录分数。如果拿 held-out 来筛选版本，它就变成了训练集，泛化验证就失效了。
3. **`patience_left`**：连续 3 轮（`PATIENCE`）没有任何版本被接受 → 提前停止。被接受时重置为 3。
4. **停止时取 `store.best()`**，不是最后写入的版本。

---

## 5. 一次真实进化的完整过程

初始 prompt（75 字符）：

```
你是电商客服退款工单分流助手。根据工单文本和可用工具说明，判断应该走哪个处理动作。
只输出一个 JSON 对象，形如 {"tool": "工具名"}。
```

**Baseline**：train 17/30（57%），held-out 6/15（40%）。13 条失败，大多是「该转人工的在走自动退款」。

**第 1 轮变异**（变异器同时看到 13 条失败 + 17 条正确样例）：
- 归纳出：「未发货→取消；已发货时仅普通会员、签收≤7 天、金额<200、非质量类问题→自动退款；其余转人工」
- 小回归集探测：新 8/8 vs 旧 5/8
- 全量 train：**30/30**；held-out：**15/15**
- 门控通过 → 接受 v1 → `failures` 为空 → 停止

最终 prompt（408 字符，从 75 字符长出来的）：

```
你是电商客服退款工单分流助手。先解析工单中的：是否已发货、签收天数、金额、会员等级、问题类型。按以下优先级判定，输出对应工具：

1. 订单尚未发货 → cancel_order。
2. 已发货时，只有同时满足以下全部条件才走 refund_request：
   - 会员等级为普通会员（黄金、铂金等等级一律不自动退款）
   - 签收天数 ≤ 7 天（超过 7 天转人工）
   - 金额 < 200 元（≥200 元转人工）
   - 问题属于主观非质量类：不合身、尺码不合适、颜色不喜欢、不想要
3. 其余情况一律 transfer_to_human，包括：商品质量问题、破损、发错货等质量/责任类问题（无论金额天数会员）、以及不满足条件2任一项的工单。

难以判断或信息缺失时，默认 transfer_to_human。
只输出一个 JSON 对象，形如 {"tool": "工具名"}，不要输出其他内容。
```

held-out 也满分，说明学到的是**通用规则**而不是死记 train 样例。

---

## 6. 三个难点的对应解法（速查）

| 难点 | 症状 | 本项目的解法 | 代码位置 |
|---|---|---|---|
| 评估不可靠 | 同 prompt 两次评测结果不同 | 自适应多数投票（2 次一致即停，分歧补第 3 次） | `evaluator._decide` |
| 评估不可靠 | LLM 输出空/带废话 | 空输出重试 + 多层 JSON 提取 | `evaluator._one_call`, `llm.extract_json` |
| 防退化 | 改完变差 / 越改越差 | 门控：提升 ≥2%、回归 ≤2 条、长度上限、去重 | `gate.Gate.check_*` |
| 防退化 | 改坏了回不去 | 全版本快照 + diff，停止时取历史 best | `store.Store` |
| 收敛 | 反复震荡 / 死循环 | 相似度去重 + 连续 3 轮无提升停止 + 最大轮数 12 | `store.seen_before`, `evolver.main` |
| 收敛 | 每轮全量评测太慢 | 前 8 条小回归集先粗筛 | `evolver.probe` |
| 变异质量 | 模型瞎猜伪相关规则 | 同时喂正确样例作对照 + 历史理由防重复 | `mutator.mutate` |

---

## 7. 如何读实验结果

跑完 `python3 src/evolver.py` 后看：

```bash
cat results/summary.json        # 最终摘要：baseline vs final、各版本分数
cat results/run.log             # 逐轮日志：变异理由、探测、门控决定
python3 src/plot.py             # 终端表格 + learning_curve.png
cat results/prompts/v01.txt     # 某版本完整 prompt
python3 -c "import json;print(json.load(open('results/history.json'))['versions'][1]['diff'])"  # 看 diff
```

`run.log` 里每条「门控拒绝（…）」都是有用的诊断信号：如果反复出现 `长度超限` 或 `空提示词` 或 `提升不足`，说明对应参数/模块需要调。

---

## 8. 换成你自己的任务怎么改

本项目是一个**范式**，换任务只动 3 个地方：

1. **`dataset/*.json`**：换成你的任务样例，`expected` 换成你的标准答案（比如分类标签、抽取字段）
2. **`evaluator.py`**：改 `score_case` 的打分逻辑（分类→标签相等；抽取→字段匹配；生成→LLM 裁判/规则校验）
3. **`evolver.py` 的 `INITIAL_PROMPT`**：写一个「什么规则都不给」的最小 prompt
4. **`mutator.py` 的 `MUTATOR_SYSTEM`**：告诉它你的任务是什么、要求什么格式、规则从样例归纳

其余模块（门控、store、主循环、投票）基本原样可用。

**任务设计三原则**（决定项目有没有价值）：
- 有「可学会但没告诉它」的知识 → 否则 baseline 就满分
- 有确定性打分 → 否则每次评测都是主观判断，进化不可信
- 样例分布要覆盖规则边界 → 否则学到的可能只是巧合

---

## 9. 已知局限与进阶方向

| 局限 | 现象 | 进阶做法 |
|---|---|---|
| 一轮就收敛 | 本任务 baseline 57% → 1 轮 100%，学习曲线太短 | 拆出多层级规则（先判类型再判阈值）、让失败样例有依赖顺序 |
| 单路径贪心 | 只保留 1 个 best，可能陷局部最优 | beam search 保留 top-k 候选；定期插入"大改探索" |
| 只改 prompt | 工具描述、few-shot 样例都不动 | 扩展变异器同时改写工具描述 / 增删样例 |
| 没有统计显著性 | 提升阈值是写死的 2% | 按样例数算标准差，要求提升 > 1 个标准差 |
| 成本不可控 | 每轮 = 2~3 次全量评测 | 缓存未变部分的评测结果、按失败类型分组采样 |
| 只测单轮独立 | 没有多步任务（工具调用链） | 把评测改成多轮对话 + 最终状态检查 |

---

## 10. 一句话总结

**自我进化 Agent 的本质不是"让 AI 变得更强"，而是"建立一个不会说谎的评估 + 一套只允许单调变好的门控，然后让 LLM 在这个约束下自己搜索更好的 prompt"。**

看懂这一点，`evaluator.py` 和 `gate.py` 才是这个项目里最值得读的两个文件。
