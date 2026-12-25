# 自进化运行报告 — intent

- 运行目录: `runs/v2_intent`
- 模型: `deepseek-v4.1-flash`
- 投票次数: 2 | 并发: 4 | beam: 1 | 每父节点候选: 1

## 数据集

| split | total | cancel_order | change_order | get_refund | track_refund |
|---|---|---|---|---|---|
| train | 40 | 10 | 10 | 10 | 10 |
| val | 20 | 5 | 5 | 5 | 5 |
| test | 20 | 5 | 5 | 5 | 5 |
| canary | 12 | 3 | 3 | 3 | 3 |

## Baseline vs Final

| split | baseline acc (95% CI) | final acc (95% CI) | baseline macro-F1 | final macro-F1 | baseline balanced | final balanced |
|---|---|---|---|---|---|---|
| train | 90.0% [77.0%, 96.0%] | 90.0% [77.0%, 96.0%] | 0.8958 | 0.8958 | 0.9 | 0.9 |
| val | 90.0% [69.9%, 97.2%] | 90.0% [69.9%, 97.2%] | 0.9 | 0.9 | 0.9 | 0.9 |
| test | 100.0% [83.9%, 100.0%] | 100.0% [83.9%, 100.0%] | 1.0 | 1.0 | 1.0 | 1.0 |
| canary | 100.0% [75.8%, 100.0%] | 100.0% [75.8%, 100.0%] | 1.0 | 1.0 | 1.0 | 1.0 |

## Final 模型在 test 上的 per-class 指标

| class | precision | recall | f1 | support |
|---|---|---|---|---|
| cancel_order | 1.0 | 1.0 | 1.0 | 5 |
| change_order | 1.0 | 1.0 | 1.0 | 5 |
| get_refund | 1.0 | 1.0 | 1.0 | 5 |
| track_refund | 1.0 | 1.0 | 1.0 | 5 |

## 版本演进

| id | round | parent | source | accepted | train | val | canary | len | audit | rationale |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | None | baseline | ✅ | 90.0% | 90.0% | 100.0% | 238 |  | initial |
| 1 | 1 | 0 | mutate | ❌ | - | - | - | 1952 | 1) 规则中把「expecting/waiting for a refund or compensation amoun | 失败样例均为“陈述期望收到某笔退款/补偿金额”，被误判为申请退款(get_refund)。对照正确样例可见：get_refund 是“提出/请求退款”的诉求（a |
| 2 | 1 | 0 | mutate | ❌ | - | - | - | 1738 | 1) 规则中 track_refund 的「waiting for/expecting a refund or comp | 失败样例显示：当客户只是陈述“期待/等待某笔退款或补偿金额”时，模型误判为 get_refund；正确样例表明，get_refund 是“请求/申请拿回钱”，而 |
| 3 | 2 | 0 | mutate | ❌ | - | - | - | 1571 | 1) 规则4中「expresses waiting/expectation for a refund or compen | 失败样例均为“表达对某笔金额的期待/等待（expect/waiting for ... $X）”，属于查询退款/补偿进度，而非发起退款申请。需按诉求方向区分：发 |
| 4 | 2 | 0 | mutate | ❌ | - | - | - | 1748 | 1) 失败样例显示「waiting for / expect a refund/compensation/restitu | 失败样例均为“等待/期望某笔金额返还”的表述被误判为 get_refund。对照正确样例可见：get_refund 是“请求/申请退款”（obtain mone |

Pareto 前沿（val acc / val macro-F1 / train acc / 长度）: `[0]`

候选来源: baseline 1/1 接受 | mutate 0/4 接受

## 策略规划器决策

| round | parent | mode | focus | stop | reason |
|---|---|---|---|---|---|
| 1 | 0 | full | 区分 track_refund 与 get_refund 的意图边界 | False | 当前 val=0.9，仍有明确混淆（期望 track_refund 实际 get_refund），且仅第 1 轮、patience 充足；应基于基线完整重写提示 |
| 2 | 0 | full | 区分 track_refund 与 get_refund 的意图边界 | False | 当前 val=0.9，仍有提升空间；主要混淆是 track_refund 与 get_refund。上一轮候选因长度超限被拒，本轮需在 1200 字符内做精简重 |

![learning curve](learning_curve.png)

## 最终提示词

```text
You are a customer support intent classifier. Read the customer message and choose the correct intent label.
Output only a JSON object of the form {"label": "<label>"}.
```

## 最终工具描述

```text
available labels: cancel_order, change_order, get_refund, track_refund
```

## 用量

- 实际调用: 102 | 缓存命中: 132 | 失败: 0
- tokens: prompt=20908, completion=5763, total=26671

## 复现

```bash
python -m selfevolve.evolver --task intent --run-dir <new_run_dir>
```
