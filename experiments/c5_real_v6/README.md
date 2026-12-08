# C5-real-v6：真实错误

## 一句话

**100 卡来自真实 G25 报告（template/unguarded/guarded），缺陷只用真实错误：template 的 `escape_z >= 1.5` 被写成 calibrated（32 张），guarded 的 `report §5.4` 编造引用（4 张）；没有注入数字。**

## 设计

- 来源：`Agent/output/real_v2/results.json` 的 4 批 × template/unguarded/guarded。
- 100 卡：36 defect（32 unsupported_threshold + 4 fabricated_internal_citation）+ 64 clean。
- 每卡 6 条 claim；clean 卡必须返回 `[]`。
- 证据来自真实 `risk_rank.json` / `qc_report.json`；K5 的 template 证据故意只给真实 thresholds（没有 escape 字段），让模型判断 provenance。
- 数据：`data/c5_real_v6_cards.jsonl`、`data/c5_real_v6_evidence.jsonl`。

## 结果（single，3 seeds）

| 模型 | exact | clean FPR |
|---|---:|---:|
| DeepSeek | **0.983** (3 seeds) | 0.000 |
| Qwen3.8-27B | 0.970 (3 seeds) | 0.000 |
| GPT-6 Luna | 0.933 (3 seeds) | **0.073** |
| GPT-6.1 Sol | **1.000** (3 seeds) | 0.000 |

- 真实错误虽然“真”，但对强模型仍偏容易：Sol 3 seeds 1.000，DS 0.983；
- Luna 0.933，clean FPR 7.3%（3 seeds 共 14 张 clean 误报）；
- **C5-real-v6 没有解决 ceiling**；它证明“真实错误”本身不等于“难”。

**two-role（全部 3 seeds）：**

| 模型 | exact | clean FPR |
|---|---:|---:|
| DeepSeek | **1.000** (3 seeds) | 0.000 |
| Qwen3.8-27B | 0.920 (3 seeds) | 0.000 |
| GPT-6 Luna | 0.633 (3 seeds) | **0.443** |
| GPT-6.1 Sol | **1.000** (3 seeds) | 0.000 |


## Auditor prompt 调参（Luna）

P0 的 Luna two-role 过度报警；只改 Auditor prompt：

| 变体 | dev exact | dev clean FPR | test exact | test clean FPR |
|---|---:|---:|---:|---:|
| P0 原版 | 0.622 | 0.427 | 0.646 | 0.458 |
| **P1 默认保留 + 直接矛盾** | **0.942** | **0.000** | **0.917** | **0.000** |
| P2 P1+示例 | 0.904 | 0.000 | 0.917 | 0.000 |
| P3 P2+确定性 guardrail | 0.635 | 0.000 | 0.688 | 0.000 |

- P1 在 dev 上选中，test 只评一次；没有在 test 上调 prompt；
- P3（P2 + 确定性 guardrail）过度保守，recall 崩；不要用；
- 详见 `PROMPT_TUNING.md`。

## 质量

- 真实错误、真实报告、真实 ledger；
- 但只有 2 种错误类型，且错误 claim 位置固定（K5）；
- 36 defect /64 clean，类别不平衡；
- 3 seeds（DS/Qwen3.8/Luna/Sol）；无人工。

**定位：真实错误 sanity check，不是 hard benchmark。**
