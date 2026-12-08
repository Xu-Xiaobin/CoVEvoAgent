# C5-real-v6：Auditor prompt 调参（Luna）

## 问题

Luna 的 two-role 在 C5-v6 上：

```text
P0 exact 0.6218 dev / 0.6458 test
clean FPR 0.4271 dev / 0.4583 test
```

Auditor 过度报警：clean 卡被大量误报。

## 变体

只改 **Auditor system prompt**，Analyst/Planner/JSON schema 不变：

- **P0**：原 prompt，“independently audit; may keep or change”。
- **P1**：默认保留 Analyst；只有**具体 evidence field 直接矛盾**才新增 defect；不能因为“看起来可疑/不完整”就加。
- **P2**：P1 + clean/near-miss 示例（值相同但看起来异常 → 不要报）。
- **P3**：P1 + 返回前逐条检查新增 defect 的 field/value；不能引用就删。

## Dev 结果（52 卡，1 seed）

| 变体 | exact | clean FPR | recall |
|---|---:|---:|---:|
| P0 | 0.6218* | 0.4271* | — |
| P1 | **0.9423** | **0.000** | 0.9423 |
| P2 | 0.9038 | 0.000 | 0.9038 |
| P3（P2+确定性 guardrail） | 0.6346 | 0.000 | 0.6346 |

\* P0 是 3 seeds 的 dev 均值；P1–P3 是 1 seed。

## Test（每个变体只评一次）

| 变体 | exact | clean FPR | recall |
|---|---:|---:|---:|
| P0 | 0.6458 | 0.4583 | — |
| P1 | **0.9167** | **0.000** | 0.9167 |
| P2 | 0.9167 | 0.000 | 0.9167 |
| P3（guardrail） | 0.6875 | 0.000 | 0.6875 |

P1/P2/P3 均在 dev 上定义，test 只评一次；没有在 test 上调 prompt。

## 结论

- **P1 有效**：clean FPR 0.4271 → **0.000**，exact 0.6218 → **0.9423 dev / 0.9167 test**。
- **P3（P2+确定性 guardrail）过度保守**：clean FPR 也是 0，但 dev 0.6346、test 0.6875；guardrail 把太多 auditor 新增的 defect 丢掉，不能用于当前任务。
- P2 示例没有超过 P1，反而略低；简单默认保留 + 直接矛盾门槛最好。
- 这是 **Luna 的 1-seed 结果**；要写进主表还需 3 seeds/其他模型。

## 边界

- 只在 dev 选 prompt，test 一次；
- 没有人工 gold；
- prompt 变体只对 Luna 跑，Qwen/DS/Sol 未跑；
- P1 的 0.9167 是 48 卡 test，不是全量。
