# P1 跨模型尝试（C5-v6 dev，1 seed）

## 结果

| 模型 | P0 dev | P1 dev | P1 clean FPR | 结论 |
|---|---:|---:|---:|---|
| DeepSeek | 1.000 | 0.8846 | 0.000 | P1 降低 exact，不用 |
| Qwen3.8 | 0.920（3seed two-role） | 未完成 | — | 本地服务两次被请求打崩，未得到结果 |
| GPT-6.2 Sol | 未跑 P0 | 0.9231 | 0.000 | 没有过度报警；P1 不是为它设计 |
| GPT-6 Luna | 0.622（P0 3seed） | **0.9423** | 0.000 | 只有 Luna 从 P1 明显受益 |

Luna P1 test：0.9167 / clean FPR 0（1 seed）。

## 结论

**P1 不是通用增益；目前只证明它修复 Luna 的过度报警。**

- DeepSeek：P1 反而从 1.000 降到 0.8846；
- Sol 6.2：P1 0.9231，clean FPR 0，但没有证据优于它的 P0；
- Qwen：服务崩溃，未完成；
- 因此不能把 P1 设为所有模型的默认 auditor prompt。

## 未完成

- P1 Luna 3 seeds：dev 20/156、test 20/144 时停止（API 太慢）；
- P1 Qwen：服务崩溃；
- Sol 6.2 全任务：C3-v3 3seed 启动后未完成，C5-v6 未开始。

**当前可写结论：P1 只适用于 Luna；其他模型保持 P0/single，不要全局替换。**
