# C3-real-v3：多源推理

## 一句话

**4 份真实报告 ×25 题 =100 卡；每题同时给渲染报告 + `risk_rank`/`qc` ledger，要求跨源判断阈值来源、数值、跨表和多跳动作。**

## 设计

- 批次：`w2021H2a` / `w2022H1a` / `w2022H2a` / `w2023H1a`；dev/test 按批次 2/2。
- 每批 25 题：
  - 5 provenance：报告阈值是否有 ledger 依据；
  - 5 value-match：报告数值与 ledger 是否一致/是否过阈值；
  - 5 cross-table：fitness + escape 联合；
  - 5 multi-hop：fitness + escape + batch share 决定动作；
  - 5 scope：population / temporal / DAPT gate / absent。
- **真实 source conflict**：报告写 `escape_z >= 1.5` 是 “Stage 2 calibration”，ledger 的 `thresholds` 只有 `risk_theta` 和 `dapt_gate_decile`；这就是真实 provenance 错误。
- 数据：`data/c3_real_v3.jsonl`；清单：`data/c3_real_v3_manifest.json`。

## 结果（single 3 seeds；two-role 见下）

| 模型 | single | two-role |
|---|---:|---:|
| DeepSeek | 0.907 (3 seeds) | 0.553 (3 seeds) |
| Qwen3.8-27B | 0.907 (3 seeds, full ledger/compact JSON) | 0.287 (3 seeds) |
| GPT-6 Luna | **0.977** (3 seeds) | 0.430 (3 seeds) |
| GPT-6.1 Sol | 0.950 (3 seeds) | **0.823** (3 seeds) |

- **Sol 3 seeds 0.950**，没有 1.000，说明“跨源 + provenance”确实增加了难度；
- 但 Luna 0.977 更高，模型排序不是单调的；
- Qwen3.8 的 3-seed 用 full-ledger compact JSON（7.6k tokens）完成，0.907；另有一版 minimal-table compact（0.893）作稳健性记录。
- two-role：Sol 3 seeds **0.823** 最好；DS 0.553；Luna 0.430；Qwen3.8 0.287。

## 质量

- 真实报告 + 真实 ledger；
- 真实阈值 provenance 冲突，不是注入；
- 只有 4 份报告；single 用 3 seeds（DS/Luna/Sol），Qwen 因 8K 上下文只保留 1 seed；
- provenance 题每批模板重复，题面多样性有限。

**定位：多源 stress test，不是正式 benchmark。**
