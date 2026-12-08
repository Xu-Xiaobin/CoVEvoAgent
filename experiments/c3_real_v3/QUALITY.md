# C3-real-v3 质量审计

**判决：8/10。**

加分：
- 真实报告 + 真实 `risk_rank`/`qc` 双源；
- 真实 provenance 冲突（escape 1.5 无 ledger 依据）；
- 100 卡，覆盖 provenance/value/cross-table/multi-hop/scope；
- Sol 3 seeds 0.950，不再是 1.000 ceiling；Luna 0.977；Qwen3.8 full-ledger 3 seeds 0.907。

扣分：
- 只有 4 份报告、test 2 批；
- single 3 seeds（DS/Luna/Sol），Qwen3.8 3 seeds（full-ledger compact JSON）；标签是 policy；
- provenance 题每批固定 5 条，模板重复；
- two-role 四个模型都补了 3 seeds；Sol 0.823 最好。
- 没有人工双标（按用户要求跳过）。

结论：可作 Fig5 的 multi-source stress test；不能写成正式 benchmark。
