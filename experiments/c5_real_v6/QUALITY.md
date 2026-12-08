# C5-real-v6 质量审计

**判决：6.5/10。**

加分：
- 缺陷完全来自真实 G25 报告，不是注入数字；
- 有真实 provenance 错误和真实编造引用；
- 64 张 clean 控制，可测误报。

扣分：
- 错误类型只有 2 种，位置固定在 K5；
- Sol 仍 1.000，DS 0.983；Sol 仍 1.000。
- 36/64 不平衡；
- 全部 3 seeds（DS/Qwen3.8/Luna/Sol），无人工；
- 真实错误“少而显眼”，没有自然写作中的 subtle error。

结论：只能作“真实错误 sanity check”；要区分强模型，需要更多真实错误类型/自然位置/人工写的 clean hard negatives。
