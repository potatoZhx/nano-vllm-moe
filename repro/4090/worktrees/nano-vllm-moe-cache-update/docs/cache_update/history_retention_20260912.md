# 保留历史观测，消费时检查驻留资格

`predictive_history_retain_residents=true` 要求 cyclic prefetch，默认关闭。
profile `qwen_cache_update_packed_slab_history` 单独启用；
`qwen_cache_update_packed_slab_history_backfill` 再加入已有的严格保护 backfill。

原 plain LRU 路径在 metadata 入索引时过滤 cached/pending 专家。metadata histogram
包含全部 logical active expert，但此过滤使部分真实观测不进入 history；处理完成的
layer generation 因而不保证每个随后被驱逐 expert 仍有该代观测。它与 worker 的
发布迟到是不同原因，须分别消融。

新选项只取消 verify/prefill history 入索引时的驻留过滤。查询仍检查 TTL、inflight、
cache/pending，提交前再次验证，因此不会重复发起正在传输或已经命中的专家。
专家随后被驱逐/取消 pending 后，可以直接使用已有观测，不需要等待另一个 metadata。
draft 数据源和因果 C 不变，ground-truth 计数不增减，history 重复/迟到版本检查不变。
这会改变预测候选与 score accumulation，不能宣称与旧策略算法等价，也不能仅凭
latest-history 比例提高就断言 TPOT 改善；需要测量 CPU 更新开销、传输量和最终 TPOT。

CPU 测试覆盖 resident→evicted、pending→cancelled、cached expert 的新一代观测、
重复/迟到 history、latest window、GT 计数一致及 zero-C backfill 不绕过门槛。
完整 Qwen `packed_slab_lazy_history_backfill` probe 已通过：49,403,904 个采样权重字、
12,063,744 个 LUT 项均零不一致（2×32，含实际 verify bucket warmup，KV25）。
正式 ABBA 在 `history_ablation_plan_20260912.json` 中分别比较 retention 和 backfill。

同次配置审计还补充了 snapshots 的组合边界：published 候选顺序和 canonical
admission 分值可能来自不同代，因此拒绝 snapshots + admission pruning。原 pruning
的单调拒绝证明要求两者的分值顺序一致；普通未剪枝策略不受此问题影响。
transfer-aware shadow 当前读取 canonical index，也不支持发布视图的时序，故该组合
在启动校验中拒绝。当前正式 profile 均不使用这些不受支持的组合。
