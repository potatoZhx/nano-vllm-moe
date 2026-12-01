# 跨 TTL 的 history 生命周期

补充审计发现，单次候选查询相同不保证下一次观测后的 history 分数相同。旧 eager
查询会删除扫描到的过期项；streaming 查询只过滤过期项，保留底层累积分数。测试
中两条路径在超过 TTL 时都返回空候选，但同一专家重新出现后，分数为 1.0 与
1.688646。既有 streaming/snapshot 性能结果因而包含这种 history 生命周期差异，
不能描述为完全不改变策略的实现替换。短期事务等价测试并未证明跨 TTL 等价。

新增 `predictive_history_expire_on_observe=true`（默认关闭，要求 cyclic）使处理方式
明确：verify/prefill 新观测到达时，先清理该批已观测层中 `age > TTL` 的历史，再
累计新观测。只处理这些层；空/all-hit 观测也清理。`age == TTL` 保留累计，超过
TTL 的专家重新出现时从本次数据开始计分。是否恰好查询过该专家，不再决定这一
行为。重复/迟到 verify 仍先通过原 generation 检查；cache reservation、LUT 和
ground-truth 更新路径不改动。

这既是明确的生命周期策略，也减少了发布视图复制/排序过期存量的机会；它不是
对原有 eager 所有副作用的逐条仿真。默认关闭保留既有对照，独立 profile
`qwen_cache_update_packed_slab_snapshots_expiry` 在 incremental snapshot 上启用。
profile 计数 `predictive_cyclic_history_observe_expired_candidate_count` 只统计此次
观测清理，不等于所有路径的全部过期删除次数。

CPU 相关测试 129 passed、20 subtests：跨 TTL 再观测、没有中间查询、严格 TTL
边界、partial/empty/all-hit、prefill、重复/迟到、缓存槽和 pending reservation
保持不变。初次新增 empty 测试误用了不支持空输入的 fixture 默认权重，日志保留；
显式传入空权重后通过。集成后的相关 GPU/CPU 测试为 225 passed、20 subtests，
源码 `c0b1da3`。完整 Qwen expiry probe 检查 46,246,400 个采样权重字和
11,192,832 个 LUT 项，均零不一致（2×32、含实际 bucket warmup、KV25）。
独立 ABBA 见 `idle_gpu2_history_expiry_abba_r1`。

该 ABBA 为 incremental control 23.806→expiry 24.577 ms/token，-3.24%，95%
prompt CI [-6.31%, -0.49%]，control drift 3.61%，全部 guard 通过，因此保持关闭。
两次运行分别清理 34,103 / 33,398 项；verify snapshot build 均值 1433→568 ms，
draft host-buffer reuse wait 220→52 ms。与此同时，published 119.773→127.090 GiB，
draft calls 832.5→859，TPOT 仍回退。verify CPU route fraction 17.92%→16.95%，
也未转化为更好的整机延迟；减少发布工作或 CPU routes 不能单独作为优化目标。
