# 复用未更新的已发布候选

`predictive_snapshot_reuse_unchanged=true` 要求 versioned candidate snapshots；profile 为
`qwen_cache_update_packed_slab_snapshots_reuse`。保持默认关闭，便于单独消融。

snapshot prepare 原来每次复制受影响 segment 的全部历史 candidate。新选项捕获
上一份 published map；对相同 expert、相同 last_seen_step 且早于本次 observation
的条目，复用已拥有的候选数值，其余条目仍克隆。排序继续使用同一静态年龄公式，
未改变 top-k 次序、TTL、版本拒绝或最终缓存资格检查。

成立前提：canonical score/count/source/confidence 的每次写入都同时设置
last_seen_step=本次 observation step。重观测当前 step、未来/迟到 step 不走复用。
已发布值与 canonical 分离；取用时计算 priority 的返回对象也是独立副本，因此后续
metadata 更新不能改写共享的旧值。新增测试保留旧 view 引用，检查下一代 canonical
更新后它仍逐字段不变；并比较 80 次部分/迟到/重复 observations 的完整候选结果。

CPU publisher 微测包含 capture、build、install，12 层、128 专家、40 resident slots：

| 每层新观测专家数 | 全量复制 | 复用未变条目 | 比例 |
|---|---:|---:|---:|
| 8 | 2317 µs | 960 µs | 2.41× |
| 32 | 2356 µs | 1291 µs | 1.83× |
| 64 | 2381 µs | 1707 µs | 1.40× |

这没有计入 collect、canonical 更新或模型执行，不能直接换算 TPOT。
计数器记录每种 mode 的 snapshot_reused_candidates / snapshot_cloned_candidates，
即本次实际构建工作量；epoch 检查可以随后拒绝过时的构建结果。
原始结果及源码哈希在 `snapshot_reuse_cpu_validation_20260912/`。

另修复了 runtime profile 只导出 `predictive_cyclic_` 前缀而漏掉
`predictive_candidate_` 指标的问题。早期 Qwen probe 中 cursor 计时为空是导出遗漏，
不能当作没有 cursor 工作。正式候选 ABBA 会在修复导出后重新冻结源文件。
