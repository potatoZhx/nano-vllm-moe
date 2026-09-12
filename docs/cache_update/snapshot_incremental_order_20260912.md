# 复用未变化候选的静态顺序

`predictive_snapshot_incremental_order=true` 要求 unchanged candidate reuse，默认关闭。
完整 profile 是 `qwen_cache_update_packed_slab_snapshots_incremental`。

触发这一改动的正式证据是 snapshot ABBA：published control 24.461→snapshot
31.170 ms/token，慢 27.43%，95% prompt CI [-30.84%, -24.11%]，control drift 1.15%。
两次 snapshot 运行分别克隆 1,959,860 / 2,360,344 个 verify 候选，verify build 主机
累计 7,952 / 9,207 ms。draft 边界取锁等待减少，但 worker 周转与 host buffer
复用等待增加。完整排序和 Python 对象复制移出锁后仍然消耗 CPU/GIL；这些计时
不能相加为 GPU 关键路径，但说明不能仅按锁持有时间判断改进。

新选项在已发布 view 中保存每个候选的静态 rank key 与完整有序序列。未变化候选
复用对象、rank key 和相对顺序；只克隆和排序变化/新增项，删除不再存在的项，再
合并两个有序流。rank key 与原 index 的公式和 `(layer, expert)` tie breaker 相同。
共同线性年龄项不进入每 token 重排，TTL 与当前资格仍在消费时检查。

capture/build/install 的 epoch、segment sequence 和原子替换边界不变；rank keys
随候选值和顺序一起替换。共享的旧候选、旧序列和旧 keys 都不原地修改。此优化
要求模型运行期间 scoring config 保持固定，且仅 metadata worker 写 canonical
预测值；若引入动态权重或多个 metadata writers，必须增加配置/数据版本失效机制。
所有 snapshot 的 admission pruning / shadow transfer / backfill 组合限制继续适用。

CPU 相关测试 112 passed、20 subtests，新增 160 轮 128 专家变化、删除、空视图与
大量同分值的完整排序等价检查，另覆盖 partial/delayed/repeated observation 与
已发布旧对象不被后续 canonical 写入修改。

12 层、每层 128 专家、40 resident，capture/build/install 中位数（µs）：

| 每层变化专家数 | 全量克隆排序 | 仅复用对象 | 再复用顺序 |
|---|---:|---:|---:|
| 8 | 2417 | 984 | 585 |
| 32 | 2438 | 1319 | 1071 |
| 64 | 2455 | 1752 | 1706 |

这些不含 collect/observation/model execution，不证明 TPOT 加速。完整 Qwen
incremental probe 已检查 44,527,360 个采样权重字、10,676,736 个 LUT 项，均零
不一致（2×32，含实际 verify bucket warmup，KV25）。集成后的相关 GPU/CPU
回归 218 passed、20 subtests。独立 ABBA 已进入后续串行计划；不会因为相对一个
已经回退的 snapshot 父配置有改善，就自动宣称优于未启用 snapshots 的控制。
