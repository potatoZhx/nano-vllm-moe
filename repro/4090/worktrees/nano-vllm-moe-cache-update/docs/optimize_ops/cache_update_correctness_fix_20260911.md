# Cache update 的读者、权重和 LUT 顺序修复

基于 `31e8c0c` 的[正确性审计](cache_update_correctness_audit_20260911.md)，本次先建立
可用于后续算法比较的正确实现。这里仍使用原来的候选算法和 segment 目标；下一阶段再变更
draft/verify 的 next-segment 调度、history 回退和 reroute 置信度。

## 更新协议

**Deferred reservation 保留旧映射，也保留旧 active 权重。** H2D 现在写入独立 staging，
待完成后，在 compute stream 的发布边界依次执行：

```text
已经入队的旧 graph / 旧 GEMM
  → wait(H2D ready)
  → staging gate/up、down 两块 D2D 到 active
  → fused LUT / cached mask publication
  → 后续 graph / 新 route plan
```

因此，ready=false 时继续执行旧映射是合法的；即使 H2D 在旧 graph 执行前已完成，旧 graph
仍读取旧 active 权重。发布的 D2D 与映射更新串在 compute stream 上，不会穿过此前 graph
的旧 route plan。draft 每个 segment 开头增加与 verify 对应的 ready publication 边界。

默认 Qwen 每层已有两个 staging slots，deferred 更新复用这部分显存。staging 满时当前
reservation 返回 None，候选可在后续边界重试。配置为零 staging 时使用临时私有 GPU 张量，
并通过 producer/consumer `record_stream` 保护 allocator 生命周期；这是正确性兼容路径，
不声称零 staging 没有临时显存成本。

**Staging 生命周期覆盖最后一次 GPU 读取。** CPU commit 返回不能立刻回收 staging。
发布后记录 D2D consumed event，只有 event 完成才允许新的 H2D 重用该 staging slot。
取消正在进行的 H2D 同样保留 staging lease 到 DMA 完成，旧 active 权重和 LUT 都不改变。
临时私有 GPU 张量在取消及发布时由相应 stream 的 allocator 生命周期机制保护。

**直接 active 写入保留 unmap 模式，但增加反向依赖。** 在读者的 compute stream 上撤销映射，
随后 record unmap event；transfer stream 等待此 event 后才写 active。event 同时覆盖
已经排在 unmap 前面的旧 graph/GEMM。commit 还要求两块 H2D 已完成。
调用方必须先提交所有旧读者，再提交 unmap；不能在 unmap 后继续使用缓存的旧 route plan。

显式 `put_to_slot` 若覆盖 pending 更新，会取消独立 staging 更新，或等待已有直接 DMA
完成后再写入，避免旧 DMA 迟到破坏新 placement。过期 deferred state 可以释放自己的
staging lease，不会清除新 generation 的 pending 状态。

已有 staging→active API 也增加 publish stream 对此前 compute 的等待，避免只存在
compute→publish 完成等待、却没有旧 reader→D2D 依赖。最优 predictive 路径的 D2D 直接
位于 compute stream，仍由同流顺序保护 LUT/mask 与两个权重矩阵。

## Metadata 提交窗口

Metadata observation 与权重提交分开：同轮较旧 token 的 metadata 可以更新历史索引，
但只有当前仍打开的 draft token 可以通过 worker handler 提交预取。

- 下一 token 的入口 drain 返回后，上一 token 的迟到 metadata 不能再新增 ticket。
- verify 入口关闭 draft iteration 后，空 active set 表示提交窗口关闭。
- 新一轮开始时仍拒绝上一轮 draft metadata。

这个条件独立于 staging 保护：staging 解决权重身份一致性，窗口约束解决迟到工作的归属。
下一阶段将进一步让 worker 专注于信号，并统一在 segment 调度边界发出预取。

## 验证与限制

新增 `tests/test_cache_update_ordering.py` 验证以下 GPU 顺序：

- CUDA Graph 在 H2D 已完成、LUT 尚未发布时仍读到旧权重；发布后读到新权重。
- 预分配 staging 和临时私有 staging 两种路径都保持该行为。
- compute 尚未完成 D2D 时 staging 不得复用。
- 取消尚未完成的 H2D 保留旧 active 权重，staging 等待 DMA 完成再回收。
- 直接 DMA 等待已经入队的旧读者及 unmap。
- 显式 cache fill 覆盖 pending 更新后不会被迟到 DMA 再次覆写。
- 实际 metadata worker handler 在 token/phase 边界拒绝旧提交，但保留允许的 observation。

相关回归为 **133 passed、3 subtests passed、3 deselected**。三个被排除的旧 integration
节点都在 `test_verify_prefetch_comprehensive.py::TestVerifyPrefetchIntegration`，仍调用
缺少必需 model 参数的 `Config()`；在未修改的 `31e8c0c` worktree 上已重现相同 setup 错误。
另修正了一个旧 dual-queue 测试的异步假设：读取 offload metadata 前显式等待完成。

实际 Qwen/RTX 4090 的诊断使用原 E189 sampling 配置、verify buckets 2..10 warmup 和
MMLU-Pro offset 16 的 2×32-token 请求。在每次 GPU grouped GEMM 前后，各 active expert
抽样 64 个 BF16 words，与 LUT 指向的原始 CPU expert 权重比较：累计 **50,956,544** 个
抽样值，**0 不一致**。诊断包含 warmup，不是完整权重逐元素验证，也不是输出分布等价证明。

诊断脚本与结果位于：

```text
experiments/cache_update_optimization_20260911/benchmark_entry.py
experiments/cache_update_optimization_20260911/correctness_probe_r3/result/weight_probe.json
experiments/cache_update_optimization_20260911/correctness_tests.log
```

插桩加载额外 CUDA kernel，诊断进程的 KV blocks 为 3；其 TPOT 不作为性能基线。
随后无插桩基线在 KV 分配时失败，检查发现其他作业已占用 GPU 2 的约 728 MiB，
后续 GPU 1/2/3 也均出现持续外部负载。因此没有把这次分配失败归因于修复的显存开销，
也没有调整 cache ratio 来绕过；正式性能比较须在 GPU 空闲后重跑。
无插桩性能对照单独沿用 8×128、GPU 2、CPUs 64–96、seed 20260719、temperature 0.8、
cache ratio 0.3125 和真实 verify bucket warmup 协议，使用同一 wrapper 但不加
`--audit-weights`。后续算法必须与这个修复后的实现比较，不能用旧错误协议的输出作为参考。
