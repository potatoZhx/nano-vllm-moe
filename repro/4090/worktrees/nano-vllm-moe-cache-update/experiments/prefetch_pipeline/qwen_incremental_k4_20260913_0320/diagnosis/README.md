**结论：真实发得少，与图上落在何处，是两个同时存在的问题。**

2026-09-13 对已有 `qwen_incremental_k4_20260913_0320` 结果进行离线复核：

- **Draft：主要被保守的传输成本估计与固定 3 ms 预算卡住。** 244 个边界中 243 个提交 3 个专家后触发预算停止；并非实测窗口只剩约 1 ms。
- **Verify：主要被每边界最多 4 个专家限制。** 12 ms 的传输预算没有触发停止；单纯增加这个时间预算不会解除目前的限制。
- **图表还有窗口与归属效应。** H2D 经常早于发起它的 source segment 的实际 GPU 执行，甚至在上一个 GPU segment 内完成。完整 K=4 verify 的 S1–S3 图内没有权重 H2D，不能据此说这几个边界没有预取。
- **现有证据不支持权重传输被长时间 wait event 阻塞是主因。** 所有边界进入时 inflight=0；H2D stream 无已记录同步事件；排除同 stream 前一条 DMA 排队后，启动额外延迟平均仅 1.31 μs。
- **调度只在主机边界提交固定小批次，没有依据实际剩余设备计算窗口持续补发。** 因而短批次传完后，后面即使仍有较长的 CPU/GPU 工作，也不会自动扩大本批次。

本诊断没有运行新的 GPU 实验，也没有修改生产代码或原始结果。主要分析 ON 的独立 Nsight 请求（16 轮、61 次 draft、308 个 segment/batch、982 条权重 H2D）；完整 K=4 verify 表使用 15 轮、60 个 segment，包含 R0，排除最后的输出预算尾轮。以下时序是 profiler 下的观察，不能直接代替无 profiler 的关键路径或最优参数结论。

**1. 预算为什么只让 3–4 个专家通过**

实际 resolved config 来自 [on.json](../profile/on.json)，没有根据 TOML 的局部覆盖值猜测默认值。

| 限制/测量 | Draft | Verify |
|---|---:|---:|
| 传输时间预算 | 3.0 ms | 12.0 ms |
| 每边界数量上限 | 16，自适应值始终为 16 | 4 |
| `prefetch_step_budget` | 16 | 16 |
| `prefetch_max_inflight` | 16 | 16 |
| 进入边界时 inflight | 244/244 次为 0 | 64/64 次为 0 |
| 实际提交数 | 243 次 × 3，1 次 × 1 | 61 次 × 4，2 次 × 3，1 次 × 2 |
| 预算停止计数增量 | 243 | 0 |
| slot/reservation 等合并的 pending 跳过计数 | 8 | 4 |

代码中的 [`_estimated_expert_transfer_ms`](../../../../nanovllm/expert/prefetcher/base.py) 只计算 `bytes / configured_bandwidth`。当前带宽估计固定为 **12 GB/s**，没有利用此 trace 的 DMA 实测反馈，也没有读取当前 segment 的实际剩余窗口。

每专家是 9 MiB，因此：

```text
估算：9 × 1024² / (12 × 10⁹) × 1000 = 0.786432 ms / expert
Draft：3 个 = 2.359296 ms；4 个 = 3.145728 ms > 3 ms，停止
Verify：4 个 = 3.145728 ms < 12 ms，但数量上限已经达到 4
```

982 条实际 packed H2D 的均值是 **0.354453 ms/expert**，P95 为 **0.359524 ms**，最大 **0.367396 ms**；按总字节/总 DMA 活动时间算得 **26.6246 GB/s**。这里是 DMA 活跃期间的有效速率，不能理解为整个 decode 的平均 PCIe 带宽。传输成本被高估约 **2.22 倍**，典型 3 个专家实际只传约 **1.06 ms**，4 个约 **1.42 ms**。

Draft 的自适应数量预算始终为 16，因此不是自适应机制把上限降到了 3。还有一个容易混淆的实现细节：`draft_prefetch_visible_budget_ms` 既参与估算传输量的停止条件，又作为主机提交耗时的自适应反馈阈值。`visible_overhead_ms` 统计的是 CPU 侧候选、reservation、enqueue 等调用耗时，不是 DMA 占用或 GPU 可隐藏窗口。本次 draft/verify 的这个内部主机计时平均约 0.691/0.825 ms；包括外层 audit 范围则约 0.733/0.866 ms。

Verify 的候选截断还会放大数量上限的影响：`rank_limit` 等于 `dispatch_budget × rank_multiplier`，本次为 4；[`_iter_cyclic_segment_candidates`](../../../../nanovllm/expert/prefetcher/predictive.py) 最后用 `islice(..., 4)` 截断。64 批都 yield 4 个候选；3 批有候选在后续 slot/reservation 检查中失败，实际只提交 2/3/3 个，没有继续向第 5 个候选补足。因此 audit 的 `iterator_exhausted=True` 表示被截断的迭代器耗尽，**不能解释成整个目标 segment 只有 4 个候选**。这些合并计数不能单独区分是 victim 选择失败还是 staging reservation 失败。

Draft 唯一只提交 1 个专家的是 R13/D2 → target S3，迭代器实际耗尽、没有预算停止；这是本次确实存在的候选不足例外，但不是整体主因。其余 243 批都因估算预算停止，也不能从它们只 yield 约 4 个就推断候选全集大小。

**2. 为什么后几个 segment 图中没有 H2D**

[`analyze.py`](../analyze.py) 用对应 graph 的设备活动最早开始、最晚结束定义 segment 包络，然后将所有真实 DMA 区间裁剪到包络里；它没有把主机 batch 的全部传输时间强行记到 source segment。这个统计对“这段 GPU 执行期间有什么 DMA”是准确的，但不等于“这个边界发了多少预取”。

全请求权重 H2D 活动合计 **348.073 ms**，所有 segment 包络内合计 **242.473 ms**；**105.600 ms，约 30.34%** 在所有 segment 包络之外。完整 phase 图/轨道仍包含这些传输，segment 内的百分比自然更低。这是统计窗口的排除，并没有发现 982 条已关联权重 DMA 被漏记。

更显著的是 source batch 与设备 segment 错位：

| 按发起 batch 归属 | Draft | Verify |
|---|---:|---:|
| 本阶段提交的 H2D 总活动 | 258.734 ms | 89.339 ms |
| 在自己的 source graph 开始前完成的部分 | 258.734 ms，100% | 79.687 ms，89.20% |
| 在自己的 source graph 内执行的部分 | 0 ms | 9.652 ms |
| 整批在自己的 source graph 开始前完成 | 244/244 | 48/64 |
| 在自己的 source graph 结束后才执行的部分 | 0 ms | 0 ms |

这里的“source”指触发下一段预取的主机逻辑边界；不是预取目标。例如 S0 入口发 target S1。上表的 source 归属不能与下表按真实设备时间裁剪的数字直接相减。

完整 K=4 verify 每段的均值如下：

| 设备执行 segment | graph 包络 ms | 包络内权重 H2D ms | 观察 |
|---|---:|---:|---|
| S0 | 15.004 | 4.774 | 可包含多个后续主机边界发出的 DMA |
| S1 | 12.318 | 0 | 15/15 轮为 0 |
| S2 | 12.950 | 0 | 15/15 轮为 0 |
| S3 | 11.255 | 0 | 15/15 轮为 0 |

具体看 R2 verify，时间均相对 decode 原点，单位 ms：

| source → target | 主机 batch 范围 | 本批实际 H2D 范围 | source graph 设备范围 |
|---|---|---|---|
| S0 → S1 | 560.986–561.738 | 561.215–562.635 | 561.944–579.680 |
| S1 → S2 | 564.666–565.438 | 564.919–566.339 | 579.747–596.523 |
| S2 → S3 | 568.321–569.108 | 568.569–569.991 | 596.591–613.744 |
| S3 → S0 | 571.973–572.748 | 572.227–573.648 | 613.811–628.929 |

主机已经提交了 S1–S3 的边界和 graph，GPU 还在执行 S0。这一轮四批 H2D 在 573.648 ms 前已完成，之后直到最后 graph 结束还剩约 **55.282 ms**。这段长空白源于小批次早已发完；不能归因为 H2D 被阻塞到没有可用窗口。也不能把这些 55 ms 全部当成可以无代价填满的有效预取时间：目标使用时刻、候选收益、缓存驱逐和发布成本仍有约束。

Draft 同样存在主机与设备进度错位：例如 R2/D1 的 S2→S3 H2D 在 498.756–499.823 ms，实际落在 S1 的 graph 496.958–500.052 ms 内。其自己的 source S2 graph 要到 500.447 ms 才开始。Draft 的 S3 包络也在 61/61 次调用中没有权重 H2D。

**3. 有没有事件阻塞、主机阻塞或发布阻塞**

在 [on.sqlite](../profile/on.sqlite) 中，全部 982 条权重 H2D 使用 stream 13，该 stream 没有记录到 `CUPTI_ACTIVITY_KIND_SYNCHRONIZATION` 行。现有配置有每层 2 个 staging slots，走 [`cache.py`](../../../../nanovllm/expert/cache.py) 的 deferred staging 路径；这条路径提交 H2D 时不等待 compute stream。代码中的 allocation-stream wait 是没有 staging、需要临时分配时的另一分支；写回活动权重的 compute-stream wait/D2D 则位于 publication。

原始 API 返回到 DMA 开始的正延迟均值约 **0.196642 ms**，看起来并非为零，但主要由同一 stream 已排队的前一条 H2D 解释。对每条 DMA 计算：

```text
max(0, DMA.start - max(cudaMemcpyAsync.end, previous_weight_DMA.end))
```

得到均值 **1.311 μs**，P95 **3.003 μs**，最大 **3.712 μs**。这不是把 API 墙钟时间当作 GPU wait，而是检查排队后是否还存在无法由前一条复制解释的启动空白。

同批复制间隙合计：draft 1.567 ms/486 个间隙，verify 0.498 ms/188 个间隙；中位数均约 **1.088 μs**。批内 DMA 活动占首条开始到末条结束包络的比例约 **99.4%/99.4%**。所以更贴切的判断是：**小批次内部传得很连续，但两批之间没有足够的已提交工作来持续占用传输 stream。**

确实还存在主机 metadata、锁竞争、graph enqueue、CPU result sync、publication 等成本。特别是 D2D 和 LUT 发布必须服从旧 graph 读者的顺序；H2D 提前完成不代表新权重已经发布或必然命中。但它们没有在这份 trace 中把权重 H2D 的启动压缩到 segment 尾部，也没有造成边界 inflight 满额。针对“为什么 DMA 占比小”的问题，当前证据不足以把这些成本排在预算/提交方式之前。

Nsight 原采集有事件完整性警告，因此“未记录同步行”单独不能证明绝无同步；结论同时依赖 982 条 H2D 完整关联、短启动残差、308 次 inflight=0，以及逐批相对 graph 的时序。也不能从本次 profiler 下的主机耗时直接推导无 profiler 下的瓶颈比例。

**4. 怎么改、先验证什么**

建议按能区分因果的顺序做后续消融；本次只完成诊断，没有擅自改变实验参数。

1. **Draft 先校准传输成本。** 当前 12 GB/s 明显低于这次 packed 路径实测的 26.6 GB/s。若仅按本 trace 均值估算，3 ms 可以容纳约 8 个专家，而非 3 个；这是算术容量，不是已验证最优提交数。宜用实测 DMA 成本加余量，区别冷态/并发情形，并将主机 overhead 阈值与设备传输预算分开。
2. **Verify 先测试数量上限 4→8→12。** 只调 `verify_prefetch_visible_budget_ms` 不会突破 4。提高数量后，同步检查 rank limit 是否过早耗尽、同层 staging=2、全局 inflight=16 是否成为新约束。当前 pending 少不代表增加提交后仍然少。
3. **再考虑按目标 deadline/设备剩余窗口补发。** 当前一次边界提交不会在实际 graph 长时间运行时自动重新填充。尤其 verify 的主机进度领先于设备进度，不能简单把每个主机边界等同于刚开始的 GPU segment。
4. **后续图表同时报告两个口径。** 一组是物理设备窗口内各资源活动；另一组是每个 source batch 的提交数、限制原因、H2D 起止、完成距目标使用的余量、publication 完成时刻。两者并排才能区分少发、早发、晚发与无法及时发布。

判断增大发送量是否有益，应结合 TPOT、实际 CPU expert 工作减少、已发布后命中、额外驱逐及 publication 成本。当前使用 LRU，更多候选并未做完整的迁移收益判断；提高 DMA 占用率本身不保证更快。已有无 profiler ON 收益也不等价于“提高预算还能获得多少收益”。

**证据与复算**

- 原始逐批限制原因：[attributed_records.json](../profile/attributed_records.json) 中 `kind=batch` 的 `profile_delta`、`candidates_yielded`、`adaptive_budget`、`inflight_before`。
- 物理复制：[prefetch_dma.csv](../profile/prefetch_dma.csv)、[prefetch_batches.csv](../profile/prefetch_batches.csv)。
- 设备窗口：[on_segments.csv](../plots/on_segments.csv)、[on_full_phases.csv](../plots/on_full_phases.csv)。
- 离线复算脚本：[analyze_utilization.py](analyze_utilization.py)；机器可读结果：[metrics.json](metrics.json)。运行 `python experiments/prefetch_pipeline/qwen_incremental_k4_20260913_0320/diagnosis/analyze_utilization.py`，只读原始 CSV/JSON/SQLite，写入本目录 `metrics.json`。
- 复算断言逐批提交数与 H2D 数相等，每条为 9 MiB，逐批时间分解守恒；并核对以上 5 份生产源码 SHA-256 与采集 provenance 一致，当前全部匹配。没有重写原实验 `SHA256SUMS`，新增诊断文件不在原 manifest 内。
