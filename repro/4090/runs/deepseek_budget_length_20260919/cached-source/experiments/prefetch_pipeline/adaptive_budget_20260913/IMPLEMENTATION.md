**本次接入的自适应预算**

已提交配置 `1e0440b` 使用 source segment 时间 EMA 与 warmup 传输成本，但 verify 数量上限为 16，预算比例固定为 0.8。本次在同一 predictive cyclic 路径增加 `predictive_adaptive_verify_budget`，draft 仍使用已提交的保守配置。

每个 `(verify bucket, source segment)` 独立维护启动延迟、每专家有效传输成本和退让系数。warmup 自动建立初始反馈，正常生成继续更新：

```text
T = source graph 的时间 EMA
L = 设备边界 → 首条传输计时 event 的延迟 EMA
C = 首条传输 event → 批次末尾 event 的时间 / 专家数，再作 EMA
P = warmup 测得的每专家发布成本
r = 配置的最大窗口比例
f = 在线退让系数，初值 1，范围 [0.25, 1]

可用窗口 W = max(0, r × T - L) × f
时间允许的数量 N = floor(W / (C + P))
```

数量仍受配置的资源上限、inflight、resident/pending 状态和可发布 slot 限制。`C` 是包含批内 enqueue 间隙的有效服务成本，不宣称是 CUPTI 统计的纯 DMA 活跃时间；它仅影响 verify，不改写 draft 的 warmup 带宽。

传输开始和结束 event 记录在单一 transfer stream，边界 event 和 graph 结束 event 位于 compute stream；两个结束 event 都已完成才消费反馈。正常生成只用 `query()`，不新增 host synchronize。主机领先导致 `query()==False` 时保留待测记录，不据此判定超时。

若实测批次结束时间加 `N × P` 的发布预留超过 source graph 结束 0.05 ms，`f *= 0.8`；连续 4 个按时且用满时间预算的批次，`f += 0.05`，最高恢复到 1。候选不足不作为扩大预算的证据。另记录纯 DMA 超出 source graph 的次数，区分真实传输越界和发布预留不足。

提交过程中同时检查：当前 graph 是否已经完成，以及 `max(主机准备已耗时, 已排队传输估算时间) + 下一专家传输 + 累计发布成本` 是否仍在 W 内。CPU 准备与 DMA 可以重叠，因此两项不直接相加。主机与设备时钟没有强行对齐；这是保守的剩余窗口估计和后续批次反馈，不是可取消 DMA 的硬实时调度器。

仍只在 source segment 入口提交一批 next-segment 任务。设备边界 fence、目标权重发布顺序和旧读者保护沿用已验证实现。该功能要求自动校准、dynamic budget、verify replay 后提交以及一个 transfer stream；暂不将多个 stream 的耗时相加冒充串行成本。

运行时的 `calibrated_cost_snapshot()['adaptive_verify']` 保存逐 bucket/segment 状态，profile 导出 `predictive_adaptive_verify_*` 计数。独立 Nsight audit 额外记录每批的预算状态及预测 source 时长，供结果复算。
