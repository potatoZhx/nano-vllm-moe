# Overhead 的关键路径口径修订

2026-09-21 根据读者能否判断最终 TPOT 影响重新审查。此前数据有效，但测量的是主机执行工作量；仅将其除以 decode wall time，不能得到关键路径上的额外延迟。因此，原来的 7 行表适合作为主机工作量诊断，尚不足以作为“最终延迟影响”的完整 overhead 表。

本次只复查已有结果和**实验时的隔离源码快照**，未重新运行 GPU 实验，未把 9 月 21 日工作区的新实现与 9 月 19 日结果混用。

## 现有数据应如何分类

统一单位为 ms / decode token interval；数值来自 `results/overhead_direct_active_20260919_r2/analysis.json`。

| 项目 | 已测主机时间 | 执行关系 | 已测关键路径暴露时间 |
|---|---:|---|---|
| K 决策、辅助处理及回读 | 0.341 | 主线程串行控制，下一次 draft/verify 发射需要等待；仍可能与未完成的异步传输重叠 | 未分离 |
| Draft 预取提交 | 1.459 | 当前 segment replay 前执行；可能与之前已经发射的 segment 重叠，也可能延迟当前发射 | 未分离 |
| Verify 预取提交 | 0.869 | 当前 segment replay 后执行；有机会被当前 GPU 计算覆盖，超出可重叠窗口的部分会暴露 | 未分离 |
| 显式主机 drain 同步 | 0.015 | 主机等待传输事件；可能覆盖仍在执行的设备工作，也含请求边界/prefill drain | 仅主机等待计时，不能当作全部暴露等待 |
| GPU 消费者等待权重就绪 | 未测 | compute stream 等待 transfer ready，可能直接延迟 segment 执行 | 未测 |

“串行控制”说明依赖关系，不是已经证明该项全部处于系统最长依赖路径。尤其不能把 0.341 ms/token 直接写成“关闭控制器后 TPOT 必然降低 0.341 ms”。删除决策本身还会改变 K、命中率和执行轨迹。

“异步”或“可重叠”说明有隐藏机会，不是“已隐藏”。即便时间上重叠，带宽、CPU 或锁竞争仍可能延长其他任务；这类影响不能从函数累计时间推导。

## 冻结源码证据

所有路径相对于 `results/overhead_direct_active_20260919_source_snapshot/`。

- `nanovllm/engine/model_runner.py:1046`：采样 token 通过同步 readback 返回。`run_draft` 随后在 `:1271` 回读 acceptance 信号，交给主机决策。
- `nanovllm/engine/speculative/spec_engine.py:2170`：K 预测和停止判断发生于下一次 draft/verify 调用之前。
- `nanovllm/engine/execution/cudagraph/draft.py:184`：draft 提交在本 segment 的 `graph.replay()` 之前；仅据主机区间不能判断前一 segment 是否已完成。
- `nanovllm/engine/execution/cudagraph/verify.py:1112`：`predictive_verify_submit_after_replay=true` 时，verify 提交位于当前 replay 之后。
- `nanovllm/expert/cache.py:848`：目标 compute stream 可以 `wait_event(ready)`。Python 发射该等待所用时间不是 GPU 实际阻塞时间。
- `nanovllm/expert/prefetcher/base.py:1760`：旧表的 drain 指标只计主机 `ready_event.synchronize()`。

实际配置启用 `predictive_target_wait` 和 `predictive_verify_submit_after_replay`。保存的决策样本只有耗时，没有绝对开始/结束时间；检查的请求中 `transfer_lifecycle_events` 为空，也没有可对齐的 compute/copy stream 时间线。因此现有数据不能离线拆出 hidden/exposed 比例，未知值必须保持缺失。

## 正式单栏表建议

优先保留以下四列，把读者关心的最终影响放在后两列：

| Component | Host work (ms/token) | Exposed (ms/token) | Exposed / decode |
|---|---:|---:|---:|
| Controller | 0.341 | 待测 | 待测 |
| Draft submission | 1.459 | 待测 | 待测 |
| Verify submission | 0.869 | 待测 | 待测 |
| Consumer dependency stalls | 不适用 | 待测 | 待测 |

GPU 传输总 busy time 如果报告，应单列其资源口径，不与主机函数时间混成“总时间”。表注说明哪些工作可重叠，并给出 GPU 传输的隐藏比例（测到之后再填）。不再将“主机时间 / decode”简写成仿佛已经是最终开销的百分比。

## 最小补测范围

只需要对同一冻结实现上的少量代表请求采集时间线，无需重跑全量性能矩阵：

1. 标注控制器、draft/verify 提交、metadata/publication 的主机起止时间，并关联 speculative round、segment 和 transfer ticket。
2. 同时记录 compute stream 的 segment 执行、copy stream 的传输完成及目标 stream 的依赖等待；使用不阻塞在线执行的事件/时间线采集，结束后读取。不能通过每段 `cuda.synchronize()` 把原来的重叠消掉。
3. 按实际依赖关系判断下一段执行为何等待。GPU 空闲或主机函数与 kernel 的时间交集都不是充分的归因依据。对重叠的主机/设备等待按依赖归因并去重，不把两个观察到的等待当作两份损失。
4. 先报告观察到的关键路径暴露与消费者等待。若还要声称“去掉管理成本可降低多少 TPOT”，需要固定 token、route、K 和缓存更新动作的受控重放，保持必要的数据依赖，比较正常控制与预录动作重放。普通 updater on/off 会改变缓存命中率和计算量，测的是净收益，不能当成纯 overhead。

目前 ABBA 的 control 是“同一策略不插入计时”，不是“无控制器成本”。其 -0.55% 仅用于计时敏感性检查，不能用于估计机制的关键路径成本。

## 当前可用的谨慎表述

The host controller executes before subsequent decoding actions and consumes
0.341 ms per generated-token interval. Draft and verify prefetch submission
take 1.459 and 0.869 ms/token of host time, respectively, with opportunities to
overlap previously launched GPU work. These measurements quantify host work,
not exposed critical-path latency; the latter requires correlated host/device
timelines, including compute-stream waits for prefetched weights.

这段文字可以用于说明当前测量边界，但它没有替代上述暴露时间补测。原表中的 1.67% 是已测主机控制时间与 decode 的比值，不是全系统额外延迟的结论。
