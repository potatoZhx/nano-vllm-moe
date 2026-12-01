# GPU 0 cache-update 消融记录

模型 Qwen3-30B-A3B，cache ratio=0.3125，MMLU-Pro validation offset16，8×128，
KT16/CPU0–32；dynamic-K、真实 verify bucket warmup、sampling seed 与参数保持一致。
每个变体安排独立 A→B→B→A。完整算法与复现命令见
[算法报告](cyclic_prefetch_algorithm_20260911.md)。

## 结果

下表 TPOT 为两次运行、8 个 prompt 的均值，改善为 `1 - B/A`。区间按 prompt 配对
bootstrap，不能排除共享主机负载噪声。前后对照相对极差超过 5% 的组不用于收益结论。

| 批次 | A → B | A / B (ms/token) | 改善 | 95% 改善区间 | 对照漂移 | 状态 |
|---|---|---:|---:|---|---:|---|
| baseline_cyclic_r1 | e2526df → cyclic | 28.2610 / 27.4380 | 2.91% | [-1.48%, 6.98%] | 2.24% | 区间包含零 |
| numpy_r1 | cyclic → NumPy | 28.5321 / 28.2794 | 0.89% | [-3.79%, 4.47%] | 5.02% | 漂移超阈值，重跑 |
| optional_r2 / numpy | cyclic → NumPy | 28.1501 / 28.3180 | -0.60% | [-4.71%, 3.10%] | 0.71% | 稳定对照，无 TPOT 收益 |
| optional_r2 / overlap | cyclic → 无入口 drain | 27.4014 / 27.3575 | 0.16% | [-5.13%, 5.00%] | 2.27% | 无明确收益 |
| optional_r2 / signal | cyclic → signal | 28.0398 / 29.9327 | -6.75% | [-12.28%, -2.54%] | 3.34% | 原实现回退 |
| optional_r2 / budget1 | 实际为相同预算16 | 29.1241 / 27.7582 | — | — | 6.51% | preset 覆盖，配置未生效 |
| optional_r2 / signal_overlap_numpy | cyclic → 原 signal + overlap + NumPy | 27.8808 / 30.1284 | — | — | 6.89% | 漂移超阈值且违反源码冻结，排除 |
| refined_r1 / budget1 | cyclic → 实际预算1 | 27.4228 / 28.9495 | -5.57% | [-12.31%, -0.37%] | 1.49% | 配置生效，出现退化 |
| refined_r1 / signal | cyclic → 直接查表 signal | 28.7707 / 29.3673 | -2.07% | [-7.56%, 2.41%] | 3.47% | 无 TPOT 收益证据 |
| refined_r1 / signal_overlap_numpy | cyclic → 新 signal + overlap + NumPy | 27.7603 / 29.5699 | -6.52% | [-9.68%, -3.18%] | 3.07% | 完整复测出现退化 |
| target_wait_r1 | 无入口 drain → 再加 target wait | 28.1303 / 27.3604 | 2.74% | [-2.13%, 6.72%] | 2.80% | 有改善迹象，区间包含零 |
| final_baseline_r1 | e2526df → 最终 cyclic + confidence | 28.6694 / 28.6222 | 0.16% | [-4.78%, 5.00%] | 1.91% | 稳定对照，未证明 TPOT 收益 |

首组没有占位 context，KV blocks=25；此后均采用相同常驻 context，KV blocks=9。
它们是各自组内的对照，不能跨组比较绝对 TPOT 后归因给算法或占位。

最终独立复测的 ABBA 为 28.3961 / 28.7670 / 28.4774 / 28.9427 ms/token，
四次均为 8 条成功请求、每条固定 128 token、KV blocks=9，源码和配置检查通过。
控制组使用独立 `e2526df` checkout，变体为最终 `qwen_cache_update`；本组没有
GPU0 外部计算进程。其他 GPU 的作业仍共享主机，因此 0.16% 均值差不解释为性能提升。
保留循环、history 回退和必需的 reroute 置信度，其他候选继续作为独立消融开关。

NumPy r1 两次 verify metadata collect 为 0.720 / 0.716 ms/call，对照为
7.841 / 7.032；draft collect 为 0.824 / 0.847，对照为 1.508 / 1.440。
该 CPU 聚合路径明显缩短，但多数工作与模型执行重叠，不能把这些 timer 相加后当成
端到端延迟改善。两次新算法置信度均实际生效，mean observed confidence 为
0.805 / 0.824。该组不支持稳定 TPOT 提升的结论。

NumPy 重跑使用 `gpu0_optional_abba_r2/qwen_cache_update_numpy_p0_i{0,1,2,3}`。
对照漂移通过筛选，但 TPOT 均值没有改善，所以保留 Torch 作为基础配置。
CPU backend 虽不改变 metadata 内容，其到达时刻会改变 history/draft source 选择、
cache 状态和后续 draft/accept 路径；不能将局部 timer 缩短视为固定执行路径下的等量收益。

文中的 published bytes/GiB 指所有已排入发布的预取权重，不能称为整卡 PCIe 流量或
独立的有效预取字节；初始化权重、metadata 和 CPU 输出归并等传输不在此计数中。

无入口 drain 的两次运行都没有该入口的 event.synchronize，发布量为
125.130 / 125.877 GiB；首个 control 为 123.724 GiB，入口 drain timer 为 495.51 ms。
它没有在当前组中明显减少传输量；主机等待减少也没有转化为稳定的 TPOT 改善。

budget1 组在核对原始 resolved config 时发现，旧 benchmark preset 将 TOML 中的 1
覆盖为 16；这组实际未改变预算，不能作为预算消融。已修正 runner，使 profile 的
显式 draft budget 同时作为 benchmark CLI 参数传入，并在模型初始化后检查全部
profile 预期值。其他选项仍通过 engine-config 传递。分析器也按运行时
commit 的 profile 核查旧结果，将该组标为 `configuration_valid=false`；原始数据保留。
NumPy、overlap、signal 和组合配置均通过同样的 profile 值核对。

修复后的 `refined_r1 / budget1` 四次实际预算为 16 / 1 / 1 / 16，source snapshot
全程不变、KV blocks 均为 9。两次均值的预取发布量从 123.684 降到 68.704 GiB，
入口 drain 从 515.44 降到 314.37 ms，发布 host timer 从 1,750.32 降到 1,059.98 ms；
但 verify calls 从 248.5 增到 276.5，accepted tokens 从 767.5 降到 739.5，TPOT
反而慢 5.57%。这是传输减少伴随 cache/draft/verify 路径变化的反例，不能只按发布
字节或主机等待选择配置。保留 budget1 作为可插拔消融，不将其纳入推荐配置。

直接查表后的 signal 组中，A/B 每次运行均值的 draft victim timer 为
166.81 / 547.67 ms，draft rank 为 1.017 / 1.772 ms per draft call；signal
仍比原 LRU 做更多评分工作。verify calls 为 298.0 / 261.5，accepted tokens 为
718.0 / 754.5，发布量为 129.248 / 128.083 GiB。路径变化同时影响 draft 次数、
verify 次数和 CPU 调度，不能把局部 timer 的变化简单相加来解释全部 TPOT。

组合组的最后一遍 control 尚未退出时合并了后续生产改动：commit 时间为 UTC
16:50:38，最终 summary 写入时间为 16:50:58.804162。虽然子进程以 c835f6c 启动，
仍违反了运行期间源码冻结的要求，因此整组排除，不据此声称组合策略退化。原始字节
保持不变，`protocol_exclusions.json` 和分析结果保留该原因。新 runner 在每次运行前、
运行中每 5 秒及退出后核对生产目录和 benchmark 入口的 Git tree/blob 与未提交变更；
发现变化停止自己的实验。文档和归档的提交不改变这些源码 hash。

## 原始数据与复现

原始批次目录在 `experiments/cache_update_optimization_20260911/`，前缀为 `gpu0_`。
每批 `comparison.json` 包含逐 prompt TPOT、实际 warmup prior、配置差异、GPU UUID、
CPU 绑定、占位状态和漂移；`profile_summary.json` 归一化 draft/verify 的 CPU timer，
同时保留传输量、置信度和 admission 计数。

完整原始字节（含逐请求 profile、token、run log 和全机资源采样）压缩存放在
`experiments/cache_update_optimization_20260911/archives/*.tar.gz`。
对应 `*.tar.manifest.json` 保存每个文件及压缩包的 SHA-256；归档工具逐项读回校验。
压缩避免将大量重复 profile 展开为文本 diff，不丢弃原始字段。

```bash
# 在仓库根目录恢复一个已归档批次（已经存在时不要重复覆盖）：
tar -xzf experiments/cache_update_optimization_20260911/archives/gpu0_baseline_cyclic_abba_r1.tar.gz \
  -C experiments/cache_update_optimization_20260911
python experiments/cache_update_optimization_20260911/analyze_comparison.py \
  experiments/cache_update_optimization_20260911/gpu0_baseline_cyclic_abba_r1 --control baseline
```

比较脚本的 `baseline` 使用独立的 e2526df checkout。尚未将任何可选变体晋升为默认
配置；后续各组也保留全部数据，包括无收益或对照不稳定的结果。
