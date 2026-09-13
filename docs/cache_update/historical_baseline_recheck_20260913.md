# 原最优基线复核：24.257 ms 仍是历史参照

用户指出优化前的最优 baseline 约为24 ms，这一记忆正确。历史记录是
**24.257 ms/token**。此前交付摘要中的 **27.113→25.086 ms、降低7.48%**
来自另一组控制和样本窗口，没有证明超过原最优版本。9月13日补做原窗口的直接
ABBA，结果也未支持这一加速结论。
CPU experts、完整verify延迟与传输重叠的后续分析见
[为什么没有超过历史基线](historical_attribution_20260913.md)。

## 原窗口直接复测

| 版本 / 记录 | 第一遍 | 第二遍 | 均值 |
|---|---:|---:|---:|
| 9月11日历史最优记录 | 24.470 | 24.044 | **24.257** |
| 9月13日历史提交 `31e8c0c` 重放 | 24.814 | 24.671 | **24.743** |
| 9月13日当前增量快照方案 | 24.739 | 25.843 | **25.291** |

单位 ms/token。9月13日运行顺序为历史、增量、增量、历史；两者均为
MMLU-Pro validation offset16、8×128，GPU2、CPU64–96、KT16，ratio0.3125、
KV25、Dynamic K1–9、verify buckets2–10真实warmup，temperature0.8，
seed20260719+源索引。四次均为独立进程，32/32请求完成。

当前方案相对同场历史版平均**慢2.22%**（+0.548 ms/token），
95% prompt bootstrap 的慢速比例区间为 **[-1.02%, +6.22%]**。
历史对照首尾漂移仅 **0.58%**；源码、实际配置、KV、资源检查均通过，
全程其余GPU无计算任务。这个小样本未确认显著回退，也不能排除回退；
**没有证据证明当前方案比原最优实现更快，更不能宣称性能等价。**

同场历史版比旧记录高0.486 ms。旧记录与复测跨时段，差值原因尚未隔离，
不能直接全部归为环境噪声，也不能把它全部算作新代码的退化。
当前方案没有完成“超过原最优24.257 ms”的性能验收。

## 为什么此前数字不构成这一比较

| 名称 | 具体参照 | 用途 |
|---|---|---|
| 历史最优 | `31e8c0c` / `historical_best`，原记录offset16 | 最初的性能参照 |
| 正确性修复基线 | `e2526df` / `baseline` | 评估权重与LUT发布修复的代价 |
| cyclic阶段对照 | `qwen_cache_update` | 对已加入cyclic和C的实现做后续消融 |

27.113 ms是第三种控制在offset24、8×128上的结果。它与24.257 ms同时存在
样本窗口、实现和运行时段差异，不能用它替换最初基线，也不能把7.48%沿消融链
累加为最终方案相对历史版本的收益。

增量方案继续作为可插拔实验配置保留。benchmark入口的默认选择体现此前的设计
偏好，不代表它已成为新的性能最优；基础Config默认值未因此修改。
此前pinned内存和局部metadata指标的改善保留各自证据，不能替代端到端TPOT验收。
后续结论应同时列出原协议的直接比较和独立窗口结果，避免继续混用这些控制名称。

## 源码与原始记录核对

历史checkout为 `nano-vllm-moe-cache-historical-baseline` 的 `ddceb33`，
生产源码与 `31e8c0c` 相同。当前checkout为 `cd99e49`，生产源码与前次冻结的
`c0b1da3` 相同；新增的harness支持在当前wrapper设置KV cap25，并检查冻结
历史wrapper自动分配恰好为25，不修改历史源码。

旧 `pinned_r2` 与此次历史重放的实际配置差异只有通信端口。其记录的7个源码hash
全部匹配旧实验的 `validated_candidate_sources/`。提交版有3个文件hash不同：
两个是格式/import顺序整理，一个是metadata publication计时计数补充。
本次保留完整diff，不把提交版误称为旧测量源码的逐字节副本。

原始24.257记录位于
`/home/linke/nano-vllm-moe-h2d-analysis/experiments/baseline_recovery_20260911/comparison.json`。
本次结果目录为
`experiments/cache_update_optimization_20260911/idle_gpu2_historical_incremental_abba_20260913_r1/`，
包括 `comparison.json`、逐请求结果/profile、命令、资源日志、旧配置及源码hash核对。
完整payload及SHA-256 manifest封存于同父目录的
`archives/idle_gpu2_historical_incremental_abba_20260913_r1.tar.gz`。

原协议的直接复现命令（输出目录须不存在）：

```bash
cd /home/linke/nano-vllm-moe-cache-update
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 2 --cpu-list 64-96 --kv-block-cap 25 \
  --control historical_best \
  --profiles qwen_cache_update_packed_slab_snapshots_incremental \
  --repeats 2 --num-samples 8 --sample-offset 16 \
  --output experiments/cache_update_optimization_20260911/historical_direct_replay_new
```
