# 按层选择来源后使用有界候选排序

循环预取要求每个目标层优先使用本轮 draft 信号，否则使用 verify/prefill history。
第一版实现分别扫描三个 index 的全部候选，在合并时才选择来源。该实现语义正确，但
无法在过滤来源前安全使用 rank limit：错误来源可能先占据有限的候选位置。

本次将目标层先分配给它们应使用的 index，并向 index 查询传入 `selected_layers`。
每个 index 最多扫描一次；非选中层在计算优先级和占用 rank-limit 名额之前过滤。
verify 查询因此可以复用已缓存的排序，只寻找每个来源中最好的 K 个合法候选，最后
全局合并截断 K。全局 top-K 必然包含在各来源 top-K 的并集中，不改变选择结果。
Draft 的无界查询也避免对另两个来源的无效层计算优先级。

不能把每一小段相同来源的连续层分别查询：混合就绪状态会重复扫描同一个 segment。
这个中间实现已因 CPU 微基准回退被拒绝，数据保存在
`candidate_ranking_contiguous_runs_rejected.json`。

## 验证

16 个参数组合对照全扫描参考实现，包含全 history、全 draft、交错就绪、部分就绪、
TTL 年龄、inflight 过滤，以及无界/1/3/20 个候选限制，结果的 layer、expert、priority
和 confidence 完全相同。此次优化与置信度、victim/admission 或权重发布协议正交。

CPU 微基准使用 seed20260911，48 层×128 experts，40 resident/layer，目标12层；三个
index 均稠密，交替执行参考实现与优化实现，每种情况5次×100轮，绑定 CPU0。下表为
每次查询的中位数，不包含模型计算、GPU 传输或 metadata 生产：

| 信号来源 | 候选上限 | 第一版全扫描 (µs) | 本次优化 (µs) | 加速 |
|---|---:|---:|---:|---:|
| history | 无界 | 4215.74 | 2015.19 | 2.09× |
| draft | 无界 | 4175.22 | 1995.12 | 2.09× |
| 混合 | 无界 | 4203.34 | 2111.96 | 1.99× |
| history | 4 | 4220.10 | 14.89 | 283.34× |
| draft | 4 | 4177.41 | 16.19 | 258.08× |
| 混合 | 4 | 4246.86 | 32.15 | 132.08× |

这是相对于**第一版循环预取**的稠密合成候选扫描的改善，不能当作旧最优 Qwen 配置或
端到端 TPOT 的加速倍数。收益主要来自有限候选查询复用排序缓存；稀疏 index 和缓存
刚失效的实际开销不同。测试故意让所有来源都有历史条目，以验证避免无效来源扫描的收益。

复现命令：

```bash
cd /home/linke/nano-vllm-moe-cache-update
taskset --cpu-list 0 /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/cache_update_optimization_20260911/benchmark_candidate_ranking.py \
  --iterations 100 --output /tmp/cache_candidate_ranking.json
```

原始逐次耗时：`experiments/cache_update_optimization_20260911/candidate_ranking.json`。
正式 Qwen TPOT 对照仍需空闲 GPU。
