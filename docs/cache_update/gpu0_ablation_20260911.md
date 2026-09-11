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

首组没有占位 context，KV blocks=25；此后均采用相同常驻 context，KV blocks=9。
它们是各自组内的对照，不能跨组比较绝对 TPOT 后归因给算法或占位。

NumPy r1 两次 verify metadata collect 为 0.720 / 0.716 ms/call，对照为
7.841 / 7.032；draft collect 为 0.824 / 0.847，对照为 1.508 / 1.440。
该 CPU 聚合路径明显缩短，但多数工作与模型执行重叠，不能把这些 timer 相加后当成
端到端延迟改善。两次新算法置信度均实际生效，mean observed confidence 为
0.805 / 0.824。该组不支持稳定 TPOT 提升的结论。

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
