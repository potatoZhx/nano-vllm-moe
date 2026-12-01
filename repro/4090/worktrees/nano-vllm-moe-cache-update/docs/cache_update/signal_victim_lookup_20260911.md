# Signal victim 选择的等价 CPU 优化

GPU0 的首轮独立 signal ABBA 对照发现：原实现平均 TPOT 29.9327 ms，对照
28.0398 ms，慢 6.75%。首个 signal run 的 draft victim 选择耗时 1,205 ms，
对应 control 为 169 ms；完整比较见主分支的 GPU0 消融报告。

原 `_select_protected_victim` 每次扫描整个 segment 的 index，且在过滤 layer 之前
计算 age。12×128 的稠密 index 每次需要遍历 1,536 个条目。实际 selector 只读取
当前 active slot 的 resident 分数和 incoming 分数，其他 nonresident 分数不影响
victim 或 admission。因此直接按 `(layer, expert)` 查表，只需最多 `slots+1` 次
lookup；Qwen profile-weighted 的 slots 在 34–56 之间。

没有缓存派生分数，也没有跨 metadata 更新复用旧值。TTL、置信度、来源权重、严格
保护、pending 排除、LRU/LFU tie-break 和 incoming 与 victim 的比较全部保持原样。
本优化随 `predictive_admission_policy="signal"` 生效，不需要额外算法开关。

测试覆盖三种信号来源、LRU/LFU、缺失分数、空位、pending、保护、TTL 和零置信度，
在 600 个固定种子随机状态下对比完整 segment 评分得到相同 victim；相关文件
31 个测试全部通过。

`benchmark_signal_victim.py` 从 c835f6c 提取原生产方法，与新生产方法交替执行。
CPU200，CUDA 不可见，OMP/MKL=1；12 层×128 专家、40 resident，6 轮×2,000 次：

| 方法 | 中位耗时 / 调用 |
|---|---:|
| 整个 segment 扫描 | 231.61 μs |
| 本层相关专家查表 | 36.15 μs |

局部方法加速 6.41×，不代表 TPOT 加速 6.41×。完整模型也受到候选 rank、metadata
到达时刻及 draft/accept 路径影响，signal 策略仍需新对照后才可晋升默认配置。
原始结果在 `experiments/cache_update_optimization_20260911/signal_victim_cpu.json`。

完整 Qwen 复测 `gpu0_refined_abba_r1` 使用独立 ABBA，四次为
28.2720 / 29.6029 / 29.1318 / 29.2693 ms/token。新 signal 均值 29.3673，对照
28.7707，慢 2.07%；改善的 prompt bootstrap 95% 区间为 [-7.56%, 2.41%]，
对照漂移 3.47%。没有稳定 TPOT 收益，因此保留原 LRU 为基础策略。
局部评分优化保持等价并予以保留；不能把旧、新两组跨时间的 TPOT 差直接归因于它。

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 200 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/cache_update_optimization_20260911/benchmark_signal_victim.py
```
