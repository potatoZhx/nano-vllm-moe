# DeepSeek-V2-Lite 的 direct-active cache update 适配

## 结论

DeepSeek 接受 `segment-safe direct-active all` 更新算法，并已将其设为 `auto`
默认配置；`deepseek_dynamic_k_cache_update_direct_all` 保留为显式别名。最终参数为 42 个 active slots、
0 个 staging slots，并保留 DeepSeek 原有的 Dynamic K=3..6、
`online_guarded` 接受率预测、round-robin reroute 和按专家字节数缩放的预算。

同一组 8 个请求中，旧算法平均 TPOT 为 20.515 ms，新算法为 20.253 ms，
变化为 -0.262 ms（-1.27%）。该差异优于“回归不超过 1 ms”的接受标准。
中位数从 21.037 ms 降至 19.903 ms。两组权重抽检全部一致，结束时 pending
transfer 和 pending feedback 均为 0。

## 算法适配

新路径在提交传输前确定源 segment 和目标 active slot：

1. Dynamic-K 控制器预测本轮 draft 长度，并据实际 draft/verify segment
   计算可隐藏的传输时间预算。
2. 候选专家按 DeepSeek 的 runtime-cache 路由信息排序，预算同时限制单边界
   提交数、总 inflight 数以及预计传输时间。
3. 对 segment-safe 候选，先等待该目标 slot 的旧读者所在 segment 完成，再把
   CPU 权重异步 H2D 写入目标 active slot。
4. LUT 仍保留旧映射，直到 H2D 完成；完成后原子式发布新 expert-to-slot 映射。
5. 下一次可能读取该 slot 的 segment 在使用前等待对应传输事件。这样不会出现
   LUT 指向正在覆盖的权重，也不需要 staging 后再执行一次 D2D publication copy。
6. 若安全条件不成立，候选本轮不提交，由后续边界重新调度。

`all` 模式因此能直接覆盖空 slot 或已占用但 segment-safe 的 slot。它移除了旧
路径按 `prefetch_max_inflight=32` 预留的 528 MiB 私有传输缓冲区。实测可用 KV
容量从 2,816 tokens 恢复到 4,864 tokens，并将 8 请求累计 visible prefetch overhead 从
435.99 ms 降到 332.64 ms，累计同步等待从 23.17 ms 降到 14.43 ms。

## 为什么不是 44 slots

DeepSeek 的旧配置本来就是 42 active + 0 staging；此前从 40 active + 2 staging
改为 42 active + 0 staging 的容量转换只发生在 Qwen。因此 DeepSeek 删除
direct-off 私有缓冲区后会释放运行时预留，但并没有两个 staging slots 可以一一
转换成 active slots。

仍然测试了 43 和 44 active slots。DeepSeek 每个专家约 16.5 MiB，共 26 个
MoE 层；42 增加到 44 会增加约 858 MiB 常驻权重。结果如下：

| active slots | 平均 TPOT（4 请求） | 中位 TPOT | verify hit | KV 容量 |
|---:|---:|---:|---:|---:|
| 42 | **18.805 ms** | 18.933 ms | 83.01% | **4,864 tokens** |
| 43 | 19.119 ms | **18.855 ms** | 84.57% | 3,328 tokens |
| 44 | 19.755 ms | 19.059 ms | 83.67% | 2,048 tokens |

44 比 42 慢 0.950 ms，并把 KV 容量从 4,864 tokens 降到 2,048 tokens。更高 slot 数
没有带来稳定命中率收益，因此最终保留 42。

## 其他尝试

将 Qwen 的其余策略直接搬到 DeepSeek 没有继续改善筛选结果：

| 42-slot direct-active 变体 | 平均 TPOT（4 请求） | 判断 |
|---|---:|---|
| DeepSeek 原预算与 online_guarded | **18.805 ms** | 采用 |
| Qwen SVIP entropy | 19.595 ms | 不采用 |
| Qwen 较大传输预算 | 19.205 ms | 不采用 |
| verify budget ratio 0.6 | 20.637 ms | 不采用 |

SVIP 虽提高了该小样本的接受率，但把平均 K 降到 3.11；更大的 Qwen 预算把提交
专家数从 1,622 增到 2,323，同时增加可见开销和同步等待。DeepSeek 专家更大，
继续使用其原有的 byte-scaled 预算更合适。

## 实验范围

实验使用单张 RTX 4090、DeepSeek-V2-Lite、MMLU-Pro validation、batch=1、
固定输出 64 tokens、temperature=0、CPUInfer 16 threads。筛选使用 4 个请求；
接受判断使用同一批 8 个请求的一次 baseline/candidate 对照。按新的 1 ms 接受
规则，没有继续执行原计划的四进程 ABBA，因此结论适用于当前单请求、短输出协议。

原始结果位于
`experiments/prefetch_pipeline/deepseek_direct_active_20260915/`。

## 更大的 Dynamic-K 范围

direct-active 降低传输开销后，重新测试了更大的 K 上界：

| Dynamic-K 范围 | 平均 TPOT（4 请求） | KV 容量 | 结果 |
|---|---:|---:|---|
| 3..6 | **18.805 ms** | **4,864 tokens** | 采用 |
| 3..7 | 20.395 ms | 2,816 tokens | 不采用 |
| 3..8 | 21.553 ms | 2,560 tokens | 不采用 |
| 3..9 | 20.780 ms | 2,304 tokens | 不采用 |

3..7 的控制器确实会选择 K=7，但平均 TPOT 比 3..6 增加 1.590 ms。3..8 在
`gpu_memory_utilization=0.99` 下捕获额外 verify graph 后，于成本校准临时分配时
OOM；降到 0.985 后才能完成。3..9 需要降到 0.98。更大的范围增加 CUDA Graph
显存占用，而控制器很少选择新增的最大 K，无法抵消 verify 成本和拒绝浪费。

## 三数据集完整 benchmark

默认配置使用单张 RTX 4090、batch=1、每请求固定输出 512 tokens，完整运行
MMLU-Pro validation、MT-Bench 和 HumanEval：

| 数据集 | 成功请求 | 平均 TPOT | P50 | P90 | P99 | decode 吞吐 |
|---|---:|---:|---:|---:|---:|---:|
| MMLU-Pro | 70/70 | 19.358 ms | 19.306 ms | 21.645 ms | 22.309 ms | 51.99 token/s |
| MT-Bench | 80/80 | **18.789 ms** | 18.762 ms | 20.494 ms | 21.585 ms | 53.59 token/s |
| HumanEval | 164/164 | 19.379 ms | 19.384 ms | 20.242 ms | 20.947 ms | 51.67 token/s |

共 314/314 请求成功，160,768 个输出 tokens，未发现固定长度或输出校验错误。
按请求数加权的平均 TPOT 为 **19.224 ms**，低于约 21 ms 的优化目标。不同数据集
初始化时测得的可用 KV 容量为 5,888–7,424 tokens；direct-active 运行时传输
预留保持为 0。

完整结果位于
`/home/linke/benchmark_outputs/deepseek_dynamic_k_direct_default_20260915_full/`。
