# Training-Free Dynamic-K：10%--30% 连续容量矩阵（2026-09-07）

## 1. 节点目标

本节点在干净提交 `92737d9` 上完成 acceptance route 双专家门控的 30% cache
完整 fixed-oracle 复验，并与已经完成的约 10%/20% 结果合并检查容量泛化性。运行中没有按模型、
cache ratio、GPU 或本轮 oracle 修改 controller 参数；Qwen 与 DeepSeek 继续使用同一
`online_guarded` 算法。

每个 30% cell 都执行：

- Qwen 全部整数 fixed K1..9，DeepSeek 全部整数 fixed K1..6；
- 普通 `model_free` case，不是 ratio 专属变体；
- 两轮正序/反序 paired repeats；
- 每个已配置 verify graph bucket 的真实、untimed warmup；
- 每轮独立 fixed oracle、输出有效性、组件准确性和连续 K action 汇总。

## 2. 30% 完整 fixed 曲线

请求的 0.30 ratio 分别映射到 Qwen 38/128=`0.296875` 与 DeepSeek
19/64=`0.296875` 个 slots/layer。

| 模型 | K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 | K9 | dynamic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen TPOT ms | 32.009 | 30.851 | **29.678** | 31.624 | 30.281 | 29.903 | 30.461 | 32.000 | 34.940 | 29.911 |
| DeepSeek TPOT ms | **35.781** | 37.756 | 40.100 | 41.328 | 45.106 | 45.579 | - | - | - | 37.431 |

表中固定值和 dynamic 值都是两轮几何平均；paired oracle 仍逐轮选择，而不是直接使用表中跨轮
平均最小项。Qwen 两轮 oracle 是 K3/K7，DeepSeek 两轮都是 K1。

| 模型 | dynamic TPOT | fixed oracle TPOT | 每轮 paired delta | 几何 delta | 最坏 repeat | 5% aggregate |
|---|---:|---:|---|---:|---:|---|
| Qwen E132 | 29.910539 | 29.678000 | +2.340%, +3.214% | **+2.776%** | +3.214% | 通过 |
| DeepSeek E133 | 37.430718 | 35.780688 | +2.270%, +7.007% | **+4.612%** | +7.007% | 通过 |

Qwen 两轮都通过。DeepSeek 第二轮超过 5%，但约定的 paired geometric-mean gate 通过；该点接近
边界，不能声称逐轮稳定。

## 3. 10%--30% 容量泛化汇总

| 模型 / 实际 ratio | paired fixed oracle | dynamic TPOT | oracle TPOT | paired 几何 delta | 结论 |
|---|---|---:|---:|---:|---|
| Qwen / 0.1015625 | K1, K1 | 47.548656 | 48.068787 | **-1.082%** | 通过 |
| Qwen / 0.203125 | K2, K2 | 37.692173 | 37.723551 | **-0.083%** | 通过 |
| Qwen / 0.296875 | K3, K7 | 29.910539 | 29.678000 | **+2.776%** | 通过 |
| DeepSeek / 0.09375 | K1, K1 | 51.606455 | 49.175565 | **+4.943%** | 通过 |
| DeepSeek / 0.203125 | K1, K1 | 41.297236 | 40.906566 | **+0.955%** | 通过 |
| DeepSeek / 0.296875 | K1, K1 | 37.430718 | 35.780688 | **+4.612%** | 通过 |

六个独立 cell 全部满足 aggregate 5% fallback；六个 cell 的等权几何 delta 为 `+1.995%`。
12 个单轮 pair 中 9 个不超过 5%，最坏为 Qwen 20% 的 `+7.902%`；因此当前证据支持“容量变化时
自动接近 fixed oracle”，但还不支持“每次运行都小于 5%”。绝对 TPOT 随 cache 降低而变差是
系统容量的正常结果，不用于跨容量比较算法收益。

## 4. 连续 K 与组件准确性

30% 的实际 action 不是从预设的少数端点选择：

| 模型 | 两轮 K histogram | 正 K 覆盖 |
|---|---|---|
| Qwen | `{0:5,1:362,2:83,3:34,4:104,5:52,6:49,7:11}` | K1..7 |
| DeepSeek | `{0:20,1:883,2:19,3:64,4:32,5:28,6:2}` | K1..6 |

Qwen 的 MPC target 还覆盖 K8/K9，但这些目标在后续风险/边界检查中没有成为最终 action。这说明
上限是 graph 可执行空间，不是人为将 controller 框在少数 length；策略可以选择每个整数 K，
但没有义务在每个 workload 中使用全部 K。

| 模型 | selected acceptance bias / MAE | base MAE | route MAE | route gate/signals |
|---|---:|---:|---:|---:|
| Qwen | -0.047742 / 0.217294 | **0.225635** | 0.237067 | 147 / 421 |
| DeepSeek | -0.059063 / 0.379452 | **0.332743** | 0.370149 | 127 / 357 |

两模型 route acceptance expert 在本 workload 都略逊于 base，因此门控多数时候回退
online+logits；最终 bias 仍为负，没有恢复到旧 predictor 的乐观方向。路由在 verify cost 上仍然
有效：

| 模型 | base verify-cost MAE | route-conditioned MAE | 改善 | warm verify MAE |
|---|---:|---:|---:|---:|
| Qwen | 12.286753 ms | 11.108645 ms | **9.59%** | 6.863622 ms |
| DeepSeek | 11.698642 ms | 10.608913 ms | **9.31%** | 4.934848 ms |

这与 10%/20% 的结论一致：route 不适合被无条件重复乘进 acceptance，但适合作为可回退的
接受率 expert，并且能稳定改善 step-aligned verify-cost prediction。

## 5. 命令、环境与结果路径

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen --cache-ratios 0.30 --paired-repeats 2 \
  --qwen-dataset-samples 8 --qwen-dataset-offset 8 \
  --qwen-gpu 2 --qwen-cpus 64-96 --dist-port-base 58000 \
  --output-root results/model_free_dynamic_k_optimization_20260907/e132_qwen_capacity030_acceptance_route_gate_full_oracle_matrix

PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families deepseek --cache-ratios 0.30 --paired-repeats 2 \
  --deepseek-dataset-samples 16 --deepseek-dataset-offset 16 \
  --deepseek-gpu 1 --deepseek-cpus 16-23,33-56 --dist-port-base 61000 \
  --output-root results/model_free_dynamic_k_optimization_20260907/e133_deepseek_capacity030_acceptance_route_gate_full_oracle_matrix
```

最终入口：

```text
results/model_free_dynamic_k_optimization_20260907/e132_qwen_capacity030_acceptance_route_gate_full_oracle_matrix/matrix_summary.json
results/model_free_dynamic_k_optimization_20260907/e133_deepseek_capacity030_acceptance_route_gate_full_oracle_matrix/matrix_summary.json
```

两个 resource guard 启动时均通过：GPU memory 为 4 MiB、utilization 0%，CPU 平均 busy 低于
0.5%。Qwen 遵循历史 runner 的 CPU64--96 affinity 合同，CPUInfer 实际建立 NUMA1/16-thread
pool；DeepSeek runner 不加 outer taskset，CPUInfer 自行建立 NUMA0/16-thread pool。服务器另有
用户在 GPU0 运行长期任务，未终止或修改；paired 反序与逐轮 oracle 用于降低随时间漂移的影响。

## 6. 决策

`92737d9` 的共享连续 dynamic-K 在同一服务器、两模型、约 10%/20%/30% cache 的六个 cell
全部通过 aggregate 5% fixed-oracle gate，不需要独立人工调优。本节点不修改 runtime，保留该
算法作为 opt-in 最优候选；生产 `auto` 仍为 fixed K6/K4。下一阶段优先增加更多 repeats、请求
slice 与不同服务器/GPU 架构的自动矩阵；若出现失败，应先改统一在线损失/成本模型，而不是增加
model/cache ratio 特例。
