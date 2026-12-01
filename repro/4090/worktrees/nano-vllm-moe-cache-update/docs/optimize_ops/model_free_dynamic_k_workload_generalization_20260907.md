# Training-Free Dynamic-K：未调参请求切片泛化（2026-09-07）

## 1. 节点目标

本节点在干净提交 `1f80708` 上更换 MMLU-Pro 请求切片，复验同一个
`online_guarded` continuous dynamic-K。Qwen 使用 offset 16--23，DeepSeek 使用 offset
32--47；它们都不与前一轮相同模型的容量矩阵切片重叠。运行前、运行中和运行后均没有根据新
请求、fixed oracle、模型或 cache ratio 修改 controller 参数。

每个模型都在约 20% expert cache 下执行：

- Qwen 全部整数 fixed K1..9，DeepSeek 全部整数 fixed K1..6；
- 普通共享 `model_free` case，不创建 workload 专属 profile；
- 两轮正序/反序 paired repeats，每轮独立选择 fixed oracle；
- 每个 verify graph bucket 的 untimed 真实 speculative warmup；
- 输出有效性、实际 chosen K、acceptance 与 verify-cost 准确性聚合。

## 2. 性能结果

请求的 ratio 0.20 分别舍入为 Qwen 26/128=`0.203125` slots/layer 与 DeepSeek
13/64=`0.203125` slots/layer。表中 TPOT 是两轮几何平均；paired oracle 仍在每轮独立选择，
不是直接采用跨轮平均最小项。

| 模型 | K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 | K9 | dynamic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen TPOT ms | 36.355 | **34.553** | 34.635 | 36.419 | 37.896 | 38.164 | 39.247 | 40.474 | 41.334 | 35.550 |
| DeepSeek TPOT ms | **42.138** | 42.903 | 44.609 | 48.831 | 50.903 | 57.010 | - | - | - | 42.246 |

| 模型 | 每轮 dynamic | 每轮 fixed oracle | paired delta | 几何 delta | 最坏 repeat | 5% gate |
|---|---|---|---|---:|---:|---|
| Qwen E134 | 35.642781, 35.457589 | K3 34.260810, K2 34.241225 | +4.034%, +3.552% | **+3.793%** | +4.034% | 2/2 通过 |
| DeepSeek E136 | 42.159471, 42.332056 | K1 41.481699, K1 42.803905 | +1.634%, -1.102% | **+0.256%** | +1.634% | 2/2 通过 |

两个新 cell 的等权几何回退是 `+2.009%`，四个单轮 pair 全部在 5% 内。Qwen 共
`160/160`、DeepSeek 共 `224/224` 个 case-request 输出有效。这里的计数包含每个 fixed case
与 dynamic case 的两轮请求，不是只统计 dynamic 输出。

上一轮相同容量但不同切片的 aggregate delta 是 Qwen `-0.083%`、DeepSeek `+0.955%`；本轮
为 `+3.793%/+0.256%`。四个 model/slice cell 全部通过，等权几何回退为 `+1.219%`。不同切片
的 prompt 与生成路径不同，所以绝对 TPOT 不直接互比；只比较每个切片内部同设置、同轮次的
dynamic/fixed oracle。

## 3. 连续 K 与组件准确性

dynamic case 的实际 action 覆盖完整正整数范围，不是少数手工候选：

| 模型 | 两轮 draft K histogram | 正 K 覆盖 | MPC target 覆盖 |
|---|---|---|---|
| Qwen | `{0:8,1:437,2:138,3:69,4:81,5:32,6:14,7:11,8:10,9:1}` | K1..9 | K2..9 |
| DeepSeek | `{0:18,1:964,2:112,3:22,4:27,5:3,6:1}` | K1..6 | K2..6 |

Qwen 和 DeepSeek 的最大 K 只由各模型已有 verify graph 可执行范围决定；范围内每个整数都能
选择，且本轮确实全部被选择过。大多数 action 自动落到较短 K，与完整 fixed 曲线中长 K 成本
快速上升一致。

| 模型 | selected acceptance bias / MAE | base bias / MAE | route bias / MAE | acceptance route gate/signals |
|---|---:|---:|---:|---:|
| Qwen | -0.040122 / 0.280874 | +0.025912 / **0.282815** | -0.009630 / 0.309604 | 68 / 418 |
| DeepSeek | -0.084050 / 0.430690 | -0.002067 / **0.406479** | -0.134373 / 0.433397 | 170 / 354 |

route acceptance expert 的 MAE 在两个新切片都不如 base，因此 prequential gate 多数时候使用
online+logits base；最终 selected bias 都是负值，没有出现旧 trained predictor 的乐观方向。
route 并未被删除，它还独立用于 verify cost：

| 模型 | base verify-cost MAE | route-conditioned MAE | 改善 | warm verify bias / MAE | cost route gate / decisions |
|---|---:|---:|---:|---:|---:|
| Qwen | 11.096239 ms | 9.814086 ms | **11.55%** | +1.479690 / 6.724798 ms | 350 / 1644 |
| DeepSeek | 16.296465 ms | 14.780032 ms | **9.31%** | -2.523407 / 5.387567 ms | 72 / 1361 |

这继续支持共享的双用途设计：route acceptance 只在请求内前序误差更小时生效；step-aligned
route execution signal 对 verify cost 保持约 9%--12% 的 MAE 改善，也只在 active cost expert
前序误差不劣于 base 时进入 MPC。

## 4. 命令、环境与结果路径

Qwen E134：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen --cache-ratios 0.20 --paired-repeats 2 \
  --qwen-dataset-samples 8 --qwen-dataset-offset 16 \
  --qwen-gpu 2 --qwen-cpus 64-96 --dist-port-base 64000 \
  --output-root results/model_free_dynamic_k_optimization_20260907/e134_qwen_capacity020_acceptance_route_gate_disjoint_oracle_matrix
```

DeepSeek E136：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families deepseek --cache-ratios 0.20 --paired-repeats 2 \
  --deepseek-dataset-samples 16 --deepseek-dataset-offset 32 \
  --deepseek-gpu 1 --deepseek-cpus 16-23,33-56 --dist-port-base 61000 \
  --output-root results/model_free_dynamic_k_optimization_20260907/e136_deepseek_capacity020_acceptance_route_gate_disjoint_oracle_matrix
```

`--warmup-verify-buckets` 在 matrix runner 中默认开启，并被显式传给每个 cell runner。最终入口：

```text
results/model_free_dynamic_k_optimization_20260907/e134_qwen_capacity020_acceptance_route_gate_disjoint_oracle_matrix/matrix_summary.json
results/model_free_dynamic_k_optimization_20260907/e136_deepseek_capacity020_acceptance_route_gate_disjoint_oracle_matrix/matrix_summary.json
```

两次有效运行都记录 revision `1f807081520e953c67b17a964b139dde157065b2`、tracked worktree
clean。resource guard 启动时 GPU memory 均为 4 MiB、utilization 0%；Qwen 指定 CPU64--96，
CPUInfer 建立 NUMA1/16-thread pool；DeepSeek guard 指定 CPU16--23,33--56，runner 不加 outer
taskset，CPUInfer 建立 NUMA0/16-thread pool。服务器 GPU0 上另有用户任务，未终止或修改。

## 5. 无效启动记录

E135 使用 `--dist-port-base 67000`，resource guard 通过后，配置验证在模型加载和正式请求前以
`dist_port must be <= 65535` 拒绝。该目录没有性能证据，不参与任何汇总：

```text
results/model_free_dynamic_k_optimization_20260907/e135_deepseek_capacity020_acceptance_route_gate_disjoint_oracle_matrix/runner.status.json
results/model_free_dynamic_k_optimization_20260907/e135_deepseek_capacity020_acceptance_route_gate_disjoint_oracle_matrix/deepseek/slots_013_ratio_0p203125/matrix_runner.log
```

随后仅修正运行端口为 61000 得到 E136；算法、模型配置、请求切片和资源合同未改变。

## 6. 决策

接受 `1f80708` 的共享 continuous dynamic-K 通过新请求切片节点：两个模型、两轮、完整整数
fixed-oracle 扫描均在 5% 内，无需人工或自动 controller 调优。结合此前容量矩阵，证据已覆盖
两个模型、约 10%--30% cache 和同容量不重叠请求切片；仍只有一台服务器和一种 GPU class，
所以生产 `auto` 保持 fixed K6/K4，training-free profile 继续 opt-in。

下一阶段优先使用同一自动矩阵验证不同输出长度/请求规模与不同服务器或 GPU 架构。若新环境
需要适应，应依赖已有 verify-bucket warmup 和在线反馈，或增加统一的自动校准流程；不得增加
model、cache ratio、GPU 或 workload 专属 length/毫秒阈值。
