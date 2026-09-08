# Training-Free Dynamic-K：DeepSeek 连续 K1..9 与 workload 轴（2026-09-08）

## 1. 结论

DeepSeek 的 opt-in dynamic-K profile 现与 Qwen 使用相同的连续整数候选空间 K1..9、相同的
online + logits + accuracy-gated route acceptance、route-conditioned verify cost 和全局
graph-bucket MPC。`num_experts_per_tok=6` 是每个 token 的 MoE 路由宽度，不是 speculative
draft length 的上限；此前把 DeepSeek 限在 K1..6 没有算法或 graph 依据。

在 RTX 4090 GPU 0、MMLU-Pro 16 请求 × 64 output、真实 verify bucket warmup 下，单次正向
K1..9 sweep 得到：

| 实际 cache ratio | dynamic TPOT | 实测 fixed oracle | delta | 5% gate |
|---:|---:|---:|---:|---:|
| 0.09375（6/64） | 48.138856 | K1，47.322794 | **+1.724457%** | 通过 |
| 0.203125（13/64） | 41.701335 | K1，40.139344 | **+3.891421%** | 通过 |
| 0.296875（19/64） | 35.442909 | K2，35.662728 | **-0.616383%** | 通过 |

因此不能把 DeepSeek 各容量的最优 fixed K 都当作 K1：本次 30% cell 的完整 sweep 明确变为
K2，而 dynamic 比该 oracle 快 0.616%。三个容量使用同一 profile 和参数，没有 ratio→K 表。

按用户要求，本节点从 E145 起只跑一次正向顺序，不再为执行顺序平衡额外跑反序。以上是
single-forward 证据，不声称具有此前 paired/order-balanced 结果的方差强度。

## 2. 实现

- 新增 `deepseek_v2_lite_model_free_k9` benchmark preset，graph bucket 为 2..10；旧
  `deepseek_v2_lite_model_free_k6` 保留为可选复现实验。
- `deepseek_model_free_dynamic_k.toml` 和统一 optimization driver 的普通 `model_free` case
  切换到 K1..9；DeepSeek fixed oracle case 补齐 K7/K8/K9。
- capacity matrix 新增 `--deepseek-workload {mmlu_pro,per_layer_slots}`。选择
  `per_layer_slots` 时不要求或传入 MMLU 数据集参数，manifest、status 和 cell summary 均记录
  workload；matrix 默认改为一个 forward sweep，显式增加 repeat 仍可做顺序审计。
- controller、预测公式、route gate、cost risk 和生产 `auto` 均未修改；这次只消除模型间
  人工 action-space 差异并补齐可复现实验入口。

## 3. MMLU-Pro 完整 fixed 曲线

TPOT 单位均为 ms/token：

| 实际 ratio | K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 | K9 | dynamic |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.09375 | **47.323** | 55.193 | 60.343 | 66.409 | 69.847 | 83.769 | 79.177 | 88.088 | 107.793 | 48.139 |
| 0.203125 | **40.139** | 42.317 | 44.582 | 51.150 | 52.995 | 54.807 | 60.626 | 67.939 | 65.649 | 41.701 |
| 0.296875 | 37.544 | **35.663** | 39.364 | 40.046 | 45.137 | 43.346 | 48.599 | 58.067 | 60.518 | **35.443** |

10% 数据来自 E144 已完整结束的 repeat 00。用户取消反序后，runner 在 repeat 01 中途停止，
所以该 cell 没有合成 `comparison.json`；上表直接来自十个完整 case 的 `summary.json`，delta
按 dynamic/K1 计算。20%/30% 来自正常完成并生成 `matrix_summary.json` 的 E145。

结果路径：

```text
results/model_free_dynamic_k_optimization_20260908/
  e144_deepseek_mmlu16_capacity010_030_k9_candidate/
  e145_deepseek_mmlu16_capacity020_030_k9_forward/
```

E145 命令：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --output-root results/model_free_dynamic_k_optimization_20260908/\
e145_deepseek_mmlu16_capacity020_030_k9_forward \
  --model-families deepseek --cache-ratios 0.20,0.30 \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --deepseek-dataset-offset 0 --paired-repeats 1 \
  --deepseek-gpu 0 --deepseek-cpus 16-23,33-56 \
  --dist-port-base 35000 --warmup-verify-buckets
```

## 4. 组件准确性

| ratio | selected acceptance bias / MAE | base logits bias / MAE | route-conditioned verify-cost MAE 改善 |
|---:|---:|---:|---:|
| 0.09375 | -0.074889 / 未单独聚合 | -0.043998 / 0.390271 | **19.25%**（21.943 → 17.718 ms） |
| 0.203125 | -0.052339 / 0.398480 | -0.020487 / 0.353476 | **11.74%**（12.664 → 11.178 ms） |
| 0.296875 | -0.068558 / 0.306233 | -0.045999 / 0.305861 | **17.78%**（16.275 → 13.382 ms） |

三个容量的 selected acceptance bias 都为负，说明 predictor 保持保守而非用户担心的乐观方向。
route acceptance 不准时会被在线 expert gate 抑制，但 step-aligned route signal 在三个容量都
降低 verify-cost MAE，所以路由信号仍然有效且保留。

20% 的实际 dynamic action 覆盖 K1,2,3,4,5,6,7,9；30% 覆盖 K1,2,3,5,6,7,9，lookahead
在两者均覆盖 K8。因此 K8 未成为最终 action 是在线收益判断，不是边界缺失。

## 5. 历史约 20 ms workload 诊断

E143 使用 `per_layer_slots`、42/64 cache slots、1 请求 × 64 output，补回此前约 20 ms 的历史
负载。两轮 fixed K1..9 都完整执行；每轮 oracle 都是 K8，但单请求方差很大：K8 为
17.829/22.324 ms，K4 为 21.506/27.947 ms。dynamic 为 24.891/21.129 ms，严格逐轮 oracle
几何 delta 为 +14.952%，未通过，因此不把该实验包装成正结果：

```text
results/model_free_dynamic_k_optimization_20260908/
  e143_deepseek_per_layer_capacity065625_k9_candidate/matrix_summary.json
```

这个结果也证明 K1..6 的旧边界确实会漏掉潜在 K8 最优点。但单请求、九个 fixed action 的
hindsight minimum 有明显选择偏差，且 standard sampling 下不同 K 消耗随机数不同；不能为了
一次 K8=17.829 ms 添加 DeepSeek/ratio/prompt 特例。后续研究以共享、因果的 logits expert
accuracy gate 或自动在线校准为候选，并仍需在低容量 MMLU 上通过 5% gate。

## 6. 验证与决策

定向测试：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_model_free_dynamic_k_capacity_matrix.py \
  tests/test_model_free_dynamic_k_runner.py \
  tests/test_file_config.py tests/test_eval_tpot_config.py
```

结果：`88 passed in 3.17s`。修改脚本/config 的 `py_compile` 通过。

接受 DeepSeek K1..9 和 workload-aware matrix runner 作为有效节点：主 MMLU 容量合同 3/3
通过，30% oracle 变化已由实测捕获，且没有改变共享算法或生产 `auto`。E143 作为明确的负面
泛化诊断保留；下一节点研究在线 logits/base expert 选择，而不是为该 prompt 调常数。
