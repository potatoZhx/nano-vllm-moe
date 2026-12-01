# Training-Free Dynamic-K：交错配对评测与成本风险收缩（2026-09-07）

对应提交主题：`perf(spec): stabilize dynamic K with paired cost risk`

本节点保持 Qwen K=1..9、DeepSeek K=1..6 的逐整数 action space，以及完全相同的
online + logits + route controller。没有加入模型、GPU、cache ratio、数据集或服务器专属阈值。
生产 `auto` 仍为 fixed K6/K4。

## 1. 问题与验收合同

前一节点发现 DeepSeek fixed K4 在相同 GPU、NUMA、cache 和 workload 下，不同时段的绝对 TPOT
可漂移约 8%。一次 fixed 后接一次 dynamic，或者拿当天 dynamic 对更早 fixed，都会把系统漂移
误算成算法收益/回退。

本节点采用两个独立约束：

1. runner 以 `fixed -> dynamic -> dynamic -> fixed` 交错执行两个 repeat；
2. 每个 repeat 内先计算相对 matched fixed 的 TPOT ratio，再对 ratios 做几何平均；5% 合同作用于
   paired ratio，不作用于跨时段绝对差。

每个 repeat 的 delta、最坏 delta 和通过次数仍全部报告，不能用 aggregate 隐藏单轮失败。

## 2. 自动化 runner

`scripts/run_model_free_dynamic_k_optimization.py` 新增 `--paired-repeats N`。当 `N > 1` 时：

- 要求 cases 同时包含 `model_free` 和至少一个 `fixed_k*`；
- 偶数 repeat 使用用户给定顺序，奇数 repeat 反转顺序；
- 输出布局为 `repeat_XX/<case>/`，每次运行仍保留独立 command、log、summary 和 profile；
- `comparison.json` 保存真实执行顺序、逐 repeat comparison、TPOT min/median/max、paired delta
  数组、几何平均、最坏值与 pass count；
- gate 使用 paired geomean，完整 fixed-K sweep 时仍可逐 repeat 对 ratio-matched fixed oracle 比较。

一次命令即可完成顺序平衡、结果聚合和 gate，不需要人工挑选邻近 baseline。

## 3. 负面基线 E113/E114

先只加入 paired runner，不改变 controller：

| 模型 | repeat deltas vs matched fixed | paired geomean | 5% gate |
|---|---:|---:|---:|
| Qwen E113, cache 0.30 | +7.334%, +3.345% | **+5.321%** | 失败 |
| DeepSeek E114, cache 0.65625 | +1.954%, +5.613% | **+3.767%** | 通过 |

Qwen E113 repeat0 的 435 个 speculative rounds 中有 361 个选择 K1；repeat1 则只有 113/337
选择 K1。两轮 fixed K6 仅为 28.658/28.529 ms，说明该分歧不是 fixed baseline 大幅漂移。

profile 定位到 verify warmup 小样本风险：每个 bucket 只有两条有效 forecast residual，E113
repeat0 某些 bucket 的单条正 residual 达 20--31 ms。旧公式直接按 `risk/sqrt(n)` 收费，使一次
warmup 噪声长期主导 MPC，并把请求压到 K1。这是跨模型/服务器都会出现的统计问题，不是 Qwen
特例。

负面结果保留在：

```text
results/model_free_dynamic_k_optimization_20260907/e113_qwen_capacity030_paired_repeats/
results/model_free_dynamic_k_optimization_20260907/deepseek_e114_gpu1_capacity066_paired_repeats/
```

## 4. 统一成本风险收缩

成本均值仍来自真实 system warmup 与 request-local bucket history；只改变正向 signed-bias risk
的置信度。对 model-free `online_guarded` controller：

```text
n_eff = min(observations, EWMA effective-memory limit)
raw_uncertainty = positive_signed_bias / sqrt(n_eff)
confidence = n_eff / (n_eff + online_prior_weight)
action_uncertainty = raw_uncertainty * confidence
```

`online_prior_weight=8` 已用于 acceptance posterior、optimism 与 route-cost shadow，本节点直接复用，
没有新增可调参数。随着同一 bucket 的因果观测增加，confidence 自动增大；环境变化时 EWMA 的有限
memory 又避免旧证据无限累积。非 model-free cost policy 保持原行为。

## 5. 最终 paired 性能 E115/E116

| 模型 | fixed TPOT repeats | dynamic TPOT repeats | paired deltas | geomean | 最坏值 |
|---|---:|---:|---:|---:|---:|
| Qwen E115, cache 0.30 | 29.0883, 29.1688 | 29.4633, 27.0932 | +1.289%, -7.116% | **-3.004%** | +1.289% |
| DeepSeek E116, cache 0.65625 | 23.8671, 22.9245 | 23.0571, 23.2603 | -3.394%, +1.465% | **-0.994%** | +1.465% |

两模型 4/4 paired repeats 均单独通过 5% fallback；几何平均都优于 matched fixed。全部 48/48
dynamic outputs 和 48/48 fixed outputs 有效。

Qwen 两轮 risk penalty mean 降到 0.223/0.337 ms；选择覆盖 K1..9，而不是被 warmup 离群点
人为框定到 K1。DeepSeek 合并两轮也覆盖 K1..6。连续 action space、graph bucket 与 route guard
均保持启用。

组件准确性没有被性能优化隐藏：

- Qwen acceptance bias 为 -0.0465/-0.0495，继续保守；route shadow MAE
  14.870->12.703 和 11.942->10.429 ms；
- DeepSeek acceptance bias 为 -0.0646/-0.0631，继续保守；route shadow MAE
  6.267->5.648 和 5.762->5.448 ms；
- aligned route-count 对 bucket-centered verify cost 的 correlation 为 Qwen 0.816/0.761、
  DeepSeek 0.587/0.595。route 信号仍保留，成本 shadow 仍不直接控制 action。

最终结果：

```text
results/model_free_dynamic_k_optimization_20260907/e115_qwen_capacity030_shrunk_cost_risk_paired/
results/model_free_dynamic_k_optimization_20260907/deepseek_e116_gpu1_capacity066_shrunk_cost_risk_paired/
```

## 6. 复现

Qwen：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen \
  --cases fixed_k6,model_free --paired-repeats 2 \
  --qwen-dataset-samples 8 --cache-ratio 0.30 \
  --warmup-verify-buckets --gpu 2 --cpus 64-96 \
  --dist-port-base 43300 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260907/e115_qwen_capacity030_shrunk_cost_risk_paired
```

DeepSeek：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen \
  --cases fixed_k4,model_free --paired-repeats 2 \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --cache-ratio 0.65625 --warmup-verify-buckets \
  --gpu 1 --cpus 0-63,128-191 --dist-port-base 43400 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260907/deepseek_e116_gpu1_capacity066_shrunk_cost_risk_paired
```

## 7. 验证与决策

定向测试覆盖 order alternation、repeat 输出布局、within-repeat ratio/geomean、5% aggregate gate、
小样本 system/request cost risk 收缩与旧非 model-free 行为。扩展定向 suite 为
`235 passed, 4 subtests passed`；另执行 `compileall` 和 `git diff --check`，均通过。

接受 paired runner 与统一 prior-shrunk cost risk。E113/E114 作为未收缩对照永久保留；不通过的
Qwen E113 不计入最终正面证据。`auto` 不变，route-cost correction 继续 shadow-only；下一步应
先在 0.10--0.30 cache ratio matrix 与另一服务器上使用相同 `--paired-repeats` 自动流程验证，
而不是加入独立手调。
