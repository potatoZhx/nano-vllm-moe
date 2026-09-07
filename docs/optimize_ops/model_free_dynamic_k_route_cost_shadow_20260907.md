# Training-Free Dynamic-K：路由对齐与 Verify 成本影子校准（2026-09-07）

状态：实现、双模型组件准确性与性能回归通过；route-conditioned cost predictor 保持 shadow，
尚未进入 dynamic-K action。

分支：`research/model-free-dynamic-k`

提交主题：`perf(spec): align route-aware verify cost shadow`

## 1. 本节点目标与约束

连续 MPC 节点已经让 Qwen 在 K=1..9、DeepSeek 在 K=1..6 的每个整数边界都能退出，但旧
analyzer 把最近一次异步 route-cache overlap 一直带到后续 verify round。该统计混合了当前轮
信号、跨轮旧信号与不同 signal age，得到的 predicted-vs-actual correlation 只有 0.21--0.38，
不足以判断路由信息本身是否有效。

本节点遵守以下约束：

- Qwen/DeepSeek 使用同一实现和同一在线先验；
- 不按模型、cache ratio、GPU 或 workload 设置阈值；
- 不增加 GPU route copy 或同步 readback，只复用 prefetch 已异步复制到 host 的 metadata；
- K 动作空间保持逐整数连续，现有 MPC action 不变；
- 新成本预测先做 prequential shadow，只有双模型准确性和后续 action TPOT 都通过才可启用。

## 2. 实现

### 2.1 从 weighted mass 扩展到 execution-aligned route 特征

`runtime_cached_route_features()` 在原有 weighted cached mass 外，从同一个
`LayerRuntimeMetaCPU` 聚合：

```text
weighted_cpu_ratio = 1 - cached_score_sum / total_score_sum
route_cpu_ratio    = 1 - cached_activation_count / total_activation_count
unique_miss_ratio  = 1 - cached_unique_experts / total_unique_experts
unique_miss_count  = total_unique_experts - cached_unique_experts
```

weighted mass 继续服务 acceptance route guard；activation count 与真实 verify CPU route ratio
定义更接近，unique expert 则为后续 transfer-work 建模保留。生产路径优先使用已有 host resident
mask 做向量化 lookup，兼容测试/替代 cache 的 scalar fallback。

每个观测同时记录 metadata 的 `signal_step` 与当前 draft `observation_step`。analyzer 只把
`signal_step` 属于当前 speculative round 的样本与本轮 verify outcome 配对；旧的 carried
统计继续保留，便于量化错配影响。

### 2.2 稀疏采集，而不是每步后台聚合

曾尝试在每个 draft step 都聚合 route 特征。它把 Qwen 的同轮对齐覆盖率提高到 62.7%、
DeepSeek 提高到 43.0%，且 signal age 基本为一步；但 DeepSeek E108 的 worker observe 时间相对
E102 增加约 27 ms/request，动态 TPOT 相对当轮 fixed K4 回退 5.259%，未通过 5% 合同。

最终继续复用 acceptance 原有的每四个 boundary 一次采样：一次 metadata 聚合同时产生 weighted、
route-count 和 unique-expert 特征，不扩大采样频率。该选择没有额外 GPU 工作，也避免 CPU worker
与 verify CPU experts 竞争。对齐覆盖虽然只有约 30%--38%，但恰好集中在存在较长 draft horizon
的轮次，足以用于因果 shadow 校准。

### 2.3 请求内在线 route-conditioned cost shadow

对每个有同轮 route 信号的 verify，先保存旧 bucket-history 预测 `base`，再使用真实 cost 更新
request-local Welford statistics。预测严格发生在当前 outcome 更新之前：

```text
residual = actual_verify_ms - base_verify_ms
slope = max(0, covariance(route_ratio, residual) / variance(route_ratio))
slope *= n / (n + online_prior_weight)
intercept = mean(residual) * n / (n + online_prior_weight)
shadow = base + intercept + slope * (route_ratio - mean(route_ratio))
```

总 correction 由已观测 residual standard deviation 做数据驱动限幅。`max(0, slope)` 只编码物理
单调性：预测的 CPU route 比例更高时，不应因线性噪声预测更低的 verify work。先验权重复用
acceptance 的 `online_prior_weight=8`，没有新增部署专属常量；请求切换时与其他 online state 一起
重置。

当前 `shadow` 只写 trace/profile 和准确性报告，不参与 target bucket 排名或 stop decision。

## 3. 组件准确性

结果根目录：

```text
results/model_free_dynamic_k_optimization_20260907/
```

| 指标 | Qwen 0.30 E110 | DeepSeek 0.65625 E111 |
|---|---:|---:|
| aligned verify rounds | 119 / 316（37.66%） | 111 / 375（29.60%） |
| route-count → actual CPU ratio Pearson | 0.86157 | 0.67890 |
| bucket-centered route-count → actual ratio | 0.83552 | 0.69235 |
| bucket-centered route-count → verify cost | 0.76052 | 0.61373 |
| route-count CPU-ratio MAE | 0.05499 | 0.05159 |
| base verify-cost MAE / RMSE | 10.9851 / 16.1102 ms | 6.8634 / 8.7684 ms |
| route-conditioned MAE / RMSE | **9.6099 / 14.6589 ms** | **5.9388 / 7.6073 ms** |
| MAE 改善 | **12.52%** | **13.47%** |
| RMSE 改善 | **9.01%** | **13.24%** |

旧 carried proxy 在此前连续 MPC 报告中只有 0.21--0.37 的 bucket-centered cost correlation；
显式 step 对齐后两个模型均超过 0.61。结论是 route 信号有效，主要问题是旧评估的 temporal
join 错误，以及主动使用前仍需解决的稀疏在线可用性，而不是需要离线训练一个模型。

acceptance 仍保持保守方向：E110 的 bias/Brier/ECE 为
`-0.03483 / 0.07545 / 0.04544`，E111 为
`-0.05246 / 0.10901 / 0.08230`。

## 4. 性能与运行漂移审计

| 实验 | dynamic / fixed TPOT | delta | 结论 |
|---|---:|---:|---|
| Qwen E110 / E92 fixed K6 | 29.16158 / 28.28982 | +3.082% | 通过 5% |
| DeepSeek E109 / E108 fixed K4 | 23.02626 / 22.28291 | +3.336% | 稀疏版本通过 |
| DeepSeek E111 / 较早 E108 fixed K4 | 24.14817 / 22.28291 | +8.371% | 跨时间比较失败 |
| DeepSeek E111 / 紧邻 E112 fixed K4 | 24.14817 / 24.07086 | **+0.321%** | 同运行时段通过 |

E108 先测 fixed 后测 dynamic，E111 后紧接 E112 fixed。相同 GPU1、CPU NUMA set、cache、数据集
和输出长度下，fixed K4 自身从 22.283 漂到 24.071 ms（+8.02%）。因此文档同时保留旧基线失败
和紧邻基线通过，不把服务器漂移错误归因于 shadow 算法，也不删除负面结果。后续自动化 runner
应支持交错/paired repeats，而不是依赖一次固定顺序。

保留的路径：

- `e106_qwen_capacity030_fresh_route_proxy/`：首次显式对齐；
- `e107_qwen_capacity030_continuous_route_shadow/`：每步聚合的 Qwen 消融；
- `deepseek_e108_gpu1_capacity066_continuous_route_shadow/`：每步聚合失败与当轮 fixed；
- `deepseek_e109_gpu1_capacity066_sparse_route_cost_shadow/`：稀疏 slope-only shadow；
- `e110_qwen_capacity030_sparse_route_cost_shadow/`：最终 intercept+slope shadow；
- `deepseek_e111_gpu1_capacity066_sparse_route_cost_intercept_shadow/`：最终 DeepSeek shadow；
- `deepseek_e112_gpu1_capacity066_fixed_k4_recheck/`：紧邻 fixed 漂移复测。

## 5. 复现

Qwen：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen --cases model_free \
  --qwen-dataset-samples 8 --cache-ratio 0.30 \
  --warmup-verify-buckets \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e92_qwen_capacity030_verify_bucket_warmup_forward/fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260907/e110_qwen_capacity030_sparse_route_cost_shadow
```

DeepSeek：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen --cases model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --cache-ratio 0.65625 --warmup-verify-buckets \
  --gpu 1 --cpus 0-63,128-191 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260907/deepseek_e108_gpu1_capacity066_continuous_route_shadow/fixed_k4/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260907/deepseek_e111_gpu1_capacity066_sparse_route_cost_intercept_shadow
```

单独重算报告：

```bash
python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260907/e110_qwen_capacity030_sparse_route_cost_shadow/model_free \
  --output /tmp/qwen_route_cost_analysis.json
```

## 6. 验证与决策

扩展定向 suite：

```text
232 passed, 4 subtests passed
```

另有 `compileall` 与 `git diff --check` 通过。新增测试覆盖 weighted/count/unique 三种 host route
特征、signal/observation step trace、当前 speculative round 对齐、prequential Welford regression、
负 slope 单调保护、route-conditioned base/shadow 对比和旧 profile 兼容。

接受稀疏 route-count telemetry、严格 temporal alignment 和 request-local route-conditioned cost
shadow。拒绝每个 draft step 的持续 route 聚合；保持逐整数 continuous MPC 和现有 action 不变。
`auto` 继续 fixed K6/K4。下一节点可以让 route shadow 以 opt-in 方式进入 cost action，但必须先
增加交错 fixed/dynamic repeats，并证明 Qwen/DeepSeek、多 cache ratio 均不超过 5% fallback。
