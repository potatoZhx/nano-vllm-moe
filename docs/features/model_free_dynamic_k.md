# Training-Free Dynamic-K

状态：Qwen3-30B-A3B 与 DeepSeek-V2-Lite 的 `auto` 已统一为 paired-safe joint
`online/logits/route` 连续整数 K 算法；acceptance 和 verify cost 均显式使用 draft
route/reroute 信号，并在 request-local paired one-SE 准确性不足时分别回退 online/history。
两模型均不加载 predictor 或 verify-cost checkpoint，均可选择 K1..9。

分支：`research/model-free-dynamic-k`（基于 `integration/unified-mainline`）

更新日期：2026-09-10

## 1. 结论

dynamic K 不需要离线收集数据或训练 acceptance predictor。本分支用三个因果、在线且
training-free 的信号估计继续 draft 的收益：

1. 按 draft depth 维护 verify accepted-prefix 的 censored posterior；
2. 从 sampler 实际 distribution 得到 logit entropy，并只相对同 depth 历史异常做降权；
3. 复用 predictive prefetch 已有的异步 route metadata，计算选中 route 的 GPU cache resident
   weight，作为 cache/reroute-risk guard。

online posterior 与 logits/entropy guard 先作为两个 acceptance expert，由当前请求已完成 verify
的严格前序 Brier loss 自动选择；route guard 再构成第三个更保守的 MAE expert。路由还独立参与
accuracy-gated verify cost；该成本特征进一步乘实际候选 verify token 数，使同一 CPU route
ratio 能表达不同 K 的 CPU 工作量，因而 richer signal 被保留但不再无条件重复惩罚。

两模型的 predictor、先验、entropy/route 公式、全局 MPC、在线成本风险和每四个边界采样一次
的规则完全一致；现在两者也都可选每个 K=1..9，对应 verify graph bucket 2..10。两边的固定
latency hysteresis 都为零，也都不加载 acceptance 或 verify-cost checkpoint。

最新 Brier online/logits gate 单向矩阵在实际 10%/20%/30% cache 下，Qwen 相对对应
forward fixed oracle 为 `-0.695%/-5.611%/+2.489%`，DeepSeek 为
`+1.730%/-1.611%/+1.869%`；6/6 通过 5% fallback。DeepSeek oracle 在 30% 从 K1 变为 K2，
证明评估没有假定各容量都以 K1 最优。按要求不跑反序，因此属于 single-forward 证据。

最新 acceptance route-gate 回归覆盖两模型约 10%/20%/30% cache，未按 cell 修改参数；六个
paired aggregate 都满足相对同设置 fixed oracle 的 5% fallback，所有输出有效。

| 模型 / 实际 expert cache | workload | continuous dynamic TPOT | 每轮 fixed oracle | paired 几何 delta |
|---|---|---:|---|---:|
| Qwen / 0.1015625 | MMLU-Pro 8×128 ×2 | **47.548656** | K1, K1 | **-1.082%** |
| Qwen / 0.203125 | MMLU-Pro 8×128 ×2 | **37.692173** | K2, K2 | **-0.083%** |
| Qwen / 0.296875 | MMLU-Pro 8×128 ×2 | **29.910539** | K3, K7 | **+2.776%** |
| DeepSeek / 0.09375 | MMLU-Pro 16×64 ×2 | **51.606455** | K1, K1 | **+4.943%** |
| DeepSeek / 0.203125 | MMLU-Pro 16×64 ×2 | **41.297236** | K1, K1 | **+0.955%** |
| DeepSeek / 0.296875 | MMLU-Pro 16×64 ×2 | **37.430718** | K1, K1 | **+4.612%** |

连续 controller 在所有同设置对照的 paired aggregate 中均处于允许的 5% fallback 内，并实际选择
完整范围内的中间 K，不是只在两个端点切换。12 个单轮 pair 中 9 个不超过 5%；Qwen 20%、
DeepSeek 10%/30% 各有一个单轮超过 5%，所以结论仅针对约定的 paired aggregate。仍只有一台
服务器和一种 GPU class，不足以替换生产默认，因此两个 profile 继续 opt-in，`auto` 不变。

在上述结果完全冻结后，未调参的 disjoint workload 节点又把 Qwen 请求换为 offset 16--23、
DeepSeek 换为 offset 32--47，并重新扫描完整整数 oracle。Qwen 两轮相对 oracle 为
`+4.034%/+3.552%`（几何 `+3.793%`），DeepSeek 为 `+1.634%/-1.102%`（几何
`+0.256%`）；四个单轮 pair 全部通过。当时两模型的实际 action 分别覆盖 K1..9/K1..6；
DeepSeek profile 现已进一步扩展为 K1..9，继续排除收益来自手工 length 候选框定。

完整命令、逐轮消融、清理和结果路径见
[`../optimize_ops/model_free_dynamic_k_optimization_20260906.md`](../optimize_ops/model_free_dynamic_k_optimization_20260906.md)。
各有效提交节点的独立记录为：

- [`../optimize_ops/model_free_dynamic_k_qwen_20260906.md`](../optimize_ops/model_free_dynamic_k_qwen_20260906.md)
- [`../optimize_ops/model_free_dynamic_k_deepseek_20260906.md`](../optimize_ops/model_free_dynamic_k_deepseek_20260906.md)
- [`../optimize_ops/model_free_dynamic_k_unified_guarded_20260907.md`](../optimize_ops/model_free_dynamic_k_unified_guarded_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_adaptive_risk_20260907.md`](../optimize_ops/model_free_dynamic_k_adaptive_risk_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_capacity_generalization_20260907.md`](../optimize_ops/model_free_dynamic_k_capacity_generalization_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_device_generalization_20260907.md`](../optimize_ops/model_free_dynamic_k_device_generalization_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_request_isolation_20260907.md`](../optimize_ops/model_free_dynamic_k_request_isolation_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_continuous_mpc_20260907.md`](../optimize_ops/model_free_dynamic_k_continuous_mpc_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_route_cost_shadow_20260907.md`](../optimize_ops/model_free_dynamic_k_route_cost_shadow_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_paired_cost_risk_20260907.md`](../optimize_ops/model_free_dynamic_k_paired_cost_risk_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_route_cost_active_20260907.md`](../optimize_ops/model_free_dynamic_k_route_cost_active_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_low_capacity_active_20260907.md`](../optimize_ops/model_free_dynamic_k_low_capacity_active_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_acceptance_route_gate_20260907.md`](../optimize_ops/model_free_dynamic_k_acceptance_route_gate_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_capacity_matrix_20260907.md`](../optimize_ops/model_free_dynamic_k_capacity_matrix_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_workload_generalization_20260907.md`](../optimize_ops/model_free_dynamic_k_workload_generalization_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_workload_axis_runner_20260907.md`](../optimize_ops/model_free_dynamic_k_workload_axis_runner_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_output_memory_reserve_20260907.md`](../optimize_ops/model_free_dynamic_k_output_memory_reserve_20260907.md)
- [`../optimize_ops/model_free_dynamic_k_output_generalization_validation_20260908.md`](../optimize_ops/model_free_dynamic_k_output_generalization_validation_20260908.md)
- [`../optimize_ops/model_free_dynamic_k_deepseek_k9_matrix_20260908.md`](../optimize_ops/model_free_dynamic_k_deepseek_k9_matrix_20260908.md)
- [`../optimize_ops/model_free_dynamic_k_logits_accuracy_gate_20260908.md`](../optimize_ops/model_free_dynamic_k_logits_accuracy_gate_20260908.md)
- [`../optimize_ops/model_free_dynamic_k_brier_gate_20260908.md`](../optimize_ops/model_free_dynamic_k_brier_gate_20260908.md)
- [`../optimize_ops/model_free_dynamic_k_brier_disjoint_validation_20260908.md`](../optimize_ops/model_free_dynamic_k_brier_disjoint_validation_20260908.md)
- [`../optimize_ops/model_free_dynamic_k_fallback_staging_20260908.md`](../optimize_ops/model_free_dynamic_k_fallback_staging_20260908.md)
- [`../optimize_ops/model_free_dynamic_k_route_work_cost_20260908.md`](../optimize_ops/model_free_dynamic_k_route_work_cost_20260908.md)

## 2. 为什么替换 trained predictor

原 Qwen MLP 约 72k 参数，输入包含 48 层路由特征、top-32 logit 统计、hidden state 和历史
状态。主要成本不是参数量，而是每种模型、cache/reroute policy 和 workload 都要重新收集
数据、训练、选 checkpoint 与域外校准；Qwen artifact 也不能直接用于 26 个 MoE 层且路由
分布不同的 DeepSeek。

仓库内已有 MTBench test 还暴露了危险方向：true alpha < 0.5 时，true/predicted mean 为
`0.1838 / 0.4074`，bias `+0.2236`；threshold=0.85 的 false-safe rate 为 `25.66%`。这会在
真实接受率低时继续过长 K。证据在
`artifacts/acceptance_predictor/run_20260614_133025/analysis/analysis_summary.md` 与
`final_test_report.json`。

本实现把安全目标改为：预测尽量不偏乐观，并直接用 chosen K、无效 draft work、输出验证和
TPOT 评估，而不是单独优化离线 MAE。

### 2.1 与 AdaServe / AdaEDL 的关系

[AdaServe](https://arxiv.org/abs/2501.12162) 将 dynamic speculation 作为硬件感知的在线
serving policy，支持“不必为每个部署训练 acceptance regressor”这一方向。本仓库是 batch-1
为主的线性 self-speculative MoE，不是 multi-SLO tree selection，因此没有照搬它的优化问题，
而是用实测 draft/verify cost 在现有 CUDA Graph bucket 间选择。

[AdaEDL](https://arxiv.org/abs/2410.18351) 直接用 draft-logit entropy 构造
training/parameter-free early-stop signal。本实现还拥有它没有同时使用的 accepted prefix、首次
拒绝、MoE route metadata、cache resident state 和实际 latency；因此 entropy 只作为 online
posterior 的异常 guard，并与 route-cache guard 一起进入同一决策。

[SVIP](https://arxiv.org/abs/2411.18462) 进一步从 draft distribution entropy 推导
`1 - sqrt(c * H(q))` 的 acceptance lower bound，并逐 token 用 entropy 决定 draft
长度。`svip_entropy` source 使用这个绝对 lower bound 替代 accepted-prefix posterior，
同时保留本系统的因果 route/reroute guard、TPOT 成本选择与 cache-update 控制器。它不把
verify 的 accepted-prefix outcome 写回下一轮 acceptance 估计。

Qwen 的同模型 self-speculative 路径还支持 `reroute_kl` 与 `reroute_entropy`：前者用
draft 原始 route 与实际 reroute 的 raw TV 直接估计 route-induced KL，后者用 raw TV
动态替代 SVIP 的常数 `c` 并保留 entropy 敏感度。设计、实现过程和短实验记录见
[`../optimize_ops/svip_dynamic_reroute_kl_20260914.md`](../optimize_ops/svip_dynamic_reroute_kl_20260914.md)。

## 3. 统一 `online_guarded` predictor

### 3.1 Depth-conditioned online posterior

每个 draft depth `d` 和请求全局分别维护 posterior；局部样本稀疏时向当前请求的 pooled
接受率收缩：

```text
alpha_global = global_success / global_trials
alpha_online[d] = (w0 * alpha_global + local_success[d]) /
                  (w0 + local_observations[d])
alpha_lower[d] = clamp(alpha_online[d] - 1.64485 * standard_error[d], 0, 1)
```

共同配置为 `alpha0=0.9, w0=8`。一轮 draft K 个 token、接受前缀为 `m` 时：

- depth `1..m` 各记录 success；
- 若 `m<K`，只在 depth `m+1` 记录 failure；
- 首次拒绝后的 token 不可观测，作为 censored data 忽略。

所以在浅层边界预测更长 K 时，未来 depth 不再永久使用乐观 0.9，而是先使用本请求 pooled
posterior；积累局部观测后再转向该 depth 自身证据。实际 action 只减去可观测
`prediction-outcome` 的正 bias，并用同一个 `w0` 向零收缩，避免单次拒绝支配整条请求。单侧
95% lower bound 仍记录为诊断字段。状态只存在于当前 engine，请求结束时恢复固定先验，不保存
训练 artifact。

### 3.2 Relative logit-entropy guard

sampler 的实际 token distribution 为 `q`：

```text
H(q) = -sum_v q(v) log q(v)
B(q) = clamp(1 - sqrt(gamma * H(q)), 0, 1)
relative = clamp(B(q) / causal_mean_same_depth(B), 0, 1)
G_entropy = 0.5 * (1 + relative)
```

共同 `gamma=0.2`。standard sampling 的 `q` 精确包含 temperature、top-k 与 top-p；greedy row
用 temperature=1 的 raw distribution，避免 one-hot 熵恒为零。token 永远由原始 compiled
sampling RNG 路径产生；需要信号时再运行无 RNG 的 entropy kernel，避免另一个 compiled
sampling program 改变 Philox offset。信号只在每四个边界采样，且在已有 token D2H sync 前
消费。

Qwen/DeepSeek 的绝对 entropy 尺度不同，直接把 `B` 当 alpha 会分别产生过度保守与乐观问题。
`online_guarded` 只比较因果同-depth reference，并把 ratio 向 neutral 1.0 收缩一半，所以它是
异常保护而不是新的绝对 acceptance regressor。

### 3.3 Runtime route-cache guard

`acceptance_model_free_route_source=runtime_cache` 复用 predictive prefetch 本来就会异步复制的
draft metadata：

```text
C_route = cached selected-route weight / total selected-route weight
G_route = clamp(C_route / route_floor, 0, 1)
```

共同 `route_floor=0.5`。计算按 expert id 和 routing weight 聚合，同一个 step 的多个 graph
segment 累加。metadata 完成后更新状态，后续采样边界才读取，因而没有同步 D2H 或未来信息。
它表达的是当前选中 route 的 cache/reroute 风险，不等同于原始 route 与 reroute 后 route 的
全量 overlap。

旧 `route_source=overlap` 仍用于需要 original/executed 全量对比的分析；统一性能 profile 不再
为 predictor 单独复制每层 route。`route_discount=false` 时 runtime cache-mass 扫描也关闭。

### 3.4 组合与稀疏采样

每个新信号点形成三个名义预测：

```text
alpha_logits[d] = alpha_online[d] * G_entropy
alpha_base[d] = prequential_lower_Brier(alpha_online, alpha_logits)
alpha_route[d] = alpha_base[d] * G_route
alpha_hat[d] = prequential_lower_MAE(alpha_base, alpha_route)
```

冷启动先保留 logits 与 route richer-signal expert；之后两个 gate 都只比较当前请求已 verify、
且真正采样了 logits/route 的可观测 prefix。online/logits 用适合概率预测的 Brier loss，route
guard 保留 absolute loss。选择先于当前 outcome，首次拒绝后的 suffix 不参与，状态在新请求
重置。两个 follow-the-lower-loss 规则都没有模型、GPU、cache ratio 阈值；expert 累计误差
重新追平时可以恢复启用。

只有需要刷新信号的决策边界会取 logits/route signal；每四次决策边界采一次，其他三次使用
新的 online posterior 乘最近 guard。这样保留 richer signal，同时把 DeepSeek 上每轮取信号
造成的 TPOT 回退消除。

profile trace 会输出：

- `predicted_alpha`、`model_free_online_alpha`；
- `model_free_acceptance_online_alpha`、`model_free_acceptance_logits_alpha`、logits gate；
- `model_free_acceptance_base_alpha`、`model_free_acceptance_route_alpha`、route gate/signal；
- `model_free_entropy_lower_bound`、`model_free_entropy_factor`；
- `model_free_route_overlap`、`model_free_route_factor`；
- depth posterior/reference、采样边界数与最新 guard。

`scripts/analyze_model_free_dynamic_k.py` 聚合可观测 acceptance bias/MAE/Brier/ECE/by-depth、
draft/verify cost bias/MAE/RMSE/MAPE/by-bucket、route CPU execution ratio 误差/相关性、chosen-K
与 MPC target histogram。它不会把首次拒绝后的 prediction 错配为 outcome，也不会把上一轮的
异步 route signal 错配给当前 verify。runtime metadata 还同时产生 activation-count CPU ratio
和 unique-expert miss；Qwen/DeepSeek 的 step-aligned route-count 对实际 CPU ratio correlation
分别为 0.862/0.679，对 verify cost 的 bucket-centered correlation 为 0.761/0.614。

请求内的 monotone Welford regression 用相同 `online_prior_weight` 校准 base verify-cost residual，
作为严格 prequential prediction；初始 shadow 把两模型对齐样本的 MAE 分别降低 12.5%/13.5%。
持续每-step route 聚合因 DeepSeek 后台 CPU 竞争被拒绝，最终仍用每四个 boundary 的原稀疏
采样。

两个 model-free profile 现默认 `draft_tpot_model_free_route_cost_mode=active`，并把
`draft_tpot_model_free_route_cost_feature` 设为 `token_work`。base 与 route
prediction 对已经完成的 verify 累计 pre-update absolute error；只有 route cumulative MAE 不高于
base 且当前 signal step 已对齐时，route correction 才加入当前/候选 K 的 verify cost。否则自动
回退到 base history cost。这个 follow-the-lower-loss gate 没有新增阈值，显式设为 `shadow` 可做
旧行为消融；显式把 feature 设回 `ratio` 可复现 length-independent correction。`token_work`
使用 `aligned_cpu_ratio * (K + 1) * batch_size`，回归系数仍完全由当前请求在线学习。跨 Brier
profiles 的严格因果重放把 active MAE 在 Qwen/DeepSeek 分别降低 3.75%/1.10%；最新正序运行中
route MAE 相对 base 分别改善 8.59%/8.96%。

## 4. 连续整数 K 的全局 Graph-bucket MPC

`model_free_boundary` 在每个精确 verify CUDA Graph bucket 都可以停止，同时比较所有更长的
可行 bucket：

| profile | K range | graph bucket steps | continue improve | stop margin |
|---|---:|---|---:|---:|
| Qwen `auto` / `model_free_dynamic_k` | 1..9 | 2..10 | 0.0 | 0.0 |
| DeepSeek `auto` / `deepseek_model_free_dynamic_k` | 1..9 | 2..10 | 0.0 | 0.0 |

控制器先用 nominal acceptance/cost 选择全局最小 expected-TPOT target，再对该 action 加因果
风险，并在每个整数边界重新规划。这样既能跨越相邻 bucket 的局部 TPOT 峰值，也不会被强制
draft 到预先指定的两个 length。

warmup/request bucket 的正向 signed-bias risk 还会乘
`n_eff / (n_eff + online_prior_weight)`。这避免只有一两条 residual 时，一次系统噪声把整条请求
压到 K1；随着在线证据增加，风险置信度自动恢复。它复用 acceptance 的先验权重，对 Qwen 与
DeepSeek 完全一致。

普通 prefill 不执行 speculative verify，不能热 verify graph。benchmark 的 opt-in
`--warmup-verify-buckets` 在计时前为每个 bucket 运行三次真实短 speculative request；第一次
热 shape，后两次构成 system-local cost prior。每次只记录目标 full verify shape，tail 不参与。
system prior 跨请求保留，请求内同 bucket observation 按样本数与它融合。

成本 absolute error、underprediction error 和 signed residual 都保留用于准确性分析。action 只
对持续低估收费：

```text
cost_risk = max(0, EMA(actual - previous_prediction))
            / sqrt(effective_EWMA_samples)
alpha_action = alpha_nominal - max(0, sum(prediction - outcome)
                                     / (observable_count + prior_weight))
T_action = (draft_mean + draft_cost_risk + verify_mean[target]
            + verify_cost_risk) / expected_tokens(alpha_action)
continue iff T_action <= T_now
```

高估成本时 nominal action 已经保守，随机正负 jitter 也不应稳定产生正罚项；服务器负载持续
升高时 signed residual 会转正并恢复保护。未观测 bucket 回退到 system/aggregate verify mean，
第一次没有任何可用观测时仍先停一轮。这使成本面从当前机器和 workload 的真实执行得到，而
不是通过模型专属 latency 阈值固化。

controller 的所有在线状态都以当前请求为作用域：sequence identity 改变时同时重置接受率
posterior、entropy/route reference、draft/verify cost mean 与 error/bias EMA。读取
`get_profile(reset=True)` 只清 telemetry 和 trace，不再重置 controller。由此 profile 采集频率、
warmup 和前一个 prompt 不会改变当前请求的 K；Qwen 与 DeepSeek 也不再因 benchmark 是否逐请求
reset profile 而拥有不同算法语义。

配置验证要求：

- speculative mode、batch size 1、`draft_stop_policy=tpot`；
- `draft_tpot_cost_model=history`；
- trained verify-cost model 与 alpha calibration 关闭；
- 每个允许选择的 K 都命中 `K+1` verify graph bucket；
- 需要 full original/executed route 的 transfer-aware/verify-cost profile 必须显式用
  `route_source=overlap`，不能把 runtime cache mass 误当 full overlap。

这些约束在 Config/TOML、benchmark CLI 和 engine validation 层均有覆盖。

## 5. 保留的 opt-in 消融 source

| source | 含义 | 用途 |
|---|---|---|
| `analytic` | 当前 token 的绝对 entropy lower bound，可选 full route overlap | Qwen 首个有效节点与对照 |
| `svip_entropy` | SVIP 绝对 entropy lower bound × 因果 route/reroute guard，不使用 accepted-prefix history | Qwen entropy 替换实验 |
| `online_history` | 只使用 censored depth posterior，不取 logits/route | 最低 predictor overhead 对照 |
| `hybrid` | 浅层用 online posterior，只在边界 forecast window 取 analytic signal | 中间消融 |
| `online_guarded` | online posterior × relative entropy × route guard，支持稀疏采样 | 两模型最终统一 profile |

前三者保持 opt-in 兼容，不进入生产 `auto`，也不覆盖最终统一 preset。

## 6. 使用方式

Python API：

```python
from nanovllm import LLM

qwen = LLM("/data1/models/Qwen3-30B-A3B", config="auto")
deepseek = LLM("/data1/models/DeepSeek-V2-Lite", config="auto")
```

benchmark preset：

```bash
python scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto --optimized-config k9_model_free_boundary ...

python scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto \
  --optimized-config deepseek_v2_lite_model_free_k9 ...
```

screen/gate driver：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate \
  --output-root results/model_free_qwen_gate

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --output-root results/model_free_deepseek_gate

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases fixed_k4,model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --deepseek-dataset-offset 0 --warmup-verify-buckets \
  --output-root results/model_free_deepseek_mmlu16_gate
```

DeepSeek driver 刻意不包外层 `taskset`，让 CPUInfer 保留自身 NUMA affinity。driver 写入
`command.txt`、`commands.json`、原子 `runner.status.json`、case log、summary 与
comparison；`--detach` 支持断连运行，并在启动前检查 baseline summary 等外部输入。
`--cache-ratio` 可为 paired cases 覆盖相同 expert-cache 容量；comparison 会把实际 ratio 纳入
baseline/历史 gate 可比性。DeepSeek ratio 0.50 的两轮顺序平衡结果为 dynamic/fixed
27.654648/28.673747 ms（`-3.554%`）。

runner 还会在每个 output root 写入 `environment.json`，记录 GPU UUID/型号/PCI/显存/驱动、
主机 CPU/NUMA 合约和 Git revision；comparison/status 只保存该 manifest 的稳定路径。硬件查询
失败会记录诊断而不会阻断 benchmark。

`--paired-repeats N` 会在奇数 repeat 反转 case 顺序。runner 先算每个 repeat 内的
dynamic/fixed ratio，再以 ratios 的几何平均执行 5% gate，并同时保留最坏 delta 与逐轮 pass
count；因此无需人工挑选相邻 baseline。

完整容量/oracle 自动评估：

```bash
python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.10,0.20,0.30 \
  --paired-repeats 1 --warmup-verify-buckets \
  --output-root results/model_free_dynamic_k_capacity_matrix
```

该入口对每个 cell 扫描两模型 K1..9 的全部整数 fixed K，自动选择每轮 oracle、聚合组件准确性，
并以一个 5% matrix gate 退出；它评估同一算法，不按 cell 搜 controller 参数。默认
`--paired-repeats 1` 只跑正向；显式增加 repeat 仍可用于执行顺序/方差审计。
可用 `--qwen-output-tokens` / `--deepseek-output-tokens` 给每个模型的全部 paired case 设置同一
输出长度；`--deepseek-workload per_layer_slots` 可复现历史单请求负载。DeepSeek 的
context/batched-token budget 会自动扩展。整张矩阵的确定性端口范围也会在任何 cell 启动前验证。

## 7. 实现与测试范围

主要路径：

- `nanovllm/layers/sampler.py`：原始 sampling RNG 路径与无 RNG entropy 观测；
- `nanovllm/engine/speculative/spec_engine.py`：分层 censored posterior/lower bound、relative
  entropy、稀疏边界采样、guard、accuracy-gated route cost、连续全局 bucket MPC 和 optimism
  correction；
- `nanovllm/engine/speculative/tpot_tracker.py`：system/request draft/verify mean 与
  forecast-error/signed-bias EWMA；
- `benchmarks/eval_tpot/runtime.py`：真实 verify graph bucket warmup；
- `nanovllm/engine/model_runner.py`：按 source 控制 estimator/metadata 接线，并从实际 expert
  shape/dtype 构造单-expert fallback staging；staging guard 与 graph/runtime reserve 分别向上
  取整为 KV blocks，避免长输出或整数余数挤占 fallback workspace；
- `nanovllm/engine/prefetch_wiring.py`：异步 runtime route weighted/count/unique 聚合；
- `nanovllm/engine/execution/cudagraph/draft.py`：segment metadata 的边界采样标记；
- `configs/models/qwen3-30b-a3b.toml` 与 `deepseek-v2-lite.toml`：统一的生产
  `auto` 默认；`configs/experiments/model_free_dynamic_k.toml` 与
  `deepseek_model_free_dynamic_k.toml` 保留为显式复现 alias；
- `scripts/run_model_free_dynamic_k_optimization.py` 与
  `scripts/analyze_model_free_dynamic_k.py`：实验和诊断入口；
- `scripts/analyze_model_free_route_cost_features.py`：请求隔离、严格 prequential 的 route feature
  反事实重放；
- `scripts/run_model_free_dynamic_k_capacity_matrix.py`：跨模型/容量的完整连续 fixed-oracle 自动矩阵。
- `scripts/calibrate_model_free_dynamic_k.py`：从短 pilot 的可观测 acceptance prefix 自动生成
  model/cache-specific empirical-Bayes controller JSON/TOML，不训练 predictor。
- `scripts/calibrate_model_free_dynamic_k_matrix.py`：按 model/实际 rounded cache slots 自动生成
  capacity artifact tree，供 matrix runner 无手调地逐 cell 注入。

测试覆盖 sampler distribution/RNG stream、route id/weight 向量化聚合、分层 censored
posterior/lower bound、可观测 optimism、cost error/signed bias/cold start、接受率三 expert gate、四边界
采样复用、连续 graph bucket、真实 warmup、全局跨峰 MPC、route step 对齐、online cost shadow、
driver fixed oracle/5% gate 与组件 analyzer。准确命令与最终计数见 continuous-MPC、
route-cost-shadow、paired-cost-risk、active-route-cost 节点文档和总进度文档。

## 8. 当前边界与下一步

2026-09-10 新增的 opt-in `model_free_joint` 将 acceptance 改为分 depth sleeping-expert Brier
Hedge，将 verify cost 改为分 bucket 的 route count、route weight、unique miss、actual effective
reroute gap ensemble；两边都显式使用 draft route/reroute 信号。cost expert 用 bounded relative
loss，并以 paired mean + one-standard-error action gate 在证据不足时回退 history。约 20% cache
的 forward-only 同设置结果为 Qwen `36.205879 ms`（相对当前默认 +0.786%）、DeepSeek
`39.858481 ms`（-3.373%），两项通过 5%。完整设计和准确率见
[`../optimize_ops/model_free_dynamic_k_joint_route_controller_20260910.md`](../optimize_ops/model_free_dynamic_k_joint_route_controller_20260910.md)。

容量矩阵默认运行 joint controller，并自动在 0.10/0.20/0.30 之外加入 Qwen 0.3125、DeepSeek
0.65625 两个 production 最大 ratio。自动校准后的 disjoint gate 已完成 8/8：Qwen 为
`+3.153%/-0.068%/-4.177%/+2.560%`，DeepSeek 为
`+2.107%/+3.371%/+4.372%/+0.254%`，八 cell 等权几何 fallback 1.414%，最差 4.372%。
joint-safe 已替换 `auto`；默认最大 ratio 使用 pilot 自动生成的 Qwen/DeepSeek alpha
0.899154/0.928665、weight 32、interval 3。低容量或其他部署可运行 matrix calibrator 生成同
schema artifact，不需要训练 predictor 或手调 TPOT。

- 数据仍只覆盖记录的一台服务器和 RTX 4090；Qwen/DeepSeek 已各自在第二张物理卡复验，
  DeepSeek 也已扩展为真实数据集多请求 paired gate，但跨 GPU 架构/服务器仍需实测。
- standard sampling 下不同 K 会改变随机数消费与 accepted path，输出只验证各自合法性，不把
  不同策略的 token digest 当语义等价证明。
- `runtime_cache` 是异步、稀疏采样的风险 guard；它刻意避免同步精确 route readback。显式
  temporal alignment 已证明 route-count 有效，但只有部分 decision 有同轮信号；active cost 在
  无信号或在线精度落后时自动回退 base history。
- 当前已按用户决定先晋级 `auto`；仍应在多台服务器/不同 GPU 架构继续扩大请求与 seed，
  并报告均值、分位数、chosen K、wasted draft work 与 positive-overprediction tail。硬件不匹配
  时配置系统会拒绝自动套用 RTX 4090 profile。

最新 Brier online/logits gate 在不调参的 Qwen/DeepSeek 10%--30% 单向容量 sweep 中 6/6 通过
5%：Qwen 为 `-0.695%/-5.611%/+2.489%`，DeepSeek 为
`+1.730%/-1.611%/+1.869%`。相对 MAE gate 有 5/6 cell 更快，六 cell 等权几何 delta 为
`-0.344%`。六个 cell 的最终 selected acceptance bias 都为负；logits 使用率在 Qwen 为
83.3%/67.4%/66.2%，在 DeepSeek 为 68.9%/83.0%/64.4%。详见
[`../optimize_ops/model_free_dynamic_k_brier_gate_20260908.md`](../optimize_ops/model_free_dynamic_k_brier_gate_20260908.md)。

冻结该策略后，未见 MMLU-Pro 请求切片的约 20% cache forward 验证也通过：Qwen 相对完整
K1..9 oracle K3 为 `+1.727%`，DeepSeek 相对完整 K1..9 oracle K1 为 `-0.793%`，两 cell
几何回退 `+0.459%`。route-conditioned verify-cost MAE 分别改善 14.80%/9.58%，且 selected
acceptance bias 均为负。详见
[`../optimize_ops/model_free_dynamic_k_brier_disjoint_validation_20260908.md`](../optimize_ops/model_free_dynamic_k_brier_disjoint_validation_20260908.md)。

最新双 route-expert gate 在约 10%/20%/30% cache 的 Qwen paired geomean 为
`-1.082%/-0.083%/+2.776%`，DeepSeek 为 `+4.943%/+0.955%/+4.612%`，六个 cell 均相对同
容量 fixed oracle 通过 5% aggregate 合同；六 cell 等权几何回退为 `+1.995%`。接受率 route
expert 不准时自动回到 online+logits base，但 step-aligned route 仍改善 verify-cost MAE。保留
统一 continuous-MPC training-free profile。未调参 disjoint slice 又得到 Qwen/DeepSeek
`+3.793%/+0.256%`，四个单轮 pair 全部通过，route-conditioned verify-cost MAE 改善
11.55%/9.31%。新 output=64 Qwen 完整 oracle 矩阵进一步取得 `-1.813%`，实际覆盖 K=1..9；
DeepSeek output=128 首轮因 legacy GPU fallback 的瞬时权重复制 OOM 而无效，现已按实际 expert
shape/dtype 自动从 KV budget 预留整 block。干净提交复跑后 DeepSeek/Qwen 的严格 paired
oracle delta 为 `-0.855%/+1.359%`，四个单轮 pair 全部通过；两 cell 几何回退仅 `+0.246%`，
route-conditioned verify-cost MAE 分别改善 16.87%/10.70%。算法和 `auto` 不变，详见
[`../optimize_ops/model_free_dynamic_k_output_generalization_validation_20260908.md`](../optimize_ops/model_free_dynamic_k_output_generalization_validation_20260908.md)。

在最终 Brier 策略不变的基础上，长输出 K1..9 又暴露了 legacy GPU fallback 的逐请求权重分配
碎片：DeepSeek 在第 8/16 个请求前只剩 9.75 MiB，而下一份 gate/up 权重需要 12 MiB。现在两个
模型都用同一套、按实际 expert shape/dtype 推导的单-expert 常驻 staging（普通与 CPUInfer
NUMA 分片权重均覆盖），并将其 guard 与运行 reserve 分别折算为整 KV block。最终
forward-only 同版本 control 中，Qwen 8×64 dynamic
`37.016611` 相对 fixed K3 `38.588999` 改善 4.075%；DeepSeek 16×128 dynamic `42.278477`
相对 fixed K1 `40.418031` 回退 4.603%，仍通过 5%；两 cell 几何 delta `+0.170%`。两边分别
完成 8/8 与 16/16，且实际 action 继续覆盖多个整数 K。详见
[`../optimize_ops/model_free_dynamic_k_fallback_staging_20260908.md`](../optimize_ops/model_free_dynamic_k_fallback_staging_20260908.md)。

route-cost 现在还按候选 verify shape 使用 `CPU route ratio * verify token count`，不增加离线参数。
跨 workload/capacity 旧 profile 的请求隔离重放把 active MAE 在 Qwen/DeepSeek 分别改善
3.75%/1.10%。最新 forward-only 同代码 control 中，Qwen 8×64 dynamic `36.375465 ms` 相对
K3 `37.599063 ms` 改善 3.254%；DeepSeek 16×128 dynamic `42.812991 ms` 相对 K1
`40.796420 ms` 回退 4.943%，两者都通过 5%，两 cell 几何 delta 为 `+0.761%`。详见
[`../optimize_ops/model_free_dynamic_k_route_work_cost_20260908.md`](../optimize_ops/model_free_dynamic_k_route_work_cost_20260908.md)。
该 route-work 版本现在作为显式 opt-in predecessor 保留。`auto` 已晋级 paired-safe joint
route/reroute 版本；完整容量证据与默认配置见
[`../optimize_ops/model_free_dynamic_k_joint_default_promotion_20260910.md`](../optimize_ops/model_free_dynamic_k_joint_default_promotion_20260910.md)。
