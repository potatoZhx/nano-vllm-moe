# Acceptance paired-safe cold start（2026-09-10）

## 1. 结论

本节点解决 joint training-free controller 在短请求上的 acceptance cold-start 退化。Qwen 与
DeepSeek 继续使用完全相同的 continuous K=1..9 算法；允许 empirical-Bayes 脚本按
model/cache pilot 自动给出 prior alpha/weight，但没有模型名、cache ratio、GPU、服务器或
workload 分支。

默认最大 expert-cache ratio 的 forward-only 同轮比较为：

| model / workload / ratio | fixed control | dynamic | delta | 5% gate |
|---|---:|---:|---:|---:|
| Qwen / disjoint MMLU-Pro 8x128 / 0.3125 | K4 27.009273 | 27.700802 | +2.560337% | pass |
| DeepSeek / `per_layer_slots` 1x64 / 0.65625 | K3 24.730626 | 23.213689 | -6.133842% | pass |

Qwen 请求为 offset 16--23，和用于自动校准的 offset 8--15 完全不重叠。DeepSeek 的单请求
负载方差很高：此前完整 K1..9 扫描中的 K3 为 22.099127 ms，本节点同轮 K3 为
24.730626 ms；因此验收只使用同一时段、同一代码和同一系统状态的 forward control，不把跨轮
差值伪装成算法变化。

## 2. 算法变化

### 2.1 严格对齐的 acceptance expert observation

旧 `depth_hedge` 分两次更新 mixer：online/logits 一次、route 单独一次。这可以计算各自
prequential Brier loss，但无法严格计算同一个 token depth 上 route/logits 相对 online 的配对
regret。

新 observation path 在 verify 完成后为每个可观测 token 构造：

```text
predictions(depth) = {online, optional logits, optional route}
loss(expert)       = (prediction - outcome)^2
paired_regret      = loss(expert) - loss(online)
```

只记录 accepted prefix 和首次 rejection；rejection 后的 suffix 仍为 censored。logits 与 route
各自遵守生成预测时保存的 signal mask，没有信号的 expert 在该 depth 睡眠。这样 acceptance
预测中的 route 输入和 verify cost 中的 route/reroute 输入都保持因果、可审计。

### 2.2 `depth_safe_hedge`

每个 depth 以及 request-local global 层分别用 Welford moments 维护 logits/route 相对 online 的
paired Brier regret。非 online expert 只有在已有至少两个配对结果，且

```text
mean_regret + standard_error <= 0
```

时才能进入原有 Hedge mixture。depth 证据不足时使用 global 配对证据；整个请求冷启动时只用
online posterior。该规则与 verify-cost action gate 使用同一种 one-standard-error 语义，不需要
毫秒阈值或 acceptance 阈值。旧 `depth_hedge` 和 `global_gate` 均保留为 opt-in 复现入口。

自动校准脚本现在推荐 `depth_safe_hedge`；它仍只从 observable accepted prefix 做
request-leave-one-out empirical Bayes，不拟合 predictor 权重。Qwen pilot 给出 alpha
0.899154/weight 32/interval 3，DeepSeek pilot 给出 alpha 0.928665/weight 32/interval 3。

## 3. 性能与组件准确性

公共条件为 RTX 4090、batch 1、temperature 0.8、固定 16 个 CPUInfer expert threads、完整
verify graph bucket 2..10 的真实 warmup、只跑 forward、输出 token id/text 校验开启。

| metric | Qwen 0.3125 | DeepSeek 0.65625 |
|---|---:|---:|
| valid outputs | 8/8 | 1/1 |
| selected acceptance bias | -0.021601 | +0.016230 |
| selected acceptance Brier | 0.076657 | 0.108961 |
| online expert Brier | 0.076251 | 0.113098 |
| logits expert Brier | 0.066959 | 0.117465 |
| route expert Brier | 0.067629 | 0.117465 |
| verify base MAE | 7.291512 ms | 4.844160 ms |
| route/reroute joint MAE | 6.985215 ms | 4.100140 ms |
| verify MAE improvement | 4.201% | 15.359% |

Qwen 的最终 K histogram 为
`K0:4,K1:2,K2:100,K3:38,K4:47,K6:57,K7:15`；DeepSeek 为
`K0:1,K1:6,K3:6,K4:2,K6:1,K8:1,K9:1`。K0 是请求 tail，不是 controller action。两个模型都
覆盖多个正整数 K，且共同 action space 仍为 K1..9；性能不是来自人为限定候选 length。

route acceptance expert 在 Qwen/DeepSeek 分别改变 25/311、2/17 个有信号 action；logits
expert 分别改变 84/311、5/17。verify route/reroute action gate 分别在 202/946、7/54 个候选
决策上允许 joint cost 修改 base。因此 route 信号不仅被记录，也实际进入两条决策链；当其
paired accuracy 不足时才安全回退。

## 4. 实验路径与复现

- DeepSeek 首次 safe 单跑诊断：
  `results/model_free_dynamic_k_optimization_20260910/e187_deepseek_default_ratio_per_layer_safe/`；
- DeepSeek 同轮 fixed/dynamic gate：
  `results/model_free_dynamic_k_optimization_20260910/e188_deepseek_default_ratio_per_layer_safe_paired/`；
- Qwen disjoint-request fixed/dynamic gate：
  `results/model_free_dynamic_k_optimization_20260910/e189_qwen_default_ratio_safe_disjoint/`；
- 每个 dynamic 目录内的 `model_free_analysis.json` 保存 acceptance、cost、route workload 和
  action histogram；根目录 `comparison.json` 保存配对 gate；`controller_calibration.json` 保存
  自动校准参数和输入 profile provenance。

关键命令：

```bash
python scripts/calibrate_model_free_dynamic_k.py \
  --model-family qwen --output results/e189/controller_calibration.json \
  results/e182/qwen/slots_040_ratio_0p312500/model_free_joint/*_profiles/sample*.json

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen --cases fixed_k4,model_free_joint \
  --controller-calibration results/e189/controller_calibration.json \
  --qwen-dataset-samples 8 --qwen-dataset-offset 16 \
  --qwen-output-tokens 128 --cache-ratio 0.3125 --gpu 2 \
  --warmup-verify-buckets --output-root results/e189

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen --cases fixed_k3,model_free_joint \
  --controller-calibration results/e187/controller_calibration.json \
  --deepseek-workload per_layer_slots --cache-ratio 0.65625 --gpu 0 \
  --warmup-verify-buckets --output-root results/e188
```

文档中的短路径仅便于阅读；上面的完整有效路径是审计依据。

## 5. 验证与边界

相关动态 K suite 为 `209 passed, 4 subtests passed in 9.52s`。新增测试覆盖 cold-start online
fallback、两次证据后的 one-SE admission、depth/global 层级、signal mask、censored suffix、
配置 schema/CLI、calibrator 推荐值和两个 model profile。

本节点通过两个默认最大 ratio 的 5% gate，但尚未用新 safe policy 重跑 10%/20%/30% 完整
K1..9 matrix，也尚未用 safe policy 重跑 DeepSeek 0.65625 的多请求 MMLU-Pro。它们属于下一
节点；本提交不据此声称完整跨容量晋级，也不修改当前 production `auto` 默认。
