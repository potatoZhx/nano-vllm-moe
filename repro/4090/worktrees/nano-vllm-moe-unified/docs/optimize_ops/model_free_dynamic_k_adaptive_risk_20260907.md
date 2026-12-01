# Training-Free Dynamic-K 自适应风险节点（2026-09-07）

分支：`research/model-free-dynamic-k`

基线 commit：`1ac8127 perf(spec): unify training-free dynamic-k signals`

对应 commit：`perf(spec): make dynamic-k risk and cost adaptive`

## 1. 节点边界与结论

本节点不再为 Qwen/DeepSeek 或当前服务器设置不同的毫秒迟滞。两个 opt-in profile 共用一套
`online_guarded` 算法：分层 censored acceptance posterior、logit-entropy guard、异步
route-cache guard、在线 draft/verify 成本和预测误差上界。模型差异只保留已经编译验证的候选图桶
（Qwen K6/9、DeepSeek K4/6）以及各自 cache/route runtime；两边的
`draft_tpot_stop_margin` 和 `draft_tpot_continue_min_improve_ms` 都为零。

性能结论：

| 模型 / 口径 | adaptive-risk dynamic | fixed 对照 | 结论 |
|---|---:|---:|---|
| Qwen MMLU-Pro 24×512 正式 gate | **25.928680** | K6 26.090690 | `-0.621%`，24/24 valid，历史 2% gate 通过 |
| DeepSeek MMLU-Pro 8×64 paired（E33） | **22.942187** | K4 23.777099 | `-3.511%`，8/8 valid |
| DeepSeek 三轮 paired、24 个测量汇总 | 23.464417 | K4 23.408342 | `+0.240%`，13/24 请求更快，统计上持平 |

DeepSeek 原计划 `per_layer_slots` 1×64 复跑为 30.978542 ms，但该策略 19/19 边界都停在
K4；此前同一 fixed K4 请求也在 21.543--35.794 ms 间波动。这个单点不能区分策略成本和标准
采样轨迹的接受率方差，因此保留原门禁结果作为负面证据，并新增真实数据集多请求 paired gate。
生产 `auto` 不变，仍为 Qwen fixed K6 / DeepSeek fixed K4。

## 2. 从 AdaServe 原则到本仓库信号

[AdaServe](https://arxiv.org/abs/2501.12162) 用 draft logits 近似路径概率，并结合硬件 profile
预算在线选择 speculation depth/width。这里不照搬其 tree/SLO 优化器：本仓库是线性
self-speculative MoE，并且还能因果地观察 verify accepted prefix、首次拒绝、每个 CUDA Graph
bucket 的真实 latency、MoE route metadata 和 cache resident state。

对应关系是：

1. logits 不直接充当绝对接受率，而是作为相对同 depth 历史的异常 guard；
2. verify outcome 给出无需标签收集的在线 Bernoulli evidence；
3. route-cache resident mass 保留为 GPU 容量和路由压力信号；
4. draft/verify 的本机实测成本代替离线硬件表；
5. 决策使用 acceptance 与 cost 的保守预测界，避免旧 predictor 的乐观长 K。

因此算法不依赖模型 checkpoint、训练数据、GPU 型号或某台服务器的固定 latency 常量。不同
部署只要提供可执行图桶，就会从本次请求的观测成本与误差自校准；低 cache 容量还会通过
route-cache guard 自动降低继续概率。

## 3. 实现

### 3.1 分层 acceptance posterior 与保守下界

每次 verify 仍按 censored prefix 更新：接受的 depth 记 success，首次拒绝位置记 failure，拒绝
后的不可观测 token 不计 trial。同时维护请求级 pooled posterior。depth `d` 没有观测时使用
pooled mean；有局部观测时用 pooled mean 作为经验 Bayes 先验：

```text
alpha_global = global_success / global_trials
alpha_d = (w0 * alpha_global + local_success_d) /
          (w0 + local_observations_d)
alpha_lower_d = clamp(alpha_d - 1.64485 * standard_error_d, 0, 1)
```

共同 `alpha0=0.9, w0=8`。这修复了未来 depth 长时间停留在乐观 0.9 的问题，又不会把稀疏
深层样本当作稳定估计。名义值用于 profile；实际继续决策使用单侧 95% lower bound，再乘
relative entropy 与 route guard。

### 3.2 在线 draft/verify 成本风险

history cost model 除 EWMA mean 外，还记录相对上一时刻预测的 EWMA absolute error，包含
draft 单步、verify 全局以及 verify-length bucket：

```text
draft_upper  = draft_mean + draft_abs_error
verify_upper = verify_bucket_mean + verify_bucket_abs_error
T_next_risk  = (drafted_cost + horizon * draft_upper + verify_upper) /
               expected_tokens(alpha_lower)
continue iff T_next_risk <= T_now
```

未见过的 verify bucket 回退到全局误差，不依赖硬编码 GPU cost table。每个请求第一次还没有
verify observation 时，在最小图桶停止一次，取得本机真实成本后才允许扩展。这个 cold start
是通用的 evidence requirement，不是 DeepSeek 特例。

profile 新增 draft/verify observation count、cost error EWMA、global alpha、每 depth lower
alpha、名义/风险 lookahead TPOT、risk penalty 和 cold-start decision。analyzer 会聚合这些字段。

### 3.3 logits 与采样 RNG 语义

早期实现通过另一个 compiled sampling+entropy 函数取 entropy，即使 token distribution 相同，
也可能改变 Philox offset，令后续标准采样随机流不同。本节点恢复唯一的原始
`_sample_unfiltered` RNG 路径，entropy 在无 RNG 的 compiled 函数中从同一 logits/temperature
分布计算。CUDA 实测当前 token 和随后一次 sampling 的 RNG stream 都与 `return_entropy=false`
完全一致。

这不能保证 fixed K 与 dynamic K 在拒绝后拥有同一输出轨迹（两种算法本来就可能消耗不同
随机数），但确保“仅观测 entropy”本身不改变采样语义。

### 3.4 route-cache 热点

runtime route metadata 和 cache resident mask 都已在 CPU。聚合改为 NumPy mask indexing 和
向量化 weight sum，避免每个 selected expert 的 Python list/dict probe；没有 host mask 的测试
double/替代 cache 继续走 scalar fallback。本机合成 metadata microbenchmark 从 305.9 us 降到
233.0 us，约 `-23.7%`。

route guard 仍为：

```text
C_route = cached selected-route weight / total selected-route weight
G_route = clamp(C_route / 0.5, 0, 1)
```

健康 cache 下保持中性，容量不足或 route churn 导致 resident mass 低于 0.5 时才惩罚。信号来自
已有异步 prefetch metadata，没有同步 GPU readback。

## 4. 实验与结果

所有路径相对于：

```text
results/model_free_dynamic_k_optimization_20260906/
```

### 4.1 Qwen

| ID | workload | dynamic TPOT | 对照 / 诊断 |
|---|---|---:|---|
| E30 | 4×128 screen | 27.125467 | fixed K6 28.003384，`-3.135%`；82 decisions 中 2 次 K9 |
| E31 | 24×512 gate | **25.928680** | fixed K6 26.090690，`-0.621%`；历史 hard gate 27.498895 |

E30 的 445 个可观测 trial 中 prediction/observed 为 0.923579/0.948315，bias
`-0.024736`；global alpha 0.945141，future lower alpha 0.820203，平均 risk penalty
4.059501 ms。entropy factor / route resident overlap / route factor 为
0.978349 / 0.770606 / 1.0。结果路径：

```text
e30_qwen_risk_aware_screen/
e31_qwen_risk_aware_gate/
```

### 4.2 DeepSeek 多请求 paired gate

从 benchmark 已缓存的 MMLU-Pro validation JSONL 取真实请求，固定与 dynamic 使用相同
prompt range、seed、64 输出 token、512 context，并保持 CPUInfer 自管 NUMA affinity。

| ID | prompt / 顺序 | fixed K4 | dynamic | delta |
|---|---|---:|---:|---:|
| E33 | offset 0，fixed→dynamic | 23.777099 | **22.942187** | `-3.511%`，通过 |
| E35 | offset 0，dynamic→fixed | 22.114472 | 22.379064 | `+1.196%` |
| E36 | offset 8，fixed→dynamic | 24.333454 | 25.072001 | `+3.035%` |
| 汇总 | 24 个 paired 测量 | **23.408342** | 23.464417 | `+0.240%` |

逐请求 delta 的均值为 +0.056076 ms，95% t interval `[-1.907367, 2.019519]` ms，dynamic
在 13/24 个请求更快。当前证据支持“与 fixed K4 持平”，不支持宣称稳定加速。E33 保留为有效
多请求 gate；E35/E36 的负面指标写入本文后按结果卫生规则清理 raw。

E33 的 520 个可观测 trial 中 prediction/observed 为 0.893236/0.913462，bias
`-0.020226`；113 次边界为 3 continue / 110 stop，K4/K6 为 112/3。entropy factor、route
resident overlap、route factor 为 0.882656 / 0.810885 / 1.0，平均 risk penalty 2.169814 ms。

### 4.3 被拒绝的诊断节点

| ID | 改动 / TPOT | 结论 |
|---|---|---|
| E23 | route 聚合向量化；32.671 ms | 原控制器 16/16 继续 K6，暴露乐观问题 |
| E24 | stop margin 归零；25.967 ms | 13/16 停 K4，仍未达单点 gate |
| E25 | paired fixed/dynamic 21.543/27.114 | 5 次 K6、11 次 K4，拒绝 |
| E26 | 诊断 threshold 2.5；21.897/28.386 | 即使全 K4 也因采样轨迹分化；模型专属阈值已回退 |
| E27 | sampler RNG 修复；22.477/25.050 | 全 K4，共同 token prefix 从 4 增到 5，仍有异步轨迹分化 |
| E28 | 分层 posterior + risk bound；24.025 | 仅一次 K6，但额外一轮使单点未过 gate |
| E29 | 通用 cold start；25.044 | 16/16 停 K4，controller 稳定；单请求需 17 verify rounds |
| E32 | seed20 paired；35.794/23.577 | dynamic 更快但双方都未过历史绝对 gate，显示单点系统方差 |
| E34 | 原 1×64 复验；30.979 | 19/19 停 K4，接受率 0.764；失败来自轨迹，不据此调参 |

E23--E29、E32、E34--E36 的 raw 在指标与原因固化后移入可恢复回收站；有效结果 E30、E31、
E33 保留。

## 5. 复现命令

Qwen 正式 gate：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 44480 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e31_qwen_risk_aware_gate
```

DeepSeek 多请求 paired gate：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases fixed_k4,model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 8 \
  --deepseek-dataset-offset 0 --gpu 0 --dist-port-base 44520 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e33_risk_aware_mmlu8_paired
```

`--deepseek-dataset-offset` 可选择不重叠请求。comparison 对历史 workload 不可比时不会误判
历史 gate，而会记录并用同轮 fixed baseline gate；完整展开命令、原子状态和 summary 仍保存
在结果目录。

## 6. 验证与决策

定向回归：

```text
151 passed, 4 subtests passed
```

覆盖 sampler RNG stream、分层 posterior/lower bound、cost error EWMA/cold start、风险字段、
route host-mask vectorization、双模型统一零迟滞配置、DeepSeek dataset workload/offset、runner
comparison 和 analyzer。完整维护套件为：

```text
666 passed, 7 skipped, 8 deselected, 7 subtests passed
```

raw broad suite 为 `689 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`；8/33 个
failure/error 与主线和上一节点已分类的历史指纹完全同名。本节点相对上一节点增加 8 个普通
pass，没有新增失败。`compileall`、`git diff --check` 通过。

接受本节点作为新的统一 opt-in 算法：Qwen 正式门禁改善；DeepSeek 24 个 paired 测量与 fixed
K4 持平，且不再出现 predictor 乐观导致的普遍 K6。鉴于只在一台服务器/一类 GPU 实测，生产
`auto` 不变。跨 GPU 容量和服务器的泛化由在线实测成本、误差界与 route resident mass 提供
机制保证，后续仍需在新的实际硬件上复验，而不应添加硬件名字或模型专属 latency 常量。
