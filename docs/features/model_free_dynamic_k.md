# Training-Free Dynamic-K

状态：Qwen3-30B-A3B 与 DeepSeek-V2-Lite opt-in 实现已完成并通过各自 TPOT gate；
生产 `auto` 默认值保持 fixed K=6 / K=4。

分支：`research/model-free-dynamic-k`（基于 `integration/unified-mainline`）

日期：2026-09-06

## 1. 结论

dynamic K 不需要依赖离线训练的 acceptance predictor。本分支提供两个互补的
training-free signal source，并统一接入只在精确 verify CUDA Graph 边界做决策的
`model_free_boundary` TPOT controller：

| 模型 | signal source | 动态范围 | 热路径代价 |
|---|---|---:|---|
| Qwen3-30B-A3B | 当前 sampling distribution 的全词表熵 + MoE reroute 异常保护 | K=6/9 | 复用 sampler softmax；仅到 K=6 收集信号 |
| DeepSeek-V2-Lite | 按 draft depth 统计 verify outcome 的在线 Beta posterior mean | K=4/6 | 不计算额外熵、不复制逐层 route、不加载模型 |

两条路径都不收集离线训练数据、不拟合参数、不加载 acceptance/verify-cost checkpoint。
draft 与 verify cost 使用本次进程内的 latency EWMA。正式结果为：

| 模型 | training-free TPOT | 对照 | 结果 |
|---|---:|---:|---|
| Qwen，24×512 MMLU-Pro | 26.295574 ms/token | 分支同 workload fixed K6 26.090690 | +0.785%；低于当前主线 26.602455 和 27.498895 hard gate |
| DeepSeek，1×64 `per_layer_slots` | 20.867212 ms/token | 同轮 fixed K4 24.213210 | -13.819%；低于当前主线 21.544278 和 22.561380 hard gate |

DeepSeek 的 gate 只有一个请求，同配置诊断轮为 22.122152 ms/token，说明 variance 足以
改变相对排序；Qwen dynamic 也没有超过本分支重跑的 fixed K6。因此本分支交付可复现实验
profile，不修改 `auto` 生产默认值。

完整命令、逐轮消融、清理记录和结果路径见
[`../optimize_ops/model_free_dynamic_k_optimization_20260906.md`](../optimize_ops/model_free_dynamic_k_optimization_20260906.md)。
两个已提交节点的独立记录分别是
[`../optimize_ops/model_free_dynamic_k_qwen_20260906.md`](../optimize_ops/model_free_dynamic_k_qwen_20260906.md)
和
[`../optimize_ops/model_free_dynamic_k_deepseek_20260906.md`](../optimize_ops/model_free_dynamic_k_deepseek_20260906.md)。

## 2. 为什么替换 trained predictor

原 Qwen MLP 约 72k 参数，输入包含 48 层路由特征、top-32 logit 统计、hidden state 和
历史状态。它本身不大，昂贵的是为特定模型、cache/reroute policy 和 workload 收集数据，
再训练、选 checkpoint 和做域外校准；这个 artifact 也不能用于 26 个 MoE 层且路由分布
不同的 DeepSeek。

仓库内已跟踪的 MTBench test 结果还暴露了错误方向：

| 指标 | 值 |
|---|---:|
| steps / prompts | 3000 / 200 |
| MAE / RMSE | 0.1332 / 0.2336 |
| true alpha < 0.5 时 true / predicted mean | 0.1838 / 0.4074 |
| 低 alpha 区间 bias | +0.2236 |
| threshold=0.85 false-safe rate | 25.66% |

false-safe 表示真实接受率较低而 predictor 仍越过继续阈值，正好会把 draft length 推得
过长。证据位于
`artifacts/acceptance_predictor/run_20260614_133025/analysis/analysis_summary.md` 与
`final_test_report.json`。所以目标不是单独降低整体 MAE，而是减少乐观误判，并直接以
chosen K、无效 draft work 和 TPOT 衡量控制质量。

## 3. 与 AdaServe / AdaEDL 的关系

[AdaServe](https://arxiv.org/abs/2501.12162) 将 multi-SLO serving 写成硬件感知的受约束
优化，按请求构造 speculation tree，并随 workload 动态调整 speculation 参数。它支持一个
关键方向判断：动态 speculation 可以是在线 serving policy，不必为每个部署训练 acceptance
regressor。不过本仓库是 batch-1 为主的线性 self-speculative MoE，不是 multi-SLO tree
selection，因此没有照搬其优化问题。

[AdaEDL](https://arxiv.org/abs/2410.18351) 直接以 draft logits entropy 近似 token
acceptance 的 lower-bound signal，是更接近 Qwen 路径的 training/parameter-free early
stopping。这里进一步使用本系统独有的信息：draft 实际执行前后的 expert route，以及
verify 返回的 accepted prefix / first rejection。

## 4. Qwen analytic signal

### 4.1 复用真实 sampling distribution

令 sampler 实际使用的 token distribution 为 `q`：

```text
H(q) = -sum_v q(v) log q(v)
B(q) = clamp(1 - sqrt(gamma * H(q)), 0, 1)
```

profile 使用 `gamma=0.2`。standard sampling 的 `q` 精确包含 temperature、top-k 和 top-p；
greedy row 则使用 temperature=1 的 raw distribution，避免 temperature=0 退化成 one-hot、
熵恒为零。Sampler 同时返回 sampled token 与 entropy，draft tail 在既有 token D2H 同步前
消费 entropy，不再启动第二次 full-vocabulary softmax。未走 CUDA Graph 的兼容路径仍保留
稳定、按 vocabulary chunk 的精确 entropy 计算。

### 4.2 route anomaly guard

第 `l` 层把 original/executed top-k route 看成 expert-id 上的稀疏分布：

```text
R_l = sum_e min(w_original_l(e), w_executed_l(e))
R   = mean_l R_l
F   = clamp(R / route_floor, 0, 1)
alpha = B(q) * F
```

匹配按 expert id 而不是 top-k slot，因此纯顺序变化不会受罚。`route_floor=0.5` 时，常规
reroute overlap 不会被重复计费；只有异常低 overlap 才降低信号。route discount 可关闭，
关闭后 recorder 不挂到 MoE layer，因而没有逐层 route copy。

### 4.3 K=6/9 边界决策

Qwen 在 K=6 估计是否继续到 K=9。未来三个位置的 alpha 使用最近三个可观测 signal 中的
最小值，结合在线 draft/verify latency EWMA 估算两边 expected TPOT。只有预计改善至少
0.5 ms/token 才继续。K=7--9 不再做 acceptance tail/readback；短尾轮次不做无意义决策。

4×128 的 final screen 中，prediction mean 0.898738、可观测 acceptance 0.949622，bias
-0.050884；74 次边界决策中继续 20 次、停止 54 次，K histogram 为
`{0:1, 3:1, 4:1, 5:1, 6:54, 9:20}`。该信号没有复现 trained predictor 在低 alpha 区间
向上的危险偏差。

## 5. DeepSeek online-history signal

DeepSeek 的 standard-sampling analytic entropy 消融出现两个问题：原 `gamma=0.2` 过于
保守而总停在 K4；把 gamma 降到 0.005 后又预测偏乐观并几乎总走 K6，TPOT 反而恶化。
最终路径完全绕开 logit/route extractor，直接使用此前 verify round 的因果反馈。

对每个 draft depth `d` 独立维护 prior-weighted posterior mean：

```text
success_d = w0 * alpha0 + accepted observations at depth d
trial_d   = w0 + observable observations at depth d
alpha_d   = success_d / trial_d
```

profile 使用 `alpha0=0.9, w0=8`。若一轮 draft K 个 token、接受前缀长度为 `m`：

- depth 1..m 各记录一次 success；
- 若 m<K，仅 depth m+1 记录一次 failure；
- 更深 token 在首次拒绝后不可观测，按 censored data 忽略，绝不算作 failure。

K=4 决策时直接用 depth 5、6 各自的 posterior 预测 K6，而不是把当前/最近 depth 的信号
外推到未来。正式 gate 中 prediction mean 0.902431，可观测 acceptance 0.945455，bias
-0.042524；10 次 K4 边界判断均继续，K histogram 为 `{2:1, 6:10}`。独立诊断轮则为
`{0:1, 4:13, 6:1}`，说明 latency history 会在相同 acceptance prior 下改变是否继续。

该设计是 model-free 但有在线状态。状态在 engine/profile reset 时清零到固定先验，不跨进程
保存，也不产生训练 artifact。

## 6. TPOT controller 的共同约束

`model_free_boundary` 只支持 batch size 1，并要求：

- speculative mode、`draft_stop_policy=tpot`；
- `draft_tpot_cost_model=history`；
- trained verify-cost model 与 alpha calibration 关闭；
- Kmin/Kmax 都精确命中 `verify_cuda_graph_bucket_steps` 中的 `K+1` bucket；
- 每次继续必须比当前预测 TPOT 至少改善
  `draft_tpot_continue_min_improve_ms`。

这些约束在 file-driven config、benchmark CLI 和 engine validation 三层校验。旧
`acceptance_predictor_kind=trained` 路径保持兼容；DeepSeek 会显式拒绝误加载 Qwen trained
predictor。

## 7. 使用方式

Python API 的 opt-in profile：

```python
from nanovllm import LLM

qwen = LLM("/data1/models/Qwen3-30B-A3B", config="model_free_dynamic_k")
deepseek = LLM(
    "/data1/models/DeepSeek-V2-Lite",
    config="deepseek_model_free_dynamic_k",
)
```

benchmark preset：

```bash
python scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto --optimized-config k9_model_free_boundary ...

python scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto \
  --optimized-config deepseek_v2_lite_model_free_k6 ...
```

完整 screen/gate driver：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen \
  --output-root results/model_free_qwen_screen

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --output-root results/model_free_deepseek_gate
```

DeepSeek runner 只设置 `CUDA_VISIBLE_DEVICES=0`，不包外层 `taskset`，让 CPUInfer 保留自身
NUMA affinity。driver 会写 `command.txt`、`commands.json`、原子
`runner.status.json`、case log 和 comparison；`--detach` 支持断连运行。

分析 profile trace：

```bash
python scripts/analyze_model_free_dynamic_k.py RESULT_CASE_DIR \
  --output RESULT_CASE_DIR/model_free_analysis.json
```

## 8. 实现与测试范围

主要路径：

- `nanovllm/layers/sampler.py`：sampling + entropy 单次计算；
- `nanovllm/engine/execution/cudagraph/draft.py`：deferred acceptance tail；
- `nanovllm/engine/speculative/model_free_acceptance.py`：Qwen analytic estimator；
- `nanovllm/engine/speculative/spec_engine.py`：online posterior 与边界 TPOT policy；
- `nanovllm/engine/model_runner.py`：analytic/online-history 零 extractor 分流；
- `configs/experiments/model_free_dynamic_k.toml` 与
  `deepseek_model_free_dynamic_k.toml`：opt-in profiles；
- `scripts/run_model_free_dynamic_k_optimization.py` 与
  `scripts/analyze_model_free_dynamic_k.py`：实验和分析入口。

测试覆盖 sampler 的 greedy/unfiltered/filtered entropy、route-id 对齐与 anomaly guard、
censored posterior 更新、future-depth forecast、跳过 extractor 热路径、两模型 profile、benchmark
preset/命令/resource contract 和结果聚合。最终回归记录见优化过程文档。

## 9. 当前边界与下一步

- 结果仅适用于记录的单 RTX 4090 资源；DeepSeek gate 尤其只有一个请求。
- DeepSeek 使用 standard sampling，fixed/dynamic K 会改变随机数消费与接受路径，输出只做各自
  合法性验证，不把不同策略的 token digest 当作语义等价证明。
- Qwen analytic signal 仍是风险 proxy，不是 target acceptance 的严格统计下界。
- DeepSeek posterior 目前只按 depth 分桶；长 workload 可继续加入少量 cache-ratio/acceptance
  regime bucket，但应避免重新变成需要离线拟合的模型。
- 晋级 `auto` 前应在相同 prompt/seed/GPU 上交错跑至少五个 seed，并扩大 DeepSeek 请求数；
  同时报告均值、分位数、chosen-K、wasted draft work 和 positive-overprediction tail。

当前决策是保留两条 training-free profile。它们已经满足本轮历史 TPOT hard gate，但现有
fixed K 生产默认仍有更成熟的多请求或复测证据。
