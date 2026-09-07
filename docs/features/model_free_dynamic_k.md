# Training-Free Dynamic-K

状态：Qwen3-30B-A3B 与 DeepSeek-V2-Lite 已使用同一套 opt-in `online_guarded` 算法，并通过
各自 TPOT gate；生产 `auto` 仍保持 fixed K=6 / K=4。

分支：`research/model-free-dynamic-k`（基于 `integration/unified-mainline`）

更新日期：2026-09-07

## 1. 结论

dynamic K 不需要离线收集数据或训练 acceptance predictor。本分支用三个因果、在线且
training-free 的信号估计继续 draft 的收益：

1. 按 draft depth 维护 verify accepted-prefix 的 censored posterior；
2. 从 sampler 实际 distribution 得到 logit entropy，并只相对同 depth 历史异常做降权；
3. 复用 predictive prefetch 已有的异步 route metadata，计算选中 route 的 GPU cache resident
   weight，作为 cache/reroute-risk guard。

两模型的 predictor、先验、entropy/route 公式及每四个边界采样一次的规则完全一致；差异只在
模型/硬件已有的 K graph bucket 和 latency hysteresis：Qwen 选择 K=6/9，DeepSeek 选择 K=4/6。
它们都不加载 acceptance 或 verify-cost checkpoint。

| 模型 | 正式 workload | unified dynamic TPOT | 固定 K 对照 | 结果 |
|---|---|---:|---:|---|
| Qwen | MMLU-Pro 24×512 | **25.451257** | fixed K6 26.090690 | `-2.451%`，24/24 valid |
| DeepSeek | `per_layer_slots` 1×64 | **19.477448** | fixed K4 24.213210 | `-19.559%`，1/1 valid |

两者也分别低于历史 2% hard gate 27.498895 / 22.561380。DeepSeek 只有一个正式 request，方差
不足以支持替换生产默认，因此两个 profile 继续 opt-in，`auto` 不变。

完整命令、逐轮消融、清理和结果路径见
[`../optimize_ops/model_free_dynamic_k_optimization_20260906.md`](../optimize_ops/model_free_dynamic_k_optimization_20260906.md)。
三个有效提交节点的独立记录为：

- [`../optimize_ops/model_free_dynamic_k_qwen_20260906.md`](../optimize_ops/model_free_dynamic_k_qwen_20260906.md)
- [`../optimize_ops/model_free_dynamic_k_deepseek_20260906.md`](../optimize_ops/model_free_dynamic_k_deepseek_20260906.md)
- [`../optimize_ops/model_free_dynamic_k_unified_guarded_20260907.md`](../optimize_ops/model_free_dynamic_k_unified_guarded_20260907.md)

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

## 3. 统一 `online_guarded` predictor

### 3.1 Depth-conditioned online posterior

每个 draft depth `d` 独立维护：

```text
success_d = w0 * alpha0 + accepted observations at depth d
trial_d   = w0 + observable observations at depth d
alpha_online[d] = success_d / trial_d
```

共同配置为 `alpha0=0.9, w0=8`。一轮 draft K 个 token、接受前缀为 `m` 时：

- depth `1..m` 各记录 success；
- 若 `m<K`，只在 depth `m+1` 记录 failure；
- 首次拒绝后的 token 不可观测，作为 censored data 忽略。

所以在 Kmin 边界预测 Kmax 时，会读取未来 depth 自己的 posterior，而不是把浅层接受率直接
外推到更深位置。状态只存在于当前 engine，profile reset 时回到固定先验，不保存训练 artifact。

### 3.2 Relative logit-entropy guard

sampler 的实际 token distribution 为 `q`：

```text
H(q) = -sum_v q(v) log q(v)
B(q) = clamp(1 - sqrt(gamma * H(q)), 0, 1)
relative = clamp(B(q) / causal_mean_same_depth(B), 0, 1)
G_entropy = 0.5 * (1 + relative)
```

共同 `gamma=0.2`。standard sampling 的 `q` 精确包含 temperature、top-k 与 top-p；greedy row
用 temperature=1 的 raw distribution，避免 one-hot 熵恒为零。sampler 返回 token 时同时返回
entropy，CUDA Graph tail 在已有 token D2H sync 前消费，不再启动第二次 full-vocabulary
softmax。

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

最终预测：

```text
alpha_hat[d] = alpha_online[d] * G_entropy * G_route
```

只有 Kmin 决策边界会取 logits/route signal，边界后的 draft tail 不做 predictor work；并且每
四次决策边界只采一次，其他三次使用新的 online posterior 乘最近 guard。这样保留 richer
signal，同时把 DeepSeek 上每轮取信号造成的 TPOT 回退消除。

profile trace 会输出：

- `predicted_alpha`、`model_free_online_alpha`；
- `model_free_entropy_lower_bound`、`model_free_entropy_factor`；
- `model_free_route_overlap`、`model_free_route_factor`；
- depth posterior/reference、采样边界数与最新 guard。

`scripts/analyze_model_free_dynamic_k.py` 聚合可观测 prediction bias、chosen-K histogram、边界
stop/continue、online/entropy/route mean。它不会把首次拒绝后的 prediction 错配为 outcome。

## 4. Graph-boundary TPOT controller

`model_free_boundary` 只在精确 verify CUDA Graph bucket 比较当前 K 与下一个 K：

| profile | Kmin/Kmax | graph bucket steps | continue improve | stop margin |
|---|---:|---|---:|---:|
| Qwen `model_free_dynamic_k` | 6/9 | 7 / 10 | 6.0 ms/token | 0.0 |
| DeepSeek `deepseek_model_free_dynamic_k` | 4/6 | 5 / 7 | 0.5 ms/token | 0.2 ms/token |

两模型均用本进程实际 draft/verify latency EWMA，而不加载 verify-cost model。阈值反映两个模型
及 graph bucket 的成本面，不改变共同 acceptance predictor。Qwen 实验显示 0.5 threshold 会
因短期 verify history 过度进入 K9，6.0 成本迟滞才稳定优于 fixed K6 screen 与正式 gate。

配置验证要求：

- speculative mode、batch size 1、`draft_stop_policy=tpot`；
- `draft_tpot_cost_model=history`；
- trained verify-cost model 与 alpha calibration 关闭；
- Kmin/Kmax 均命中 `K+1` verify graph bucket；
- 需要 full original/executed route 的 transfer-aware/verify-cost profile 必须显式用
  `route_source=overlap`，不能把 runtime cache mass 误当 full overlap。

这些约束在 Config/TOML、benchmark CLI 和 engine validation 层均有覆盖。

## 5. 保留的 opt-in 消融 source

| source | 含义 | 用途 |
|---|---|---|
| `analytic` | 当前 token 的绝对 entropy lower bound，可选 full route overlap | Qwen 首个有效节点与对照 |
| `online_history` | 只使用 censored depth posterior，不取 logits/route | 最低 predictor overhead 对照 |
| `hybrid` | 浅层用 online posterior，只在边界 forecast window 取 analytic signal | 中间消融 |
| `online_guarded` | online posterior × relative entropy × route guard，支持稀疏采样 | 两模型最终统一 profile |

前三者保持 opt-in 兼容，不进入生产 `auto`，也不覆盖最终统一 preset。

## 6. 使用方式

Python API：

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

screen/gate driver：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate \
  --output-root results/model_free_qwen_gate

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --output-root results/model_free_deepseek_gate
```

DeepSeek driver 刻意不包外层 `taskset`，让 CPUInfer 保留自身 NUMA affinity。driver 写入
`command.txt`、`commands.json`、原子 `runner.status.json`、case log、summary 与
comparison；`--detach` 支持断连运行，并在启动前检查 baseline summary 等外部输入。

## 7. 实现与测试范围

主要路径：

- `nanovllm/layers/sampler.py`：sampling + entropy 单次计算；
- `nanovllm/engine/speculative/spec_engine.py`：censored posterior、relative entropy、稀疏边界
  采样、guard 组合和 TPOT forecast；
- `nanovllm/engine/model_runner.py`：按 source 控制 estimator/metadata 接线；
- `nanovllm/engine/prefetch_wiring.py`：异步 runtime route cached-mass 聚合；
- `nanovllm/engine/execution/cudagraph/draft.py`：segment metadata 的边界采样标记；
- `configs/experiments/model_free_dynamic_k.toml` 与
  `deepseek_model_free_dynamic_k.toml`：统一 opt-in profile；
- `scripts/run_model_free_dynamic_k_optimization.py` 与
  `scripts/analyze_model_free_dynamic_k.py`：实验和诊断入口。

测试覆盖 sampler distribution、route id/weight 聚合、censored posterior、三信号乘法、相对
entropy、四边界采样复用、tail skip、两模型 TOML/CLI/runtime config、graph bucket、driver 与
analyzer。准确命令与最终计数见统一节点文档和总进度文档。

## 8. 当前边界与下一步

- 数据只覆盖记录的单 RTX 4090 资源；DeepSeek gate 尤其只有一个 request。
- standard sampling 下不同 K 会改变随机数消费与 accepted path，输出只验证各自合法性，不把
  不同策略的 token digest 当语义等价证明。
- `runtime_cache` 是异步、滞后一采样点的风险 guard；它刻意避免同步精确 route readback。
- 本轮健康 cache 的 route factor mean 为 1.0；低 resident-mass 下的降权已有数值测试，但仍应
  补充 route 压力 workload，才能量化实际收益。
- 晋级 `auto` 前应交错跑至少五个 seed，扩大 DeepSeek request 数，并报告均值、分位数、chosen
  K、wasted draft work 与 positive-overprediction tail。

当前决策是保留统一 training-free profile，继续优化信号采样开销和 route guard 灵敏度，不用
单点结果替换生产 fixed-K 默认。
