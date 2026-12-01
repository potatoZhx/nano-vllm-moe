# Qwen Dynamic K：用动态 reroute 风险替代固定 SVIP 系数

日期：2026-09-14

## 1. 工作区保护

实现前已把包含 SVIP entropy、连续整数 K 全局 bucket 搜索和此前自适应
cache-update 修改的完整工作区保存为：

```text
stash: svip-entropy-dynamic-k-global-search-20260914
object: dbb39f91e52e10e3d4a5ea5518c07fcfbb59b008
```

保存后重新应用 stash，工作区文件指纹保持一致，因此本文的实验可以继续使用此前
尚未提交且彼此关联的修改。

## 2. 对 SVIP 假设的修正

[SVIP](https://arxiv.org/abs/2411.18462) 面向一般的独立 draft/target 模型，使用：

```text
beta = 1 - TV(p, q)
     >= 1 - sqrt(KL(q || p) / 2)
KL(q || p) = (gamma - 1) H(q)
beta_hat = 1 - sqrt(c H(q))
```

其中 `c` 是 `(gamma - 1) / 2` 的常数近似。原实现中的
`acceptance_model_free_entropy_gamma` 实际对应论文的 `c`。

本仓库的 Qwen self-speculative 路径只实例化一套模型。draft 和 verify 共享 embedding、
attention、dense MLP、normalization、router 和 LM head 的参数；draft mode 与 verify mode
的结构性分叉位于 MoE expert 的执行计划：draft 可以把原始 route 改为 cache-aware
reroute，verify 则重新从最后一个 accepted token 开始，用精确 expert 路径计算 target。

因此忽略不同 kernel/backend 的浮点舍入时：

```text
no reroute => q == p => KL(q || p) == 0 => beta == 1
```

这与独立小 draft 模型不同。高 draft entropy 本身不会在没有 reroute 时造成拒绝，固定
`c > 0` 会对这类 token 作不必要的折扣。reroute 是 target/draft 偏差的因果来源，适合
替代固定 `c`。

## 3. 第一版算法

每层先计算归一化 sparse route 分布的 overlap：

```text
overlap_l = sum_e min(route_l[e], reroute_l[e])
overlap   = mean_l(overlap_l)
r         = 1 - overlap
```

`r` 是逐层 router total variation distance 的均值。第一版使用局部二阶近似：

```text
KL_route_hat = lambda * r^2
alpha_route  = clamp(1 - sqrt(KL_route_hat / 2), 0, 1)
dynamic_c    = KL_route_hat / (2 * max(H(q), 1e-6))
```

默认 `lambda=2`，此时未叠加独立 guard 的 `alpha_route == overlap`。这个初值有明确、易读
的解释，方便用短实验先观察 raw overlap 的尺度；它还不是经过校准的 KL 上界。

Dynamic K 使用 `alpha_route` 替代常数 `1-sqrt(c H(q))`，但继续保留：

- causal runtime-cache guard；
- route-conditioned verify-cost learner；
- 全局 CUDA Graph bucket 搜索；
- predictive reroute confidence 和 adaptive cache-update budget；
- 固定 `c=0.2` 的 entropy alpha 作为 shadow 诊断，不参与 reroute-KL 模式的决策。

新增配置：

```text
acceptance_model_free_svip_mode = "entropy" | "reroute_kl" | "reroute_entropy"
acceptance_model_free_route_kl_scale = 2.0
```

`entropy` 完整保留旧行为。第一版实验后，Qwen adaptive-budget profile 改用下述第二版；
此前方法仍可通过 stash 或把 mode 改回 `entropy` 恢复。

### 3.1 第二版：reroute-conditioned entropy

第一版 GPU trace 表明 raw route TV 有动态范围，但 moved mass 单独预测 rejection 的能力弱于
entropy。第二版保留 entropy 作为输出分布对 expert perturbation 的敏感度，并仅用 reroute
替代全局常数 `c`：

```text
c_t          = lambda * r_t
KL_route_hat = 2 * c_t * H(q_t)
alpha_route  = clamp(1 - sqrt(c_t * H(q_t)), 0, 1)
```

它仍满足 `r_t=0 => c_t=0 => alpha=1`，同时比第一版更接近 SVIP 的原始分解。新增 mode 名为
`reroute_entropy`。短实验选择 `lambda=1.25` 作为当前候选；它在第一版轨迹上使平均动态 `c`
接近旧常数 0.2，尽量把整体激进度和信号动态性分开。

## 4. 已知限制

当前 `r` 只比较 draft hidden state 上计算的原始 route 与实际执行 route。verify 时 target
会在精确 hidden state 上重新计算 router，因此早先层和早先 draft token 的 expert 误差可能
继续改变后续 route、attention 和 KV。它们仍由 expert reroute 引起，但单个 token 的 mean
route TV 没有完整描述这种传播。

此外，ID/mass 相同的 route gap 可能对应不同的 expert 语义误差。后续候选是使用已有
`cond_sim`、`skip_err` 对替换 `(expert -> substitute)` 加权，并加入 draft span 内的累计风险。

`runtime_cache overlap` 表示 target route 的驻留质量。当前 verify miss 会由 CPU 精确执行，
所以该信号主要描述 TPOT；它继续作为独立 guard/cost feature，不作为 `KL_route_hat` 的主体。

## 5. 实现与静态验证

实现增加了 graph-static buffers 和一次合并 readback，trace 会输出：

- `model_free_entropy`；
- `model_free_entropy_lower_bound`；
- `model_free_route_overlap` / `model_free_route_risk`；
- `model_free_route_kl` / `model_free_dynamic_c`；
- `model_free_svip_base_alpha`；
- 叠加原有 causal runtime-cache guard 后的 `predicted_alpha`。

静态验证结果：

```text
tests/test_model_free_acceptance.py + tests/test_file_config.py: 38 passed
tests/test_eval_tpot_config.py: 27 passed
focused SpecEngine SVIP/route/global-search tests: 3 passed
python py_compile: passed
git diff --check: passed
```

其中新增测试覆盖：高 entropy 但零 reroute 时 alpha 为 1；`lambda=2` 时 base alpha 等于
raw route overlap；SpecEngine 使用新的 route-KL base alpha，同时仍施加 causal
runtime-cache guard。

## 6. 两请求 GPU 迭代

每次运行只取 MMLU-Pro 前两个请求，固定：Qwen3-30B-A3B、GPU2、seed 20260719、batch 1、
temperature 0.8、输出 128 token、cache ratio 0.3125、K 1..9、verify buckets 2..10。

| 模式 | 参数 | TPOT ms | 相对旧方法 | accepted/drafted | draft accept | mean K |
|---|---:|---:|---:|---:|---:|---:|
| 固定 entropy | `c=0.2` | **24.675** | 基线 | 168/181 | 92.82% | 2.10 |
| reroute KL | `lambda=2.0` | 25.016 | +1.38% | 158/174 | 90.80% | 1.81 |
| reroute KL | `lambda=0.5` | 27.098 | +9.82% | 175/199 | 87.94% | 2.52 |
| reroute entropy | `lambda=1.25` | **24.841** | **+0.67%** | 178/198 | 89.90% | 2.61 |
| reroute entropy | `lambda=2.0` | 25.684 | +4.09% | 185/200 | 92.50% | 2.90 |

两请求逐项 TPOT：

```text
fixed entropy:          25.387, 23.964 ms
reroute KL lambda=2:    24.614, 25.419 ms
reroute KL lambda=0.5:  27.077, 27.119 ms
reroute entropy 1.25:   24.062, 25.619 ms
reroute entropy 2.0:    25.277, 26.090 ms
```

`reroute_kl(lambda=2)` 的 raw route risk 范围为 0.024..0.756，均值 0.155，证明此前
`model_free_route_overlap=1` 是因为 `route_source=runtime_cache` 时没有挂接 draft route
recorder，并不表示实际没有 reroute。新模式在保留 runtime-cache guard 的同时显式挂接该
recorder。

第一版在自身轨迹的 168 个可观测 token 上过于保守：实际接受率 0.940，base alpha 均值
0.845、Brier 0.0779；同轨迹固定 entropy 的均值为 0.903、Brier 0.0587。把 lambda 降到
0.5 后 draft 变长且无效 draft 增加，TPOT 明显变差。

第二版 `lambda=1.25` 在自身 194 个可观测 token 上取得：

| 预测 | mean alpha | Brier | bias |
|---|---:|---:|---:|
| reroute-conditioned entropy | 0.9295 | **0.0460** | +0.0120 |
| 固定 entropy shadow | 0.9325 | 0.0520 | +0.0150 |

同一轨迹上 rejected token 的平均 route risk 为 0.266，accepted token 为 0.186，说明
reroute 对 entropy 提供了增量信息。但其 mean K=2.61，高于基线 2.10，最终 TPOT 仍慢
0.67%。`lambda=2` 的运行又受到明显更高的 warmup verify-cost 标定值影响，planner 反而
选择 mean K=2.90；这说明两请求足够做快速淘汰，无法稳定区分 1% 左右的 TPOT 差异。

当前判断：纯 route TV 第一版应淘汰；`reroute_entropy(lambda=1.25)` 保留为后续候选，已经
写入 Qwen adaptive-budget profile，但尚未证明超越固定 entropy。下一步比继续扫单个 lambda
更有价值的是给 route risk 加入 expert 语义距离和 draft-span 累计传播，再使用相同两请求
协议快速筛选。

原始结果位于：

```text
/home/linke/benchmark_outputs/qwen_svip_routekl_2req_20260914/
```
