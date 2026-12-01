# Unified Guarded Training-Free Dynamic-K 节点（2026-09-07）

分支：`research/model-free-dynamic-k`

对应 commit：`perf(spec): unify training-free dynamic-k signals`

前置节点：

- `f6a3cac feat(spec): validate training-free dynamic-k for Qwen`
- `7ccdc47 feat(spec): extend training-free dynamic-k to DeepSeek`

## 1. 节点目标与审计结论

前两个有效节点已经去掉训练 artifact，但 Qwen 使用 analytic entropy/route、DeepSeek 使用
online history，尚未满足“两模型最终使用同一套算法”和“保留 logits + route 信号”的要求。
本节点审计结论是“底层信号均已部分存在，组合与低开销闭环尚未实现”：

- sampler 已能复用真实 sampling distribution 计算 entropy，无需再次 softmax；
- verify 已返回 accepted prefix / first rejection，可形成按 depth 的 censored posterior；
- predictive prefetch 已异步复制 draft runtime route metadata，无需再开启逐层
  original/executed route recorder；
- TPOT controller 已能在精确 verify CUDA Graph bucket 上比较 Kmin/Kmax。

因此本节点没有引入模型或训练流程，而是把三类已有在线信息组合成同一个
`online_guarded` predictor，并限制信号采样频率和位置。

## 2. 统一算法

两模型使用完全相同的 acceptance predictor 参数：

```text
source                 = online_guarded
online prior           = Beta mean alpha0=0.9, weight=8
entropy gamma          = 0.2
route source           = runtime_cache
route floor            = 0.5
signal interval        = 4 decision boundaries
forecast window        = 3
```

### 2.1 在线接受率

每个 draft depth `d` 独立维护因果 posterior mean：

```text
alpha_online[d] = (8 * 0.9 + success[d]) / (8 + trial[d])
```

一轮接受 `m` 个 token 时，depth `1..m` 记 success；若 `m<K`，只在 `m+1` 记
failure；首次拒绝后的 depth 是 censored data，不错误计为 failure。

### 2.2 相对 entropy guard

sampler 对实际 temperature/top-k/top-p 后的 distribution `q` 计算：

```text
B(q) = clamp(1 - sqrt(gamma * H(q)), 0, 1)
relative = clamp(B(q) / causal_mean_same_depth(B), 0, 1)
G_entropy = 0.5 * (1 + relative)
```

第一次观察为 neutral `1.0`。相对同 depth 历史而不是直接使用绝对 entropy，使 Qwen 与
DeepSeek 不同的 logit 尺度仍可共享公式；向 `1.0` 收缩一半，避免 DeepSeek 的单个高熵
token 把整轮过度压低。

### 2.3 runtime route-cache guard

`runtime_cache` 复用 predictive prefetch 已有的异步 draft metadata。对选中 expert 的 routing
weight 求当前 GPU cache resident mass：

```text
C_route = cached_selected_route_weight / total_selected_route_weight
G_route = clamp(C_route / route_floor, 0, 1)
```

它是 cache/reroute-risk 信号，不是原路径与执行路径的全量一致性比较。metadata 完成后才更新
signal，下一次采样边界读取，因此没有同步 D2H，也不会偷看未来；同一步的多 graph segment
按 weight 累加。`route_discount=false` 时不做额外 cache-mass 扫描。

最终边界预测为：

```text
alpha_hat[d] = alpha_online[d] * G_entropy * G_route
```

只在最后一个可决策边界采样 entropy/route，每四次边界采一次；中间三次复用最近 guard 并
继续更新 online posterior。边界后的 tail 不做 predictor 工作。`analytic`、`online_history`
和实验中形成的 `hybrid` source 继续作为 opt-in 消融路径保留。

### 2.4 共同算法与不同成本阈值

Qwen 使用 K=6/9 graph bucket，DeepSeek 使用 K=4/6 graph bucket。两者 predictor、信号参数和
采样规则相同；controller 的硬件成本迟滞仍按各自已测 latency surface 配置：Qwen 继续到 K9
需要至少 `6.0 ms/token` 预测改善，DeepSeek 需要 `0.5 ms/token`，并保留 `0.2 ms/token`
stop margin。这些是 K/graph/hardware 成本阈值，不是模型专属 predictor。

## 3. 实验演进

所有路径均相对于：

```text
results/model_free_dynamic_k_optimization_20260906/
```

### 3.1 Qwen，4×128 screen 与 24×512 gate

| ID | 变化 | TPOT ms/token | 结论 |
|---|---|---:|---|
| E08 | online-history only | 27.775787 | 有效 opt-in 消融；`e08_qwen_online_history_screen/` |
| E09 | hybrid tail window | 28.055643 | 有效 opt-in 消融；`e09_qwen_hybrid_screen/` |
| E10 | 初版 online + entropy + full route overlap | 27.679528 | 比 screen fixed K6 低 1.16%；`e10_qwen_online_guarded_screen/` |
| E17 | interval=4 + runtime route，0.5 continue threshold | 31.433827 | K9 过多，未达 gate，raw 已移入回收站 |
| E18 | 相同 predictor，成本迟滞 6.0 | 27.624857 | 4/4 valid；比 screen fixed K6 低 1.352%；`e18_qwen_unified_margin600_screen/` |
| E19 | E18 正式 gate | **25.451257** | 24/24 valid；通过；`e19_qwen_unified_guarded_gate/` |

E18 profile 的 452 个可观测 trial 中，prediction/observed mean 为
`0.906309 / 0.918142`，bias `-0.011833`，没有复现 trained predictor 的乐观方向；87 个边界
均在 K6 停止，K histogram 为 `{0:1,1:1,2:1,4:3,6:87}`。采样边界上的 entropy
factor mean 为 `0.977886`，runtime cached route mass mean 为 `0.769769`，本轮健康 cache 下
route factor mean 为 `1.0`。

E19 对 branch fixed K6 `26.090690` 改善 `0.639433 ms/token`（`-2.451%`），比历史主线
`26.959701` 低 `5.595%`，比 `27.498895` hard gate 低 `7.446%`。

### 3.2 DeepSeek，1×64 gate

| ID | 变化 | TPOT ms/token | 结论 |
|---|---|---:|---|
| E08 | 初版全 token 三信号 | 24.197360 | predictor overhead 过高，raw 已移入回收站 |
| E09 | 只在 K4 取 full overlap | 24.207096 | full route copy 仍贵，raw 已移入回收站 |
| E10 | E09 正式复验 | 26.005052 | 未达 gate，raw 已移入回收站 |
| E11 | 强制 cold-start K4 | 29.032121 | 无收益，代码已回退，raw 已移入回收站 |
| E12 | stop margin 0.2 | 23.543883 | 未达 gate，raw 已移入回收站 |
| E13 | 只采 4 个 route layer | 23.792415 | 仍有 graph route-copy 代价，代码已回退，raw 已移入回收站 |
| E14 | 改复用 runtime route metadata | 22.801777 | 接近但未过 hard gate，raw 已移入回收站 |
| E15 | runtime route 仅在边界记录 | 23.403507 | 每轮边界仍偏贵，raw 已移入回收站 |
| E16 | 边界信号 interval=4 | **19.477448** | 1/1 valid；通过；`deepseek_e16_sampled_signal_gate/` |

E16 的 55 个可观测 trial 中，prediction/observed mean 为 `0.914066 / 0.963636`，bias
`-0.049570`；10 次 K4 边界均继续，K histogram `{5:1,6:9}`。三个采样点的 runtime cached
route mass 平均 `0.719334`；entropy/route factor mean 均为 `1.0`，说明本轮由 online history
与 latency cost 主导，两个 guard 在健康区间保持中性，但 unit test 覆盖异常信号下的乘法降权。

E16 对同 workload fixed K4 `24.213210` 改善 `4.735762 ms/token`（`-19.559%`），比历史
`22.119000` 低 `11.942%`，比 `22.561380` hard gate 低 `13.669%`。该 workload 只有一个
request，收益百分比不能外推为稳定生产收益。

## 4. 复现与分析

Qwen 正式 gate：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 44200 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e19_qwen_unified_guarded_gate
```

DeepSeek 正式 gate（刻意不加外层 `taskset`）：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases model_free \
  --gpu 0 --dist-port-base 43920 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e07_gate/fixed_k4/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e16_sampled_signal_gate
```

信号分析：

```bash
python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/e18_qwen_unified_margin600_screen/model_free \
  --output \
  results/model_free_dynamic_k_optimization_20260906/e18_qwen_unified_margin600_screen/model_free_analysis.json

python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e16_sampled_signal_gate/model_free \
  --output \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e16_sampled_signal_gate/model_free_analysis.json
```

每个 gate 根目录保留 `commands.json`、原子 `runner.status.json`、`comparison.json`；case 目录
保留完整 `command.txt`、log、rows 与 summary。driver 现在也会在启动前验证外部 baseline
summary 存在，避免路径拼错后白跑 GPU。

## 5. 正确性、回归与清理

定向回归覆盖统一三信号计算、相对 entropy history、censored online update、四边界采样复用、
runtime route weight 聚合、segment/普通 metadata 接线、两模型 TOML/benchmark preset、analyzer
和 runner：

```text
134 passed, 4 subtests passed
```

`compileall`、`git diff --check` 与文档目标存在性检查均通过。维护 suite 为
`658 passed, 7 skipped, 8 deselected, 7 subtests passed`；raw broad suite 为
`681 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`，8/33 均与主线已分类历史指纹
同名，没有新增失败。

E08--E15 DeepSeek 与 E17 Qwen 共 9 个被有效 E16/E18/E19 取代且未达 gate 的 raw 目录已通过
`gio trash` 移入可恢复回收站。代码中 E11 cold-start、E13 route-layer sampling 均已回退，
没有把失败机制留在最终 profile；指标和失败原因保留在上表。

## 6. 节点决策

接受 `online_guarded` 为 Qwen 与 DeepSeek 共用的最终 training-free 算法。两模型均不加载
acceptance/verify-cost checkpoint，不收集训练数据；Qwen/DeepSeek 正式 gate 均通过且不慢于
各自固定 K 对照。

继续保持两个 profile 为 opt-in，不修改生产 `auto`。原因是 DeepSeek 正式口径仍只有一个
request，而当前提交的目标是交付可复现、性能达标的统一算法，不以单点结果替换已经过更多
主线验证的 fixed K 默认。
