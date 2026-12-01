# DeepSeek Training-Free Dynamic-K 节点（2026-09-06）

状态：有效，性能 gate 通过

对应 commit：`feat(spec): extend training-free dynamic-k to DeepSeek`

## 目标

在不复用 Qwen trained predictor、不收集 DeepSeek 训练数据的前提下，为 DeepSeek-V2-Lite
实现 K4/K6 dynamic policy，并通过 `docs/unified_mainline_plan.md` 的
22.561380 ms/token hard gate。

## 从 analytic signal 转向 online history

DeepSeek 的 26 个物理 MoE layer 能映射到连续 feature row，但 standard-sampling entropy
消融不稳定：`gamma=0.2` 的 prediction mean 只有 0.3157，导致总停 K4；`gamma=0.005`
又把 prediction 推到 0.898 并几乎总走 K6，TPOT 恶化到 27.797 ms/token。

最终 signal 不进入 logit/route extractor，而是按 draft depth `d` 维护带固定先验的在线
posterior mean：

```text
alpha_d = (8 * 0.9 + successes_d) / (8 + observations_d)
```

一轮接受前缀 `m` 时，depth 1..m 记 success；若 `m<K`，只在 depth m+1 记 failure；
首次拒绝后的更深位置不可观测，按 censored data 忽略。K4 边界使用 depth 5/6 各自的
posterior 预测 K6。该路径不计算额外 entropy、不复制逐层 route、不加载 checkpoint。

profile 为 `configs/experiments/deepseek_model_free_dynamic_k.toml`，benchmark preset 为
`deepseek_v2_lite_model_free_k6`。driver 不使用外层 `taskset`，保留 CPUInfer 的 NUMA affinity。

## 实验账本

所有路径相对于：

```text
results/model_free_dynamic_k_optimization_20260906/
```

| ID | 配置 | TPOT ms/token | 结论 / raw path |
|---|---|---:|---|
| E01 fixed | fixed K4 screen | 21.275571 | control；`deepseek_e01_screen/fixed_k4/` |
| E01 analytic | gamma 0.2 + route | 22.492714 | 严重偏保守；负面机制证据保留 |
| E02 | fixed K6 ablation | 20.823217 | 相对 E01 fixed -2.13%；`deepseek_e02_fixed_k6/` |
| E03 | entropy-only gamma 0.005 | 27.797 | 偏乐观、K6 过多；移入回收站 |
| E04 | initial online recent forecast | 24.272848 | future-depth forecast 错误；移入回收站 |
| E05 | depth posterior | 22.122152 | 通过 hard gate；`deepseek_e05_depth_posterior/` |
| E06 | depth posterior zero threshold | 30.371837 | K6 过多；移入回收站 |
| E07 fixed | paired fixed K4 | 24.213210 | 同轮 control variance 偏高；`deepseek_e07_gate/fixed_k4/` |
| E07 dynamic | final K4/K6 | 20.867212 | 正式 gate 通过；`deepseek_e07_gate/model_free/` |

E07 dynamic 为 1/1 valid，decode 47.922 token/s，相对同轮 fixed K4 -13.819%，低于当前主线
21.544278 与历史 hard gate。prediction/observed mean 为 0.902431/0.945455，bias
-0.042524；10 次边界判断均继续，K histogram `{2:1,6:10}`。

E05 是必须保留的 variance 对照：22.122152 ms/token，prediction/observed
0.896337/0.923077，K histogram `{0:1,4:13,6:1}`。单请求不足以证明稳定的 13.8% 收益，
因此本节点只晋级 opt-in profile，不改 DeepSeek `auto` fixed K4。

正式复现：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --gpu 0 --dist-port-base 42920 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e07_gate
```

## 验证与清理

双模型定向 suite 为 `88 passed, 4 subtests passed`；维护 suite 为
`653 passed, 7 skipped, 8 deselected, 7 subtests passed`。raw broad suite 的 8 failures 与
历史完全同名，33 errors 均来自已分类的归档/旧 mock 路径，没有新增 fingerprint。

被修复取代的 `deepseek_e03_entropy_scaled/`、`deepseek_e04_online_history/`、
`deepseek_e06_zero_margin/` 和临时 dry-run 已通过 `gio trash` 移入可恢复回收站；metric 与原因
保留在本文和总进度账本。
