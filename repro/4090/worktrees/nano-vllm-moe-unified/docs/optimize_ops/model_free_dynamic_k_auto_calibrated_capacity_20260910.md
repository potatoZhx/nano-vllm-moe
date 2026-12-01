# Model/cache 自动校准与完整容量准入（2026-09-10）

## 1. 结论

本节点把 training-free 校准从单个实验接入完整 capacity matrix，并用未参与校准的请求验证
Qwen、DeepSeek 的低/中/高容量和各自 production 默认最大 ratio。两模型继续运行同一套
continuous K=1..9 joint controller；不同 model/cache cell 只允许从 observable-prefix pilot
自动生成 prior alpha/weight/signal interval，不允许按测试 TPOT 手调。

forward-only 结果如下。`fixed control` 是此前完整 K1..9 curve 确定的候选，并在新请求切片上
重跑；存在漂移迹象的 cell 同时补跑额外候选，表内取本次实际最快者。

| model | actual ratio (slots) | fixed control | dynamic TPOT | delta | 5% gate |
|---|---:|---:|---:|---:|---:|
| Qwen | 0.1015625 (13/128) | K1 46.193543 | 47.649932 | +3.152799% | pass |
| Qwen | 0.203125 (26/128) | K2 34.965901 | 34.941983 | -0.068403% | pass |
| Qwen | 0.296875 (38/128) | K6 29.561817 | 28.327001 | -4.177063% | pass |
| Qwen default max | 0.3125 (40/128) | K4 27.009273 | 27.700802 | +2.560337% | pass |
| DeepSeek | 0.09375 (6/64) | K1 49.941985 | 50.994396 | +2.107266% | pass |
| DeepSeek | 0.203125 (13/64) | K1 41.465207 | 42.863130 | +3.371316% | pass |
| DeepSeek | 0.296875 (19/64) | K1 37.357247 | 38.990430 | +4.371797% | pass |
| DeepSeek default max | 0.65625 (42/64) | K2 23.479238 | 23.538785 | +0.253614% | pass |

Qwen 四点、DeepSeek 四点与全部八点的等权几何 delta 分别为
`+0.324774%/+2.514423%/+1.413689%`；最差单点为 `+4.371797%`。这不是把 dynamic K 约束到
手工 endpoints：正 action 横跨 K1..9；低容量自然集中到短 draft，高容量自动扩展到长 draft。

DeepSeek 默认容量的固定最优也不是 K1：同轮 K1/K2/K4 为
25.371940/23.479238/24.414839 ms，dynamic 与 K2 只差 0.253614%。此前同容量
`per_layer_slots` 1x64 的 E188 又测得 dynamic/K3 为 23.213689/24.730626 ms
（-6.133842%）。因此默认 ratio 同时覆盖多请求 MMLU-Pro 和用户要求保留的历史约 20 ms
单请求负载。

## 2. 自动校准链路

新增 `scripts/calibrate_model_free_dynamic_k_matrix.py`。它递归读取一个或多个 pilot/matrix
结果，忽略 fixed-K profile，按 profile 内记录的实际 rounded cache ratio 分组，再逐 cell 调用
已有 request-leave-one-out empirical-Bayes calibrator。输出布局为：

```text
<root>/<model_family>/slots_NNN_ratio_0pXXXXXX/
  controller_calibration.json
  controller_calibration.toml
<root>/<model_family>_calibrations.json
```

`scripts/run_model_free_dynamic_k_capacity_matrix.py --controller-calibration-root <root>` 对每个
cell 用同一 model/rounded-slots identity 解析 artifact，并交给 child optimization runner 做
model type、cache ratio、max draft length 和 schema 校验。缺少任一 cell artifact 时在启动 GPU
实验前 fail fast；artifact 只应用于 dynamic case，不污染 fixed controls。

单 cell calibrator 现在拒绝少于两个 request profile，防止单请求 leave-one-out 退化为使用
自身结果的泄漏。整个流程仍不训练模型、不拟合 route/cost 权重，只从 accepted prefix 和首次
rejection 的可观测 Bernoulli outcome 选择 prior；测试请求不参与校准。

本次 E190 自动产物为：

| model | actual ratio | requests / trials | alpha | weight | interval |
|---|---:|---:|---:|---:|---:|
| Qwen | 0.1015625 | 8 / 605 | 0.721947 | 32 | 3 |
| Qwen | 0.203125 | 8 / 751 | 0.855718 | 32 | 3 |
| Qwen | 0.296875 | 8 / 798 | 0.895494 | 32 | 3 |
| Qwen | 0.3125 | 8 / 708 | 0.899154 | 32 | 3 |
| DeepSeek | 0.09375 | 16 / 662 | 0.649321 | 32 | 3 |
| DeepSeek | 0.203125 | 16 / 659 | 0.785606 | 32 | 3 |
| DeepSeek | 0.296875 | 16 / 652 | 0.806279 | 32 | 3 |
| DeepSeek | 0.65625 | 16 / 763 | 0.928665 | 32 | 3 |

`depth_safe_hedge`、`joint_work` 和 active route-cost gate 是同一算法配置，不是校准搜索项。

## 3. Route/reroute 信号与组件准确性

acceptance 链对 `online/logits/route` 做同 token/depth 的 paired Brier regret；route expert 明确
消费 draft route overlap/novelty。verify-cost 链按 bucket 同时建模 CPU route work、weighted
route work、unique miss work 和 actual effective reroute gap work。两条链都只有在 request-local
paired one-SE accuracy gate 通过后才能改变 fallback prediction。

| model / ratio | acc bias | acc Brier | verify base MAE | joint route/reroute MAE | improvement |
|---|---:|---:|---:|---:|---:|
| Qwen / 0.1015625 | -0.025320 | 0.206842 | 5.866727 | 5.716899 | 2.55% |
| Qwen / 0.203125 | -0.006516 | 0.123585 | 8.549806 | 7.546197 | 11.74% |
| Qwen / 0.296875 | -0.022786 | 0.081968 | 7.171055 | 6.542870 | 8.76% |
| Qwen / 0.3125 | -0.021601 | 0.076657 | 7.291512 | 6.985215 | 4.20% |
| DeepSeek / 0.09375 | +0.004201 | 0.235230 | 4.824728 | 4.775381 | 1.02% |
| DeepSeek / 0.203125 | +0.006055 | 0.200550 | 6.488197 | 5.653607 | 12.86% |
| DeepSeek / 0.296875 | +0.000111 | 0.191396 | 5.806651 | 5.337686 | 8.08% |
| DeepSeek / 0.65625 | -0.016516 | 0.070449 | 5.493145 | 4.554094 | 17.09% |

八个 cell 的 joint route/reroute cost MAE 全部优于 history base。acceptance bias 最大绝对值
为 0.025320，没有出现旧 predictor 的系统性乐观偏差；DeepSeek 10%--30% 的偏差接近零。

## 4. 数据隔离、fixed 证据与实验路径

低容量 Qwen pilot 来自 E151/E153 的 offset 0--7，验证 E191--E193 使用 offset 16--23；
DeepSeek pilot 来自 E152 的 offset 0--15，验证 E194--E196 使用 offset 16--31。默认 ratio pilot
来自 E182/E183 的早期切片，Qwen E189 与 DeepSeek E197 也使用不重叠的 offset 16 起始切片。

已有 E151--E153、E182--E183 的完整 forward K1..9 curves 用来限定 fixed 候选；新 disjoint
切片没有机械重跑每个明显劣势 K，而是重跑历史 oracle 和漂移候选。Qwen 30% 的 K6 在新切片
反超历史 K3；DeepSeek 20%/30% 的 K1 反超历史 K2，表明本文没有预设 ratio→fixed-K。
严格地说，表中是“本次已测最佳 fixed control”，不是对新切片九个 action 的 hindsight 全扫描；
完整旧曲线和新候选共同构成准入证据，避免为了 hindsight oracle 反复顺序运行并放大服务器漂移。

结果根目录：

- 自动校准与 E190 dry-run：
  `results/model_free_dynamic_k_optimization_20260910/e190_safe_matrix_calibrations/`、
  `results/model_free_dynamic_k_optimization_20260910/e190_safe_matrix_dry_run/`；
- Qwen 10%/20%/30% disjoint：E191/E192/E193；默认最大 ratio：E189；
- DeepSeek 10%/20%/30% disjoint：E194/E195/E196；默认最大 ratio MMLU-Pro：E197；
- DeepSeek 默认最大 ratio `per_layer_slots`：E188；
- 每个 dynamic 目录的 `model_free_analysis.json` 保存 acceptance/cost/bucket/action 准确性，
  根目录的 `comparison.json` 保存同轮 TPOT gate 与 artifact path。

完整路径均位于
`results/model_free_dynamic_k_optimization_20260910/<experiment>/`。

## 5. 复现命令

```bash
python scripts/calibrate_model_free_dynamic_k_matrix.py \
  --model-family qwen \
  --output-root results/model_free_dynamic_k_optimization_20260910/e190_safe_matrix_calibrations \
  results/model_free_dynamic_k_optimization_20260908/e153_qwen_mmlu8_capacity010_020_brier_gate_candidate \
  results/model_free_dynamic_k_optimization_20260908/e151_qwen_mmlu8_capacity030_brier_gate_candidate \
  results/model_free_dynamic_k_optimization_20260910/e182_qwen_joint_default_ratio_oracle

python scripts/calibrate_model_free_dynamic_k_matrix.py \
  --model-family deepseek \
  --output-root results/model_free_dynamic_k_optimization_20260910/e190_safe_matrix_calibrations \
  results/model_free_dynamic_k_optimization_20260908/e152_deepseek_mmlu16_capacity010_030_brier_gate_candidate \
  results/model_free_dynamic_k_optimization_20260910/e183_deepseek_joint_default_ratio_mmlu_oracle

python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.10,0.20,0.30 \
  --controller-calibration-root \
    results/model_free_dynamic_k_optimization_20260910/e190_safe_matrix_calibrations \
  --paired-repeats 1 --warmup-verify-buckets \
  --output-root results/model_free_dynamic_k_calibrated_matrix
```

matrix runner 自动补入 Qwen 0.3125 与 DeepSeek 0.65625；不需要把默认 ratio 再写入 CLI。
E191--E197 为节省固定曲线重复时间使用 direct optimization runner，完整命令和参数保存在各
`runner.status.json`/`environment.json`，统一固定 16 个 CPUInfer expert threads、real verify
bucket 2..10 warmup、forward-only、输出有效性检查。

## 6. 验证与边界

新增测试覆盖跨 ratio 自动分组、fixed profile 过滤、rounded-slot 路径、per-cell 注入、单请求
泄漏拒绝和缺失 artifact fail-fast。production `auto` 在本节点仍保持上一版 route-work；本提交
只接受自动校准基础设施和完整容量性能证据。下一独立提交再把已经通过的 joint safe controller
及默认 ratio 校准值晋级到两模型 `auto`，避免把未测配置变化混入同一节点。

提交前相关扩展 suite 为 `150 passed, 4 subtests passed in 4.62s`；校准/matrix 专项为
`17 passed in 0.09s`，`compileall` 与 `git diff --check` 通过。无筛选仓库级 pytest collection
仍会触发既有 `archive/tests_adhoc` import-time 运行，并有两个旧测试依赖已经不存在的
benchmark module；它们没有被误记为通过，也不属于本节点回归。
