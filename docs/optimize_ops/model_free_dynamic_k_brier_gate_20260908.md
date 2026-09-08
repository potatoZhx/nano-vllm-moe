# Training-Free Dynamic-K：Brier Acceptance Expert Gate（2026-09-08）

## 1. 结论

online/logits acceptance expert 的选择从 cumulative MAE 改为 cumulative Brier score。Brier 是
二元概率预测的 proper scoring rule，与 dynamic-K 的 expected-output/expected-TPOT 概率语义
一致；MAE 面对 0/1 outcome 会偏好更极端的预测。新 gate 仍然完全 training-free、request-local、
严格因果且没有阈值：

```text
L_online += (alpha_online - accepted_outcome)^2
L_logits += (alpha_logits - accepted_outcome)^2
alpha_base = alpha_logits if L_logits <= L_online else alpha_online
```

冷启动仍保留 logits/entropy 信号。只有已完成 verify 且真正采样了新 logits/route signal 的
accepted prefix 和首次拒绝参与 loss；拒绝后的不可观测 suffix 与复用旧 guard 的边界不参与。
route acceptance gate 继续使用 MAE，route-conditioned verify-cost gate 也继续使用毫秒 MAE：
这两个量分别比较概率 guard 的保守损失与实际 latency 误差，不在没有证据时机械改动。

Qwen 与 DeepSeek 继续使用同一套 K1..9 / verify bucket 2..10 controller，没有模型、cache ratio、
GPU、服务器或 workload 分支。按用户要求，本节点只跑单向 sweep，不跑反序。

## 2. 性能结果

fixed oracle 均来自相同服务器、相同数据切片和系统设置下已有的完整 forward K1..9 sweep。
Qwen 是 MMLU-Pro offset 8、8 请求 × 128 output；DeepSeek 是 offset 0、16 请求 × 64 output。

| 模型 / 实际 cache ratio | Brier dynamic TPOT | forward fixed oracle | delta | 相对 MAE gate | 5% gate |
|---|---:|---:|---:|---:|---:|
| Qwen / 0.1015625 | 47.811194 | K1，48.145716 | **-0.694810%** | **-1.276283%** | 通过 |
| Qwen / 0.203125 | 36.624959 | K2，38.801969 | **-5.610564%** | +0.336280% | 通过 |
| Qwen / 0.296875 | 29.836420 | K3，29.111887 | **+2.488790%** | **-1.589400%** | 通过 |
| DeepSeek / 0.09375 | 48.141641 | K1，47.322794 | **+1.730343%** | **-2.057565%** | 通过 |
| DeepSeek / 0.203125 | 39.492858 | K1，40.139344 | **-1.610605%** | **-1.479860%** | 通过 |
| DeepSeek / 0.296875 | 36.329251 | K2，35.662728 | **+1.868964%** | **-2.199564%** | 通过 |

六个 cell 全部通过 5% fallback，4 个在 ±2% 内，2 个快于 forward oracle。相对上一提交的 MAE
gate，5/6 cell 更快；唯一回退是 Qwen 20% 的 0.123 ms / 0.336%。六 cell 等权几何 delta 从
MAE gate 的正回退收窄为 **-0.344318%**，即整体略快于对应 forward oracle。

结果路径：

```text
results/model_free_dynamic_k_optimization_20260908/
  e151_qwen_mmlu8_capacity030_brier_gate_candidate/
  e152_deepseek_mmlu16_capacity010_030_brier_gate_candidate/
  e153_qwen_mmlu8_capacity010_020_brier_gate_candidate/
```

Qwen 30% 与 DeepSeek 三档并行使用 GPU 2/GPU 0，CPU 资源不重叠；Qwen 10%/20% 随后仍按
ratio 正向顺序运行。没有同一模型的并发 benchmark，也没有反序结果。

代表性命令：

```bash
# Qwen；E151 运行 0.3，E153 运行 0.1,0.2
CUDA_VISIBLE_DEVICES=2 taskset --cpu-list 64-96 env PYTHONPATH=. \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto --optimized-config k9_model_free_boundary \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 8 --sample-offset 8 --output-lens 128 \
  --decode-driver generate --collect-profile true --engine-profile true \
  --engine-profile-cuda-sync false --save-profile-json true \
  --save-token-ids true --save-text true --reset-seed-after-warmup true \
  --warmup-verify-buckets true --cache-ratios 0.1,0.2 \
  --fail-fast true --fail-on-output-validation-error true \
  --skip-existing false --seed 20260719 --dist-port-base 45000 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e153_qwen_mmlu8_capacity010_020_brier_gate_candidate

# DeepSeek
CUDA_VISIBLE_DEVICES=0 env PYTHONPATH=. \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto --optimized-config deepseek_v2_lite_model_free_k9 \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 16 --sample-offset 0 --output-lens 64 \
  --max-input-tokens 448 --max-num-batched-tokens 512 --max-model-len 512 \
  --decode-driver generate --collect-profile true --engine-profile true \
  --engine-profile-cuda-sync false --save-profile-json true \
  --save-token-ids true --save-text true --reset-seed-after-warmup true \
  --warmup-verify-buckets true --cache-ratios 0.1,0.2,0.3 \
  --reset-profile-before-request true --fail-fast true \
  --fail-on-output-validation-error true --skip-existing false \
  --seed 20260719 --dist-port-base 44000 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e152_deepseek_mmlu16_capacity010_030_brier_gate_candidate
```

## 3. Predictor 准确性与 action 覆盖

`online/logits/base Brier` 只统计 fresh-signal 可观测 outcome；selected bias 统计 controller 实际
采用预测的全部可观测 prefix。Brier gate 的实际 logits 使用率随请求内 loss 自适应。

| 模型 / ratio | online Brier | logits Brier | selected-base Brier | logits 使用率 | 最终 selected bias |
|---|---:|---:|---:|---:|---:|
| Qwen / 0.1015625 | 0.227506 | **0.215814** | 0.219610 | 83.3% | -0.089833 |
| Qwen / 0.203125 | 0.154205 | **0.144007** | 0.150106 | 67.4% | -0.036428 |
| Qwen / 0.296875 | 0.102638 | **0.095825** | 0.099205 | 66.2% | -0.036486 |
| DeepSeek / 0.09375 | 0.208086 | **0.198181** | 0.205561 | 68.9% | -0.084836 |
| DeepSeek / 0.203125 | 0.199584 | **0.179183** | 0.188661 | 83.0% | -0.055660 |
| DeepSeek / 0.296875 | **0.125577** | 0.127120 | 0.126607 | 64.4% | -0.048345 |

六档最终 selected bias 仍全部为负，没有恢复 trained predictor 的乐观长-K 风险。除 DeepSeek
30% 外 logits expert 的 hindsight Brier 都更低；该 cell 的 gate 仍在前序 loss 支持时使用
logits，而不是读取完整请求的未来 hindsight winner。

实际 action 并未退化为固定 K：Qwen 20%/30% 分别覆盖 K1..9 中的 9/8 个正整数 action，
DeepSeek 20%/30% 均覆盖 6 个正整数 action；低容量自然主要收缩到 K1，同时仍探测更长
bucket。这说明
收益不是来自人为限制候选集合。

每个结果目录都包含由 `scripts/analyze_model_free_dynamic_k.py` 生成的
`*_analysis.json`，保存 acceptance、draft/verify cost、route workload、bucket 与 action 的完整
准确性明细。

## 4. 历史约 20 ms workload

E154 复验 DeepSeek `per_layer_slots`、42/64 cache slots、1 请求 × 64 output，Brier gate 为
21.859521 ms，较 MAE gate E147 的 23.114 ms 改善约 5.43%。但它仍比该轮高方差 hindsight
K8=17.829 ms 慢约 22.6%，不满足严格 5% gate；继续作为负面诊断，不对单 prompt 特调。

```text
results/model_free_dynamic_k_optimization_20260908/
  e154_deepseek_per_layer_brier_gate_candidate/
```

## 5. 实现、验证与决策

- request reset 新增 online/logits Brier sum；原 MAE sum 继续输出，便于同时评估概率校准与绝对
  偏差。
- gate 使用累计 Brier sum；比较双方观测数相同，因此无需除法、学习率或容差。
- profile 显式记录两个 Brier score 以及 `model_free_acceptance_logits_gate_loss=brier`。
- analyzer 已在上一节点输出各 expert Brier/ECE；本节点无需增加模型或 benchmark 配置。

提交前执行：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_model_free_dynamic_k_runner.py \
  tests/test_file_config.py tests/test_eval_tpot_config.py \
  tests/test_spec_engine_flow.py \
  tests/test_analyze_model_free_dynamic_k.py \
  tests/test_model_free_dynamic_k_capacity_matrix.py
```

结果：`132 passed, 4 subtests passed in 4.32s`。相关模块 `py_compile` 与
`git diff --check` 也通过。

接受 Brier gate 作为新的 opt-in shared dynamic-K 默认：主容量合同 6/6 通过、5/6 cell 相对 MAE
gate 更快、六 cell 几何性能略优于 forward oracle，且 predictor 保持保守。生产 `auto` 继续为
Qwen fixed K6 / DeepSeek fixed K4。
