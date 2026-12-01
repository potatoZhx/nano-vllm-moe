# Training-Free Dynamic-K：Brier Gate 未见请求切片验证（2026-09-08）

## 1. 结论

冻结 `d05c728` 的共享 Brier dynamic-K 算法后，将请求换成未参与该节点性能选择的 MMLU-Pro
切片：Qwen offset 16--23，DeepSeek offset 32--47。两个模型只运行一次正向 dynamic；不做
反序，不调整任何 predictor、cost、cache 或 length 参数。

| 模型 / 实际 ratio | workload | dynamic TPOT | 完整 forward K1..9 oracle | delta | 5% gate |
|---|---|---:|---:|---:|---:|
| Qwen / 0.203125 | offset 16，8×128 | 34.852330 | K3，34.260810 | **+1.726522%** | 通过 |
| DeepSeek / 0.203125 | offset 32，16×64 | 41.152833 | K1，41.481699 | **-0.792798%** | 通过 |

两 cell 等权几何 delta 为 **+0.458965%**，都处于 5% fallback 内。最优 fixed K 在 Qwen 为
K3、DeepSeek 为 K1，验证按完整曲线取 oracle，没有把某个 K 预设为所有 workload 的最优值。

## 2. 完整 fixed 曲线

TPOT 单位为 ms/token：

| 模型 | K1 | K2 | K3 | K4 | K5 | K6 | K7 | K8 | K9 | dynamic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen | 36.487 | 34.867 | **34.261** | 38.208 | 37.920 | 38.555 | 38.531 | 41.414 | 40.366 | 34.852 |
| DeepSeek | **41.482** | 42.802 | 45.106 | 49.683 | 52.675 | 56.575 | 61.620 | 70.140 | 74.114 | **41.153** |

Qwen K1..9 来自先前同设置 E134 forward repeat。DeepSeek 先前 E136 只覆盖 K1..6；本节点
E157 仅补跑缺失的 K7/K8/K9 forward，没有重跑已有 K，也没有把 partial runner 生成的
K7--K9 局部 oracle 当作全局 oracle。合并后 K1 仍是 DeepSeek 完整 K1..9 的实测最优值。

DeepSeek K7/K8/K9 的 p90 分别包含明显的长尾（K7 中还有单请求 140.263 ms）；这进一步说明
大 K 在低容量时不稳，但不把长尾用于修改共享算法。dynamic 仍实际探测到 K9，而后依据在线
成本和接受率收缩。

## 3. Predictor 与成本模型准确性

| 模型 | online/logits/base Brier | logits 使用率 | selected bias / MAE | route-cost MAE | 改善 |
|---|---:|---:|---:|---:|---:|
| Qwen | 0.115431 / 0.107220 / 0.112620 | 58.5% | -0.053790 / 0.248862 | 12.496→10.646 ms | 14.80% |
| DeepSeek | 0.220236 / 0.207505 / 0.216059 | 75.0% | -0.039623 / 0.385250 | 12.514→11.315 ms | 9.58% |

两个切片的最终 selected acceptance bias 都为负，继续避免乐观长-K。logits expert 在两个模型
的未见请求上都有更低 hindsight Brier，但实际 gate 仍只读取严格前序 outcome。route signal
在两个切片都降低 verify-cost MAE，因此 logits 与路由两类 richer signal 均被实际使用。

Qwen 实际 action 覆盖 K1/K2/K3/K4/K5/K7/K8/K9，DeepSeek 覆盖
K1/K2/K3/K5/K9；不是固定 K，也没有被人为限制为两个端点。

## 4. 命令与结果路径

Dynamic 结果：

```text
results/model_free_dynamic_k_optimization_20260908/
  e155_qwen_disjoint_offset16_brier_gate/
  e156_deepseek_disjoint_offset32_brier_gate/
```

两个目录均含原始 request rows/profile，以及 `model_free_analysis.json`。

补齐 DeepSeek fixed K7--K9：

```text
results/model_free_dynamic_k_optimization_20260908/
  e157_deepseek_disjoint_offset32_fixed_k7_k9_forward/
```

执行命令：

```bash
# Qwen dynamic
CUDA_VISIBLE_DEVICES=2 taskset --cpu-list 64-96 env PYTHONPATH=. \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto --optimized-config k9_model_free_boundary \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 8 --sample-offset 16 --output-lens 128 \
  --decode-driver generate --collect-profile true --engine-profile true \
  --engine-profile-cuda-sync false --save-profile-json true \
  --save-token-ids true --save-text true --reset-seed-after-warmup true \
  --warmup-verify-buckets true --cache-ratios 0.2 \
  --fail-fast true --fail-on-output-validation-error true \
  --skip-existing false --seed 20260719 --dist-port-base 47000 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e155_qwen_disjoint_offset16_brier_gate

# DeepSeek dynamic：同一参数，仅换模型与请求切片
CUDA_VISIBLE_DEVICES=0 env PYTHONPATH=. \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto --optimized-config deepseek_v2_lite_model_free_k9 \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 16 --sample-offset 32 --output-lens 64 \
  --max-input-tokens 448 --max-num-batched-tokens 512 --max-model-len 512 \
  --decode-driver generate --collect-profile true --engine-profile true \
  --engine-profile-cuda-sync false --save-profile-json true \
  --save-token-ids true --save-text true --reset-seed-after-warmup true \
  --warmup-verify-buckets true --cache-ratios 0.2 \
  --reset-profile-before-request true --fail-fast true \
  --fail-on-output-validation-error true --skip-existing false \
  --seed 20260719 --dist-port-base 48000 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e156_deepseek_disjoint_offset32_brier_gate

# 只补 DeepSeek 缺失的 K7--K9，一次 forward
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen \
  --cases fixed_k7,fixed_k8,fixed_k9 \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --deepseek-dataset-offset 32 --deepseek-output-tokens 64 \
  --cache-ratio 0.2 --gpu 0 --paired-repeats 1 \
  --warmup-verify-buckets --dist-port-base 49000 \
  --output-root results/model_free_dynamic_k_optimization_20260908/\
e157_deepseek_disjoint_offset32_fixed_k7_k9_forward
```

## 5. 决策

接受这组结果作为 `d05c728` Brier gate 的独立请求切片泛化证据。该节点不修改 runtime；所有
输出均为 64/128 tokens、validation 通过。只使用 forward sweep，不声明 order-balanced 统计强度。
生产 `auto` 继续保持 Qwen fixed K6 / DeepSeek fixed K4。
