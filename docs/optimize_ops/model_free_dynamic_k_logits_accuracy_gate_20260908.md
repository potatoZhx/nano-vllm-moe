# Training-Free Dynamic-K：在线 Logits 准确性门控（2026-09-08）

## 1. 结论

在不增加模型、cache ratio、GPU 或 workload 特例的前提下，acceptance predictor 从此前的
`online × entropy` 固定组合改为三层因果在线专家：

```text
alpha_online = request-local censored posterior
alpha_logits = alpha_online * G_entropy
alpha_base = prequential_lower_MAE(alpha_online, alpha_logits)
alpha_route = alpha_base * G_route
alpha_hat = prequential_lower_MAE(alpha_base, alpha_route)
```

每次专家选择只使用当前请求中已经完成 verify 的可观测 prefix；首次拒绝后的 suffix 不计入
loss。logits 与 route 的选择都可在后续证据反转时重新启用，且请求结束即重置。冷启动保留
logits expert，以延续已有 richer-signal 策略；一次改为冷启动 online 的消融性能更差，已拒绝。

Qwen 与 DeepSeek 使用完全相同的公式、先验、信号间隔、K1..9 action space 和 graph bucket
2..10。按用户要求，本节点所有新容量验证只运行一次正向 sweep，不再运行反序；结果属于
single-forward 证据。

## 2. 实现与准确性观测

- engine 为 online-only 与 logits/entropy 两个 expert 记录 request-local cumulative absolute
  error；gate 在形成当前预测前读取历史 loss，verify 完成后才更新，因此不存在未来信息。
- 无新 logits/route signal 的边界沿用最近的已选择 guard，但不计入两个 expert 的对比 loss，
  避免把 stale signal 重复当作独立证据。
- route acceptance expert 仍在选出的 base 上叠加 cache-residency guard；原有 route-conditioned
  verify-cost expert 也保持 active，所以路由信号没有因 logits gate 被删除。
- profile 新增 `model_free_acceptance_online_alpha`、
  `model_free_acceptance_logits_alpha` 和
  `model_free_acceptance_logits_accuracy_gate`，同时输出两个 expert 的 request-local MAE、signal
  count 与 gate-pass count。
- analyzer 与 capacity matrix 新增 online/logits/base/route 的 bias、MAE、Brier、ECE 和实际
  gate action 聚合；旧 trace 会把原 `model_free_online_alpha` 与 base prediction 作为兼容
  fallback。

各 ratio 的 fresh-signal acceptance MAE 与 gate 使用率如下。`base` 是 online/logits 门控后的
expert；最终 selected predictor 在六个 cell 的全可观测 prefix bias 均为负，仍保持保守方向。

| 模型 / 实际 ratio | online MAE | logits MAE | base MAE | logits 使用率 | route 使用率 | 最终 selected bias |
|---|---:|---:|---:|---:|---:|---:|
| Qwen / 0.1015625 | 0.411313 | 0.413768 | 0.413553 | 53.8% | 17.8% | -0.064189 |
| Qwen / 0.203125 | 0.291794 | 0.293088 | 0.293829 | 60.5% | 16.6% | -0.057996 |
| Qwen / 0.296875 | 0.203531 | 0.207054 | 0.205253 | 40.7% | 21.4% | -0.042318 |
| DeepSeek / 0.09375 | 0.470778 | **0.445661** | 0.449812 | 74.3% | 46.8% | -0.143109 |
| DeepSeek / 0.203125 | **0.321885** | 0.323845 | 0.322414 | 51.6% | 26.1% | -0.042100 |
| DeepSeek / 0.296875 | **0.317853** | 0.328946 | 0.329855 | 56.5% | 41.4% | -0.042732 |

门控比例在两个模型和三个容量间自然变化，证明决策不是 ratio→expert 或 model→expert 的
静态表。由于这是 prequential follow-the-lower-loss，混合 expert 的事后总 MAE 不保证严格
小于两个单 expert 的 hindsight minimum；它保证的是当前 action 不读取当前 outcome。

route-conditioned verify-cost 在 Qwen 20%/30% 将 step-aligned MAE 从
15.173→13.431 / 12.593→11.023 ms，在 DeepSeek 10%/20%/30% 从
17.695→16.855 / 11.885→11.410 / 14.798→13.229 ms。Qwen 10% 的 shadow MAE
12.013→12.060 ms 略差 0.39%；已有 cost accuracy gate 会在 loss 落后时回退 base，不要求
route correction 每个 cell 都生效。

分析结果路径：

```text
results/model_free_dynamic_k_optimization_20260908/
  e148_deepseek_mmlu16_capacity010_030_logits_gate_candidate/
    analysis_ratio1000.json
    analysis_ratio2000.json
    analysis_ratio3000.json
  e150_qwen_mmlu8_capacity010_030_logits_gate_candidate/
    analysis_ratio1000.json
    analysis_ratio2000.json
    analysis_ratio3000.json
```

## 3. 性能验证

### 3.1 Qwen

Qwen 使用 MMLU-Pro offset 8、8 请求 × 128 output、GPU 2、CPU 64--96。fixed oracle 来自相同
请求切片和系统设置的完整 K1..9 forward repeat；新 dynamic 只运行单向 sweep。

| 实际 cache ratio | dynamic TPOT | forward fixed oracle | delta | 5% gate |
|---:|---:|---:|---:|---:|
| 0.1015625 | 48.429289 | K1，48.145716 | **+0.588990%** | 通过 |
| 0.203125 | 36.502209 | K2，38.801969 | **-5.926913%** | 通过 |
| 0.296875 | 30.318299 | K3，29.111887 | **+4.144056%** | 通过 |

结果：

```text
results/model_free_dynamic_k_optimization_20260908/
  e150_qwen_mmlu8_capacity010_030_logits_gate_candidate/
```

执行命令：

```bash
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
  --warmup-verify-buckets true --cache-ratios 0.1,0.2,0.3 \
  --fail-fast true --fail-on-output-validation-error true \
  --skip-existing false --seed 20260719 --dist-port-base 42000 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e150_qwen_mmlu8_capacity010_030_logits_gate_candidate
```

### 3.2 DeepSeek

DeepSeek 使用 MMLU-Pro offset 0、16 请求 × 64 output、K1..9。fixed oracle 是 E144/E145 同日
单向完整 sweep 的逐容量最优值；最优 K 随容量从 K1/K1 变为 K2。

| 实际 cache ratio | dynamic TPOT | forward fixed oracle | delta | 5% gate |
|---:|---:|---:|---:|---:|
| 0.09375 | 49.152996 | K1，47.322794 | **+3.867484%** | 通过 |
| 0.203125 | 40.086075 | K1，40.139344 | **-0.132709%** | 通过 |
| 0.296875 | 37.146308 | K2，35.662728 | **+4.160030%** | 通过 |

结果：

```text
results/model_free_dynamic_k_optimization_20260908/
  e148_deepseek_mmlu16_capacity010_030_logits_gate_candidate/
```

六个模型/容量 cell 都满足允许的 5% fallback；其中两个快于对应 forward oracle。新算法没有
针对某个 cell 调参，且保留完整 logits 与路由信号。

## 4. 历史约 20 ms workload 与拒绝消融

DeepSeek `per_layer_slots`、42/64 cache slots、1 请求 × 64 output 的 E147 使用最终冷启动规则，
TPOT 为 23.114 ms，较 E143 的 forward dynamic 24.891 ms 有改善，但仍慢于高方差的单请求
hindsight K8=17.829 ms。该 workload 不满足严格 5% oracle gate，继续作为负面泛化诊断；不为
单个 prompt 加模型/容量特例。

两个机制消融也保留：

- E146 将 entropy gamma 设为 0，得到 19.696 ms；一次采样虽快，但删除 logits 信号与用户优先
  方向冲突，且低容量多请求上 logits expert 有实际收益，未采用。
- E149 把 logits gate 冷启动改为 online，得到 24.399 ms，比最终冷启动 logits 的 E147 更差，
  已回退。

路径：

```text
results/model_free_dynamic_k_optimization_20260908/
  e146_deepseek_per_layer_entropy_gamma0_screen/
  e147_deepseek_per_layer_logits_gate_candidate/
  e149_deepseek_per_layer_logits_gate_online_cold/
```

## 5. 验证与决策

定向测试：

```bash
PYTHONPATH=. /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_model_free_dynamic_k_runner.py \
  tests/test_file_config.py tests/test_eval_tpot_config.py \
  tests/test_spec_engine_flow.py \
  tests/test_analyze_model_free_dynamic_k.py \
  tests/test_model_free_dynamic_k_capacity_matrix.py
```

结果：`132 passed, 4 subtests passed in 5.05s`。其中直接修改模块的核心子集为
`55 passed, 4 subtests passed in 3.41s`。相关模块 `py_compile` 与
`git diff --check` 也通过。

接受在线 logits 准确性门控为新的 opt-in model-free dynamic-K 节点：它在六个主要容量 cell
全部满足 5% 合同，使用共享 K1..9 算法，并使 predictor 的各组成专家可直接量化。生产
`auto` 仍保持 Qwen fixed K6 / DeepSeek fixed K4；跨服务器和 GPU 架构证据不足前不晋级。
