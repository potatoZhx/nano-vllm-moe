# Route-work verify 成本：统一 training-free dynamic-K（2026-09-08）

## 1. 结论

Qwen3-30B-A3B 与 DeepSeek-V2-Lite 的 opt-in K1..9 controller 现在使用同一个 route-work
成本特征：

```text
predicted CPU verify work = aligned CPU route ratio * verify token count
```

它没有离线拟合参数，也没有模型名、cache ratio、GPU、服务器或 workload 常量。回归仍在每个
请求内从零开始，严格用已经完成的 verify 更新；原有 cumulative prequential-MAE gate 在
route expert 不优于 base history cost 时自动回退。schema 默认仍是 `ratio`，因此旧行为可复现；
本节点提交时两个共享 K9 experiment profile 显式选择 `token_work`。随后按用户决定，该版本已
晋级两模型 `auto`，见 `model_free_dynamic_k_default_promotion_20260908.md`。

只做 forward 的同代码性能验证为：

| 模型 / workload | dynamic | matching fixed oracle | delta | 5% gate |
|---|---:|---:|---:|---:|
| Qwen / MMLU-Pro offset 24，8×64，ratio 0.2 | 36.375465 ms | K3 37.599063 ms | **-3.254330%** | pass |
| DeepSeek / MMLU-Pro offset 48，16×128，ratio 0.2 | 42.812991 ms | K1 40.796420 ms | **+4.943011%** | pass |

两 cell 等权几何 delta 为 `+0.761014%`，输出 `24/24` 有效。oracle action 来自本分支此前已经
完成的 K1..9 forward 曲线；本节点只在相同代码上重跑对应 K3/K1，没有重新扫描固定曲线，也
没有跑反序。DeepSeek 的余量较小，因此结论严格限定为当前约定的 5% aggregate contract。

## 2. 为什么 ratio 不够

旧 route-cost regression 的输入只有 CPU route ratio。MPC 比较当前 K 与更长候选 K 时，同一份
correction 会加到所有候选上；它能修正整个请求的 verify 偏差，却不能表达“同样 40% CPU
route，在 10 个 verify token 上通常比在 2 个 token 上产生更多 CPU 工作”。这会让较长候选的
verify cost 继续偏乐观。

新特征令 `x = r_cpu * N_verify`。请求内 monotone Welford regression 不变：

```text
slope = max(0, cov(x, residual) / var(x)) * n / (n + prior_weight)
correction = shrunk residual mean + slope * (x - mean(x))
```

correction 仍由已观测 residual 标准差截断。对每个候选 K 独立计算
`N_verify = (K + 1) * batch_size`，因此 continuous MPC 的 K1..9 每个 action 都得到与其 shape
一致的 route correction。`prior_weight=8`、单调约束、clipping 与 accuracy gate 都是既有共享
机制，没有为本次结果新增参数。

## 3. 严格因果离线重放

新增脚本：

```text
scripts/analyze_model_free_route_cost_features.py
```

它按 profile 文件重置状态，只对保存的 step-aligned route signal 做 pre-update prediction，随后
才观察当前 verify outcome；同时重放 `ratio` 和 `token_work`，不训练离线模型。E170 聚合 Brier
时代不同 cache ratio、请求切片与输出长度的最终有效 profiles：Qwen 48 个请求/489 个对齐事件，
DeepSeek 97 个请求/363 个对齐事件。

| 模型 | ratio active MAE | token-work active MAE | 相对变化 |
|---|---:|---:|---:|
| Qwen | 12.481635 ms | 12.013740 ms | **-3.748663%** |
| DeepSeek | 13.546136 ms | 13.396800 ms | **-1.102424%** |

结果保存在：

```text
results/model_free_dynamic_k_optimization_20260908/
  e170_route_token_work_offline/route_cost_feature_analysis.json
```

重放还会近似重算已记录 lookahead target 的 stop signal，但不能反事实恢复未被旧策略选中的全局
target；JSON 因而明确标为 `approximate`，不把 decision flips 当性能结论。GPU 晋级只依据下面
的真实端到端 forward 结果。

## 4. 正序实验与路径

有效目录：

```text
results/model_free_dynamic_k_optimization_20260908/
  e171_qwen_output064_route_token_work_forward_affinity/
  e172_deepseek_output128_route_token_work_forward/
  e173_deepseek_output128_route_token_work_fixed_k1_forward/
  e174_qwen_output064_route_token_work_fixed_k3_forward/
```

每个 `summary.json` 的 `metadata.argv` 保存完整展开参数。dynamic 的代表命令为：

```bash
# Qwen：物理 GPU 2，保持既有 CPU-affinity 比较合同
CUDA_VISIBLE_DEVICES=2 taskset --cpu-list 64-96 env PYTHONPATH=. \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto --optimized-config k9_model_free_boundary \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 8 --sample-offset 24 --output-lens 64 \
  --decode-driver generate --collect-profile true --engine-profile true \
  --engine-profile-cuda-sync false --save-profile-json true \
  --save-token-ids true --save-text true --reset-seed-after-warmup true \
  --warmup-verify-buckets true --cache-ratios 0.2 \
  --fail-fast true --fail-on-output-validation-error true \
  --skip-existing false --seed 20260719 --dist-port-base 50260 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e171_qwen_output064_route_token_work_forward_affinity

# DeepSeek：物理 GPU 1，CPUInfer 自管 NUMA，不加外层 taskset
CUDA_VISIBLE_DEVICES=1 env PYTHONPATH=. \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --engine-config auto --optimized-config deepseek_v2_lite_model_free_k9 \
  --dataset mmlu_pro --request-mode dataset \
  --mmlu-pro-path results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl \
  --num-samples 16 --sample-offset 48 --output-lens 128 \
  --max-input-tokens 448 --max-num-batched-tokens 576 --max-model-len 576 \
  --decode-driver generate --collect-profile true --engine-profile true \
  --engine-profile-cuda-sync false --save-profile-json true \
  --save-token-ids true --save-text true --reset-seed-after-warmup true \
  --warmup-verify-buckets true --cache-ratios 0.2 \
  --reset-profile-before-request true --fail-fast true \
  --fail-on-output-validation-error true --skip-existing false \
  --seed 20260719 --dist-port-base 50270 \
  --output-dir results/model_free_dynamic_k_optimization_20260908/\
e172_deepseek_output128_route_token_work_forward
```

fixed control 分别把 preset 换为 `k6_decode`/`deepseek_v2_lite_fixed_k4`，显式传入
`--max-draft-tokens-values 3/1` 与 `--verify-cuda-graph-bucket-steps 4/2`；其余 workload、GPU、
affinity、warmup 与 seed 不变。

## 5. 组件准确性与 action

`scripts/analyze_model_free_dynamic_k.py` 现在额外报告 route feature mode、feature 均值、
每 feature slope，以及 current/lookahead 两种实际 correction：

| 指标 | Qwen E171 | DeepSeek E172 |
|---|---:|---:|
| selected acceptance bias | -0.049601 | -0.044914 |
| selected acceptance MAE | 0.245081 | 0.423592 |
| selected acceptance Brier | 0.124221 | 0.226696 |
| draft warm cost MAE | 1.713908 ms | 0.437191 ms |
| verify all cost MAE | 9.396459 ms | 6.163795 ms |
| route-cost base MAE | 12.976536 ms | 12.436507 ms |
| route-conditioned MAE | 11.862472 ms | 11.322304 ms |
| route-cost MAE 改善 | 8.59% | 8.96% |

Qwen 实际正 draft action 覆盖 K1/K2/K4/K5/K9，DeepSeek 覆盖
K1/K2/K3/K4/K5/K6/K8/K9；两者使用同一个完整 K1..9 action space，并未被候选列表强制到
少数长度。结束边界产生的 K0 统计不属于 controller 可选 draft length。route 信号只在严格
对齐且 gate 通过时影响 action：Qwen/DeepSeek 分别有 166/167 个 signal decision，其中
119/129 个 gate pass。

## 6. 接口、兼容性与验证

- 新配置 `draft_tpot_model_free_route_cost_feature=ratio|token_work`；全局默认 `ratio`。
- Qwen/DeepSeek 共享 K9 experiment profiles 选择 `token_work`；历史 DeepSeek K6 preset 保留
  `ratio`，作为旧过程方法复现入口。
- trace 与 profile 写入 feature mode/value/token count/slope；benchmark metadata 与 case name
  也保存选择，避免不同算法结果混目录。
- `ratio` 模式保持旧 length-independent 行为；`token_work` 的 legacy
  `slope_ms_per_ratio` 字段按当前 token shape 换算，新的 `slope_ms_per_feature` 是规范字段。

定向测试覆盖 feature scale、ratio 兼容、候选 shape correction、配置/CLI/preset 接线、组件
analyzer 与严格因果离线 replay。扩展 dynamic-K suite 为
`177 passed, 4 subtests passed in 9.15s`；`py_compile` 与 `git diff --check` 也通过。

## 7. 决策与下一步

本节点接受 `token_work` 作为两个 K9 profile 的共同 route-cost 特征：它在跨 cell 因果
重放中同时提高两个模型的组件精度，端到端两模型都满足 5% matching-fixed gate，Qwen 还有
明确收益。该节点完成后又按用户决定晋级生产 `auto`，但 DeepSeek 当前只有 `0.057` 个百分点
的 gate 余量；下一阶段应继续在不同容量/请求上做 forward 验证，并研究由在线数据自动学习
sublinear CPU work scaling，不能据当前单 cell 把 token 数指数或阈值调成模型特例。
