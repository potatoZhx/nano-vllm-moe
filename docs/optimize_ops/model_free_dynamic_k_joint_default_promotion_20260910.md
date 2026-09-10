# Paired-safe joint dynamic-K 晋级默认（2026-09-10）

## 1. 决定

Qwen3-30B-A3B 与 DeepSeek-V2-Lite 的 RTX 4090 `auto` profile 现在默认选择已经冻结并通过
八容量 gate 的 training-free joint controller：

```text
continuous K=1..9 / verify graph buckets 2..10
  acceptance: online + logits + draft-route depth experts
              -> paired Brier one-SE safe admission
  verify cost: history + route work + weighted route work
               + unique misses + effective reroute gap work
              -> per-bucket paired relative-loss one-SE safe admission
  decision: global expected-TPOT graph-bucket MPC
```

两模型使用同一算法、信号、fallback 规则和连续 action space。唯一允许的 controller 差异是由
不接触测试 TPOT 的 observable-prefix calibrator 针对各自默认最大 expert-cache 容量生成的
acceptance prior。没有 trained predictor、verify-cost checkpoint、模型名分支、ratio→K 表或
workload 特例。

## 2. 固定配置

共同算法字段：

| field | Qwen / DeepSeek `auto` |
|---|---|
| `max_draft_tokens` | 9 |
| `verify_cuda_graph_bucket_steps` | `[2,3,4,5,6,7,8,9,10]` |
| `draft_tpot_stop_rule` | `model_free_boundary` |
| `draft_tpot_model_free_route_cost_mode` | `active` |
| `draft_tpot_model_free_route_cost_feature` | `joint_work` |
| `acceptance_predictor_kind` / path | `model_free` / empty |
| `acceptance_model_free_source` | `online_guarded` |
| `acceptance_model_free_expert_policy` | `depth_safe_hedge` |
| `acceptance_model_free_route_source` | `runtime_cache` |
| predictor / verify learned artifact | empty / off |
| stop / continue margin | 0.0 / 0.0 ms |
| CPU expert threads | 16 |

自动校准字段：

| model / default slots | prior alpha | prior weight | signal interval | E190 source trials |
|---|---:|---:|---:|---:|
| Qwen / 40/128 (0.3125) | 0.8991537377 | 32 | 3 | 708 |
| DeepSeek / 42/64 (0.65625) | 0.9286649215 | 32 | 3 | 763 |

配置解析后的六个 recommended 字段与对应 E190 JSON 逐字段 `0 mismatch`。其他 cache ratio 的
参数由 `scripts/calibrate_model_free_dynamic_k_matrix.py` 生成并由 capacity runner 依
model/rounded slots 注入；不要求独立手工调优。

配置文件为 `configs/models/qwen3-30b-a3b.toml` 与
`configs/models/deepseek-v2-lite.toml`。两份 joint experiment profile 继续作为显式 alias；此前
production route-work 方法保留为 `model_free_dynamic_k` /
`deepseek_model_free_dynamic_k`，并显式固定 `global_gate + alpha 0.9 + weight 8 + interval 4 +
token_work`，因此不会因 base=`auto` 而被这次晋级悄然改变。

## 3. 性能依据

本提交不修改 runtime，也不新跑一份可能受服务器时漂影响的性能数字；配置值精确复用上一节点
冻结并实测的 controller。所有实验均 forward-only、real verify-bucket warmup、16 CPUInfer
expert threads、输出有效性检查开启。

| model | actual cache ratio | dynamic TPOT | best current fixed control | delta | gate |
|---|---:|---:|---:|---:|---:|
| Qwen | 0.1015625 | 47.649932 | K1 46.193543 | +3.152799% | pass |
| Qwen | 0.203125 | 34.941983 | K2 34.965901 | -0.068403% | pass |
| Qwen | 0.296875 | 28.327001 | K6 29.561817 | -4.177063% | pass |
| Qwen default | 0.3125 | 27.700802 | K4 27.009273 | +2.560337% | pass |
| DeepSeek | 0.09375 | 50.994396 | K1 49.941985 | +2.107266% | pass |
| DeepSeek | 0.203125 | 42.863130 | K1 41.465207 | +3.371316% | pass |
| DeepSeek | 0.296875 | 38.990430 | K1 37.357247 | +4.371797% | pass |
| DeepSeek default | 0.65625 | 23.538785 | K2 23.479238 | +0.253614% | pass |

8/8 通过 5% contract；Qwen、DeepSeek 与全部 cell 的等权几何 delta 为
`+0.324774%/+2.514423%/+1.413689%`，最差单点 +4.371797%。DeepSeek default 同轮 K1/K2/K4
为 25.371940/23.479238/24.414839 ms，明确没有假设 K1 最优。E188 的同容量
`per_layer_slots` 又测得 dynamic 23.213689、K3 24.730626 ms（-6.133842%），保留约 20 ms
历史负载覆盖。

接受率 bias 在八 cell 的最大绝对值为 0.025320；joint route/reroute verify-cost MAE 在每个 cell
都优于 history base，改善 1.02%--17.09%。细分准确性、pilot/test 隔离、fixed 证据边界与全部
命令见 `model_free_dynamic_k_auto_calibrated_capacity_20260910.md`。

## 4. 结果与配置审计路径

```text
results/model_free_dynamic_k_optimization_20260910/
  e190_safe_matrix_calibrations/
  e189_qwen_default_ratio_safe_disjoint/
  e191_qwen_safe_capacity_disjoint_r010/
  e192_qwen_safe_capacity_disjoint_r020/
  e193_qwen_safe_capacity_disjoint_r030/
  e194_deepseek_safe_capacity_disjoint_r010/
  e195_deepseek_safe_capacity_disjoint_r020/
  e196_deepseek_safe_capacity_disjoint_r030/
  e197_deepseek_safe_capacity_disjoint_r065625/
  e188_deepseek_default_ratio_per_layer_safe_paired/
```

每个性能根目录保存 `comparison.json`、`environment.json` 和 case summary；dynamic case 的
`model_free_analysis.json` 保存 acceptance/cost/route/action 指标。E190 每个 cell 保存
`controller_calibration.json/.toml` 和输入 profile provenance。

## 5. 验证与适用边界

配置测试检查：两个 `auto` 共享全部算法字段；默认容量校准字段与 E190 精确一致；continuous
bucket K1..9 可构造；checkpoint 为空；joint route-cost active；旧 route-work profile 明确保留；
hardware/model type 不匹配继续 fail closed。

提交前扩展 suite 为 `187 passed, 4 subtests passed in 4.59s`；`git diff --check` 通过。另用
实际 E190 JSON 与 `resolve_config(..., config="auto")` 比较六个 recommended 字段，Qwen 与
DeepSeek 均为 `mismatches={}`。

当前性能结论仍限于记录服务器上的 RTX 4090。算法中的 relative loss、paired regret、无毫秒
阈值和自动 pilot 校准是跨 GPU/服务器设计，但不能代替外部硬件实测。不同 GPU 容量或新的
cache slots 应先跑自动 pilot/calibrator，再执行 forward capacity gate；不得直接把本机 prior
当成跨服务器常量。
