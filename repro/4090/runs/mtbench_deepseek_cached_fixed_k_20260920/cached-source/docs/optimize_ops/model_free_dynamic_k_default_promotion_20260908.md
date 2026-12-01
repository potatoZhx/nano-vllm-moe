# Route-work dynamic-K 晋级双模型默认（2026-09-08）

## 1. 决定

Qwen3-30B-A3B 与 DeepSeek-V2-Lite 的 RTX 4090 `auto` profile 现在默认使用同一套
training-free dynamic-K：

```text
request-local censored online posterior
  + relative logit entropy
  + accuracy-gated runtime-cache route acceptance
  + Brier-loss online/logits expert selection
  + accuracy-gated route-work verify cost
  + global continuous graph-bucket MPC over K1..9
```

route-work 指 `predicted CPU route ratio * candidate verify token count`。它保留 MoE 路由信息，
又让同一 CPU/GPU 执行比例能区分不同 K 的 verify 工作量。所有状态从已完成的本请求事件在线
更新；没有离线训练、训练数据收集、模型/cache ratio/GPU/服务器专用阈值，也不加载
acceptance 或 verify-cost checkpoint。

本次只晋级已经在 `04ad004` 实现并验证的算法，没有混入尚未完成端到端验证的新 cost-feature
候选。旧 fixed-K 和显式 `model_free_dynamic_k` experiment profiles 继续保留用于复现。

## 2. 各 cache ratio 的现有性能证据

完整 10%--30% forward 矩阵来自最终 Brier acceptance gate、route-cost=`ratio` 的冻结节点；
它与当前默认只差之后晋级的 route-cost feature。每个 fixed oracle 都扫描相同 workload 和容量的
完整 K1..9，不假定 K1 最优。

| 模型 / 实际 cache ratio | dynamic TPOT | fixed-K oracle | delta，越低越好 | 5% gate |
|---|---:|---:|---:|---:|
| Qwen / 0.1015625 | 47.811194 ms | K1 48.145716 ms | **-0.694810%** | pass |
| Qwen / 0.203125 | 36.624959 ms | K2 38.801969 ms | **-5.610564%** | pass |
| Qwen / 0.296875 | 29.836420 ms | K3 29.111887 ms | **+2.488790%** | pass |
| DeepSeek / 0.09375 | 48.141641 ms | K1 47.322794 ms | **+1.730343%** | pass |
| DeepSeek / 0.203125 | 39.492858 ms | K1 40.139344 ms | **-1.610605%** | pass |
| DeepSeek / 0.296875 | 36.329251 ms | K2 35.662728 ms | **+1.868964%** | pass |

六 cell 等权几何 delta 为 `-0.344318%`，即整体略快；6/6 都在 5% fallback 内。workload 为
Qwen MMLU-Pro offset 8、8×128，DeepSeek offset 0、16×64。结果和完整固定曲线在
`model_free_dynamic_k_brier_gate_20260908.md` 及其 E151--E153 路径。

当前默认的最终 route-work 版本另做了相同代码、forward-only 的 20% 长输出复测：

| 模型 / workload | dynamic TPOT | 已确定的 fixed oracle | delta | 5% gate |
|---|---:|---:|---:|---:|
| Qwen offset 24，8×64 | 36.375465 ms | K3 37.599063 ms | **-3.254330%** | pass |
| DeepSeek offset 48，16×128 | 42.812991 ms | K1 40.796420 ms | **+4.943011%** | pass |

两 cell 等权几何 delta 为 `+0.761014%`，24/24 输出有效。严格请求隔离的离线 prequential
重放覆盖多容量旧 profiles，route active MAE 相对 ratio feature 在 Qwen/DeepSeek 分别再改善
3.748663%/1.102424%。有效路径为：

```text
results/model_free_dynamic_k_optimization_20260908/
  e170_route_token_work_offline/route_cost_feature_analysis.json
  e171_qwen_output064_route_token_work_forward_affinity/
  e172_deepseek_output128_route_token_work_forward/
  e173_deepseek_output128_route_token_work_fixed_k1_forward/
  e174_qwen_output064_route_token_work_fixed_k3_forward/
```

证据边界必须明确：尚未用 route-work 最终版本重新跑完整六-cell矩阵，因此不能把上表六个
Brier 数字表述为 route-work 的新实测；它们证明 controller 对容量的已有泛化，20% 长输出和
因果重放证明最后一次 cost-feature 改动。DeepSeek 0.65625 的历史单请求 `per_layer_slots`
Brier 诊断为 dynamic 21.859521 ms、hindsight K8 17.829 ms，单轮回退约 22.6%，没有通过 5%
oracle gate；该点方差很高，但仍作为负面证据保留，不能隐藏或据此添加 workload 特例。

## 3. 固定的默认配置

两模型 profile 共同固定以下 controller 字段；placement、reroute、prefetch 和 CPU backend
仍分别使用各模型已验证值。

| 字段 | 默认值 |
|---|---|
| `max_draft_tokens` / `draft_tpot_min_steps` | `9` / `1` |
| `draft_stop_policy` / `draft_tpot_stop_rule` | `tpot` / `model_free_boundary` |
| `draft_tpot_cost_model` | `history` |
| `acceptance_predictor_kind` / path | `model_free` / empty |
| `acceptance_model_free_source` | `online_guarded` |
| logits selector | strictly prequential Brier loss |
| route source / interval | `runtime_cache` / `4` |
| route-cost mode / feature | `active` / `token_work` |
| verify learned model / path | `off` / empty |
| verify graph buckets | every integer `2..10` |
| stop/continue millisecond margins | `0.0` / `0.0` |

配置文件：

```text
configs/models/qwen3-30b-a3b.toml
configs/models/deepseek-v2-lite.toml
```

因此匹配的 RTX 4090 上 `LLM(model, config="auto")` 直接启用该算法。硬件或 HF model type
不匹配时，配置解析仍显式拒绝自动套用，避免把单机证据伪装成跨硬件结论。

## 4. 验证

配置晋级不修改 runtime，性能证据直接复用上面已冻结的 forward 结果。代码测试命令：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_file_config.py tests/test_eval_tpot_config.py \
  tests/test_bench_eval_workload_tpot.py \
  tests/test_run_eval_workload_tpot_suite.py \
  tests/test_model_free_dynamic_k_runner.py \
  tests/test_model_free_dynamic_k_capacity_matrix.py \
  tests/test_model_free_acceptance.py \
  tests/test_spec_engine_basic.py tests/test_spec_engine_flow.py \
  tests/test_spec_engine_prefetch.py \
  tests/test_analyze_model_free_dynamic_k.py \
  tests/test_analyze_model_free_route_cost_features.py
```

测试不仅检查 `max_draft_tokens=9`，还检查两模型 `auto` 的 model-free kind、空 checkpoint、
continuous buckets、Brier/route source 和 `token_work` cost feature，防止以后静默退回 fixed K。
实际结果：`172 passed, 4 subtests passed in 4.39s`；`git diff --check` 通过。另有专门断言
比较 Qwen/DeepSeek `auto` 的全部 controller 字段，保证两模型没有静默分叉。

## 5. 后续泛化工作

默认晋级不等于算法研究结束。下一步优先在不新增模型/ratio专用参数的前提下：重新跑 route-work
完整容量矩阵；扩大 seed/request；复验 DeepSeek 0.65625 高方差 workload；再扩展到不同 GPU
架构和服务器。只有这些新实测能扩大当前结论范围。
