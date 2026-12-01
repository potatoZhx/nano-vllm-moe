# Training-Free Dynamic-K 请求隔离与成本时域节点（2026-09-07）

分支：`research/model-free-dynamic-k`

基线 commit：`9e3d50a test(spec): qualify dynamic-k across physical devices`

对应 commit：`perf(spec): isolate model-free controller by request`

## 1. 问题与节点边界

Qwen 与 DeepSeek 已共用 `online_guarded` 的 logits、route 和 censored verify feedback 算法，
但审计发现 controller 状态的实际生命周期受 benchmark instrumentation 影响：

- DeepSeek runner 为保存逐请求 profile 使用 `--reset-profile-before-request true`；
- Qwen 不使用该开关；
- `SpeculativeEngine.get_profile(reset=True)` 原先同时清 profile、draft/verify cost EMA、online
  posterior、entropy reference 和 route/logits guard。

因此相同算法会因“是否采 profile”产生不同 K 决策，warmup 或前一个 prompt 也可能污染下一个
请求。这种行为无法泛化到不同监控频率、服务器负载和 benchmark 工具。

本节点不添加模型、GPU、显存容量或指标专属阈值。最终修改只定义状态时域：

1. `get_profile(reset=True)` 只清 telemetry counter、K histogram 与 step trace，不改变决策；
2. `seq_id` 集合改变时，统一清空 online posterior、entropy reference、最近 logits/route guard、
   draft/verify latency mean 和 absolute-error EMA；
3. 同一请求内，即使中途读取并 reset profile，controller 仍连续学习；
4. Qwen/DeepSeek 当前都只验证 batch size 1；请求身份仍保存为 tuple，避免未来扩 batch 时隐式
   退化成“最后一个 seq”。

最终算法仍然是同一 `online_guarded`：接受率 lower bound × relative entropy guard × runtime
route resident-mass guard，加上在线 draft/verify mean+error 成本。模型之间仅保留由 CUDA Graph
形状决定的 K6/9 和 K4/6 bucket。

## 2. 被拒绝的成本观测候选

在状态时域修复前，先测试了 `round wall time - sum(draft model call time)` 作为 verify 成本观测，
试图覆盖 rollback、metadata、prefetch wait、verify 和 accept。该定义在 DeepSeek 上表现很好：

| 实验 | fixed K4 | residual dynamic | delta |
|---|---:|---:|---:|
| E46 fixed→dynamic，8 requests | 23.089028 | 21.914065 | `-5.089%` |
| E47 dynamic→fixed，8 requests | 23.088285 | 21.452888 | `-7.083%` |
| 聚合 | 23.088657 | **21.683477** | `-6.086%` |

但 Qwen 跨设备正式 gate 不稳定：

| 实验 | GPU | dynamic TPOT | 对 E00 fixed K6 |
|---|---:|---:|---:|
| E48，24×512 | 2 | 26.360903 | `+1.036%`，strict gate 失败 |
| E49，24×512 | 3 | 26.011294 | `-0.304%` |
| 两卡均值 | - | 26.186099 | `+0.366%` |

E45 的 4×128 screen 为 26.994908 ms/token，但短测通过不能覆盖 E48 的正式失败。更重要的是，
该 residual 把与 K 无关和随系统抖动变化的 host wall time 全部归因到 verify，会放大成本误差，
且两卡均值比上一节点已接受的 controller 更慢。因此该实现已从工作树撤销，没有作为默认或
opt-in 代码提交；原始结果保留用于反例审计：

```text
results/model_free_dynamic_k_optimization_20260906/
  e45_qwen_round_residual_screen/
  e48_qwen_round_residual_formal_gate/
  e49_qwen_round_residual_gpu3_formal_gate/
  deepseek_e46_round_residual_mmlu8/
  deepseek_e47_round_residual_mmlu8_reverse/
```

## 3. 状态时域消融

第一版只把 semantic feedback 按请求隔离，成本 EMA 跨请求保留。DeepSeek E50/E51 的顺序平衡
8-request 聚合为 dynamic 22.607631、fixed 22.388805 ms/token（`+0.977%`）。trace 显示 warmup
产生的高 draft forecast error 会进入首个真实请求，所以拒绝跨请求 cost state。

第二版把所有 controller state 按请求隔离。最初 8-request E52/E53 聚合仍为 dynamic
23.243223、fixed 23.003822（`+1.041%`），其中 E52 dynamic 的单请求出现 32.243 ms 异常值。
按照用户允许从 benchmark 数据集增加请求的要求，没有针对该 prompt 或模型加规则，而是把同一
MMLU-Pro workload 扩成 16 requests 并保留正反执行顺序。

这些探索结果均保留在：

```text
results/model_free_dynamic_k_optimization_20260906/
  deepseek_e50_request_scoped_cost_persistent_forward/
  deepseek_e51_request_scoped_cost_persistent_reverse/
  deepseek_e52_request_scoped_all_forward/
  deepseek_e53_request_scoped_all_reverse/
```

## 4. 最终性能验证

### 4.1 Qwen

E54 使用 4 requests × 128 output 的 paired screen：

| case | TPOT | valid | delta |
|---|---:|---:|---:|
| fixed K6 | 28.087622 | 4/4 | - |
| request-scoped dynamic K6/9 | **26.595745** | 4/4 | `-5.312%` |

dynamic 的 81 个 round 中 K6/K9 为 63/13；4 个请求各自一次 cold start，boundary
continue/stop 为 14/63。prediction-minus-outcome 为 `-0.026591`，保持保守方向；route
resident overlap 为 `0.793717`，route factor 在健康 cache 上为 1.0，路由信号仍被采集和保留。

E55 按 `docs/unified_mainline_plan.md` 执行 24 requests × 512 output 正式 gate：

| case | TPOT | valid | 对 E00 fixed K6 | hard gate |
|---|---:|---:|---:|---:|
| E00 fixed K6 | 26.090690 | 24/24 | - | 27.498895 |
| E55 request-scoped dynamic | **25.560834** | 24/24 | `-2.031%` | 通过 |

保留路径：

```text
results/model_free_dynamic_k_optimization_20260906/
  e54_qwen_request_scoped_screen/
  e55_qwen_request_scoped_formal_gate/
```

### 4.2 DeepSeek

E56/E57 使用缓存的 MMLU-Pro validation dataset 前 16 条请求，每条 64 output tokens、context
512、cache ratio 0.65625；第二轮反转 case 顺序。运行期间 GPU0 与 CPU 0--63 通过 resource
guard，Qwen gate 位于 GPU2/NUMA1，不占用所声明的 DeepSeek 资源。

| 实验 | fixed K4 | request-scoped dynamic | delta | valid |
|---|---:|---:|---:|---:|
| E56 fixed→dynamic | 23.554904 | **23.127707** | `-1.814%` | 16/16 + 16/16 |
| E57 dynamic→fixed | 23.798499 | **23.280997** | `-2.175%` | 16/16 + 16/16 |
| 32-request 聚合 | 23.676701 | **23.204352** | `-1.995%` | 64/64 outputs |

两轮 dynamic 共 499 个 verify round，K4/K6 为 455/16；boundary continue/stop 为 16/447。
prediction-minus-outcome 为 `-0.029861/-0.037041`，route overlap 为
`0.806597/0.814723`，route factor 均为 1.0。结果说明请求隔离没有重新引入 predictor 偏乐观
导致的 length 过高。

保留路径：

```text
results/model_free_dynamic_k_optimization_20260906/
  deepseek_e56_request_scoped_mmlu16_forward/
  deepseek_e57_request_scoped_mmlu16_reverse/
```

## 5. 复现命令

Qwen 正式 gate：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 45500 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e55_qwen_request_scoped_formal_gate
```

DeepSeek 扩样正序；反序只需把 cases 改为 `model_free,fixed_k4` 并换 output/port：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen --cases fixed_k4,model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --deepseek-dataset-offset 0 --gpu 0 --cpus 0-63 \
  --dist-port-base 45600 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e56_request_scoped_mmlu16_forward
```

## 6. 验证

完整 dynamic-K 定向 suite：

```text
158 passed, 4 subtests passed
```

相对上一节点新增两个测试：一项证明 profile reset 后 cost/uncertainty controller 仍连续，一项
证明同请求的 semantic/cost state 不受 profile reset 影响、但新 `seq_id` 会统一回到 prior/cold
start。raw broad suite 为：

```text
696 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed
```

8 failures/33 errors 与前一节点完全相同，属于已记录的旧 CUDA/operator mock、缺失归档 benchmark
脚本和缺失旧 predictor 数据模块；普通 pass 从 694 增到 696。`compileall`、`git diff --check` 和
文档路径检查均通过。

## 7. 决策

接受请求级 controller state 和 observational-only profile reset。该修改让 Qwen/DeepSeek、是否
采 profile、不同采样频率使用一致算法语义；Qwen 正式 gate 改善 2.031%，DeepSeek 32-request
顺序平衡 gate 改善 1.995%。不接受 round-residual verify cost，也不把 E52 的异常 prompt 写成
特例。生产 `auto` 仍保持 fixed K6/K4，training-free dynamic K 继续作为两个模型共用的 opt-in
profile，等待不同服务器/GPU 架构的外部复验。
