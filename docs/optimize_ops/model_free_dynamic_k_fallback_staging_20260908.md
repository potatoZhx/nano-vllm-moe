# Training-Free Dynamic-K：Legacy fallback 常驻 staging（2026-09-08）

## 1. 结论

本节点不修改 shared Brier online/logits/route controller，只修复 continuous K1..9、长输出和
大 prefill 组合暴露的 GPU fallback 显存生命周期。Qwen 与 DeepSeek 使用同一实现：从已加载
expert 的实际 shape/dtype 推导一个单-expert 常驻 staging pair，CPU backend 拒绝大 batch 时
按 expert 复用；staging guard 与 CUDA-graph/runtime reserve 独立向上取整为 KV blocks。

最终代码的新增实验全部为 forward-only，没有反序：

| 模型 / workload | dynamic | 当前代码 fixed control | delta | 5% gate |
|---|---:|---:|---:|---:|
| Qwen，MMLU-Pro offset 24，8×64，20% | 37.016611 | K3，38.588999 | **-4.074704%** | 通过 |
| DeepSeek，MMLU-Pro offset 48，16×128，20% | 42.278477 | K1，40.418031 | **+4.603008%** | 通过 |

两 cell 等权几何 delta 为 **+0.170228%**，24/24 dynamic 与 24/24 fixed 输出全部有效。K3/K1
来自同 workload 已完成的 forward fixed 曲线；本节点只重跑两个 oracle action 作为当前代码
control，以缩短优化周期，没有重跑反序或重复完整 K1..9 curve。

## 2. 问题与因果诊断

冻结提交 `9007ac1` 后，E158 的 Qwen 8×64 正序先得到 36.219987 ms，相对已有 forward K3
oracle 回退 0.714%。E159 随后运行 DeepSeek K1..9、16×128，在完成 7 个请求后 OOM：第 8 个
请求是 448-token prompt，失败点在 `_compute_gpu_fallback_outputs` 将 gate/up 权重复制到 GPU；
当时仅 9.75 MiB free，而分配需要 12 MiB。

每个已完成 E159 profile 都记录 `cpu_backend_fallback_count=26`。原因是 CPUInfer decode backend
不接受大 prefill batch，于是 26 个 MoE 层进入 legacy GPU fallback；旧实现对每个 expert、每个
prefill 都执行 `gate_up.to(cuda)` 与 `down.to(cuda)`。已有 16.5 MiB whole-block reserve 能覆盖
单次权重大小，却不能保证长进程中反复分配仍有连续 allocator block。

E160/E161 把失败点 offset 55 分别用 K9/K6 单独运行，二者都完成，排除固定 prompt 峰值；因
外层 restricted `taskset` 触发 CPU backend 警告，这两项只作为显存诊断，不作 TPOT 证据。

## 3. 通用实现

`GpuFallbackStagingWorkspace` 常驻一份最大 gate/up 和 down buffer。创建时扫描所有 loaded
experts，各维度取最大值；实际 expert 较小时使用对应 view，再通过已有 `copy_expert_tensor`
复制。计算顺序和旧 legacy F.linear 路径一致，因此只改变分配生命周期，不改变 fallback 数学。
shape 扫描、reserve 统计和复制同时支持普通 CPU tensor 与 CPUInfer NUMA 分片 tensor，避免更换
权重后端或服务器后静默跳过 staging。CPU execution 关闭时仍使用原来的 multi-expert grouped
`GpuFallbackWorkspace`。

KV cache 预算改为：

```text
runtime_blocks = ceil(runtime_reserve_bytes / kv_block_bytes)
staging_guard_blocks = ceil(preallocated_staging_bytes / kv_block_bytes)
usable_blocks = max(0, raw_blocks - runtime_blocks - staging_guard_blocks)
```

`available_bytes` 已包含 staging 的物理分配，但它可能完全落在 floor division 的余数中。如果只
把两项字节相加或只依赖 `available_bytes`，Qwen 的 9 MiB staging 可能不减少任何 24 MiB KV
block，却侵占 graph capture 余量；分别取整才能在不同 tensor shape、block size 和 GPU 容量下
保持预算语义。

最终日志：

```text
Qwen:    raw_blocks=284 fallback_reserve_mib=9.00  fallback_staging_mib=9.00  fallback_reserve_blocks=2 blocks=282
DeepSeek: raw_blocks=185 fallback_reserve_mib=16.50 fallback_staging_mib=16.50 fallback_reserve_blocks=2 blocks=183
```

相对上一版各少一个 KV block，但仍分别有 72,192/46,848 token KV 容量，本 workload 最大单请求
只需要 306/576 tokens。expert-cache ratio 和 continuous K 候选均未改变。

## 4. 正序性能与组件准确性

有效结果：

```text
results/model_free_dynamic_k_optimization_20260908/
  e166_qwen_output064_staging_guard_brier_forward_affinity/
  e167_deepseek_output128_staging_guard_brier_forward/
  e168_qwen_output064_staging_guard_fixed_k3_forward/
  e169_deepseek_output128_staging_guard_fixed_k1_forward/
```

每个 `summary.json` 的 `metadata.argv` 保留完整 benchmark 参数；Qwen 与历史合同一致使用物理
GPU 2 + CPU 64--96，DeepSeek 使用物理 GPU 1 + CPUInfer 自管 NUMA。dynamic 都执行真实
verify bucket warmup。分析由以下入口生成：

```bash
python scripts/analyze_model_free_dynamic_k.py <profile_dir> \
  --output <result_dir>/model_free_analysis.json
```

| 指标 | Qwen E166 | DeepSeek E167 |
|---|---:|---:|
| selected acceptance bias | -0.061510 | -0.057347 |
| selected acceptance MAE | 0.296526 | 0.406004 |
| selected acceptance Brier | 0.151680 | 0.215188 |
| draft warm cost MAE | 1.493055 ms | 0.503193 ms |
| verify all cost MAE | 9.506257 ms | 6.784980 ms |
| route-cost base MAE | 13.566026 ms | 19.310980 ms |
| route-conditioned MAE | 11.749191 ms | 15.626804 ms |
| route-cost MAE 改善 | 13.39% | 19.08% |

acceptance bias 仍为负，未回到原 trained predictor 的乐观风险方向。Qwen selected K 覆盖
K1/K2/K3/K4/K5/K6/K7/K9，DeepSeek 覆盖 K1/K2/K3/K4/K5/K7/K8/K9；没有因显存修复退化成
固定 K 或离散少数边界。路由信号继续改善 verify cost。

## 5. 无效/诊断运行与边界

- E159：7/16 后 OOM，不是性能证据；用于定位 9.75 MiB vs 12 MiB 权重分配。
- E160/E161：单请求均通过，但 restricted affinity，只作显存诊断。
- E162：单 staging、独立 guard 加入前的 DeepSeek 16/16 通过，不作为最终实现证据。
- E163：先有无效 preset 名，修正后的小 warmup 配置在 graph capture OOM；无 summary。
- E164：独立 block guard 后仍使用错误的小 Qwen warmup budget，graph capture OOM；无 summary。
- E165：默认 warmup、无历史 Qwen CPU affinity，8/8 有效但 TPOT 不与 E142/E158 混比。

E159/E163/E164 没有完整 summary，已于 2026-09-08T05:13:07 UTC 用 `gio trash` 移入系统回收
站，可恢复；其余成功诊断保留在同一结果根目录并明确不参与 gate。E163/E164 还说明：手工把
Qwen `max_num_batched_tokens` 从默认值压到 512 会低估当前 CUDA-graph capture 峰值；这不是
本节点的 context/cache-ratio 优化范围，正式 Qwen workload 保持仓库已有默认 warmup 合同。

## 6. 测试与决策

定向内存/fallback suite：

```bash
python -m pytest -q \
  tests/test_model_runner_memory_reserve.py \
  tests/test_kt_direct_backend.py \
  tests/test_model_runner_cache_strategy.py \
  tests/test_model_runner_spec_modes.py
```

结果 `42 passed`，覆盖最大 shape 推导、普通与 NUMA 分片 tensor 的 staging/reserve、staging 与旧
legacy 输出逐元素一致、已有 grouped workspace 不重复 reserve、staging/runtime 分别取整和原
预算边界。扩展 dynamic-K suite 为 `174 passed, 4 subtests passed`；`py_compile` 与
`git diff --check` 也通过。

接受本实现作为 shared Brier continuous K1..9 的系统稳定性节点；不改变 controller 参数，过程
方法仍按原 opt-in profile 保留，生产 `auto` 继续 fixed K6/K4。后续性能实验一律 forward-only，
除非明确进行单独的顺序方差审计。
