# B4：融合 CUDA cache LUT publication

日期：2026-08-26

来源：`single-weight` commit `fc0c406 perf(cache): fuse prefetch LUT commits`

状态：RTX 4090 迁移保留

## 结论

把 active expert cache 每次 publication 的 3--5 个 CUDA 标量写融合成一个预热 Triton
kernel。在当前 MMLU-Pro 24 请求 k12 workload 上，两轮 TPOT 分别从 29.368890 降到
27.804549 ms/token（-5.33%），以及从 29.486508 降到 26.912951 ms/token（-8.73%）。
两轮合并改善 7.03%，因此保留。

迁移阶段该优化通过 `REFACTOR_FUSED_CACHE_LUT_UPDATES=true` 显式 opt-in。最终收敛后的
本机推荐命令为：

```bash
REFACTOR_DIST_PORT_BASE=38040 \
REFACTOR_BASELINE_OUT_ROOT=results/opt/<output> \
  bash scripts/refactor_baseline.sh k12
```

最终收敛后，本机 runner 和 `k12_transfer_step`（Local 4090 evaluation default）默认开启；
通用 `Config` 默认仍为 false。传入 `REFACTOR_FUSED_CACHE_LUT_UPDATES=false` 或
`--fused-cache-lut-updates false` 即回到原标量更新路径。

## 问题与设计

`LayerExpertCache` 同时维护三份 device-side 映射：

- `expert_to_slot_lut[expert] -> slot`；
- `slot_to_expert_lut[slot] -> expert`；
- `cached_expert_mask[expert]`。

原实现在 Python 中逐项赋值。deferred publication 需要清除旧 expert 的 LUT/mask，再发布
新 expert，共 5 个小 CUDA kernel；eager reservation 的 unmap 需要 3 个。这些写本身数据
量很小，但当前 48 层 predictive prefetch 每请求约发生 7,600--7,700 次 publication，
launch/stream 调度进入 verify 关键路径。

新模块 `nanovllm/expert/cache_lut.py` 提供：

- `_unmap_cache_slot_kernel`：一次完成 eager eviction 的三项清除；
- `_commit_cache_slot_kernel`：一次完成新映射发布，可选同时清除旧 expert；
- `warmup_cache_lut_kernels`：在 timed decode 前编译并执行全部三种语义变体。

host-side dict、slot list、generation 和 pending state 仍由原代码更新。只有
`fused_lut_updates=true` 且 LUT 位于 CUDA 时走 fused kernel；CPU cache 和默认关闭路径保持
原语义。

## 动态索引与预热约束

expert 和 slot 编号来自 runtime。若 Triton 把 Python integer 当作 specialization 输入，
不同索引组合会在 timed decode 中触发 JIT，造成数十到数百毫秒尖峰。因此 kernel 对
`previous_expert`、`expert_idx`、`slot_idx` 使用 `do_not_specialize`；仅
`EVICT_PREVIOUS` 保留为 constexpr，对应无 eviction / 有 eviction 两个真正不同的程序。

loader 完成 initial placement 后，用同一 CUDA device 上的 scratch LUT 预热：

1. eager unmap；
2. 无 eviction commit；
3. 带 eviction commit。

预热位于既有 `torch.cuda.synchronize()` 之前，保证模型 load 返回时编译和 launch 已完成。
新增调用点或 kernel 语义变体时，必须同步扩展这个预热集合。

## 本机适配

来源分支把开关放在旧的单文件 config 和专用 3080 preset 中；当前分支采用 package 化
config 和拆分后的 benchmark runtime，因此适配为：

- `nanovllm/config/__init__.py`：新增默认 false 的 Config 字段；
- `benchmarks/eval_tpot/config.py`：CLI、optimized preset override 映射；
- `benchmarks/eval_tpot/runtime.py`：传入 LLM Config；
- `nanovllm/utils/heterogeneous_loader.py`：传播到每层 cache 并负责预热；
- `nanovllm/expert/cache.py`：在三条 active-cache lifecycle 上选择 fused/fallback；
- `scripts/refactor_baseline.sh`：增加本机实验环境变量和可覆盖 dist port。

迁移阶段不改变 `k12_transfer_step` preset，累计候选只通过脚本环境变量显式开启。全部来源
候选和 CPU affinity A/B 完成后，本机 settings 收敛 commit 才把已经两轮验证的开关加入
这个明确标注为 Local 4090 evaluation default 的 preset，并让本机 runner 默认开启；显式
false fallback 和通用 Config 默认均保留。

## 正确性验证

针对测试：

```text
57 passed, 3 subtests passed
```

覆盖范围：

- raw CUDA LUT 使用变化的 expert/slot 索引，验证 publish、evict、unmap；
- `LayerExpertCache` CUDA deferred 和 eager 完整 lifecycle；
- 开关打开但使用 CPU tensor 时仍走标量 fallback；
- benchmark CLI 的通用字段默认 false；4090 preset 默认 true、显式 false 能 fallback；
- heterogeneous loader 将开关传播到 layer cache。

所有正式 workload 均为 24/24 fixed 512-token output，output validation 通过。

## 性能证据

RTX 4090、5000 次动态操作、7 轮微基准：

| 操作 | 标量 PyTorch | fused Triton | 加速 |
|:---|---:|---:|---:|
| deferred commit（5 writes） | 0.036948 ms | 0.009524 ms | 3.88x |
| eager unmap（3 writes） | 0.020403 ms | 0.008948 ms | 2.28x |

端到端固定口径：RTX 4090 physical GPU2，MMLU-Pro 前 24 条，seed 20260719，512 output
tokens，segment12，cache ratio 0.3125，vpb4，single-weight AVX2 BF16 t16。

| 指标 | B2 对照 A | B4 A | B2 对照 B | B4 clean B |
|:---|---:|---:|---:|---:|
| TPOT mean | 29.368890 | **27.804549** | 29.486508 | **26.912951** |
| TPOT p50 | 29.072492 | 27.805153 | 29.873863 | 26.946770 |
| TPOT p90 | 31.889041 | 30.484272 | 31.658154 | 28.563773 |
| TPOT p99 | 33.084684 | 31.102122 | 32.531609 | 30.551676 |
| decode tok/s | 34.180123 | 36.153565 | 34.049656 | 37.264462 |
| mean step wall | 180.5416 ms | 170.9451 ms | 179.0732 ms | 167.6756 ms |
| acceptance | 0.776100 | 0.778171 | 0.768517 | 0.782456 |
| publication/request | 7725.2 | 7663.3 | 7723.7 | 7637.8 |
| publication ms/request | 4674.0 | **408.3** | 4681.0 | **389.8** |

B4 逐请求更快数为 16/24 和 23/24。两轮 pooled TPOT 为 B2 29.427699、B4
27.358750 ms/token，改善 **7.03%**。publication 数、decode steps、acceptance 和 CPU
routes 均没有机制性下降；publication 累计计时下降约 91%，verify forward 和 mean step
wall 同步下降，符合“减少 scalar launch”假设。

正式结果目录：

```text
results/opt/swport_b4_fused_lut_retry_20260826/
results/opt/swport_b4_fused_lut_repeat_clean_20260826/
```

默认端口被外部实验占用的一次启动，以及另一 benchmark 引发 CPU 争用而中断的一轮，均
只记录在总过程文档中，不纳入上述统计。

## 运维与 fallback

- 保持开关默认 false；仅对已验证的 CUDA predictive-prefetch settings 显式开启；
- profile 中应核对 publication 数没有异常下降，避免把少做工作误判为 launch 优化；
- 若 Triton / CUDA 升级后出现首次请求尖峰，先检查 `do_not_specialize` 和三种预热变体；
- 任一正确性异常可直接关闭开关，不需要改变 cache 数据结构或模型权重。
