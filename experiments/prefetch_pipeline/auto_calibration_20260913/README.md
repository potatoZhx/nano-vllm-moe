**已实现并接受的配置**

使用 `LLM(model, config="qwen_cache_update_calibrated")` 启用本次结果。配置文件为 [qwen_cache_update_calibrated.toml](../../../configs/experiments/qwen_cache_update_calibrated.toml)。它继承 Qwen 的 Dynamic K 默认策略，并启用自动成本校准、设备 segment 边界约束和在线预算。固定 K=4 仅是本次与旧图一致的性能实验覆盖项。旧实验配置保留，便于复现对照。

最终固定 K=4 交错对照满足当前样本的 TPOT 接受标准：候选平均 **22.251 ms**，相同自动 warmup 的原调度控制组 **22.836 ms**，降低 **2.56%**；两者重复请求性能基本相同。不能把 warmup 带来的全部收益归因于放宽 verify，也不能将小样本均值差异宣称为稳定吞吐显著提升。

**为什么原有 online DDL 没有解除限制**

旧结果实际运行 `PredictivePrefetchRuntime` 的 cyclic 路径。已有 dual-queue 的 warmup/EMA 预算不参与它，`prefetch_verify_layer_enabled=false`；TPOT 的 draft-stop 成本控制也不会自动扩大 cyclic 每边界预取数量。

旧 draft 以 12 GB/s 估算 9 MiB 专家为 0.786 ms，固定 3 ms 只允许 3 个；实测约 0.354 ms。旧 verify 的首要限制是数量上限 4 和 rank 截断，12 ms 时间预算并未耗尽。主机还提前排入后续边界，造成 S1–S3 的 DMA 在 S0 完成。原图按真实 GPU graph 包络裁剪，没有漏掉已关联 DMA，但它不等于每个 source 边界发起的工作量。完整旧证据见 [原始诊断](../qwen_incremental_k4_20260913_0320/diagnosis/README.md)。

**成本与预算的实际变化**

- 启动 warmup 自动测实际 packed/unpacked H2D、D2D 发布和主机 enqueue；按 phase、verify bucket、source segment 测真实 graph 时间，排除各组首个冷样本。
- 自动执行当前 K 可使用的 verify shapes，建立 draft 完整调用成本、verify bucket 成本和启用中的 route cost model 先验；请求间保留硬件成本先验，接受率历史仍独立重置。数据在 `llm.cost_calibration`。
- source segment 时间在运行期间按 EMA 更新，alpha=0.2；传输速率使用 warmup 测值。准入按 `r × source时间 / (每专家H2D + 每专家发布成本)` 估算，仍受实际候选、slot、inflight 和数量上限约束。它是预测窗口，不是可抢占的绝对硬 deadline，也没有 graph 中途持续补发。
- draft 保守地最多 3 个，时间比例 0.45；verify 最多 16 个、比例 0.8；inflight 16→48。动态 verify 不预先截断 top-N，预约失败后可继续寻找候选。
- compute stream 在上一段和当前权重发布之后记录边界 event，transfer streams 等待这个 event。目标段按 H2D ready→D2D→LUT→graph 排队；不能仅加 transfer wait 而漏掉目标权重发布。
- verify 在边界先 enqueue 当前 graph，再提交下一段 H2D，使主机批次准备与当前 graph 重叠。draft 仍在 replay 前提交。CPU 可以提前排队，但设备 DMA 不得越过来源段边界提前开始；实际 DMA 仍可能因主机准备而晚于首个 kernel。

例如 `final_1_candidate` 的 warmup：H2D **0.372832 ms/9 MiB**、带宽 **25.312 GB/s**、发布 **0.034016 ms/专家**。固定 K=4 的额外校准时间约 **3.77–4.03 秒**，不计入请求 TPOT。完整 draft 调用成本与单 segment 时间不同，不能混用。实现公式、顺序及适用范围见 [IMPLEMENTATION.md](IMPLEMENTATION.md)。

**最终交错性能对照**

GPU2 RTX 4090，CPU affinity 64–96，KT 16 threads，batch=1；相同 38-token 提示词、64-token 输出、temperature=0、seed=42、KV 上限 25，固定 K=4。每个进程独立加载模型，运行 3 次请求；进程顺序为 control→candidate→candidate→control。TPOT 沿用 `decode_sec / decode_token_intervals`，排除 prefill 和启动校准。计时运行没有 Nsight、native audit 或额外逐段同步。

| 组别 | 进程数 / 请求数 | 全部均值 ms | 首次请求均值 ms | 重复请求均值 ms |
|---|---:|---:|---:|---:|
| 相同 warmup、原 verify=4 控制组 | 2 / 6 | 22.836 | 24.672 | 21.918 |
| 最终候选 | 2 / 6 | **22.251** | **22.934** | **21.909** |

候选的单请求最大值为 23.682 ms。性能主要改善首次请求，重复请求差约 0.009 ms，视为持平。最终四个进程的源码哈希完全一致；控制组也自动校准，draft 数量同为 3。其余调度差异完整保存在 [final_summary.json](final_summary.json)，每个请求和接受 token/round 数在 [final_requests.csv](final_requests.csv)。接受 draft 数会随缓存及执行时序变化，因此此实验衡量固定输出长度的实际 TPOT，不宣称所有组生成轨迹逐 token 相同。

旧历史参考均值约 25.628 ms；本次较早的独立无校准 baseline 6 请求均值为 24.265 ms。这些不是最终 ABBA 的同 warmup 控制组，单独列作背景，不能混在一起扩大收益。此前仅加入校准和边界限制、仍在 verify graph 前提交大批次的配置，6 请求均值 22.590 ms，几乎等于同阶段 warmup 控制组 22.558 ms；这促成了最终的 graph enqueue 顺序调整。

筛选过程全部保留，没有仅展示最快一次：

| 探索配置 | 3 请求 TPOT 均值 ms |
|---|---:|
| verify=8，第一次 / 复测 | 22.061 / 24.846 |
| verify=12 | 24.327 |
| verify=16，replay 前提交 | 21.907 |
| verify=16，replay 后提交，draft 比例 0.35 | 22.042 |
| verify=16，replay 后提交，draft 比例 0.45 | 21.014 |

这些探索均值用于选择候选；接受依据是后续独立的最终 ABBA。仍只覆盖一个提示词和短请求，每组两个独立进程，尚不足以证明其他负载或长上下文也不退化。

**最终 GPU 时间线核验**

![原调度与最终配置的真实设备时间线](boundary_comparison.png)

图中颜色表示 source segment（S0 预取 target S1，依次循环），不是目标 segment。选取两份独立 trace 的 R2 verify 展示位置，横轴单位均为 ms、范围不同；不能用 profiler 下这一个 round 的缩短代替上面的 TPOT 对照。

最终 trace 共关联 **1,282 条 H2D**（每条 9 MiB）、**2,564 条 D2D** 与 **1,282 次 publication**，无遗漏的权重复制或没有来源传输的 commit。279 个边界有提交，另 1 个 verify 边界无候选。能够找到前一个 GPU segment 的 **1,279 条 H2D** 全部满足开始时刻不早于前段结束（1 μs 容差），覆盖 S0 跨 draft/verify 调用边界；首段的 3 条复制无捕获内前驱，靠事件顺序及 CUDA 测试补充验证。

| Verify source | 每边界平均专家数 | 来源 batch H2D 忙碌 ms | source graph 平均 ms |
|---|---:|---:|---:|
| S0 | 12.67 | 4.492 | 9.529 |
| S1 | 11.33 | 4.021 | 8.236 |
| S2 | 7.40 | 2.626 | 8.142 |
| S3 | 10.47 | 3.748 | 7.485 |

Draft 平均 2.97 个专家，H2D 1.054 ms，graph 3.052 ms。表格按来源 batch 统计传输量，没有将落在包络外的时间丢弃。S0 在图中仍可见主机准备延迟，窗口约束不等于零启动延迟。

Nsight 仍报告 CUDA/NVTX 事件可能不完整，原始警告保留在 [nsys_diagnostics.json](profile/nsys_diagnostics.json)。上述完整关联只针对独立 audit 记录的权重传输/发布，已逐条闭合计数；不据此保证所有其他 CUDA/NVTX 事件完整，也不把 trace 作为唯一正确性证据。

放宽后不必强求每批都到 16：例如最终候选首进程的 3 请求累计 172 次 verify 边界提交 1,677 个专家，预算停止计数 28，slot/victim/reservation 合并跳过计数 251、无候选次数 2。候选和可用发布位置也在限制批量；这些计数口径不同，不能相加当成批次数分解。详细核验在 [boundary_validation.json](profile/boundary_validation.json)，原始 [Nsight](profile/on.nsys-rep)、[SQLite](profile/on.sqlite)、[逐条 DMA](profile/prefetch_dma.csv) 和 [来源批次](profile/prefetch_batches.csv) 均保留。

**成本模型与正确性检查**

独立使用真实 Dynamic K、K 上限 9、model-free boundary 与 active route cost model 的生成检查通过：自动覆盖 verify bucket **2–10**，每 bucket 2 个排除首次后的有效成本样本，取得 **28 条 route cost model warmup 观测**，额外校准 **9.07 秒**。随后两个请求 TPOT 为 23.496/24.025 ms，仅作实际控制器运行检查，不混入固定 K=4 对照。

生成后检查 48 层所有 resident slots 的固定权重采样位置，共 **126,720 个值**，全部等于 CPU 原权重，pending transfers=0。这是权重采样与顺序检查，不代替多任务生成质量评测。结果见 [active_cost_smoke.json](active_cost_smoke.json)。

最终相关 CPU 测试 **189 passed、18 skipped、4 subtests passed**，覆盖成本/边界准入、候选补足、成本先验重置、graph 提交顺序、配置、spec flow 和已有 predictive 路径；GPU 专用测试在隐藏 CUDA 的 CPU 检查中跳过，设备行为另由实际 CUDA 旧/新读者测试及上述模型生成、Nsight 验证。测试输出见 [final_tests.log](final_tests.log)，新 profile 的完整解析检查见 [profile_resolution.json](profile_resolution.json)。

**复现与源码**

生产入口为 [cost_calibration.py](../../../nanovllm/engine/cost_calibration.py)、[prefetcher/calibration.py](../../../nanovllm/expert/prefetcher/calibration.py)；其余修改见 graph draft/verify、profiling、spec engine 与配置 schema。旧报告和结果未重写。

每个计时进程目录包含 `command.json`、`result.json`、`resources.jsonl`、`exit.json`、`sources.zip` 和 `source_hashes.json`。最终生产 Python 代码与接受实验的快照一致；命名的新 TOML profile 是实验后将已验证覆盖项整理为入口，不改变这些运行时代码。

可在仓库根目录用独立新目录名复跑，脚本会检查 GPU2 未占用并顺序执行：

```bash
python experiments/prefetch_pipeline/auto_calibration_20260913/sweep.py warm_control4:recheck_control0 v16_post_d3:recheck_candidate0 v16_post_d3:recheck_candidate1 warm_control4:recheck_control1
```

`sweep.py` 内记录本机 Python 环境路径和 CPU/GPU 绑定；[summarize_final.py](summarize_final.py) 可复算本次四组原始结果。[analyze_boundary.py](analyze_boundary.py) 与 [plot_boundary.py](plot_boundary.py) 复算设备边界证据，输出图也有 PDF/SVG 版本。
