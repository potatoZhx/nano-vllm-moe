**提交与接入结果**

上一轮验证通过的配置及配套实现已提交为 **`1e0440b`**（`Calibrate prefetch costs during warmup and fence transfers at segment boundaries`）。本次在其上接入实际设备完成反馈的自适应 verify 预算，新增配置 [qwen_cache_update_adaptive_budget.toml](../../../configs/experiments/qwen_cache_update_adaptive_budget.toml)，调用方式为 `LLM(model, config="qwen_cache_update_adaptive_budget")`。自适应实现、配置、测试与结果摘要随本报告独立提交，calibrated 配置继续作为对照入口。

最终固定 K=4 交错复测：已提交配置平均 **22.515 ms**，自适应配置 **22.067 ms**，均值降低 **1.99%**，首次和重复请求均值均未退化。满足本次样本的约 25 ms 接受标准，但两组各仅两个独立进程，不能宣称跨负载稳定加速。

**这次的“自适应”增加了什么**

原配置已有 source segment 时间 EMA，但 H2D 使用启动测值，verify 数量上限 16，预算比例固定 0.8。新实现按 `(verify bucket, source segment)` 独立更新实际启动延迟、有效传输成本和预算退让系数，并在提交过程中检查剩余窗口。

```text
窗口 W = max(0, 最大窗口比例 × source 时间 EMA - 启动延迟 EMA) × 在线退让系数
准入数量约为 floor(W / (有效传输成本 + 每专家发布成本))
```

实际批次结束加发布预留超出 source 段末时，退让系数乘 0.8；连续 4 个按时且用满预算的批次后加 0.05，最多恢复到 1。CPU 准备和已排队 DMA 的耗时按重叠关系计算，避免直接相加。只在两个设备结束 event 完成后消费反馈，主机查询到未完成不等于超时，正常生成不新增 host synchronize。

最终候选只改变三项配置：`predictive_adaptive_verify_budget=true`、`prefetch_step_budget=32`、`verify_prefetch_max_per_boundary=32`。32 是资源上限，实际批量由测量和准入条件决定。窗口比例仍为 0.8；draft 仍最多 3 个、比例 0.45；inflight 仍为 48。设备 segment fence 和目标 publication 顺序沿用已提交实现，每段入口发出 next-segment 批次。

这不是可取消已提交 DMA 的硬实时调度器，也未用在线 TPOT 直接训练预算策略；TPOT 用作独立调参接受标准。有效传输成本包含批内 enqueue 间隙，不冒充纯 DMA 活跃时间。详细公式、反馈阈值和时钟口径见 [IMPLEMENTATION.md](IMPLEMENTATION.md)。核心实现为 [adaptive_budget.py](../../../nanovllm/expert/prefetcher/adaptive_budget.py)。

**独立交错复测**

GPU2 RTX 4090，CPU affinity 64–96，KT 16 threads，batch=1，38-token 提示词、64-token 输出、temperature=0、seed=42、KV 上限 25；固定 K=4，按 baseline→candidate→candidate→baseline 顺序启动独立进程，每进程 3 请求。TPOT 排除 prefill 和启动校准，计时运行不启用 Nsight/native audit。新 profile 本身仍继承 Dynamic K 默认配置；固定 K=4 是与既有实验一致的测量覆盖项。

| 组别 | 请求数 | 全部均值 ms | 首次请求均值 ms | 重复请求均值 ms |
|---|---:|---:|---:|---:|
| 已提交配置 | 6 | 22.515 | 23.111 | 22.218 |
| 自适应配置 | 6 | **22.067** | **22.432** | **21.884** |

候选两个进程的均值为 22.131/22.002 ms，对照为 23.549/21.482 ms。候选单请求最大值 23.461 ms。基线进程间波动大于均值收益，因此结论是当前样本通过不劣化标准，尚不足以确认稳定性能收益。生成期间 verify 轮数与接受 token 数也会变化；每请求固定输出长度，但不宣称逐 token 轨迹一致。

四进程的完整生产源码哈希相同，配置差异仅上文三项。候选启动校准约 3.70–3.72 秒。[final_summary.json](final_summary.json) 保存接受判断，[final_requests.csv](final_requests.csv) 保存全部 TPOT、verify 轮数和接受 token 数。

探索阶段结果全部保留；选择候选后才运行上面的独立复测：

| 探索组 | 上限 / 最大窗口比例 | 3 请求平均 TPOT ms |
|---|---|---:|
| 已提交配置 | 16 / 0.8 | 21.508 |
| 自适应 | 32 / 0.9 | 22.747 |
| 自适应，最终选择 | 32 / 0.8 | 21.950 |
| 自适应 | 32 / 1.0 | 21.999 |
| 自适应 | 16 / 0.9 | 22.810 |

探索阶段自适应并没有超过该次最快基线，所以没有据单次结果直接宣称收益。完整数据见 [screening_summary.json](screening_summary.json)。最初 0.9 与其对照运行后，仅补充了反馈计数导出和纯 DMA 越界计数；之后各探索组和最终复测的调度实现未改变。

**预算确实在调整**

最终两候选进程中，排除 warmup 后已消费 **344 个批次反馈**，有 **3 次**“传输结束加发布预留超过段末”，纯传输结束超过段末 **0 次**（均采用 0.05 ms 容差）。这里统计已消费的反馈，末尾尚未轮询及无提交的边界不混入分母；不将这些数字表述为所有 CUDA 工作都零超时。

以首个候选的 bucket 5 为例，warmup 末 S0/S1 的预算分别为 11/11，后续上升到 16/14，再随段时间变化回落到 15/13；在线退让系数分别从 0.8 恢复到 0.9/0.85。它们没有固定发满 32。独立 Nsight 中的调整如下，图内 host audit 会影响时间，不能替代无 profiler TPOT：

![逐段自适应预算与实际提交数](budget_adaptation.png)

图中蓝线是时间预算允许数量（受资源上限裁剪），橙线是实际提交数量。两者差距来自候选、slot、inflight 或提交期间剩余窗口限制。S2 即使预算尚有空间，也常因可准入候选不足而少发；预算增加不等于传输会自动填满。

具体地，S2 的 15 个边界全部耗尽候选迭代器，预算停止计数为 0，slot/reservation 合并跳过计数仅 2。当前动态路径已移除旧 top-N 预截断，因此这次迭代器耗尽可以作为候选不足的证据。

**设备边界与正确性**

独立 trace 关联 **1,272 次 H2D**、**2,544 次 D2D**、**1,272 次 publication**，每条 H2D 为 9 MiB，独立 audit 的权重复制与 commit 计数闭合。能找到前一个 GPU segment 的 **1,269 条 H2D** 均未提前跨界（1 μs 容差，含 S0 跨阶段边界）；捕获首段的 3 条无捕获内前驱，另用设备事件顺序测试验证。

verify S0–S3 的每边界平均提交数分别为 10.73/10.00/6.53/12.53，实际 H2D 活跃时间为 3.808/3.549/2.325/4.491 ms。没有为了提高占用率强制每段提交同样数量。

[设备时间线对比](boundary_comparison.png) 展示已提交配置与自适应配置各自独立 trace 的 R2，横轴范围不同。它用于检查物理位置，不用单个 profiler round 判断性能。[boundary_validation.json](profile/boundary_validation.json)、[逐批预算状态](profile/budget_states.json)、[原始 Nsight](profile/on.nsys-rep)、[SQLite](profile/on.sqlite) 均保留。Nsight 的 CUDA/NVTX 完整性警告见 [nsys_diagnostics.json](profile/nsys_diagnostics.json)；闭合计数仅针对独立 audit 覆盖的权重传输，不保证所有其他事件完整。

相关 CPU 回归测试 **194 passed、19 skipped、4 subtests passed**；启用 CUDA 的测试组 **13 passed**，覆盖真实事件越界反馈、旧/新权重读者顺序、预算增减、bucket/segment 隔离、异步轮询和候选不足时不盲目扩张。见 [cpu_tests.log](cpu_tests.log) 与 [cuda_tests.log](cuda_tests.log)。实际 Dynamic K 及生成后权重检查单独保存在 [active_cost_smoke.json](active_cost_smoke.json)，不混入固定 K=4 性能汇总。

Dynamic K 检查中，自动 warmup 覆盖 bucket 2–10，每 bucket 2 个排除首次后的有效成本样本，取得 **30 条 route cost model 观测**，额外校准 **9.49 秒**；随后两个请求 TPOT 为 **21.475/22.431 ms**。生成后检查 48 层所有 resident slots 的固定采样位置，共 **126,720 个权重值**，全部与 CPU 原权重相等，pending transfers=0，反馈事件也已全部排空。这是运行与权重采样验证，不代替多任务质量评测。

**复现**

本提交收录实现、配置、测试、报告、结果汇总和 PNG 图。原始 Nsight、逐请求运行目录与分析辅助脚本保留在本地实验目录；完整复算需要这些本地材料。

各计时目录保存 `command.json`、`result.json`、`source_hashes.json`、`sources.zip` 和进程退出信息。`sweep.py` 固定本机 Python 环境、GPU2 和 CPU affinity，并检查目标 GPU 未占用；使用新目录名可复跑：

```bash
python experiments/prefetch_pipeline/adaptive_budget_20260913/sweep.py baseline:recheck_baseline0 adaptive80:recheck_candidate0 adaptive80:recheck_candidate1 baseline:recheck_baseline1
```

[summarize_final.py](summarize_final.py) 复算本次结果，[analyze_boundary.py](analyze_boundary.py)、[plot_adaptation.py](plot_adaptation.py) 复算设备证据与图。新 profile 的解析检查见 [profile_resolution.json](profile_resolution.json)。本次证据不覆盖多提示词长上下文性能；单一 transfer stream 是当前反馈实现的显式配置约束。
