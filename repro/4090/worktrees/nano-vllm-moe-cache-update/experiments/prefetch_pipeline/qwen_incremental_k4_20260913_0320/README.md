本次已完成指定 `qwen_cache_update_packed_slab_snapshots_incremental` 配置的 prefetch_pipeline 实验：固定 K=4、关闭 Dynamic K，分别进行无 profiler 的 OFF/ON 计时和独立 Nsight 诊断。当前单提示词工作量中，ON 明显降低 TPOT，verify 原生 CPU experts 计算也下降；所有被记录的 draft/verify segment 边界均成功提交预取。

实验日期：2026-09-13 UTC。仓库为 `nano-vllm-moe-cache-update`，分支 `research/cache-update-20260911`，HEAD `960dcb9f3c8b393dcbb42e3cadd2f33448836ddd`。实现与用户指定的[增量 cache update 报告](../../../docs/cache_update/qwen_incremental_cache_update_report_20260913.md)一致；报告注明生产实现冻结于 `c0b1da3`。

本次新增文件全部位于当前实验目录。未改动生产代码、默认配置或安装环境，保留实验开始前已有的两份文档修改。[validation.json](validation.json) 验证原有文档哈希和 tracked diff 均保持不变。所有探针与 KV 限制只作用于实验进程，回退可将本目录移出仓库，无需恢复生产文件。

**配置与工作量**

显式加载 [incremental TOML](../../../configs/experiments/qwen_cache_update_packed_slab_snapshots_incremental.toml)，模型创建后逐项断言其中的值实际生效。不能仅用 Qwen `auto` 替代此 profile。沿用先前 prefetch_pipeline 的 [38-token 数据库索引提示词](prompt.txt)，每请求输出 64 tokens，temperature=0、seed=42、ignore_eos=True、单请求。它不是原技术报告的 Dynamic K / MMLU 工作量，结果不能与报告中的历史最优数据直接相减。

| 项目 | 两组共同设置 |
|---|---|
| 模型 | `/data1/models/Qwen3-30B-A3B`，BF16 |
| 资源 | 物理 GPU2，RTX 4090；CPU affinity 64–96（含端点）；KT 16 threads |
| 专家缓存 | 1920 slots，名义比例 0.3125，profile_weighted 分配，LRU |
| KV | 25 blocks；仅下调自然可用容量，可用量不足 25 时直接失败 |
| Draft | `max_draft_tokens=4`、`draft_stop_policy=none`、`acceptance_predictor_enabled=False` |
| 尾轮 | 仅因剩余输出预算缩短：`min(4, remaining_before - 1)`；不是 Dynamic K |
| CPU / 输出 | CPU experts 启用；KT AVX2 BF16 执行路径；`kt_graph_output_copy=mapped` |
| 预取 | cyclic next segment、reroute confidence、streaming、early publish、增量候选快照全部按指定 profile |
| 权重 | 每专家 packed 9 MiB H2D，7 experts / pinned slab；安全 staging + D2D publication |
| 环境 | Python 3.12.13，PyTorch 2.9.1+cu128，KT 0.6.2.post4，Nsight Systems 2025.3.2 |

四个计时进程保存的完整 resolved config **唯一差异是 `spec_enable_prefetch`**。`cpu_expert_execution_enabled=True` 在两组均显式设置，KV 也相同。完整覆盖值见 [common.py](common.py)，实际配置、token 和逐请求 engine step trace 见各 `latency/*/result.json`。GPU 启动前检查与运行期间采样一并保留。

**无 profiler 的性能结果**

按 OFF → ON → ON → OFF 顺序运行四个全新模型进程，每个进程连续处理三次相同请求。模型 warmup 和 prefill 不计入 TPOT；TPOT = decode wall time / 63。进程内请求之间保留专家缓存，因此首次与重复请求分开报告。没有安装本实验的 NVTX/native 探针，也没有额外的逐段同步或 CUDA Event 计时。

| 统计口径 | OFF ms/token | ON ms/token | ON 降低 |
|---|---:|---:|---:|
| 首次请求，各 2 次 | 46.670 | 32.622 | 30.10% |
| 重复请求 2、3，各 4 次 | 44.573 | 22.130 | 50.35% |
| 全部请求，各 6 次 | 45.272 | 25.628 | 43.39% |

两个 OFF 进程均值漂移为 0.83%。逐请求原值、接受数和汇总分别见 [requests.csv](latency/requests.csv)、[comparison.json](latency/comparison.json)，图见下方。四个进程的 12 个请求全部成功完成 64-token 输出。

![无 profiler ABBA 计时](latency/comparison.png)

这是单提示词、每组两个独立进程的小样本实验；重复请求相关，未推断统计显著性或跨数据集收益。12 次请求的最终 token 序列并非全部相同，共有 4 种序列；相同 seed 和 temperature 不代表预取、draft 和接受轨迹相同。本次验证长度与记录一致性，未做答案质量评测，也未证明 OFF/ON 输出等价。

**Profile 中的 CPU 计算和接受数**

OFF/ON 各另启一个独立模型进程，捕获首次请求的整个 decode。Nsight 使用 CUDA graph node trace，以实际 graph launch correlation 定位 segment 的 GPU 执行边界。模型加载、warmup、prefill 不在捕获区间内。首次启动 profiler 的停顿和探针本身会扰动时序，因此 profile 中的 TPOT 不用于上述性能结论。

CPU experts 行计量 KT 原生 forward body 的墙钟时间，包括原生内部线程池 dispatch/join；它不包含 Python metadata、外层任务排队或结果同步等待，也不是各 CPU 核 CPU time 的加总。另列 CPU queue、CPU result sync；无路由的原生空调用标成 CPU empty，不算 experts 计算。原生 shim 对当前 KT 二进制进行 SHA-256/ABI 检查；eager 和 CUDA graph 下均完成原实现与探针实现的逐位输出一致性 smoke 检查，见 [smoke_native.json](smoke_native.json)。

下表只统计完整 K=4、verify bucket=5 的轮次，包含 R0，排除输出预算尾轮。OFF 有 19 轮，ON 有 15 轮；两组的上下文、缓存与接受轨迹会分化。这些是各自实测均值，不是固定路由重放。

| 每个完整 verify 调用 | OFF | ON | ON 降低 |
|---|---:|---:|---:|
| 完整调用墙钟时间 ms | 82.185 | 55.658 | 32.28% |
| 原生 CPU experts 计算 ms | 65.923 | 35.958 | 45.46% |
| CPU result sync 范围 ms | 55.918 | 24.949 | 55.38% |
| CPU expert routes（token × layer × expert） | 1270.05 | 592.67 | 53.34% |
| 四段内部无 GPU kernel 活动的时间合计 ms | 62.030 | 31.522 | 49.18% |
| GPU kernel 活动时间 ms | 18.920 | 20.692 | — |
| H2D DMA 活动时间 ms | 0.002 | 5.578 | — |
| D2H DMA 活动时间 ms | 0.222 | 0.280 | — |

完整调用时间包括 segment 之间和前后的主机工作；四段 GPU 执行包络的合计则为 80.280→51.527 ms，两者不能混称。不同资源的时间互相重叠，CPU 计算和 sync 等待也重叠，不能相加推算调用时间。“无 GPU kernel”期间可能仍有 memcpy 或 CPU 工作，不等于 GPU 硬件整体空闲，也不能全部归因为 CPU 等待。机器可读汇总见 [profile/comparison.json](profile/comparison.json)。

![每个 verify segment 的执行与空隙](plots/verify_segment_summary.png)

两组所有 draft 调用的原生 CPU experts 计算均为 **0**。draft 中的 CPU metadata 工作和 publication 主机管理仍存在，图上单独显示。

| 整个 profile 请求 | OFF | ON |
|---|---:|---:|
| Verify 轮数 | 21 | 16 |
| Draft token 总数 | 79 | 61 |
| 接受的 draft token 总数 | 42 | 47 |
| 接受比例 | 53.16% | 77.05% |
| 最终输出 | 1 prefill + 42 accepted + 21 verify-next = 64 | 1 + 47 + 16 = 64 |

每一轮均直接保存 engine trace 的接受数，并与前后 token 快照逐 token 重建结果核对，全部一致。CSV 包含 draft_count、accepted/rejected、verify-next、上下文长度及哈希、接受 token IDs、round/verify/CPU 时间；见 [OFF](profile/off_round_acceptance.csv)、[ON](profile/on_round_acceptance.csv) 和 [acceptance_validation.json](profile/acceptance_validation.json)。同轮编号不保证相同上下文。

![逐轮 verify、CPU 计算与接受数](plots/round_acceptance.png)

**Draft 预取调用链和真实 H2D 归因**

本 profile 的 [draft segment 入口](../../../nanovllm/engine/execution/cudagraph/draft.py)先尝试安全发布已就绪权重，再调用 `submit_draft_segment_indexed_prefetch`，然后 replay 当前 segment graph。[base.py](../../../nanovllm/expert/prefetcher/base.py) 计算下一个 cyclic segment，按预算逐项消费 [_iter_cyclic_segment_candidates](../../../nanovllm/expert/prefetcher/predictive.py)；逐层优先选择本轮已发布 draft 快照，否则 verify history，再否则 prefill history。候选提交后通过 `_begin_prefetch_transfer` 产生实际 H2D。verify 同样在 segment 入口提交下一个 segment 的预取。

ON trace 共记录 **244 次 draft 边界、64 次 verify 边界，全部 submitted > 0**，目标顺序均为 S1→S2→S3→S0；全部主线程提交早于对应源 segment 的 graph replay。draft 提交 730 个专家，verify 提交 252 个专家。这里没有观察到之前的 draft 空预取现象。

以 R2/D1 为例，四个边界各提交 3 个专家：S0→S1、S1→S2、S2→S3 分别使用目标段 12 层的 verify 快照，S3→S0 使用已经发布的本轮 draft 快照。因而尚未运行的目标段也能从 history 获得候选。这个结论限定于当前 profile 和本次 trace；就绪但为空的 draft 快照、resident/pending 过滤或预算耗尽，在其他时序下仍可能导致零提交。

![R2/D1 的边界、packed H2D 与安全 D2D](plots/on_draft_boundary_targets.png)

探针为每个 batch / transfer / commit 分配 ID，记录 source、round、draft、frontier、target segment、layer、expert、slot、generation。通过 NVTX 范围中的 CUDA runtime correlation ID 与实际 CUPTI memcpy 关联，区分主机提交时间和设备传输时间；没有假定“每专家两条 H2D”。本次核对结果为：

- 982 次 transfer 对应 **982 条实际 9 MiB H2D**，无缺失、重复或无法归因的权重 H2D。
- 982 次成功 publication commit 对应 **1964 条 D2D**，每次为 6 MiB + 3 MiB，全部通过 slot/generation 匹配到先前捕获的 H2D。
- 308 个 batch 的提交数分别等于其关联 H2D 数；所有批次目标顺序与 graph 前提交顺序均通过断言。

权重 H2D 的位置按真实设备起止时间绘制，并按目标 segment 上色；它可以在当前 graph 开始前、段间或下一阶段执行，不能只从某个 graph 的内部寻找该边界发出的 H2D。完整 phase 窗口保留 S0 前和 S3 后的传输，表格也单独记录这两部分。

由于 `kt_graph_output_copy=mapped`，[mapped output kernel](../../../nanovllm/layers/fuse_moe/mapped_output.py) 在 CPU 结果就绪后，经 PCIe 读取 mapped pinned host memory。它属于 GPU kernel，不是 CUPTI H2D memcpy。因此 H2D DMA 行不代表全部物理 PCIe 读流量。本次图额外标出 GPU mapped read 子集，不能再与 GPU kernels 行重复相加。权重 D2D 在 GPU 内发生，也不归入 PCIe。D2H 与其他小 H2D 单独显示；小事件用起点刻度辅助定位，实际持续时间没有人为加宽。

详见 [attribution_summary.json](profile/attribution_summary.json)、[prefetch_batches.csv](profile/prefetch_batches.csv)、[prefetch_dma.csv](profile/prefetch_dma.csv)、[weight_d2d.csv](profile/weight_d2d.csv) 和 [attributed_records.json](profile/attributed_records.json)。候选日志仅记录 streaming iterator 实际 yield 的项，不声称扫描了整个候选索引。

**图与逐段数据的入口**

[交互时间线](plots/timeline_corrected.html) 是独立 HTML，含两组全部轮次，可选择 round、draft/verify、缩放和平移、悬停事件、点击 batch 定位传输。默认窗口是完整 phase，显示 graph 提交、metadata、GPU kernels、H2D 权重/其他、D2H、CPU experts/queue/result sync、D2D 权重/其他、mapped read 和 publication。逐段表格提供执行时间、资源活动与空隙；空隙表示该轨道没有记录活动，原因需结合相邻轨道判断。

- 常规对比：[R2 完整轮次](plots/round2_off_on.png)、[R2 第一次 draft](plots/round2_draft1_off_on.png)、[R2 verify](plots/round2_verify_off_on.png)。对应 PDF/SVG 同目录保存。
- 更大差距示例：[OFF R13 / ON R14，两组均接受 4 tokens](plots/verify_equal_acceptance.png)。verify 85.418→37.132 ms，CPU experts 69.355→16.212 ms；完整轮次 141.460→106.729 ms。这是事后选取的示例，上下文长度 78/95，不用于代替平均收益。
- 全部候选配对和选择依据：[all_full_k4_pairs.csv](profile/all_full_k4_pairs.csv)、[selected_pairs.json](profile/selected_pairs.json)。R0 与预算尾轮不参与挑选；最大同编号差异为 R14，但接受数为 OFF 0 / ON 4。
- 逐段活动：[OFF segments](plots/off_segments.csv)、[ON segments](plots/on_segments.csv)；完整 phase 的边界外传输：[OFF](plots/off_full_phases.csv)、[ON](plots/on_full_phases.csv)。
- 各轨道逐个空隙：[OFF](profile/off_gaps.csv)、[ON](profile/on_gaps.csv)；权重 H2D、D2D 和 mapped read 的补充空隙：[OFF](plots/off_transfer_gaps.csv)、[ON](plots/on_transfer_gaps.csv)。段间空隙另存 `profile/*_segment_boundary_gaps.csv`，原生逐层计算/排队/同步见 `profile/*_cpu_layers.csv`。
- 原始证据：`profile/{off,on}.nsys-rep`、同名 SQLite、`*.timeline.json.gz`（Chrome/Perfetto），以及六个模型进程的完整运行日志、resolved config 和输出 token。

Nsight 两组都发出 “Not all NVTX/CUDA events might have been collected” 提示，子进程还报告没有事件。原始诊断完整保留于 [nsys_diagnostics_all.json](profile/nsys_diagnostics_all.json)。本次对目标工作量做了额外结构核验：所有预期 segment 均存在（OFF 400、ON 308）；每个 verify segment 均有 12 个原生 body/empty、12 个 queue、12 个 result-sync；各 phase/bucket/segment 的 graph 节点数保持一致；上述全部权重传输都可关联。没有据此宣称 Nsight 的所有进程与所有事件绝对完整。

静态图已经检查。交互页面的实际 JavaScript 经 Node VM + DOM/canvas mock 验证，覆盖完整 phase 窗口、14 列 segment 表、batch 导航、缩放及 H2D/D2D/mapped 轨道，见 [viewer_validation.json](plots/viewer_validation.json)；未进行真实浏览器像素级自动测试。

**复算与再次运行**

现有原始结果可直接离线重算，不需要 GPU：

```bash
cd /home/linke/nano-vllm-moe-cache-update/experiments/prefetch_pipeline/qwen_incremental_k4_20260913_0320
task_python=/home/linke/nano-vllm-moe-unified/experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python
"$task_python" summarize_latency.py
"$task_python" analyze_results.py
"$task_python" plot.py
"$task_python" summarize_profile.py
"$task_python" validate.py
node check_viewer.cjs
```

再次采集应先把本目录根部的 `.py`、`.cpp`、`.html`、`.cjs`、`.sh` 及 `prompt.txt` 复制到 `experiments/prefetch_pipeline/` 下新的同级空目录（不复制结果目录；native .so 缺失时自动编译）。在那里依次执行 `"$task_python" run_latency_abba.py`、`"$task_python" summarize_latency.py`、`bash run_profiles.sh`。采集驱动要求输出目录尚不存在，以保留这次原始结果。`validate.py` 的仓库保留性检查使用本次 initial_state，新的实验应先保存其自己的初始状态。两个采集驱动都固定 GPU2 / CPU64–96，需串行运行。

[provenance.json](provenance.json) 保存环境、源码与配置哈希、ABI 和初始状态；[SHA256SUMS](SHA256SUMS) 覆盖本次脚本和产物（排除自身及 Python bytecode）。重新绘制后文件哈希可能变化，应重新生成 manifest。
