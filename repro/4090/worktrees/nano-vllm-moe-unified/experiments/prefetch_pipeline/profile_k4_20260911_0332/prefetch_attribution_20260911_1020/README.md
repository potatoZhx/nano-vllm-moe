# Draft prefetch 调用链与正确时间线

绘图已修正。draft 图上的空白有三种不同含义：本次调用返回 0；本次调用产生的
H2D 延迟到后面的 draft；phase-1 H2D 在 GPU S0 之前，旧交互图的窗口把它裁掉了。
当前实现不能按“每个 GPU segment 内必有一批 H2D”来解释。

- [完整交互时间线](plots/timeline_corrected.html)：原始 OFF/ON 与补录诊断 ON，全部轮次、draft、verify、segment；可以跟随 batch 跨调用查看。
- [D1 批次跨 D2/D3 的调用链图](plots/draft1_batch_followthrough.png)。
- [原始 round 2 的 OFF/ON 修正图](plots/original_round2_corrected.png)。
- [原始 D1 的完整窗口](plots/original_draft1_full_window.png)。
- [原始 OFF R13 / ON R15，均接受 4/4 的 verify 图](plots/original_verify_4accepted_corrected.png)。
- [诊断 D1/D2 的全部资源行](plots/diagnostic_draft_chain.png)及[verify 目标归属图](plots/diagnostic_verify_targets.png)。

每张 PNG 同目录有 PDF/SVG。所有原始测量、报告和 SHA256 清单保留；本目录是新增且可删除回退的实验产物。

## 先从调用链解释空批次

默认 auto Qwen profile 采用 `PredictivePrefetchRuntime`，实际模式为
`draft_segment_indexed`。固定 K=4、`draft_stop_policy=none`，acceptance predictor
关闭；CPU expert execution 的兼容开关保持前次实验设置。
本次诊断保存的完整 config 与原始 ON profile **逐字段相同**。

```mermaid
flowchart TD
    A[run_draft / begin_draft_iteration] --> B[新一轮清空 draft index；phase1 预取 S3]
    B --> C[graph.replay：异步提交一个 segment]
    C --> D[offload_async：metadata stream 等待计算流，再 D2H]
    D --> E[同一个 metadata worker 队列]
    E --> F[等待 event / collect CPU metadata]
    F --> G[observe_draft：更新当前 segment 的候选 index]
    G --> H[submit_draft_segment_indexed_prefetch]
    H --> I{目标 segment 有可用候选？}
    I -->|否| J[返回 0，无 weight DMA]
    I -->|是| K[预算检查 / 选择 slot / reserve]
    K --> L[两个 cudaMemcpyAsync：gate_up 与 down]
    L --> M[实际 H2D 可落在后续 draft / verify 时间窗]
```

源代码定位（相对仓库根目录）：

| 环节 | 文件与行号 | 直接影响 |
|---|---|---|
| 新轮清队列、phase1 | `nanovllm/expert/prefetcher/predictive.py:111`、`:129` | draft index 不继承上一轮；phase1 单独提交 |
| 原始路由记录 | `nanovllm/models/qwen3_moe.py:567` | metadata 记录发生在 draft reroute / cached plan 前，仍能含 uncached experts |
| 分段 metadata hook | `nanovllm/engine/execution/cudagraph/draft.py:132`、`:57` | hook 位于 host replay 之后，不是 GPU 执行完的同步回调 |
| D2H 与 event | `nanovllm/expert/runtime_meta.py:536` | metadata 流等待计算流，D2H 完成后才能消费 |
| 共享 worker 队列 | `nanovllm/engine/prefetch_wiring.py:1354`、`:1113` | draft 和 verify metadata 依次处理 |
| 观察 draft | `nanovllm/expert/prefetcher/predictive.py:94` | 只更新 draft index，不向 long-term index 注入 prefill/verify 历史 |
| 目标映射 | `nanovllm/expert/prefetcher/predictive.py:152` | S0→S3，S1→S1，S2→S2，S3→S3 |
| 候选过滤 | `nanovllm/expert/prefetcher/indexes.py:319`、`:463` | 入队过滤 cached/pending；选择时再过滤 inflight/cached/pending/过期 |
| 实际提交 | `nanovllm/expert/prefetcher/base.py:751`、`:141` | 可返回 0；成功后每个 expert 两条 weight DMA |

**每轮第一次 draft 的 S0 空批次有确定原因**：`observe_draft` 更新的是 S0 的候选，
但紧随其后的提交查询 S3；本轮 S3 metadata 尚未处理，S3 index 为空。
S0 的候选不是没有记录，而是此处没有查询 S0。phase1 从另一条频率路径选 S3 experts，
不会填充 draft index，所以 phase1 有传输也不改变这一结论。

本次补录在 round 2 D1 的 S0 观察后，S0 index 已有 **60** 个候选，而查询的 S3
index 为 **0**。S1、S2、S3 观察后分别查询到 **50、62、33** 个可用候选，各提交
3 experts。默认边界上限 16 不等于每批必发 16：每个 expert 为 9 MiB，按配置
12 GB/s 估算约 0.786432 ms；3 ms 的传输预算通常允许 3 个，第 4 个将超过预算。

## 为什么有提交，D1 的 GPU segment 内仍没有 H2D

补录 ON round 2 D1 的完整调用范围为 **0–18.015 ms**。下表均相对 D1 调用起点，
来源/目标/batch ID 是运行时实录，实际 DMA 通过 CUDA runtime correlation ID 关联。

| 来源 | Batch | 目标 | 提交 experts | 实际 DMA 包络 | 实际发生的调用 |
|---|---:|---|---:|---:|---|
| phase1 | 300 | S3 | 2 | 0.646–1.361 ms | D1，GPU S0 前 |
| D1 S0 metadata 后 | 310 | S3 | 0 | 无 | 目标 index 为空 |
| D1 S1 metadata 后 | 314 | S1 | 3 | 20.485–23.408 ms | D2 |
| D1 S2 metadata 后 | 324 | S2 | 3 | 27.092–28.172 ms | D2 |
| D1 S3 metadata 后 | 332 | S3 | 3 | 34.380–35.454 ms | D2 / D3 |

包络内可能有 DMA 间隙，不能把整段包络当成传输 busy 时间；图中的 DMA 矩形保留逐条实际区间。

在这个例子里，**上一轮 verify 的 metadata 处理跨入 D1，并持续到 D1 的 11.282 ms**。
同一个 worker 因而较晚处理 D1 的四份 metadata。其 D2H 结束到 worker 进入处理的
间隔分别是 **5.860、7.690、11.375、11.280 ms**；这四份 metadata 的 D2H busy
各仅约 0.004–0.007 ms，worker 内 `cudaEventSynchronize` API 各仅约 0.005–0.007 ms。

因此这一例子的延迟证据指向主机队列和 metadata 处理过程。没有采集线程调度/GIL
剖析，不能进一步把全部间隔归因于 GIL。`Host metadata process` 行含原始等待、
collect、索引更新和提交；它不是 CPU experts 计算行。

旧 trace 没有 batch ID，不能用这次新运行断言旧运行每个空白的精确来源。
新运行直接验证了这条跨调用路径；原始 ON R2 D1 也确实只有 GPU S0 前的
**0.712520 ms** phase1 权重 DMA，四个 GPU segment 包络内权重 DMA 为 0。

## 全部诊断调用的核对结果

这是一份独立的 64-token ON 诊断请求，有额外 Python 探针开销，不能用其 TPOT 替换此前无 profiler 的 ON/OFF 对照。

| 检查 | 结果 |
|---|---:|
| verify 轮数 / draft 调用数 | 16 / 61 |
| draft segment metadata / submit 调用数 | 244 / 244 |
| draft 边界成功提交 / 返回 0 | 224 / 20 |
| 首次 D1 S0 查询空 S3 | 16 |
| S3 候选全部已 inflight | 3 |
| 末轮 D1 S3 index 为空 | 1 |
| draft / verify / phase1 提交 experts | 668 / 256 / 32 |
| transfer 调用 / 实际 weight DMA | 956 / 1912 |

末轮 D1 S3 的 12 层 metadata 确实经过 index 更新及缓存过滤，但没有留下候选。
此探针没有在入队过滤时细分 cached 与 pending；结论保留为“经缓存/待发布过滤后
index 为空”。三次全部 inflight 的样本分别为 R7 D2 S0、R10 D2 S0、R13 D2 S0。
这 20 次没有发现 step/adaptive/transfer budget 返回零或 stale metadata 跳过提交。

1912 条记录到的 weight DMA 全部唯一关联到 956 个 transfer 调用，每个调用恰好
对应 6 MiB gate_up + 3 MiB down。每个 draft 都有完整的 S0–S3 metadata 链。
每个 verify segment 仍逐层核验 CPU body、CPU queue 和 result sync，draft 的 CPU
expert compute 为 0。

Nsight 仍输出通用的“可能未采集全部 CUDA/NVTX 事件”诊断及子进程无事件提示，
原文保存在 [nsys_diagnostics.json](diagnostic/nsys_diagnostics.json)。上述核对证明了
记录内的对应关系与计数一致性，不宣称排除了所有 CUPTI 丢失可能性。

此次 runner 还直接导出了 `engine_step_traces`，每轮 `accepted_draft_tokens`
与保存的 token 快照重建结果逐项相等：61 个 proposed draft 中接受 47 个，
`1 prefill + 47 accepted draft + 16 verify next = 64`。
这些是新诊断请求的计数；此前原始 ON 的 65/46、OFF 的 79/42 不变。

- [逐次 metadata 链、D2H、worker 时间](diagnostic/draft_metadata_chain.csv)
- [所有预取批次与零提交结果](diagnostic/prefetch_batches.csv)
- [逐 DMA 的来源、目标、layer/expert、host API 和实际时间](diagnostic/prefetch_dma.csv)
- [原始补录数据及完整候选计数](diagnostic/on.json)
- [逐轮接受数](diagnostic/round_acceptance.csv)与[接受数验证](diagnostic/acceptance_validation.json)

## 绘图修正与验证

完整 phase 视图采用 `run_draft/run_verify` 的 NVTX 调用范围，修正旧 viewer 采用
GPU segment 包络导致的裁剪。只有显式选择“聚焦 GPU segment”时才缩小到设备包络。

资源行拆为 GPU kernels、H2D weights、H2D other、D2H、CPU experts、CPU queue、
CPU result sync；host graph API、weight-copy API、metadata hook/offload/process
另外展示。原始 OFF 的 metadata hook 可以是无操作，不能当作实际 D2H。
图顶的 GPU segment 色带是执行包络，不是 GPU kernel busy 时间。

诊断权重 DMA 按**记录的目标 segment**上色，hover 有来源 round/draft、batch、
layer/expert 和实际时间。原始数据中未知的批次/目标保持未知。微小 DMA 不加宽
持续时间；另以短线标记起点，并提供六位小数时间、缩放和平移。
灰色无活动区间不推断等待原因，CPU result sync 的原生等待/同步单独显示。

- 每个 segment 的细分统计：[原始 OFF](plots/off_segments.csv)、[原始 ON](plots/on_segments.csv)、[诊断 ON](plots/diagnostic_segments.csv)。
- 完整调用及包络之外的传输：[原始 ON](plots/on_full_phases.csv)、[诊断 ON](plots/diagnostic_full_phases.csv)。
- H2D 两类的逐个空隙：[原始 ON](plots/on_h2d_gaps.csv)、[诊断 ON](plots/diagnostic_h2d_gaps.csv)；其余资源空隙见原始 `../results_with_wait/*_gaps.csv` 和本次 `diagnostic/on_gaps.csv`。
- [数据验证](plots/validation.json)与[交互逻辑验证](plots/viewer_validation.json)。交互验证运行真实 JS 事件处理器，使用 Node VM 的 DOM/canvas mock；PNG 已人工查看，未声称做过浏览器像素截图验证。

## 复现与回退

在仓库根目录运行离线分析（不重新加载模型）：

```bash
task_dir=experiments/prefetch_pipeline/profile_k4_20260911_0332/prefetch_attribution_20260911_1020
task_python=experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python
"$task_python" "$task_dir/analyze_attribution.py"
"$task_python" "$task_dir/plot.py"
node "$task_dir/check_viewer.cjs"
```

重新采集独立诊断请求：`bash "$task_dir/reproduce.sh"`。脚本创建新目录，顺序完成
ON 采集、导出和绘图，不覆盖本次结果。原始 OFF/ON 图始终读取既有 profile 数据。
process-local wrappers 仅在实验 runner 安装，不修改核心文件、原生二进制或预取策略，
不添加逐 segment CUDA synchronize。捕获结束只在原有 final-drain 范围补充 worker drain。
新增调用探针可能影响 host 自适应预算与异步时序，因此专用于诊断。

删除本目录即可回退此轮全部变更。`experiments/` 之外的工作区保持干净。
