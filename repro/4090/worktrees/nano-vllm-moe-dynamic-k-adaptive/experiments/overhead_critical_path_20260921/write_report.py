"""Produce the concise paper paragraph and the complete Chinese audit."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'results/overhead_critical_path_20260921'


def main():
    a=json.loads((OUT/'analysis.json').read_text());n=json.loads((OUT/'nsys_analysis.json').read_text())
    t={r['component']:r for r in a['table']};d=a['detail']
    control=sum(t[k]['exposed_ms_per_token'] for k in ['decision','control_support','acceptance_gpu'])
    decision=d['decision']['host'];floor=a['probes']['empty_gpu_ms'];weight=d['weight_wait']['exposed']
    paragraph=(
        r'Table~\ref{tab:overhead} separates foreground work from exposed compute-stream time '
        'for direct-active decoding on Qwen3-30B-A3B with an RTX 4090 '
        '(eight MT-Bench prompts, 512 output tokens, two instrumented runs). '
        'All ms/token values are amortized over generated decode tokens, excluding the first token of each request. '
        f"K decisions average {decision['mean']*1000:.1f}~$\\mu$s per evaluation (P95: {decision['p95']*1000:.1f}~$\\mu$s). "
        f"Together with entropy/acceptance estimation and host support, they expose {control:.3f}~ms/token. "
        f"Draft and verify prefetch submission take {t['draft_submit']['host_ms_per_token']:.3f} and {t['verify_submit']['host_ms_per_token']:.3f}~ms/token of foreground time, "
        f"but their exposed windows are {t['draft_submit']['exposed_ms_per_token']:.3f} and {t['verify_submit']['exposed_ms_per_token']:.3f}~ms/token, respectively. "
        f"Measured management windows total {t['total']['exposed_ms_per_token']:.3f}~ms/token ({t['total']['exposed_decode_pct']:.2f}\\% of decode time). "
        f"Weight-ready windows approach the {floor['p50']*1000:.1f}~$\\mu$s probe floor; this does not establish zero uninstrumented stalls. "
        f"Instrumented versus control TPOT is {a['events_tpot_ms']:.2f} versus {a['control_tpot_ms']:.2f}~ms ({a['events_vs_control_pct']:+.2f}\\%). "
        'We therefore report raw diagnostic windows, retaining probe costs, rather than a removable latency penalty. '
        'End-to-end performance already includes these runtime costs.'
    )
    (OUT/'paper_paragraph.tex').write_text(paragraph+'\n')
    zhlabels={'decision':'K 预测与停止判断','control_support':'信号回读、准备与反馈','acceptance_gpu':'Entropy、估计器及输入拷贝',
        'draft_submit':'Draft 预取提交','verify_submit':'Verify 预取提交','cache_maintenance':'缓存发布、预算与 drain',
        'metadata':'元数据处理及前台等待','weight_wait':'权重就绪依赖','total':'已测管理部分小计'}
    rows=['| 组成 | 主机 ms/token | 暴露 ms/token | 占 decode |','|---|---:|---:|---:|']
    for k,r in t.items():rows.append(f"| {zhlabels[k]} | {r['host_ms_per_token']:.3f} | {r['exposed_ms_per_token']:.3f} | {r['exposed_decode_pct']:.2f}% |")
    process=['| 独立进程 | TPOT ms/token | 轮数 | K 评估数 | 启动校准 s |','|---|---:|---:|---:|---:|']
    for k,r in a['cases'].items():process.append(f"| {k} | {r['tpot_ms']:.4f} | {r['rounds']} | {r['drafted']} | {r['calibration_seconds']:.3f} |")
    compar=['| 进程比较 | 完全相同输出 | 相同 K 直方图 |','|---|---:|---:|']
    for r in a['comparisons']:compar.append(f"| {r['first']} / {r['second']} | {r['identical_outputs']}/{r['requests']} | {r['identical_k_histograms']}/{r['requests']} |")
    ranges=[r['exposed_decode_pct'] for r in a['requests']]
    ratio=lambda k:(1-t[k]['exposed_ms']/t[k]['host_ms'])*100
    meta=d['metadata_lock_wait']['exposed']['mean']*d['metadata_lock_wait']['exposed']['count']/a['decode_tokens']
    detailrows=[]
    for name in ['entropy_gpu','estimator_input','acceptance_gpu','publication','budget_prepare','metadata_enqueue','metadata_flush','metadata_lock_wait','host_drain']:
        v=d[name]
        detailrows.append(f"| `{name}` | {v['host']['count']:,} | {v['host']['mean']*1000:.2f} | {v['exposed']['mean']*1000:.2f} | {v['exposed']['p95']*1000:.2f} |")
    report=f'''# direct-active overhead：工作量、隐藏路径与暴露窗口

本分析完成独立进程 ABBA：2 次未插桩对照、2 次完整计时，每次 8 个固定请求、每请求 512 个输出 token。正式计时共 **{a['measured_requests']} 个请求、{a['rounds']:,} 轮、{a['drafted']:,} 次 K 评估、{a['decode_tokens']:,} 个 decode token 间隔**。另有独立的 2×128-token Nsight 诊断，不混入正式表格。

**可用于论文的结论：主机工作量不能直接解释成延迟损失；预取提交存在明显覆盖，但 draft 提交、缓存管理与前台控制仍有可测的暴露成本。** 已测管理部分的原始计算流窗口合计 {t['total']['exposed_ms_per_token']:.3f} ms/token，占插桩 decode 的 {t['total']['exposed_decode_pct']:.2f}%。这个数描述观测中的暴露窗口，不是移除所有管理逻辑后必然节省的 TPOT，也不是整个方法相对某一基线的因果 overhead。

## 可直接放入单栏论文的表格

{chr(10).join(rows)}

Host 是前台线程的独占 wall time；Exposed 是同一计算流上 CUDA event 之间的实际 elapsed time，扣除已单列的嵌套子区域。分母为 Σ(output_tokens−1)，与 TPOT 一致。GPU 辅助运算和 GPU 已无工作时的主机调度间隙都会进入 exposed 列，因此它不是仅统计 GPU kernel 的表。主机列与暴露列不能相加。

**分母复核：表中是 amortized per generated decode token，而不是 per round。** 原始测量发生在每次作用域调用，随后累计并归一化；不是假设每个输出 token 都执行一次上述操作。本次输出 decode token 数为 16×(512−1)={a['decode_tokens']:,}，也等于 {a['normalization']['accepted_draft_tokens']:,} 个接受的 draft tokens + {a['rounds']:,} 轮各自产生的一个额外 token。平均每轮输出 {a['normalization']['generated_decode_tokens_per_round']:.4f} 个 decode tokens。提议但被拒绝的 draft tokens 不进入该输出分母。

| 同一笔累计开销 | 累计 ms | ms/round（÷{a['rounds']:,}） | ms/输出 decode token（÷{a['decode_tokens']:,}） |
|---|---:|---:|---:|
| 已测管理暴露小计 | {t['total']['exposed_ms']:.3f} | {t['total']['exposed_ms_per_round']:.3f} | {t['total']['exposed_ms_per_token']:.3f} |
| K 决策主机时间 | {t['decision']['host_ms']:.3f} | {t['decision']['host_ms_per_round']:.3f} | {t['decision']['host_ms_per_token']:.3f} |

另一个不同口径是 **每次评估**：K 决策累计主机时间 {t['decision']['host_ms']:.3f} ms ÷ {a['drafted']:,} 次评估 = {decision['mean']*1000:.2f} μs/次，不是 μs/round，也不是 μs/最终输出 token。暴露小计的 {t['total']['exposed_decode_pct']:.2f}% 直接由累计暴露时间 ÷ 累计 decode 时间得到，不依赖选用 per-round 还是 per-token 展示。

- [LaTeX 单栏表](overhead_table.tex)（需要 `booktabs`）；[PDF 预览](overhead_table.pdf)；[PNG 预览](overhead_table.png)；[未舍入 CSV](overhead_table.csv)。
- [英文实验末段](paper_paragraph.tex)。PDF 是同一数据的 Matplotlib 排版预览；本环境没有 TeX 编译器。

## 对最终结果的影响如何解释

1. **K 决策位于串行前台。** 单次主机评估平均 {decision['mean']*1000:.2f} μs，P50 {decision['p50']*1000:.2f} μs，P95 {decision['p95']*1000:.2f} μs；其暴露窗口为 {t['decision']['exposed_ms_per_token']:.3f} ms/token。加入 entropy/估计器、信号回读、准备与反馈后，已测控制部分合计暴露 {control:.3f} ms/token。这里计的是当前实现（含原有策略诊断），不是仅计一个数学公式。
2. **Draft 与 verify 提交的隐藏程度不同。** Draft 的 host/exposed 为 {t['draft_submit']['host_ms_per_token']:.3f}/{t['draft_submit']['exposed_ms_per_token']:.3f} ms/token，verify 为 {t['verify_submit']['host_ms_per_token']:.3f}/{t['verify_submit']['exposed_ms_per_token']:.3f} ms/token。以聚合时长作比较，暴露窗口分别比 host 时长小 {ratio('draft_submit'):.1f}% 和 {ratio('verify_submit'):.1f}%。这支持“提交有大量覆盖”；不能把该比值推广为整个 updater 的隐藏比例。
3. **实际暴露不只来自传输等待。** 缓存发布、预算准备和 drain 为 {t['cache_maintenance']['exposed_ms_per_token']:.3f} ms/token，元数据前台处理/等待为 {t['metadata']['exposed_ms_per_token']:.3f} ms/token，其中运行时锁竞争的独占暴露为 {meta:.3f} ms/token。因此“DMA 被覆盖”不等于“缓存更新没有成本”。
4. **主实验已经报告净效果。** 原 [40 请求消融](../qwen_ablation_mt40_20260918/report.md) 的 A4→A5 TPOT 为 22.76→21.71 ms/token，净降低 4.60%；A5 相对具备 CUDA Graph 的 offload 为 1.83×。这些实测端到端数值已经支付了决策、采样信号和 updater 成本，不应再次扣减本表。40 请求与本次 8 请求补充实验不是同一统计总体，且 A4/A5 的输出轨迹不同；不能用两组数值相减来推导“无 overhead 理想加速比”。

## 为什么这些时间具有相应路径语义

测量只在真实 `speculative_step` 内启用。在主计算流上，作用域前后各记录一个 event；所有 elapsed time 都在请求结束后的公共 drain 之后读取，**decode 内不添加全设备同步**。若前序计算覆盖整个主机作用域，两个 marker 会接近相邻执行；若主机工作耗尽已有 GPU 队列，末 marker 的延迟会保留暴露的调度间隙。作用域内在主流执行的辅助 GPU 操作也会计入。

权重消费者的 `wait_event` 单独用主计算流 event 包围，记录的是流经过该依赖的窗口，而不是把主机 API 调用时间当作 GPU 等待。子作用域（如 publication 内的 weight wait）从父作用域扣除；transfer-stream 的拷贝时间单独保存，不加进主流小计，其 enqueue 主机工作仍属于调用方。主机独占计时剔除了嵌套探针 wrapper 的时间。嵌套归属、先后顺序和总量守恒均经过分析器断言。

冻结代码的调度证据：

- [draft 图执行](../overhead_direct_active_20260919_source_snapshot/nanovllm/engine/execution/cudagraph/draft.py)：提交下一 segment 的预取发生在当前 `graph.replay()` 之前，所以只能依靠已有队列提供覆盖。
- [verify 图执行](../overhead_direct_active_20260919_source_snapshot/nanovllm/engine/execution/cudagraph/verify.py)：`predictive_verify_submit_after_replay=True`，提交发生在当前图 replay 之后，可与该图执行重叠。
- [采样器](../overhead_direct_active_20260919_source_snapshot/nanovllm/layers/sampler.py)：`_entropy_unfiltered` 是额外的 compiled softmax/entropy 程序，已计入；不能因为接口称为 entropy reuse 就假定它免费。估计器输入拷贝与 tail replay 也均计入。
- [model runner](../overhead_direct_active_20260919_source_snapshot/nanovllm/engine/model_runner.py)：采样 token 回读已有同步，之后的 signal readback 与 K 决策约束下一次调度。公共 LM head 和常规采样不计入控制开销。
- [metadata worker](../overhead_direct_active_20260919_source_snapshot/nanovllm/engine/prefetch_wiring.py)：后台发布的是候选快照；当前配置由计算边界拥有预取提交。后台可通过前台锁、buffer reuse、flush 或资源竞争产生影响，不能将其 wall time 全部标为“已隐藏”。

## Nsight 独立交叉检查

诊断捕获 {n['forward_graphs']:,} 个前向图、{n['estimator_graphs']:,} 个估计器 tail 图，以及 {n['expert_h2d_operations']:,} 个专家 H2D 操作。专家拷贝的字节数与 {n['transfer_submissions']:,} 次被标记的传输逐项总量对齐。H2D 时间区间并集为 {n['expert_dma_union_ms']:.2f} ms，其中 {n['expert_dma_forward_graph_overlap_pct']:.2f}% 与前向图执行窗口重叠。**图窗口包括内部依赖/CPU host nodes，不能当作 SM busy time；这个重叠比例也不等价于端到端完全隐藏比例。**

独立 trace 中实际估计器 tail 图平均执行 {n['estimator_graph_ms']['mean']*1000:.2f} μs；正式表的 entropy/estimator 行还包括 entropy 计算、输入拷贝及其前台 launch 窗口，因此统计范围更大。诊断 decode 内没有 `cudaDeviceSynchronize`；保留原实现的事件/流同步。Nsight 两个请求 TPOT 为 {n['diagnostic_tpot_ms'][0]:.2f}/{n['diagnostic_tpot_ms'][1]:.2f} ms，仅用于验证调度关系。

[100 ms 时间线](timeline.pdf) / [PNG](timeline.png)；[Nsight 数值与核对结果](nsys_analysis.json)；原始 `complete/diagnostic.nsys-rep` 与 SQLite 均保留。时间线的空白只代表所选作用域没有绘制，不能解释成整机 idle。

## 观察扰动、分辨率与结论边界

{chr(10).join(process)}

未插桩对照 TPOT 加权均值 **{a['control_tpot_ms']:.4f} ms**，插桩为 **{a['events_tpot_ms']:.4f} ms**，相对变化 **{a['events_vs_control_pct']:+.2f}%**。单请求已测暴露比例为 {min(ranges):.2f}%–{max(ranges):.2f}%。这是独立进程实时自适应运行的敏感性检查，包含观测扰动及校准、缓存、K/输出轨迹差异；不是纯 CUDA event 成本，也不能从本表统一减去该百分比。

所有长尾保留在均值中，没有删点或 winsorize。Verify 提交的独占暴露 P95 为 {d['verify_submit']['exposed']['p95']*1000:.3f} μs，但单次最大为 {d['verify_submit']['exposed']['maximum']:.3f} ms；平均覆盖程度并不保证每次提交都被覆盖。最大 20 个暴露窗口的请求/轮次位置在 `analysis.json` 中保留。

每请求首个 decode 轮的已测窗口累计 {a['first_decode_round']['exposed_ms']:.2f} ms，占全部已测暴露的 {a['first_decode_round']['exposed_ms']/t['total']['exposed_ms']*100:.2f}%；其中元数据锁等待为 {a['first_decode_round']['metadata_lock_exposed_ms']:.2f} ms。这说明一部分停顿集中于进入 decode 的边界，不能一概解释成每轮持续的稳态成本；它们实际发生于 TPOT 计时范围内，因此主表完整保留。

{chr(10).join(compar)}

空 GPU 窗口中位 {floor['p50']*1000:.3f} μs，P95 {floor['p95']*1000:.3f} μs。权重就绪窗口平均 {weight['mean']*1000:.3f} μs，P95 {weight['p95']*1000:.3f} μs；正式表保留原始值，不做不可靠的统一 floor 扣减。许多微小等待与观测分辨率同量级，不能据此声称“native 运行零传输阻塞”。探针延迟消费者或改变预取时序，还可能掩盖原本的等待。

GPU 合成校验覆盖三种实际队列情形：GPU 空闲时的主机延迟、被前序 GPU 运算覆盖的主机延迟、消费者等待另一条流的 ready event。每个计时进程都通过这三种断言。事件提前创建，decode 内不分配新计时事件或同步读取计时值。

这里完整分析的是 **Dynamic K / 接受率信号 / predictive cache 管理的可分离作用域**。一般 token/KV/scheduler 管理、公共 LM head/采样、融合进前向图而未单独分离的统计工作不属于小计；后台资源竞争引起的间接延迟也未做因果隔离。不能将小计称为“整个算法全部额外成本”，也不能把异步线程的累计 busy time 与前台 exposed 相加。

旧的 [低侵入主机计时](../overhead_direct_active_20260919_r2/report.md) 测得控制部分 0.341 ms/token、对照变化 −0.55%，可支持主机量级判断；它缺少完整 GPU 信号与等待窗口，未混入新表。`pilot_events/`、`formal/` 是范围验证原型，`complete_guard_attempt*/` 只保留清洁资源检查的失败记录；论文仅使用 `complete/` 的四个正式进程。

## 一次性与资源成本

正式运行的启动成本校准为 {min(r['calibration_seconds'] for r in a['cases'].values()):.2f}–{max(r['calibration_seconds'] for r in a['cases'].values()):.2f} s/进程，发生于测量前。模型加载、图 capture、warmup、prefill 与请求边界 drain 不属于 decode overhead。所有进程使用相同边界 drain 协议；相比旧主机计时，这是一个明确的请求边界变化。

配置固定为 48 层、平均每层 42 个 active expert slots（共 2,016），每专家 9 MiB，active 权重池为 18,144 MiB；预取 staging slots 为 0，KV 固定为 25×256 tokens（600 MiB）。direct-active 重用既有 active 权重容量，并没有申请额外预取 staging 容量。一般 metadata/graph/信号 buffer 与计时器显存未独立拆分，因此这里不声称整个方法零额外显存。

正式 decode 中标记了 {a['transfer']['count']:,} 次专家传输，共 {a['transfer']['bytes']/1e9:.2f} GB，即 {a['transfer']['bytes']/a['decode_tokens']/1e6:.2f} MB/token。transfer-stream event 窗口包含排队依赖，不冒充纯 DMA 时长。请求前后资源计数还保留了 metadata enqueue/collect/observe 等信息，但它们包含 prefill、可能重叠，只存作资源工作量证据，未加入 decode 小计。

## 细分审计与复现

| 作用域 | 次数 | 平均主机 μs | 平均暴露 μs | 暴露 P95 μs |
|---|---:|---:|---:|---:|
{chr(10).join(detailrows)}

使用 Sept19 的隔离快照，160 个源码 SHA256 在每次运行开始/结束核对，生产源码未修改。Qwen3-30B-A3B，物理 GPU2 RTX 4090、CPU 64–96、KT 16 threads、BS1；direct_active=all、K1–9、SVIP reroute_entropy、joint-work cost、greedy、ignore_eos、seed=42+i。输入复用 MT40 计划前 8 条 tokenized prompts，不重新格式化。

28 项现有策略流程测试、4 个 subtests 通过；4 项嵌套归属/跨流计账测试通过；AST 去插桩等价断言和完整长度、每轮接受数、decision/entropy/estimator 调用次数核对均通过。完整 trace、配置、生成输出、协议与源码哈希均保留。

```bash
# 必须使用新结果目录；suite.py 的 OUT 控制目录。
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/overhead_critical_path_20260921/suite.py
# 完成正式运行及独立 Nsight export 后生成所有论文产物：
/home/linke/miniconda3/envs/ktransformers/bin/python experiments/overhead_critical_path_20260921/analyze.py
/home/linke/miniconda3/envs/ktransformers/bin/python experiments/overhead_critical_path_20260921/analyze_nsys.py
python experiments/overhead_critical_path_20260921/write_report.py
```

[逐请求统计](per_request.json)、[完整分析 JSON](analysis.json)、[分析输入 SHA256](analysis_manifest.json)、[流程测试记录](instrumented_flow_tests.xml)。

## 英文论文末段

{paragraph}
'''
    (OUT/'report.md').write_text(report)


if __name__=='__main__':main()
