# 在线控制开销

我们评估 Dynamic K、prefetch 调度和 metadata 任务提交的在线控制成本。实验采用 Qwen3-30B-A3B、单张 RTX 4090、batch size 1 和 direct-active 配置，对 8 个 MT-Bench 请求进行两次计时运行，每个请求生成 512 个 token，共记录 2,384 个 speculative rounds 和 6,389 次 K 决策评估。

主机时间表示控制作用域的独占 wall time；暴露窗口表示这些作用域在计算流上的实际时间区间，内部嵌套调用只计一次。表中所有 ms/token 均按最终输出的 decode token 摊销，分母为 16×(512−1)=8,176；百分比使用同一组插桩运行的 decode 时间。原始窗口保留计时探针成本。

| 控制项 | 主机时间（ms/token） | 暴露窗口（ms/token） | 占 decode |
|---|---:|---:|---:|
| Dynamic K | 0.773 | 0.424 | 2.02% |
| Prefetch 调度 | 3.152 | 0.588 | 2.80% |
| Metadata 管理 | 0.054 | 0.006 | 0.03% |
| 所列控制项合计 | 3.978 | 1.018 | 4.85% |

**Dynamic K。** 控制范围包括 K 预测与停止判断，以及接受率信号计算、回读、状态准备和成本反馈。K 决策单次平均耗时 274.0 μs，P95 为 428.0 μs；包含上述支持步骤后，主机成本为 0.773 ms/token，暴露窗口为 0.424 ms/token，占 decode 时间的 2.02%。

**Prefetch。** 控制范围包括候选选择、准入与预算判断、segment 边界调度和异步传输提交。主机累计时间为 3.152 ms/token，暴露窗口为 0.588 ms/token。其中 draft 提交、verify 提交和预算准备的暴露窗口分别为 0.491、0.031 和 0.065 ms/token。Verify 在当前计算图提交后执行预取调度，提供了较充分的计算重叠窗口；draft 提交仍是主要的前台控制成本之一。

**Metadata。** 控制范围限定为任务描述构造、队列状态登记和任务入队。共测得 27,940 次任务提交，单次主机时间平均 15.66 μs、P95 21.44 μs。摊销后为 0.054 ms/token，计算流上的原始窗口为 0.006 ms/token，占 decode 的 0.03%。

所列控制作用域合计暴露 1.018 ms/token，占插桩 decode 时间的 4.85%。其中，prefetch 调度和 Dynamic K 是主要组成，metadata 任务提交的占比较小。

## 论文英文段落

\paragraph{Control overhead.} We measure online control costs for Dynamic K, prefetch scheduling, and metadata management on Qwen3-30B-A3B with an RTX 4090. K decisions average 274.0~$\mu$s per evaluation (P95: 428.0~$\mu$s). Including signal estimation, readback, and feedback, the measured Dynamic-K scopes expose 0.424~ms per generated decode token. Prefetch candidate selection, budget preparation, and submission take 3.152~ms/token of host time, with 0.588~ms/token exposed. Metadata management exposes 0.006~ms/token. The listed control scopes total 1.018~ms/token (4.85\% of instrumented decode time). Times are amortized over generated decode tokens, excluding each request's first token; raw exposed windows retain probe costs.

## 配套文件

[单栏表格 PDF](results/overhead_critical_path_20260921/paper_control_overhead.pdf) · [表格 LaTeX](results/overhead_critical_path_20260921/paper_control_overhead.tex) · [英文段落 LaTeX](results/overhead_critical_path_20260921/paper_control_paragraph.tex) · [精确数值与计时映射](results/overhead_critical_path_20260921/paper_control_overhead.json)
