# 固定 K=4：GPU / PCIe / 原生 CPU 专家计算 profile

完整结果在 [results_with_wait](results_with_wait/)。两组保持上一轮实验的实际配置，
关闭 dynamic K，均为 `max_draft_tokens=4`、`draft_stop_policy=none`、
`acceptance_predictor_enabled=False`。使用默认 Qwen3-30B-A3B auto profile，
单请求 `max_num_seqs=1`、`cpu_expert_execution_enabled=True` 延续上一轮设置；
GPU 显存比例 0.99、expert cache、CPU 16 线程及 CUDA Graph 配置没有改动。
`off.json` / `on.json` 中保存了全部配置；与上一轮相应配置逐项一致。

每组独立加载模型，顺序运行 OFF、ON，采集第一条相同请求的完整 decode：
同一 38-token prompt、seed=42、temperature=0、64 个输出 token、ignore_eos=True。
prefill 和模型初始化不在采集窗口内。每个完整轮次为 4 次 draft + bucket=5 verify；
输出尾部仍按剩余预算裁剪。OFF 为 19 个完整轮次 + 2 个尾部轮次；
ON 为 16 个完整轮次 + 1 个尾部轮次。

## 图和交互式时间线

- [离线时间线页面](results_with_wait/timeline.html)：浏览器直接打开，无外部依赖。
  可选择 OFF/ON、任意 round、draft 步骤、verify 和 segment；支持放大及悬停查看时间。
- [完整 decode 总览](results_with_wait/decode_overview.png)。
- [第 3 轮放大图](results_with_wait/round_02_off_on.png)：round 从 0 编号，含 20 个 segment。
- [该轮 verify S0 放大图](results_with_wait/verify_segment_0_round_02.png)：展示 L0–11 的 CPU 执行及同步。
- [所有完整 verify 轮次的 segment 均值](results_with_wait/verify_segment_summary.png)。

静态图均提供同名 PDF / SVG。交互页面含全部 400 个 OFF、328 个 ON segment，
并不只包含示例轮次。例图固定使用 round=2，没有挑选 ON 更快的轮次。

## 测量口径

六条轨道共用 Nsight Systems 的时间轴：

| 轨道 | 实际记录内容 |
|---|---|
| GPU kernels | CUPTI 逐 CUDA Graph node 的真实 kernel 活动，按时间并集计算 busy |
| PCIe H2D | CUPTI Host-to-Device DMA，包括预取权重、CPU 输出及其他 H2D |
| PCIe D2H | CUPTI Device-to-Host DMA，包括 CPU 输入和路由/预取元数据 |
| CPU experts | 原生 AVX2 BF16 expert forward 函数执行区间，要求 CPU routes > 0 |
| CPU queue | 原生任务入队前至 CPU worker 开始处理的区间，单独计时 |
| CPU result sync | CUDA host callback 内原生 TaskQueue::sync 的区间，包含结果等待及同步开销 |

CPU experts 是并行专家计算的**墙钟执行延迟**，包括函数内部的线程池调度和汇合，
不是 16 个线程的累计 on-core CPU 时间或仅 GEMM 指令时间。它排除了 Python 调用、
输入 D2H、外层任务排队、prefetch metadata worker 和结果同步。
无 CPU routes 的 forward 仅作为 `CPU empty` bookkeeping 记录，不画成专家计算。
本次 OFF / ON 的 draft 均没有原生 CPU expert、CPU queue 或 CPU result sync 活动。

灰色为空闲，即该资源没有所定义的活动；**不能把全部 GPU 无 kernel 区间称为等待 CPU**。
结果同步有独立的原生区间，可以和 CPU 计算直接对照。
各资源可以并发，CPU 结果同步也可与 CPU expert 重叠，不能把六行时长相加当成总时延。
D2D 和 memset 在原始 trace 中另列，未计入 PCIe H2D / D2H。

segment 的执行包络为该次 CUDA Graph launch 对应设备活动的最早开始至最晚结束，
而非主机 `graph.replay()` 提交耗时；graph 与活动通过 CUPTI correlation ID 关联。
所有层的原生 CPU 事件都校验了时间包络、layer 范围和 bucket；每个 verify segment
必须完整覆盖其 12 层。没有增加逐 segment CUDA synchronize 或逐算子 CUDA Event。

## 本次实测

以下为**完整 K=4 verify 轮次**的均值，排除尾部 bucket；四个 segment 的统计相加，
不包含 segment 之间的边界空隙。OFF / ON 的轮次数分别为 19 / 16。

| 每个完整 verify 轮次 | OFF | ON |
|---|---:|---:|
| 原生 CPU expert 执行 | 82.609 ms | 54.855 ms |
| CPU 结果同步 | 71.960 ms | 44.006 ms |
| GPU kernel busy | 20.237 ms | 21.881 ms |
| GPU 无 kernel 活动 | 78.970 ms | 57.975 ms |
| H2D busy | 0.111 ms | 10.084 ms |
| D2H busy | 0.230 ms | 0.236 ms |
| 四个 segment 执行包络之和 | 99.207 ms | 79.856 ms |
| CPU token-expert routes | 1270.053 | 594.438 |

CPU 专家执行减少 **33.60%**，结果同步减少 **38.85%**，GPU 无 kernel 时间减少 **26.59%**。
这次直接测到了减少 CPU 专家计算及结果等待的收益。

| Verify segment | OFF 执行包络 | ON 执行包络 | OFF CPU expert | ON CPU expert |
|---|---:|---:|---:|---:|
| S0，L0–11 | 25.800 ms | 30.314 ms | 21.547 ms | 18.998 ms |
| S1，L12–23 | 24.528 ms | 17.710 ms | 20.405 ms | 13.235 ms |
| S2，L24–35 | 24.633 ms | 17.953 ms | 20.522 ms | 13.531 ms |
| S3，L36–47 | 24.247 ms | 13.879 ms | 20.134 ms | 9.092 ms |

收益主要位于 S1–S3，S0 仍较慢。round=2 的 S0 为 OFF 24.540 ms / ON 29.728 ms；
ON 在该窗口内有约 10.016 ms 的 H2D 活动，CPU expert 只从 20.279 ms 降至 19.675 ms。
图中较长空隙与 H2D 重叠，提示传输及依赖关系值得继续检查；仅凭重叠不把所有空隙归因于 PCIe。
同一示例轮次 ON 178.91 ms / OFF 163.61 ms，而整次 decode 的 trace 包络
ON 2719.44 ms / OFF 3376.18 ms；单轮快慢不能代表整次请求。

这是第一条请求的 profile，未预热到上一轮独立 route probe 的第四条请求。
因此这里 CPU routes 减少 53.20%，不能直接与旧 warm-cache probe 的 83.61% 比较。
OFF 输出与上一轮第一条请求逐 token 一致；ON 输出和路由受异步预取及采集扰动影响，
并非冻结轨迹的对照。CPU 执行降幅也不等于同路由条件下的单个 expert 加速比。

Nsight 节点采集和原生标记会引入开销。`off.json` / `on.json` 中请求级 TPOT 还含
cudaProfilerStart 的启动耗时，**不用于新的吞吐结论**；上面的资源时间来自采集时间轴。
性能结论仍参考 [未开启 profiler 的固定 K=4 对照](../diagnosis_20260911_0253/README.md)。

## 数据与复现

- `results_with_wait/{off,on}_segments.csv`：逐 segment 的起止、包络、资源 busy/idle、
  段前空隙、CPU routes、主机提交时间。H2D/D2H busy 包含窗口内所有流；
  `*_graph_bytes` 仅统计归属于该 graph 的拷贝字节，不含另一预取流的传输。
- `*_gaps.csv`：每个资源每一段无活动区间；`*_gaps_ge_50us.csv` 为至少 50 μs 的便于阅读版本。
- `*_segment_boundary_gaps.csv`：相邻 segment 执行包络之间的空隙。
- `*_cpu_layers.csv`：逐层原生 CPU forward 的起止、时长、batch 和 CPU routes。
- `*_phases.csv`、`summary.json`、`full_k4_comparison.json`：阶段和完整 K=4 汇总。
- `{off,on}.nsys-rep`：Nsight Systems GUI 可打开的原始报告；同名 SQLite 为导出数据库。
- `{off,on}.timeline.json.gz`：可导入 Perfetto 等兼容 Chrome trace 格式工具，包含 D2D / memset / CPU empty。

```bash
cd /home/linke/nano-vllm-moe-unified
bash experiments/prefetch_pipeline/profile_k4_20260911_0332/reproduce.sh new_results
```

复现脚本要求新输出目录，避免覆盖结果，复用既有实验 venv。需 Nsight Systems、
g++、CUDA NVTX headers 和本工作区的模型/auto-profile artifacts。
原生 shim 针对当前 kt-kernel 0.6.2.post4 的二进制 SHA256 做严格检查：
既不重编译或写入安装的 kt-kernel，也不修改库内机器码；仅当前实验进程使用包装回调。
包装仍调用原来的 native forward、TaskQueue::enqueue、TaskQueue::sync。
ABI 地址、二进制哈希和反汇编证据随实验保存；版本不同会直接拒绝，需重新核对 ABI。

原生 smoke test 覆盖普通提交、CUDA Graph 重放、部分 GPU cached routes，输出与原实现逐位相同；
3 项区间运算测试通过，包含跨流重叠去重和空隙守恒。分析阶段还检查了全部图关联和 CPU 层覆盖。
静态图已查看；离线页面通过 JS 语法和选项切换/缩放逻辑检查，未做浏览器布局自动化。

Nsight 的原始诊断包含 `Not all NVTX/CUDA events might have been collected`，
以及无活动子进程的提示，原文保存在 `*_trace_integrity.json`。本报告仅覆盖 API 指定的
decode 采集窗口，不声称记录了进程完整生命周期。窗口内逐个核对了 400 / 328 次图提交，
相同 phase/bucket/segment 每次重放的 kernel 和 memcpy 数量均一致；全部 verify 层的
CPU expert / queue / result sync 数量对应。没有据此声称窗口外事件完整。

所有新增内容均位于本实验目录，工作区其他路径无修改。移走或删除此目录即可回退。
`results/` 保存工作目录未切换导致 artifact 相对路径错误的早期日志；
`results_checked/` 是添加 CPU result sync 之前的首版 trace，不用于以上汇总。
`provenance.json` 和 `SHA256SUMS` 记录最终源码、环境、校验及产物。
