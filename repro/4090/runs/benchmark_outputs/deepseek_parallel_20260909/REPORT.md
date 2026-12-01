> 2026-09-09 调用路径审计更正：本文 HybriMoE 测量实际使用 CPU 路由专家配置（KExpertsCPU、GPU 专家缓存为 0），未执行论文动态 CPU/GPU 专家调度，不能作为完整论文方法的复现结果。输出通过的是提取目标函数后的 HumanEval/0 测试，64 token 原始输出末尾有截断。[审计报告](/home/linke/benchmark_outputs/hybrimoe_path_audit_20260909/REPORT.md)。

# DeepSeek-V2-Lite 串行 / 并行资源隔离实验

日期：2026-09-09。每个 baseline 使用 16 个计算线程，单 GPU，32 个独立物理核作为允许范围，不使用其超线程兄弟核。

同一 HumanEval/0 原始 completion prompt、greedy、batch=1、最多生成 64 tokens、4096 上下文预算；串行与并行使用完全相同的各自资源配置。无额外模型预热，沿用先前单请求计时口径。

| Baseline | GPU | CPU 核 | NUMA | 串行 TPOT ms/token | 并行 TPOT ms/token | 变化 |
|---|---:|---|---:|---:|---:|---:|
| HybriMoE | 2 | 64-95 | 1 | 24.44 | 24.36 | -0.34% |
| Mixtral-Offloading | 0 | 0-31 | 0 | 207.66 | 206.92 | -0.36% |
| MoE-Infinity | 1 | 32-63 | 0 | 90.53 | 92.23 | +1.88% |

本轮短请求中，三个系统的完整请求 TPOT 变化均未超过 2%；没有观察到明显退化。单次样本不能用于统计显著性判断，也不能推断长期满载并发没有影响。

## 实际隔离与同步

- GPU2 对应 NUMA1，GPU0/1 对应 NUMA0。HybriMoE 使用 NUMA1；另外两个系统共享 NUMA0 的内存带宽，但 CPU 核、超线程兄弟核及 GPU 均不重叠。
- 在导入 Torch/模型之前设置进程 CPU affinity 与 MPOL_BIND，约束新分配内存到本地 NUMA。已有文件页缓存不因此自动迁移；已保存 `numa_maps.txt`。HybriMoE 串行 GGUF 映射页约 99% 位于 NUMA1。
- MoE-Infinity 的 TaskScheduler 会把两个辅助线程重新绑到全局 CPU1/2，越过 taskset。实验 wrapper 在模型加载后将其重新绑定到分配范围内，再检查全部线程；只有核验通过才允许开始请求。原始违规试跑未用于结果。
- 每个 `ready.json` 保存真实 Torch 线程数（16）、HybriMoE CPUInfer 线程数（16）、环境变量、所有线程 affinity 及修正记录；并行进程的 `affinity_after_request.json` 再次确认未越界。
- 并行三个模型全部加载完成后，controller 创建统一 release 文件，同步放行请求。模型装载和等待屏障的时间不计入 TPOT。

## 重叠范围与输出验证

三个完整请求共同运行窗口为 **2.770 秒**（包含 prefill）。

| Baseline | 请求处于三者共同运行窗口的比例 | 生成 tokens（串行 / 并行） | 输出 |
|---|---:|---:|---|
| HybriMoE | 100.0% | 64 / 64 | 完全一致，HumanEval 原始函数测试通过 |
| Mixtral-Offloading | 17.7% | 64 / 64 | 完全一致，HumanEval 原始函数测试通过 |
| MoE-Infinity | 36.8% | 58 / 58 | 完全一致，HumanEval 原始函数测试通过 |

HybriMoE 较快，先结束；较慢系统后续有部分时间只与一个系统并行或独立运行。完整请求 TPOT 因而不是“全程三者同时 decode”的压力测试。

| Baseline | 串行 TTFT ms | 并行 TTFT ms |
|---|---:|---:|
| HybriMoE | 760.11 | 794.21 |
| Mixtral-Offloading | 2599.10 | 2593.32 |
| MoE-Infinity | 2197.02 | 2218.01 |

## 复现

```bash
python /home/linke/baseline_docs/compare_deepseek_parallel.py \
  --output-dir /home/linke/benchmark_outputs/deepseek_parallel_new
```

需要新的输出目录，以防旧 release 文件导致提前开始。脚本顺序执行三个串行请求，再同步执行三个并行请求，保存日志、配置、线程 affinity、NUMA 映射及单 token 时间。

[comparison.csv](comparison.csv) · [comparison.json](comparison.json) · [实验脚本](/home/linke/baseline_docs/compare_deepseek_parallel.py)
