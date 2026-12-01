# kt_direct verify 小输出的 mapped 传输

`kt_graph_output_copy` 控制 `kt_direct` CUDA Graph verify 的 CPU 结果如何回到 GPU：

- `dma`：原有的 `target.copy_(source, non_blocking=True)`。
- `mapped`：用一个小 Triton kernel 从 mapped pinned host memory 读取结果，按原始 32-bit 字复制到已有 GPU 输出缓冲区。

可通过 Python 参数 `kt_graph_output_copy="mapped"` 或统一配置 CLI 的
`--kt-graph-output-copy mapped` 选择；切回 `dma` 即恢复原路径。该选项不改变
专家权重、预取数量、cache 发布顺序或 CPU 计算。

Qwen RTX 4090 profile 默认选择 `mapped`；通用配置和 DeepSeek profile 默认仍为 `dma`。
在同一 RTX 4090 上以 Qwen 动态 K 默认算法配置进行 2 次独立进程复测，每次 8 个请求、
每请求 64 tokens，DMA/mapped 平均 TPOT 为 **33.65/31.26 ms/token（降低 7.10%）**。
排除各进程第一个请求后降低 5.74%。测试入口与已有 TPOT benchmark 一致，显式设置
`max_num_seqs=1`、`cpu_expert_execution_enabled=True`。这不是长上下文或并发服务性能承诺。

上述 64-token、greedy 短请求实验与原 dynamic K 默认配置的 MMLU-Pro 8×128、
temperature=0.8、GPU 2/CPUs 64–96、真实 verify bucket warmup 协议不同，不能把其
33 ms 结果当作原 27.7 ms 默认基线。2026-09-11 已按原 E189 协议重放：原仓库
28.34 ms/token，mapped worktree 第一轮 25.27 ms/token。后续回读/metadata 优化均沿用
对齐后的正式协议，见 `experiments/baseline_recovery_20260911/README.md`。

## 原因与范围

Qwen 的每个专家需要传输 9 MiB 权重，单层 verify 的 CPU 输出仅为
`bucket × 2048 × 2` bytes（默认 bucket 2–10，即 8–40 KiB）。原始 profile 中，
CPU 结果已完成后，小输出 H2D 仍被已排队的权重 DMA 延迟。给计算 stream
更高优先级不能保证抢占已经排队的 DMA。

mapped 路径让 SM 发起这些小输出的读取，避开 copy engine 的队列。
数据仍经过 PCIe，仍可能受到链路和 SM 资源竞争影响；这个优化不降低专家权重流量，
也不保证在所有硬件、模型和工作负载上更快。

只对不超过 64 KiB、非空、连续、同形状同 dtype、4-byte 对齐且长度为 4 的倍数的
pinned CPU → CUDA 张量启用。通过 CUDA Driver API 查询实际 device alias，
不假定 CPU 和 GPU 虚拟地址相同。查询失败、dtype 转换、大输出等情况自动使用 DMA。
例如 FP16 模型的 CPU BF16 输出仍走原有转换路径。eager、prefill 等其他调用路径不受此选项影响。

初始化时，在 KV cache 容量计算之前预热各 verify bucket 对应的 copy kernel，
让 CUDA module 的加载发生在内存预算计算前。上述成对测试中两种路径均保留 52 个 KV blocks，
graph 捕获结束后的可用显存也相同（358,350,848 bytes）。

## 正确性约束

保留原有 `sync_with_cuda_stream(stream, 0)`，copy kernel 在同一 compute stream
的结果同步 host node 之后执行。两槽缓冲区按照原有层依赖复用，后续层不能在本次读取完成前覆盖
CPU 输出。copy plan 持有 CPU 和 GPU 张量的强引用，避免 CUDA Graph 中的裸指针悬空。

kernel 按位复制，保持 BF16 的 NaN、signed zero 和 subnormal 等全部位模式。
使用 PTX `.cv` 提示从系统内存重新读取，而不是沿用上一轮结果的缓存。
`.cv` 本身不提供同步；正确性依赖上述 host node 和 stream 顺序。
参见 [NVIDIA PTX cache operators](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#cache-operators)
和 [CUDA mapped memory](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-c-programming-guide/index.html#mapped-memory)。

验证包括变化的 host 位模式、多次 graph replay、host callback 发布、跨层两槽复用、
缓冲区生命周期和不支持输入的回退，以及实际 Qwen 多请求运行。
实际 Qwen graph 内额外同时执行 DMA 对照，441 次初始化和 2736 次 decode 输出传输均按位一致。
Nsight 中每轮 verify 的 CPU 同步后累计等待由 5.54 ms 降至 0.287 ms。
原始结果及复现入口保存在 `experiments/h2d_optimization/README.md`。
