# ktransformers Qwen3-30B-A3B CPU Experts 系统 Profile 分析报告

测试目标：分析 `ktransformers` 在 BF16、CUDA graph、MoE experts 全部卸载到 CPU、CPUInfer 32 线程时的一条请求性能。

## 1. Profile 工具选择

本机可用工具：

```text
nsys: /usr/local/cuda-13.0/bin/nsys
ncu:  /usr/local/cuda-13.0/bin/ncu
nvidia-smi: /usr/bin/nvidia-smi
perf: /usr/bin/perf
pidstat/mpstat: /usr/bin/pidstat, /usr/bin/mpstat
perf_event_paranoid: 4
```

选择的主工具：

1. PyTorch profiler
   - 用途：看 PyTorch 可见的 CPU op、CUDA kernel、CUDA API、CUDA graph launch、GPU memory。
   - 限制：CPUInfer native worker 内部细节不会完整拆开。

2. `nvidia-smi` 100ms 采样
   - 用途：看 GPU 利用率、显存、功耗、SM clock、memory clock。
   - 限制：采样粒度较粗，短 kernel 和 CPU/GPU 交替等待会被平均掉。

3. `psutil` 进程采样
   - 用途：看进程 CPU%、RSS、线程数、系统 CPU%。
   - 限制：CPU% 是按逻辑核累加，例如 3200% 约等于 32 个 logical CPU 满载。

未作为主工具：

- `perf`: `/proc/sys/kernel/perf_event_paranoid=4`，普通用户无法可靠采集硬件 PMU。
- `ncu`: 适合单 kernel 微架构分析，但本测试是 CPUInfer + CUDA graph + 大量小 GEMV/elementwise kernel 的端到端请求，直接全量跑 `ncu` 开销过高。
- `nsys`: 适合后续做 timeline 深挖；本轮先用 PyTorch profiler 和系统采样得到端到端瓶颈判断。

## 2. Profile 命令

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers
cd /home/linke/ktransformers

rm -f /tmp/ktransformers_qwen3_cpu_experts_32threads_system_profile.log

PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_once.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --max-new-tokens 64 \
  --sample \
  --temperature 0.6 \
  --top-k 20 \
  --top-p 0.95 \
  --cpu-infer-threads 32 \
  --profile \
  --system-profile \
  --system-profile-interval-ms 100 \
  2>&1 | tee /tmp/ktransformers_qwen3_cpu_experts_32threads_system_profile.log
```

CPUInfer 线程确认：

```text
WorkerPool[...] 2 subpools, [numa:threads][0:16] [1:16]
```

## 3. 运行配置

```text
Model: /data1/models/Qwen3-30B-A3B
Branch: sosp25-ae
Precision: BF16
CUDA graph: enabled
CPUInfer threads: 32
CPUInfer NUMA split: 16 + 16
Prompt tokens: 23
Generated tokens: 46
Sampling: temperature=0.6, top_k=20, top_p=0.95
```

模型结构：

```text
hidden_size: 2048
moe_intermediate_size: 768
layers: 48
experts: 128
experts_per_token: 8
```

## 4. Latency Breakdown

本轮 profile 结果：

```text
Model load: 28.936 s
TTFT: 0.628 s
CUDA graph capture: 0.092 s
Decode steps after first token: 45
Decode avg including warmup/capture: 37.92 ms/token
Decode p50 including warmup/capture: 33.49 ms/token
Decode p95 including warmup/capture: 35.79 ms/token
Graph replay avg: 33.69 ms/token
Graph replay p50: 33.45 ms/token
Graph replay p95: 34.83 ms/token
```

前两个 decode step 是异常高延迟：

```text
step 1: 126.99 ms
step 2: 130.49 ms
```

原因：

- step 1 仍是非 graph 路径。
- step 2 包含 CUDA graph capture。
- 后续 graph replay 稳定在约 33 ms/token。

非 profiler 的 32 线程普通运行结果略低：

```text
TTFT: 619.31 ms
Graph replay TPOT: 33.05 ms/token
TPOT including capture: 35.74 ms/token
```

## 5. PyTorch Profiler 观察

Decode profile 区间：

```text
Self CPU time total: 1.682 s
Self CUDA time total: 372.611 ms
```

CPU top events：

```text
cudaDeviceSynchronize: 1.302 s, 77.39% self CPU
cudaGraphLaunch:       158.45 ms, 9.42% self CPU
cudaLaunchKernel:       33.97 ms, 2.02% self CPU
cudaGraphInstantiate:   14.84 ms
aten::copy_:            10.60 ms
aten::mm:                7.54 ms
```

解释：

- `cudaDeviceSynchronize` 很高主要是 benchmark 为了精确测每 token latency 主动同步；真实服务路径中不应把它解读为纯业务开销。
- `cudaGraphLaunch` 出现 44 次，对应 graph replay token。
- CPUInfer native worker 的内部 MoE 计算不会完整展开成 PyTorch op，因此 profiler 的 CPU 表不能直接反映全部 CPU expert 计算。

CUDA top kernels：

```text
internal::gemvx...                         114.39 ms, 30.70% self CUDA
unrolled_elementwise_kernel...              27.79 ms, 7.46%
internal::gemvx...                          22.86 ms, 6.14%
elementwise_kernel...                       20.88 ms, 5.60%
reduce_kernel...                            15.34 ms, 4.12%
vectorized_elementwise_kernel...            13.25 ms, 3.56%
aten::mm                                    3.02 ms self CUDA
```

GPU 侧主要是 batch=1 GEMV/elementwise/reduce，而不是大 batch GEMM。其特征是：

- 算术强度低。
- kernel 很多且短。
- 容易受 launch/sync/CPU expert 等待影响。

## 6. 资源利用率

系统采样包含加载和推理阶段，100ms 目标间隔，实际受 `nvidia-smi` 调用开销影响。

CPU：

```text
process CPU avg: 2896% 约 29 logical CPUs
process CPU p50: 3769.8% 约 37.7 logical CPUs
process CPU p95: 4312.3% 约 43.1 logical CPUs
system CPU avg: 11.46% of 256 logical CPUs
system CPU p50: 14.9%
system CPU p95: 17.1%
thread count p50: 228
thread count p95/max: 488
```

解释：

- CPUInfer 设为 32 线程，但进程线程数包含 PyTorch、OpenMP、CUDA runtime、loader、sampling thread 等。
- 系统 CPU% 看起来不高，是因为机器有 256 logical CPUs；29-43 logical CPUs 对整机只占约 11%-17%。

内存：

```text
RSS avg: 71.1 GB
RSS p50: 57.5 GB
RSS p95/max: 170.1 GB
```

解释：

- RSS 峰值主要来自 safetensors 加载、CPU experts 权重堆叠、临时张量和 Python/PyTorch allocator。
- steady state 低于峰值，但 CPU experts 卸载意味着大量 expert 权重常驻 CPU 内存。

GPU：

```text
GPU0 avg util: 3.35%
GPU0 p50 util: 1%
GPU0 p95 util: 25%
GPU0 max util: 26%
GPU0 mem max: 2932 MB
GPU0 power avg: 56.9 W
GPU0 power max: 78.7 W
GPU1/2/3: idle
```

解释：

- 当前 device map 只使用 GPU0。
- GPU 利用率低，因为 decode 是 batch=1，且每层 MoE expert 要等待 CPUInfer 结果。
- 显存低是预期的：experts 在 CPU，GPU 只保留 dense/attention/lm_head/KV cache 等。

## 7. 算术强度估算

MoE expert 计算按 BF16、FMA=2 FLOPs 粗略估算。

单层每 token active experts：

```text
top_k = 8
hidden = 2048
intermediate = 768
每 expert: gate/up/down 三个 linear
FLOPs/expert = 3 * 2 * hidden * intermediate
FLOPs/layer/token = 8 * 3 * 2 * 2048 * 768 = 75,497,472 FLOPs
```

48 层合计：

```text
FLOPs/token for CPU experts ≈ 3.624 GFLOPs
```

如果按每 token 都从内存流式读取 selected expert BF16 weights：

```text
Bytes/layer/token = 8 * 3 * 2048 * 768 * 2 bytes = 75,497,472 bytes
Bytes/token total = 3.624 GB
Arithmetic intensity ≈ 1 FLOP/byte
```

这说明 CPU expert 路径是典型 memory bandwidth bound，而不是 compute peak bound。

按 graph replay TPOT `33.69 ms/token` 粗略换算：

```text
Expert effective FLOPs: 3.624 GFLOPs / 0.03369 s ≈ 107.6 GFLOP/s
Expert selected-weight traffic upper bound: 3.624 GB / 0.03369 s ≈ 107.6 GB/s
```

这对双路 EPYC 的内存系统是合理量级。由于 expert 权重可能有缓存/NUMA locality/重复专家命中，实际 DRAM 流量可能低于这个上界。

GPU dense/lm_head 也接近 GEMV 形态，尤其 lm_head：

```text
lm_head weight size ≈ vocab_size * hidden * 2 bytes
约 151,936 * 2048 * 2 ≈ 622 MB
FLOPs/token ≈ 622 MFLOPs
Arithmetic intensity 也接近 1 FLOP/byte
```

因此 GPU 侧同样不是大 batch GEMM 的高利用率形态，而是低算术强度 GEMV 和大量小 kernel。

## 8. 性能瓶颈判断

主要瓶颈：

1. CPU expert memory bandwidth
   - Expert 路径算术强度约 `1 FLOP/byte`。
   - 32 线程下 graph replay TPOT 约 `33 ms/token`。
   - GPU 利用率低，说明 GPU 常在等待 CPU expert 或同步。

2. Batch=1 decode 的 GEMV 形态
   - CUDA profile top kernel 是 `gemvx` 和 elementwise/reduce。
   - 4090 的 Tensor Core/GEMM 峰值无法充分发挥。

3. CUDA graph 每 token replay 仍有 CPU/GPU 同步边界
   - benchmark 主动 `cudaDeviceSynchronize` 用于测时，profile 中占 CPU self time 很高。
   - CPUInfer 与 CUDA stream 之间也有同步。

4. 只使用 GPU0
   - GPU1/2/3 完全 idle。
   - 当前规则没有做 tensor/model parallel 或多 GPU layer split。

5. 加载和内存峰值
   - model load 约 `28.9 s`。
   - RSS 峰值约 `170 GB`。
   - 若用于服务，应该尽量常驻模型，避免频繁冷启动。

## 9. 优化方向

优先级从高到低：

1. 调 CPUInfer 线程数和 NUMA 绑定
   - 当前 32 threads 为 `[0:16] [1:16]`。
   - 可以测试 `16/32/48/64/96/124` threads，找 TPOT 拐点。
   - 关注 TPOT、CPU%、内存带宽、NUMA remote traffic。

2. 减少 benchmark 同步对 profile 的干扰
   - 精确 latency 测试需要 sync。
   - 吞吐 profile 可减少每 token `cudaDeviceSynchronize`，仅在阶段边界同步。

3. 使用服务端批处理或连续 batching
   - 当前 batch=1，GPU GEMV 利用率低。
   - batching 可提升 dense/lm_head 的 GPU 算术强度。

4. 多 GPU 切分 dense/lm_head 或改用更合适的 quantized kernel
   - 当前 GPU0 显存低但其他 GPU idle。
   - 可探索 layer split 或 tensor parallel。

5. 深挖 CPUInfer native worker
   - PyTorch profiler 看不到 CPUInfer 内部热点。
   - 如需更细，可用 `perf`，但当前 `perf_event_paranoid=4` 需要 root 调低权限。
   - 需要用户执行：

```bash
sudo sysctl kernel.perf_event_paranoid=1
sudo sysctl kernel.kptr_restrict=0
```

然后可用：

```bash
perf stat -d -p <pid>
perf record -F 99 -g -p <pid>
```

6. 用 Nsight Systems 看 timeline
   - 适合确认 CPU expert、CUDA graph replay、Memcpy、kernel launch 的时间交错。
   - 示例：

```bash
nsys profile \
  --force-overwrite=true \
  --trace=cuda,osrt,nvtx \
  --sample=none \
  --cpuctxsw=none \
  -o /tmp/ktrans_qwen3_32t_nsys \
  python sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_once.py \
    --model-path /data1/models/Qwen3-30B-A3B \
    --max-new-tokens 64 \
    --sample --temperature 0.6 --top-k 20 --top-p 0.95 \
    --cpu-infer-threads 32
```

## 10. 结论

这次 profile 的核心结论：

- 32 CPUInfer threads 已生效，NUMA split 是 `16+16`。
- 输出质量正常，RoPE meta buffer 修复有效。
- 稳态 decode 约 `33.7 ms/token`，约 `29.7 tok/s`；非 profiler 普通运行约 `33.05 ms/token`，约 `30.3 tok/s`。
- GPU0 利用率低、GPU1-3 idle，说明当前不是 GPU 算力打满。
- MoE experts 是低算术强度、内存带宽敏感的 CPU 路径。
- 端到端 decode 主要受 CPU expert、batch=1 GEMV、CPU/GPU 同步共同限制。
