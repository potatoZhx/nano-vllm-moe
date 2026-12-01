# packed H2D 的 pinned 存储取整

第一组等容量 packed ABBA 中，split 对照最后采样 RSS 为约 128.414 GiB，
packed 为约 152.410/152.414 GiB。该差值需要与 TPOT 收益一起评价。

本机 Torch 2.9.1 的 `ATen/core/CachingHostAllocator.h` 用
`PowerOf2Ceil(size)` 确定每块 pinned allocation 大小。Qwen 的 gate/up 为 6 MiB、
down 为 3 MiB，split 取整后是 8+4=12 MiB；合并为 9 MiB 后则取整到 16 MiB。
48×128=6144 个专家，恰好增加 24 GiB，与实测 RSS 差值吻合。RSS 还包含其他
内存映射；取整归因来自 allocator 源码与此一致的增量，不是把 RSS 当作纯 pinned bytes。

`prefetch_packed_host_slab_experts=7` 提供独立选项：每 7 个专家共享一块
63 MiB logical storage，pinned allocator 将它取整到 64 MiB。每个专家仍持有独立的
连续 9 MiB view，gate/up 与 down 紧邻，H2D 仍为一次 copy。packer 释放或切换到
新 slab 后，旧专家的 tensor views 保留 backing storage；没有新增复用中的主机缓冲。
模型形状或 dtype 变化会开始新 slab。默认 0 保留逐专家分配，非零要求 packed 开启。

仅权重池的理论 pinned 分配：split 72 GiB，逐专家 packed 96 GiB，slab7 54.875 GiB。
最后一个不满 slab 也按完整组分配。实际模型还包含其他 pinned buffers 与 native
CPU backend 权重，必须用完整 Qwen 的 allocator counters 验证，不能把理论值当作
整个进程的实测 RSS。实验 profile 为 `qwen_cache_update_packed_slab`。

CPU 回归 53 passed、16 CUDA tests skipped、12 subtests passed。覆盖原始权重位模式、
slab 边界、packer 销毁后的生命周期、跨层分组、shape/dtype 变化及配置校验。
GPU 用例扩展到非零 storage offset 的 slab source，CUDA 验证尚待串行性能批次结束。
`benchmark_host_slabs.py` 将在独立子进程中检查真实 pinned bytes 和 Qwen 大小的
H2D 内容；该微基准不测 TPOT。

benchmark wrapper 新增 `runtime_memory.json`，仅在模型初始化后、bucket warmup 后、
workload 结束后记录 pinned allocator allocated/reserved、CUDA allocator 与进程 RSS。
采样处于计时请求之外。当前固定源码的 r3 批次不插入该改动，后续批次统一使用。
原 allocator header SHA-256、CPU 测试和原 packed ABBA 的 RSS 提取保存在
`packed_slab_cpu_validation_20260912/`。
