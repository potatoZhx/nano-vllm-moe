# nano-vllm-moe 可配置项全量清单与废弃分析

日期：2026-08-09

本文档列出仓库全部可配置项（`Config` 字段、benchmark CLI、环境变量、preset、suite 层），每项附作用简述、代码定位（定义处 + 消费处）与废弃分级建议，供逐项确认最终废弃集合。所有证据均来自源码现场 grep 复核，格式 `文件路径:行数`。

## 1. 判据：什么算"活跃"

当前有两条基准路径，它们消费的配置一律标"保留"：

1. **k6_vpb4 正式基线**：固定 K=6、vpb=4、无停止策略、predictor 关闭。suite 命令见 `scripts/run_eval_workload_tpot_suite.py:168-249`。
2. **k12_transfer_step 目标策略**：K=12、`transfer_aware_step` 主动停止、v3 verify 成本模型、predictor 开启。suite 命令见 `scripts/run_eval_workload_tpot_suite.py:251-328`。

两条路径共同的运行时形态（由 bench 默认值与硬编码决定）：

- `inference_mode=spec`、`spec_enable_prefetch=true`（`scripts/bench_eval_workload_tpot.py:2525-2533`）
- `prefetch_runtime_kind=predictive`（默认值，`scripts/bench_eval_workload_tpot.py:2643-2645`；`transfer_aware_step` 还强制校验它，`scripts/bench_eval_workload_tpot.py:454-455`）
- `cpu_expert_backend="kt_direct"`（bench 硬编码，`scripts/bench_eval_workload_tpot.py:1516`）
- `spec_verify_miss_policy="cpu"`（bench 硬编码，`scripts/bench_eval_workload_tpot.py:1529`）
- verify CUDA graph + kt_hybrid（`nanovllm/config.py:296-302` 自动推导）

因此判据为：**只有 legacy 运行时（`prefetch_runtime_kind=legacy`、`baseline_staging`/`draft_direct_active` 模式）或非 kt_direct 后端才能到达的代码，其专属配置判 P1**；被后续方案取代但代码仍可运行的策略配置判 P2。

分级定义：

| 分级 | 含义 |
|:--|:--|
| 保留 | 两条基准路径（predictive 运行时）实际消费 |
| **P0** | 完全死：全仓库仅定义，无任何读取 |
| **P1** | 仅死路径可达：只有当前不使用的 legacy 分支读取 |
| **P2** | 被取代的策略/实验遗留：代码可运行，但已被后续方案取代或实验结论为负 |
| 收编 | 值事实上固定（bench 硬编码或 post_init 强制），建议从配置面移除、改为常量或自动推导 |

## 2. 配置入口四层总览

```text
第 1 层  suite preset      scripts/run_eval_workload_tpot_suite.py:168-328
                           （硬编码 CLI 列表；k12 的 uncertainty=0.0、v3 路径、seed 只在这层）
第 2 层  optimized_config  scripts/bench_eval_workload_tpot.py:159-235（6 个 preset）
                           apply_optimized_config:316-357（CLI 显式提供时 preset 不覆盖）
第 3 层  benchmark CLI     scripts/bench_eval_workload_tpot.py:2433-2812（135 个 add_argument）
                           create_llm:1447-1586 转成 LLM kwargs；部分字段被硬编码
第 4 层  Config + env      nanovllm/config.py:8-160（约 135 字段）
                           LLMEngine 按字段名过滤 kwargs、未知项静默丢弃
                           （nanovllm/engine/llm_engine.py:19-23）
                           + 37 个已注册 NANOVLLM_* 环境变量
```

单命令可配置性缺口（重构第一阶段要消除的）：

- suite 层独占：`draft_tpot_uncertainty_scale=0.0`、v3 artifact 路径、seed、taskset CPU 绑定（`scripts/run_eval_workload_tpot_suite.py:288-293,59-62`）。
- bench 硬编码、CLI 不可改：见 §3 各表"入口 = bench固定"的行（共 16 项，`scripts/bench_eval_workload_tpot.py:1466,1478,1514-1519,1527-1530,1537,1556,1569,1573,1579`）。
- 仅 Config 默认、无 CLI：`tensor_parallel_size`、`kvcache_block_size`、`draft_cuda_graph_max_bs`、`draft_cuda_graph_bucket_steps`、`draft_scheduler`、`kt_method`、`cpu_expert_strict_dtype`、`perf_profile_level`、`prefetch_verify_layer_enabled/safety_ratio/min_compute_ms/transfer_bandwidth_gbps`。
- 仅环境变量：34 个 `NANOVLLM_*`（§4），其中 `NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER` 是**主路径功能项**却没有 Config 字段。

## 3. Config 字段全量清单

字段定义全部在 `nanovllm/config.py`（行号见"定义"列）。"入口"列含义：CLI = bench 有同名参数；preset = 出现在 optimized_config preset 中；bench固定 = create_llm 硬编码；默认 = 无 CLI 仅 Config 默认值；派生 = post_init 自动推导。

### 3.1 基本引擎

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `model` | 模型目录路径 | config.py:8 | 全局 | CLI `--model-path` | 保留 |
| `inference_mode`("standard") | standard/heter/spec 三模式选择 | config.py:9 | llm_engine.py:224-226 | CLI（bench 默认 spec） | 保留 |
| `max_num_batched_tokens`(16384) | 单批最大 token 数 | config.py:10 | scheduler.py | CLI | 保留 |
| `max_num_seqs`(512) | 最大并发序列数 | config.py:11 | scheduler.py | bench固定=1 | 收编 |
| `max_model_len`(4096) | 最大上下文长度 | config.py:12 | config.py:392 | CLI | 保留 |
| `gpu_memory_utilization`(0.9) | 显存占用率 | config.py:13 | model_runner KV 分配 | CLI | 保留 |
| `tensor_parallel_size`(1) | TP 并行度 | config.py:14 | llm_engine.py:27-33 | 默认（无 CLI） | 保留（或收编=1） |
| `dist_port`(2333) | 分布式端口 | config.py:15 | model_runner | CLI `--dist-port-base`+case | 保留 |
| `enforce_eager`(False) | 关闭全部 CUDA graph | config.py:16 | model_runner | CLI | 保留 |
| `hf_config`/`eos`/`num_kvcache_blocks` | 内部派生值，非用户配置 | config.py:17-20 | 引擎内部 | 派生 | 收编（移出 Config 或标注只读） |
| `kvcache_block_size`(256) | KV 块大小 | config.py:19 | block_manager.py | 默认（无 CLI） | 保留 |

### 3.2 异构与投机解码

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `enable_heterogeneous`(False) | 旧开关；post_init 已按 inference_mode 推导 | config.py:21 | config.py:176-194 | 派生 | 收编 |
| `enable_speculative`(False) | 同上 | config.py:22 | config.py:176-194 | 派生 | 收编 |
| `max_draft_tokens`(8) | 草稿最大长度 K | config.py:23 | spec_engine.py 全程 | CLI+preset | 保留 |
| `draft_top_c`(0) | 草稿层保留 top-c 个 CPU 专家路由（实验特性） | config.py:24 | model_runner.py:2591,2603,3410,4611 | bench固定=0 | **P2** |
| `draft_reroute_policy`("entropy_cache_bias") | 草稿 miss 专家的重路由策略 | config.py:25 | scheduling/draft_reroute.py:12-50 | CLI | 保留（选项 round_robin/drop_miss/bounded_cache_bias/similarity_replace 为 **P2**，见 §7.2） |
| `draft_reroute_artifact`("") | 离线 reroute profile（safetensors） | config.py:26 | scheduling/draft_reroute_profile.py:15-27 | CLI `--profile-artifact`（默认 results/reroute_impl_20260531/...） | 保留（profile_weighted 槽位分配依赖，config.py:215-219） |
| `acceptance_strategy`("standard_sampling") | 接受判定协议 | config.py:27 | engine/speculative/acceptance.py:10-35 | CLI | 保留（greedy/standard/sampling/spec_sampling 选项为 **P2**，见 §7.2） |
| `acceptance_threshold`(0.7) | 仅 threshold 类接受策略使用 | config.py:28 | spec_engine.py:70 | CLI | **P2**（随策略选项裁剪） |
| `draft_scheduler`("simple") | 草稿调度器工厂名，只有 simple 实现被使用 | config.py:29 | model_runner.py:290 | 默认（无 CLI） | 收编 |
| `spec_verify_eager`(True) | **无任何读取** | config.py:30 | 无（grep 全仓库仅定义） | 无 | **P0** |
| `spec_verify_miss_policy`("cache_fill") | verify miss 专家处理：cpu / cache_fill / cache_fill_no_cpu | config.py:31 | model_runner、placement | bench固定="cpu" | 保留 cpu；cache_fill 两选项 **P2**（20260601 验证后未采用，docs/verify_miss_cache_fill_plan_20260601.md） |
| `spec_enable_prefetch`(False) | 投机模式专家预取总开关 | config.py:32 | model_runner.py:295-300 | CLI（默认 true） | 保留 |
| `cache_strategy`("lru") | GPU 专家缓存驱逐策略 | config.py:33 | model_runner.py:87-95,144；prefetcher.py:1867-1907 | CLI | 保留 lru；lfu/adaptive/lfu_rankguard* 选项 **P2**（见 §7.2） |
| `rank_guard_threshold`(0.15) / `rank_guard_ema_alpha`(0.95) | 仅 lfu_rankguard 策略使用 | config.py:34-35 | model_runner.py:92-93 | CLI | **P2**（随 cache_strategy 选项） |
| `heterogeneous_slots_per_layer`(0) | 每层 GPU 专家槽位数（0=按 cache_ratio 算） | config.py:87 | heterogeneous_loader.py | CLI `--slots-per-layer`+case | 保留 |
| `heterogeneous_slots_per_layer_list`([]) | 按物理层显式指定 GPU 专家槽位；空列表关闭，0=该 MoE 层全部专家 | config/__init__.py | heterogeneous_loader.py | 引擎 CLI `--heterogeneous-slots-per-layer-list` | 保留（实验，默认关闭） |
| `heterogeneous_slot_allocation`("uniform") | 槽位分配：uniform / profile_weighted | config.py:88 | expert/slot_allocation.py | case `--allocation-modes` | 保留 |
| `heterogeneous_slot_buckets`(4) / `_max_bucket_ratio`(2.0) / `_profile_csv`("") | profile_weighted 分桶参数 | config.py:89-91 | expert/slot_allocation.py | CLI `--slot-*` | 保留 |
| `fused_cache_lut_updates`(False) | 使用融合 CUDA kernel 发布一次 cache slot 的 LUT 与 mask 更新 | config/__init__.py | expert/cache.py、cache_lut.py | schema CLI `--fused-cache-lut-updates` | 保留（opt-in） |
| `device_lut_scalar_copy`(False) | deferred publish 从持久 device scalar 做异步 D2D LUT/mask 更新；与其他发布模式互斥 | config/__init__.py | expert/cache.py | schema CLI `--device-lut-scalar-copy` | 保留（实验，默认关闭） |
| `batch_deferred_publish`(False) | 按 ticket 顺序提交 host mapping，再按层批量发布最终 device LUT/mask；与其他发布模式互斥 | config/__init__.py | expert/cache.py、prefetcher/base.py | schema CLI `--batch-deferred-publish` | 保留（实验，默认关闭） |

### 3.3 Prefetch：通用与 legacy

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `prefetch_strategy`("history_window") | 候选排序策略抽象（noop/history_window） | config.py:36 | 构造 model_runner.py:145；`rank()` 仅 legacy 提交路径调用 prefetcher.py:1215,1356,1997 | bench固定 | **P1**（predictive/dual_queue 自排序，抽象层可删） |
| `prefetch_staging_slots_per_layer`(2) | 每层 staging 缓冲槽数 | config.py:37 | heterogeneous_loader.py:149 | CLI | 保留 |
| `prefetch_max_inflight`(8) | 在途传输上限 | config.py:38 | prefetcher.py:1668,3019,3436,3697 | CLI | 保留 |
| `prefetch_transfer_stream_count`(1) | 传输 CUDA stream 数 | config.py:39 | prefetcher.py:838 | CLI | 保留 |
| `prefetch_step_budget`(4) | 每步预取提交预算（verify 段提交与 vpb 取 min） | config.py:40 | prefetcher.py:1654-1667（基类 verify 段提交，predictive 继承）,2917,3008 | CLI | 保留 |
| `cache_eviction_budget_per_step`(2) | 每步 staging→active 发布上限 | config.py:41 | prefetcher.py:2133（publish_ready，经 wait_for_verify:2301,2314 在 predictive 可达；另 model_runner.py:1880） | CLI | 保留 |
| `prefetch_verify_wait_ms`(0.0) | verify 前等待预取完成的超时 | config.py:42 | model_runner.py:3683；prefetcher.py:2298 | bench固定=0.0 | 收编（固定 0=机会式消费，是刻意设计） |
| `prefetch_global_queue_capacity`(4096) | 全局暖启动队列容量 | config.py:43 | prefetcher.py:223；队列仅 legacy `submit_from_global_queue`:1204 消费 | CLI | **P1** |
| `prefetch_history_decay`(0.9) / `prefetch_history_ttl_steps`(64) | 历史激活衰减/存活期 | config.py:44-45 | SegmentCandidateIndex（predictive 用）prefetcher.py:374,423,465,514 | CLI | 保留 |
| `prefetch_source_weight_prefill/verify/draft`(1.0/1.2/1.5) `prefetch_activation_count_weight`(0.1) | 候选优先级来源权重 | config.py:46-49 | compute_priority prefetcher.py:51-67，被 predictive segment index 调用 :294,392,438,480,544 | CLI | 保留 |
| `prefetch_age_penalty`(0.02) | 候选老化惩罚 | config.py:50 | prefetcher.py:66,291 | CLI | 保留 |
| `prefetch_use_prefill_history/verify_history/draft_live`(True×3) | 基类 observe 数据源开关 | config.py:51-53 | 仅基类 observe prefetcher.py:1133-1174；predictive 覆盖后不读（:2781-2820），dual_queue 同（:3222-3243） | CLI | **P1** |
| `prefetch_draft_layer_enabled`(True) | **无任何读取** | config.py:54 | 无 | 无 | **P0** |
| `prefetch_verify_layer_enabled`(True) 及 `_safety_ratio/_min_compute_ms/_transfer_bandwidth_gbps/_max_budget` | 逐层 verify 预取钩子（层级粒度旧机制） | config.py:55-59 | model_runner.py:2213,4059-4060,4271；prefetcher.py:1844,1968,2005,3006,3038；**主路径被强制关闭** config.py:296-302 | `_max_budget` 有 CLI，其余默认 | **P1**（kt_hybrid graph 下不可达） |
| `prefetch_metadata_host_buffer_pool_size`(3) | 路由元数据 host 缓冲池 | config.py:60 | runtime_meta.py:102 | CLI | 保留 |
| `prefetch_runtime_mode`("baseline_staging") | 运行时模式；predictive/dual_queue 强制为 draft_segment_indexed | config.py:61,247-250 | model_runner.py:554-569,654-665,... | CLI | 收编（由 kind 推导；baseline_staging/draft_direct_active 选项 **P1**） |
| `prefetch_runtime_kind`("legacy") | 运行时实现选择：legacy/predictive/dual_queue | config.py:62 | model_runner.py:295-300 | CLI（bench 默认 predictive） | 保留 predictive；**legacy 选项 P1**；dual_queue 见 §7.2 |

### 3.4 Prefetch：predictive 与 dual_queue

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `prefetch_verify_attention_ratio`(0.3) | verify 预取传输预算占层计算时间比例 | config.py:66 | PredictivePrefetchRuntime prefetcher.py:2914 | CLI | 保留 |
| `predictive_phase1_budget`(4) | 冷启动段预取专家数 | config.py:68 | prefetcher.py:3011 | CLI | 保留 |
| `dual_queue_segment_size`(12) | dual_queue 段大小（统一 draft/verify） | config.py:71 | config.py:251-260 | case segment_size | 随 dual_queue 整体决定（§7.2） |
| `dual_queue_ground_truth_decay/ttl_rounds/count_weight`(0.9/64/0.1) | dual_queue 真值频率统计 | config.py:72-74 | prefetcher.py:598-702 | CLI | 同上 |
| `dual_queue_budget_safety_ratio`(0.8) / `_segment_time_ema_alpha`(0.2) / `_secondary_index_weight`(0.5) | dual_queue 预算标定 | config.py:75-77 | prefetcher.py:3302-3352 | CLI | 同上 |
| `dual_queue_verify_submit_after_replay`(False) / `dual_queue_timing_block`(False) | 可选把下一 verify 段提交移到当前 graph replay 之后；可选在 profile 收集时阻塞排空 segment timing event，metadata 排空保持独立 | config/__init__.py | cudagraph/verify.py、profiling.py | schema CLI | 保留（实验，默认关闭，仅 dual_queue） |
| `draft_prefetch_frontier_granularity`("segment") | draft 预取前沿粒度 iteration/segment/layer | config.py:78 | model_runner draft gates | 默认；dual_queue 强制 segment config.py:255 | 收编（固定 segment；其余选项 **P1**） |
| `draft_prefetch_segment_size`(12) | draft 段大小 | config.py:79 | model_runner segment graph | case segment_size | 保留 |
| `draft_prefetch_segment_host_buffer_pool_size`(0) | draft 段 host 缓冲池 | config.py:80 | model_runner | CLI | 保留 |
| `draft_prefetch_visible_budget_ms`(3.0) | draft 段边界可见预取预算 | config.py:81 | prefetcher.py:1291,1621 | CLI | 保留 |
| `draft_prefetch_min_per_boundary`(0) | draft 段边界最小提交数 | config.py:82 | prefetcher.py | bench固定=0 | 收编 |
| `draft_prefetch_max_per_boundary`(4) | draft 段边界最大提交数 | config.py:83 | prefetcher.py:973,1295,1329,1473,1625 | CLI | 保留 |

### 3.5 CPU expert 与 KT 后端

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `cpu_expert_pin_memory`(False) | CPU 专家权重 pin memory | config.py:92 | heterogeneous_loader | bench固定=True | 收编 |
| `cpu_expert_execution_enabled`(False) | CPU 专家执行总开关 | config.py:93 | model_runner | bench固定=True | 收编 |
| `cpu_expert_backend`("torch") | CPU 专家后端：torch/torch_packed/fused/kt_kernel/kt_direct | config.py:94 | qwen3_moe.py:403-462 | bench固定="kt_direct" | 保留 kt_direct（+torch 作调试回退）；**torch_packed/fused/kt_kernel 选项 P2** |
| `cpu_expert_workspace_max_routes`(8192) | CPU 路由工作区上限 | config.py:95 | fuse_moe/cpu_workspace.py | CLI | 保留 |
| `cpu_expert_packed_min_routes`(32) | packed 后端最小路由数 | config.py:96 | qwen3_moe.py:706 | bench固定=1 | **P2**（随 torch_packed/fused 裁剪） |
| `cpu_expert_strict_dtype`(True) | 后端 dtype 严格检查 | config.py:97 | qwen3_moe.py:408-457 | 默认（无 CLI） | 保留 |
| `cpu_expert_num_threads`(4) | torch 后端 CPU 线程数 | config.py:98 | qwen3_moe.py:700-701 | CLI | 保留 |
| `cpu_expert_parallel_mode`("serial") | torch 后端并行模式 | config.py:99 | qwen3_moe.py:700 | bench固定="serial" | 收编 |
| `cpu_gpu_parallel_execution_enabled`("auto") | CPU/GPU 并行执行 | config.py:100 | qwen3_moe.py | bench固定="auto" | 收编 |
| `cpu_gpu_parallel_min_cpu_route_ratio`(0.0) | 并行执行的路由比阈值 | config.py:101 | qwen3_moe.py | bench固定=0.0 | 收编 |
| `kt_method`("BF16") | kt_kernel 后端方法名；**传入签名但函数体未使用** | config.py:102 | model_runner.py:280→kt_backend.py:182（体内无用） | 默认（无 CLI） | **P1** |
| `kt_num_threads`(0) | kt-kernel CPU 线程数 | config.py:103 | kt_direct_backend | CLI+preset | 保留 |
| `kt_threadpool_count`(1) | NUMA 子池数量 | config.py:104 | qwen3_moe.py:436,452 | CLI | 保留 |
| `kt_chunked_prefill_size`(4096) | kt prefill 分块 | config.py:105 | qwen3_moe.py:437,453 | CLI | 保留 |
| `kt_direct_backend`("auto") | kt_direct 指令集：auto/amx_bf16/avx2_bf16 | config.py:106 | fuse_moe/kt_direct_backend.py | CLI+preset | 保留 |
| `kt_numa_nodes`([]) | NUMA 绑定 | config.py:107 | qwen3_moe.py:455 | CLI | 保留 |
| `kt_capture_bs`([1..32]) | kt graph 捕获 batch 尺寸 | config.py:108 | qwen3_moe.py:456 | CLI | 保留 |
| `gpu_plan_builder_enabled`(False) / `gpu_plan_builder_fallback`(True) | **无任何读取** | config.py:109-110 | 无 | 无 | **P0** |

### 3.6 CUDA graph 与 verify 预取

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `draft_cuda_graph_enabled`(True) | draft 段 CUDA graph | config.py:111 | model_runner capture | CLI | 保留 |
| `draft_cuda_graph_max_bs`(512) | draft graph 最大 batch | config.py:112 | model_runner capture | 默认（无 CLI） | 保留 |
| `draft_cuda_graph_bucket_steps`([1,2,4,8]) | draft graph 桶 | config.py:113 | model_runner capture | 默认（无 CLI） | 保留 |
| `draft_cuda_graph_cpu_backend`("none") | 实验性 top_c>0 graph CPU 桥 | config.py:114 | model_runner.py:2604；qwen3_moe.py:576-610 | bench固定="none" | **P2**（随 draft_top_c） |
| `verify_cuda_graph`(False) | verify CUDA graph 开关 | config.py:115 | model_runner.py:4848+ | CLI（bench 默认开） | 保留 |
| `verify_cuda_graph_auto_complete`(True) | speculative 模式自动把 `max_draft_tokens + 1` 加入 effective verify graph 桶；可关闭以执行显式 fallback 对照 | `nanovllm/config/__init__.py` | config validation、benchmark preflight | schema CLI `--verify-cuda-graph-auto-complete` | 保留 |
| `verify_cuda_graph_bucket_steps`([4,8,12,16]) | verify graph 桶 | config.py:116 | capture:4848-4913；选桶:5223-5227 | CLI+preset | 保留 |
| `verify_compact_gpu_routes`(False) | Qwen kt_direct verify 保持固定 route shape，将 active GPU route 稳定分组并清零 inactive tail | config/__init__.py | expert/placement.py、models/qwen3_moe.py | schema CLI `--verify-compact-gpu-routes` | 保留（实验，默认关闭，Qwen only） |
| `verify_all_cpu_experts`(False) | Qwen verify 将 cached/miss top-k 全部交给 kt_direct CPU，metadata 与 graph route counter 同步为 all-CPU | config/__init__.py | models/qwen3_moe.py、kt_direct_backend.py | schema CLI `--verify-all-cpu-experts` | 保留（实验，默认关闭，Qwen only） |
| `verify_graph_segment_size_override`(0) / `verify_metadata_segment_size`(0) | 可选解耦物理 verify graph 层范围与 full-graph replay 后的逻辑 metadata 发布范围；两项成对启用 | config/__init__.py | prefetch_wiring.py、cudagraph/verify.py、runtime_meta.py | schema CLI | 保留（实验，默认关闭） |
| `verify_cuda_graph_kt_hybrid`(False) | kt_direct+cpu miss 下的混合 graph | config.py:117 | model_runner verify 路径 | 派生 config.py:296-301 | 收编（自动推导） |
| `verify_prefetch_segment_size`(12) | verify 段大小 | config.py:118 | model_runner | case segment_size | 保留 |
| `verify_prefetch_visible_budget_ms`(12.0) | verify 段边界可见预算 | config.py:119 | prefetcher.py | CLI | 保留 |
| `verify_prefetch_min_per_boundary`(0) | verify 段边界最小提交 | config.py:120 | prefetcher.py | bench固定=0 | 收编 |
| `verify_prefetch_max_per_boundary`(4) | verify 段边界最大提交（vpb，核心调优项） | config.py:121 | prefetcher.py:1662-1675；同时作 v3 仿真参数 model_runner.py:3305-3311 | CLI+preset | 保留 |
| `perf_profile_level`("basic") | 引擎 profile 细度；`detailed` 启用 publish/submit/segment 细分计时 | `nanovllm/config/__init__.py` | model_runner、prefetch runtime | schema CLI `--perf-profile-level` | 保留（诊断） |
| `spec_profile`(False) / `engine_profile`(False) / `engine_profile_cuda_sync`(True) | 引擎计数器/计时开关 | `nanovllm/config/__init__.py` | spec_engine、model_runner | schema CLI | 保留（诊断） |
| `profile_nvtx_ranges`(False) | 为 draft/verify/graph/prefetch/metadata 边界写 NVTX range | `nanovllm/config/__init__.py` | profiling 与 CUDA graph mixin | schema CLI `--profile-nvtx-ranges` | 保留（诊断，要求 `engine_profile`） |
| `draft_torch_profile_dir`("") / `verify_torch_profile_dir`("") | 首次实际 draft/verify forward 的 torch trace 与 summary 目录 | `nanovllm/config/__init__.py` | model_runner | schema CLI | 保留（诊断，要求 `engine_profile`） |

### 3.7 Acceptance predictor 与 TPOT 停止策略

| 字段（默认） | 作用 | 定义 | 消费点 | 入口 | 分级 |
|:--|:--|:--|:--|:--|:--|
| `acceptance_predictor_enabled`(False) | 草稿路径 GPU α 预测器 | config.py:126 | model_runner.py:336-367 | CLI+preset | 保留 |
| `acceptance_predictor_path`("") | 预测器目录（config.json+best_model.pth） | config.py:127 | acceptance_predictor.py:124-137 | CLI（默认 random_cache_srdp_scripts-1/res/run_20260614_133025，bench:120） | 保留 |
| `acceptance_predictor_step_horizon`(32) | 预测步长上限 | config.py:128 | model_runner | CLI | 保留 |
| `draft_alpha_stop_threshold`(0.85) | legacy alpha_threshold 停止策略阈值 | config.py:129 | spec_engine.py:543-544 | CLI | **P2**（随 alpha_threshold 策略） |
| `draft_stop_policy`("tpot") | none / alpha_threshold / tpot | config.py:135 | spec_engine.py | CLI+preset | 保留 none/tpot；**alpha_threshold 选项 P2** |
| `draft_tpot_td_ms`(19.0) | 固定草稿单步耗时（v1 静态模型；现仍作 EWMA 缺失时的回退） | config.py:136 | spec_engine.py:203；model_runner.py:3315（v3 next_draft_ms 回退） | CLI | 保留（作回退常量，可收编） |
| `draft_tpot_tv_ms`(80.0) | 固定 verify 耗时（v1 静态模型） | config.py:137 | spec_engine.py:216-221（active 模式不用，:210-214） | CLI | **P2** |
| `draft_tpot_cost_model`("static") | static / history 成本模型 | config.py:138 | spec_engine.py | CLI+preset(history) | 保留 history；**static 选项 P2** |
| `draft_tpot_history_alpha`(0.2) | EWMA 系数 | config.py:139 | spec_engine.py:179-198 | CLI | 保留 |
| `draft_tpot_min_steps`(0) | 停止判定前的最小草稿步数 | config.py:140 | spec_engine.py:446-456 | CLI+preset | 保留 |
| `draft_tpot_stop_margin`(0.0) | 停止余量 | config.py:141 | spec_engine.py:553-688 | CLI+preset | 保留 |
| `draft_tpot_stop_patience`(1) | legacy 规则的连续恶化步数 | config.py:142 | spec_engine.py:924-933（仅 legacy 规则） | CLI | **P2** |
| `draft_tpot_lookahead_cache_credit_ms_per_step`(0.0) | bucket_lookahead 的缓存补偿 | config.py:143 | spec_engine.py:797；transfer_aware 断言必须为 0（config.py:378-380） | CLI+preset(=0) | **P2** |
| `draft_tpot_short_verify_penalty_ms`(0.0) | history 模型短 verify 惩罚 | config.py:144 | spec_engine.py:228 | CLI | **P2** |
| `draft_tpot_verify_cost_floor_ms`(0.0) | history 模型 verify 成本下限 | config.py:145 | spec_engine.py:222-223 | CLI | **P2** |
| `draft_tpot_alpha_error_p90`(0.05) | transfer_aware 不确定度：α 误差 P90 | config.py:148 | spec_engine.py:598-652 | CLI | 保留 |
| `draft_tpot_draft_error_p90_ms`(1.0) | 不确定度：draft 耗时误差 P90 | config.py:149 | spec_engine.py:598-652 | CLI | 保留 |
| `draft_tpot_uncertainty_scale`(1.0) | 不确定度缩放（当前调优值 0.0，只在 suite 层设置！） | config.py:150 | spec_engine.py:102-104,598-652 | CLI（suite 设 0.0：run_eval_workload_tpot_suite.py:292-293） | 保留 |
| `draft_tpot_stop_rule`("first_increase") | 停止规则选择 | config.py:151 | spec_engine.py:553-764 | CLI+preset | 保留 transfer_aware_step；**first_increase/best_margin/lookahead/lookahead_hysteresis/bucket_lookahead 5 个选项 P2** |
| `draft_tpot_verify_model_mode`("off") | verify 成本模型 off/shadow/active | config.py:152 | model_runner.py:2712-2746 | CLI+preset | 保留 |
| `draft_tpot_verify_model_path`("") | v3 artifact 路径 | config.py:153 | model_runner.py:2735-2746 | CLI（bench 校验硬编码路径 :465-476） | 保留 |
| `draft_tpot_alpha_calibration_path`("") | α 校准 artifact | config.py:154 | acceptance_calibration.py | CLI | 保留 |
| `transfer_aware_profile`(False) | v3 真值采集 profile | config.py:157 | runtime_meta.py:129-131 | CLI（或 env） | 保留（诊断） |
| `verify_prefetch_tpot_dynamic_budget_enabled/token_threshold/small`(False/10/4) | TPOT 短 verify 动态降 vpb（20260709 实验，未采用） | config.py:158-160 | model_runner.py:4229-4240 | CLI | **P2**（docs/optimize_ops/draft_tpot_stop_policy_analysis.md:816 起，结论未进主配置） |

## 4. NANOVLLM_* 环境变量（37 个已注册）

### 4.1 主链路功能项（由 configure_optimized_env 设置，bench:488-567）

| 变量 | 默认 | 作用 | 消费点 | 分级 |
|:--|:--|:--|:--|:--|
| `NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER` | "1" | verify 段候选扫描上限 = 预算×倍数；**无 Config 字段**，predictive 基类提交路径读取 | prefetcher.py:1685-1692 | 保留 → **收编进 Config**（重构第一阶段） |
| `NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA` | "1"（默认开） | verify 段元数据延迟到整轮后 offload | model_runner.py:5707-5710 | 保留 → 收编 |
| `NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC` | "0" | verify 边界预取异步 worker | model_runner.py:560-562 | 保留 → 收编 |

### 4.2 Profile / 调试项（不影响功能语义，建议保留但集中注册）

| 变量 | 作用 | 消费点 |
|:--|:--|:--|
| `NANOVLLM_DRAFT_DEFER_SEGMENT_METADATA` | draft 段元数据延迟提交 | model_runner.py:2442-2446 |
| `NANOVLLM_PREFETCH_SKIP_OBSERVE` | 跳过 prefetch 元数据 observe | model_runner.py:151-153 |
| `NANOVLLM_DEBUG_PREFETCH_SUBMIT` | prefetch 提交调试日志 | model_runner.py:5261；prefetcher.py:1949 |
| `NANOVLLM_VERIFY_DISABLE_RUNTIME_METADATA` / `NANOVLLM_VERIFY_SKIP_METADATA_OFFLOAD` | 禁用 verify 元数据 offload（两个别名） | model_runner.py:581-586 |
| `NANOVLLM_VERIFY_SKIP_SYNC_METADATA_READBACK` / `NANOVLLM_VERIFY_SYNC_METADATA_PROFILE_READBACK` | 元数据 profile 回读控制 | model_runner.py:5536-5541,5712-5717 |
| `NANOVLLM_VERIFY_METADATA_LIGHTWEIGHT` / `_OMIT_SCORE_SUM` / `_OMIT_STATUS` | 轻量元数据模式 | runtime_meta.py:113-120 |
| `NANOVLLM_VERIFY_COST_MODEL_PROFILE` | verify 成本模型剖析 | model_runner.py:3867；runtime_meta.py:126-128 |
| `NANOVLLM_TRANSFER_AWARE_PROFILE` | v3 真值 profile（与 Config.transfer_aware_profile OR 关系） | runtime_meta.py:129-131 |
| `NANOVLLM_LATENCY_BREAKDOWN` | 低扰动 TPOT 延迟拆解 | verify_op_events.py:32；model_runner.py:3791-3793 |
| `NANOVLLM_VERIFY_OP_EVENT_TIMING` / `NANOVLLM_DRAFT_OP_EVENT_TIMING` | per-op CUDA event（会 sync） | verify_op_events.py:47-67 |
| `NANOVLLM_VERIFY_STREAM_EVENT_TIMING` / `NANOVLLM_VERIFY_BREAKDOWN_SYNC` / `NANOVLLM_VERIFY_DEEP_PROFILE(_SYNC)` | verify 深度剖析 | model_runner.py:3869,4288,5663,5701-5702 |
| `NANOVLLM_SEGMENT_CUDA_EVENT_TIMING` / `NANOVLLM_VERIFY_SEGMENT_...` / `NANOVLLM_DRAFT_SEGMENT_...` | 段级 CUDA event | model_runner.py:3724-3726 |
| `NANOVLLM_DRAFT_TORCH_PROFILE_DIR` / `NANOVLLM_VERIFY_TORCH_PROFILE_DIR` | torch profiler 输出目录 | model_runner.py:3498,4338 |
| `NANOVLLM_NVTX_RANGES` | `profile_nvtx_ranges` 的兼容环境变量入口 | `engine/profiling.py`、model_runner/CUDA graph mixin |
| `NANOVLLM_PREFETCH_FINE_PROFILE` | 不经配置临时启用 prefetch publish/submit 细分计时的兼容入口 | `expert/prefetcher/base.py`、`dual_queue.py` |
| `NANOVLLM_DRAFT_PERFECT_MATCH_TRACE` / `_REFILL_REJECTED` / `_DETAIL_LIMIT` / `_MAX_CHECK_TOKENS` | draft 完美匹配追踪 | model_runner.py:196-204,1956-1960；spec_engine.py:139-141 |
| `NANOVLLM_ACCEPTANCE_TRACE_PROBS` | 接受概率真值追踪（诊断，禁止用于吞吐结论） | acceptance.py:147 |
| `NANOVLLM_DRAFT_GRAPH_FUSED_ASYNC_SIDE_COMPUTE` | draft graph fused 异步 CPU sidecar | qwen3_moe.py:585-588 |
| `NANOVLLM_VG_DEBUG` | fused MoE 调试 | model_runner.py:5337；heterogeneous.py:82 |

## 5. benchmark 专属 CLI（不进 Config）

来源 `scripts/bench_eval_workload_tpot.py:2433-2812`。这些是实验编排参数，与引擎配置分开管理：

- **数据/工作负载**：`--dataset --request-mode --num-samples --sample-offset --shuffle --sharegpt-path --mt-bench-path --humaneval-path --mmlu-pro-path --max-input-tokens --truncate-prompts --output-lens`
- **扫描矩阵**（每项生成一个 case）：`--cache-ratios --max-draft-tokens-values --segment-sizes --allocation-modes`
- **运行控制**：`--output-dir --repeats --repeat-index-offset --seed --dist-port-base --skip-existing --fail-fast --fail-on-output-validation-error --dry-run --decode-driver --reuse-engine-across-draft-lengths --reset-seed-after-warmup --reset-profile-after-warmup --reset-profile-before-request`
- **采样**：`--temperature`（进 SamplingParams 而非 Config）
- **产物**：`--save-token-ids --save-text --save-profile-json --collect-profile --engine-profile --engine-profile-cuda-sync --verify-cost-model-profile --transfer-aware-profile`
- **preset 入口**：`--optimized-config`（bench:2437-2441）
- **特殊**：`--verify-prefetch-rank-multiplier` 只写环境变量、不进 Config（bench:2690-2696,515-517）

suite 层 CLI（`scripts/run_eval_workload_tpot_suite.py:832-909`）：`--suite-config --output-dir --datasets --num-samples --model-path --mmlu-pro-path --mmlu-split --mmlu-pro-parquet --mmlu-converter-python --cuda-visible-devices --cpu-list --python --dry-run`。

## 6. preset 清单

定义：`scripts/bench_eval_workload_tpot.py:159-235`。

| preset | 用途 | 状态 | 分级 |
|:--|:--|:--|:--|
| `none` | 不套 preset | — | 保留 |
| `k4_verify` | 早期 K=4 + 静态 TPOT 停止实验 | 被 k6_decode 取代 | **P2** |
| `k6_decode` | **正式基线**：K6/vpb4/无停止（五种子 33.501 tok/s，docs/optimize_ops/draft_tpot_stop_policy_analysis.md:294-303） | 活跃 | 保留 |
| `k12_decode` | K12 全草稿无停止基线（vpb10） | 对照用 | 保留（或并入 none+CLI） |
| `k12_bucket_stop` | bucket_lookahead 停止实验 | 被 transfer_aware_step 明确取代（draft_tpot_stop_policy_analysis.md:7-8） | **P2** |
| `k12_transfer_step` | **当前目标策略**（但 preset 缺 uncertainty_scale/v3 路径，散落在 suite 层） | 活跃 | 保留（重构时补全） |

suite preset：`k12_transfer_step`（run_eval_workload_tpot_suite.py:251-328）与 `k6_vpb4`（:168-249），重构后应只保留数据集编排职责。

## 7. 废弃候选汇总（待确认）

### 7.1 P0：完全死，建议直接删除（4 项）

| # | 项 | 证据 |
|:--|:--|:--|
| P0-1 | `Config.spec_verify_eager` | 仅 config.py:30，无读取 |
| P0-2 | `Config.prefetch_draft_layer_enabled` | 仅 config.py:54，无读取 |
| P0-3 | `Config.gpu_plan_builder_enabled` | 仅 config.py:109，无读取 |
| P0-4 | `Config.gpu_plan_builder_fallback` | 仅 config.py:110，无读取 |

### 7.2 P1：仅死路径可达（随 legacy 分支一起删）

| # | 项 | 说明与证据 |
|:--|:--|:--|
| P1-1 | `prefetch_runtime_kind="legacy"` 选项及 `PrefetchRuntime` 独有提交路径 | 主路径 predictive/dual_queue；legacy 提交 submit_from_global_queue prefetcher.py:1204-1282 |
| P1-2 | `prefetch_runtime_mode` 的 `baseline_staging`/`draft_direct_active` 选项 | predictive/dual_queue 强制 draft_segment_indexed config.py:247-250 |
| P1-3 | `prefetch_global_queue_capacity` + `GlobalWarmStartQueue` 消费侧 | 队列仅 legacy 提交消费 prefetcher.py:223,1204 |
| P1-4 | `prefetch_use_prefill_history/verify_history/draft_live` | 仅基类 observe prefetcher.py:1133-1174；predictive/dual_queue 均覆盖不读 :2781-2820,3222-3243 |
| P1-5 | `prefetch_strategy`（noop/history_window 抽象层） | rank() 仅 legacy 路径 prefetcher.py:1215,1356,1997 |
| P1-6 | `prefetch_verify_layer_enabled/_safety_ratio/_min_compute_ms/_transfer_bandwidth_gbps/_max_budget`（层级 verify 预取钩子） | 主路径强制关闭 config.py:296-302；hook 早退 model_runner.py:2213,4271 |
| P1-7 | `kt_method` | 传入 kt_backend.py:182 签名但函数体未用；主路径 kt_direct 不经过 |
| P1-8 | `draft_prefetch_frontier_granularity` 的 `iteration`/`layer` 选项 | dual_queue 强制 segment config.py:255；主路径均 segment |

### 7.3 P2：被取代的策略/负结论实验（按族分组，请逐组确认）

| 组 | 项 | 取代者/结论证据 |
|:--|:--|:--|
| P2-A 静态/history TPOT 旧参数 | `draft_tpot_tv_ms`、`draft_tpot_cost_model="static"` 选项、`draft_tpot_stop_patience`、`draft_tpot_short_verify_penalty_ms`、`draft_tpot_verify_cost_floor_ms`、`draft_tpot_lookahead_cache_credit_ms_per_step` | active v3 模式不读 tv_ms（spec_engine.py:210-214）；transfer_aware 断言 credit=0（config.py:378-380）；静态模型结论为负（docs/optimize_ops/draft_tpot_stop_policy_analysis.md:694-758） |
| P2-B 旧停止规则 | `draft_tpot_stop_rule` 的 `first_increase/best_margin/lookahead/lookahead_hysteresis/bucket_lookahead` 5 个选项及 spec_engine 相应分支 | transfer_aware_step 明确取代 bucket_lookahead（draft_tpot_stop_policy_analysis.md:7-8） |
| P2-C alpha_threshold 停止策略 | `draft_stop_policy="alpha_threshold"` 选项、`draft_alpha_stop_threshold` | legacy 策略（config.py:132；spec_engine.py:543-544） |
| P2-D TPOT 动态 vpb | `verify_prefetch_tpot_dynamic_budget_enabled/_token_threshold/_small` | 20260709 实验未进主配置（draft_tpot_stop_policy_analysis.md:816 起；消费 model_runner.py:4229-4240） |
| P2-E 旧 CPU 后端 | `cpu_expert_backend` 的 `torch_packed/fused/kt_kernel` 选项、`cpu_expert_packed_min_routes`、`cpu_expert_parallel_mode` | 主路径 kt_direct（bench:1516）；建议保留 `torch` 作调试回退 |
| P2-F draft top-c 实验 | `draft_top_c`、`draft_cuda_graph_cpu_backend`、`NANOVLLM_DRAFT_GRAPH_FUSED_ASYNC_SIDE_COMPUTE` | bench 固定 top_c=0（:1478）；reroute 策略要求 top_c=0（config.py:206） |
| P2-G 旧缓存策略 | `cache_strategy` 的 `lfu/adaptive/lfu_rankguard/lfu_rankguard_online` 选项、`rank_guard_threshold/_ema_alpha` | 主路径 lru（bench 默认 :2571）；lfu_rankguard 为 20260601 验证分支（docs/lfu_rankguard_cache_validation_20260601.md） |
| P2-H verify miss 旧策略 | `spec_verify_miss_policy` 的 `cache_fill/cache_fill_no_cpu` 选项 | 主路径 cpu（bench:1529）；dual_queue 断言必须 cpu（config.py:254） |
| P2-I 旧 reroute 策略 | `draft_reroute_policy` 的 `round_robin/drop_miss/bounded_cache_bias/similarity_replace` 选项 | 主路径 entropy_cache_bias（bench 默认 :2572） |
| P2-J 旧接受协议 | `acceptance_strategy` 的 `greedy/standard/sampling/spec_sampling` 选项、`acceptance_threshold` | 主路径 standard_sampling（bench 默认 :2574） |
| P2-K 旧 preset | `k4_verify`、`k12_bucket_stop` | 见 §6 |
| P2-L dual_queue 运行时 | `prefetch_runtime_kind="dual_queue"` + `dual_queue_*` 7 个字段 + `DualQueuePrefetchRuntime` | 20260709 dual_queue 在 TPOT 场景更慢（draft_tpot_stop_policy_analysis.md:684-692）；但它是完整实现且有专属 bench，是否废弃请特别确认 |

### 7.4 收编项（不删除功能，从配置面移除/自动推导，无需逐项确认）

`max_num_seqs`、`enable_heterogeneous`、`enable_speculative`、`draft_scheduler`、`prefetch_verify_wait_ms`、`draft_prefetch_min_per_boundary`、`verify_prefetch_min_per_boundary`、`verify_cuda_graph_kt_hybrid`、`prefetch_runtime_mode`、`cpu_expert_pin_memory`、`cpu_expert_execution_enabled`、`cpu_expert_parallel_mode`、`cpu_gpu_parallel_execution_enabled`、`cpu_gpu_parallel_min_cpu_route_ratio`、`hf_config/eos/num_kvcache_blocks`（改内部状态）；环境变量 `NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER`、`NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA`、`NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC` 收编为 Config 字段。

## 8. scripts/ 分类清单

### A：当前活跃主链路

| 脚本 | 用途 | 证据 |
|:--|:--|:--|
| `scripts/bench_eval_workload_tpot.py` | 核心 TPOT 基准（本文档主角） | suite 调用（run_eval_workload_tpot_suite.py:34） |
| `scripts/run_eval_workload_tpot_suite.py` | 数据集套件驱动（k6_vpb4 / k12_transfer_step） | — |
| `scripts/fit_transfer_aware_verify_cost_v3.py` | 拟合 v3 verify 成本 artifact | docs/optimize_ops/verify_time_cost_model_tpot.md:31 |
| `scripts/run_tpot_performance_breakdown.py` + `scripts/latency_breakdown.py` + `scripts/run_latency_breakdown.py` | TPOT 延迟拆解（最新 20260727） | docs/tpot_performance_breakdown_smoke_20260727.md:302+ |
| `scripts/collect_verify_time_cost_profiles.py`、`collect_verify_cost_shadow_profiles.py`、`validate_verify_cost_shadow.py`、`analyze_verify_time_cost_model.py`、`validate_verify_cost_profiles.py`、`fit_verify_cost_protocol_adjustment.py` | verify 成本模型采集/验证链 | docs/optimize_ops/verify_time_cost_model_tpot.md:622-662 |
| `scripts/analyze_acceptance_alpha_calibration.py` | α 校准分析 | 校准 artifact 生产链 |
| `scripts/analyze_tpot_policy_results.py`、`collect_tpot_policy_results.py`、`analyze_tpot_stop_curves.py`、`analyze_fixed_k_tpot.py` | TPOT 策略结果分析 | 停止策略实验链 |
| `scripts/analyze_verify_workload_proxy.py`、`validate_verify_workload_proxy.py` | verify 负载代理验证 | verify 成本模型链 |
| `scripts/offline_profile.py` | 生成 reroute/slot profile artifact（`DEFAULT_PROFILE` 的生产者） | bench:119 依赖其产物 |

### B：仍有用的通用 bench/分析工具

`bench_per_layer_slots.py`（多文档引用，qwen3_cpu_experts_slot_buckets_call_chain.md:272）、`bench_optimized_verify_perf.py`（其 wrapper）、`bench_dual_queue_prefetch.py`、`bench_acceptance_predictor.py`、`bench_verify_segment_graph.py`、`bench_verify_boundary_overhead.py`、`bench_segment_graph_no_prefetch.py`、`bench_verify_kt_hybrid.py`、`bench_ktransformers_cpuinfer_qwen3_moe.py`、`bench_qwen3_30b_a3b_cpu_experts.py`、`analyze_draft_op_breakdown.py`、`analyze_verify_op_breakdown.py`、`analyze_verify_profile_overhead.py`、`aggregate_verify_results.py`、`verify_kt_direct_profile.py`。

### C：历史一次性调试/验证（建议归档 scripts/archive/）

| 组 | 脚本 | 证据 |
|:--|:--|:--|
| precision debug（20260528） | `precision_validate.py`、`run_case_inline.py`、`run_precision_validate.sh`、`run_prec_debug.sh`、`run_prec_fix_test.sh`、`debug_precision_root.py`、`debug_single_spec.py`、`test_cpu_disabled.py` | docs/precision_debug_report_20260528.md:47-52；debug 脚本硬编码失效路径 `/home/mumura/moe_spec`（debug_single_spec.py:4） |
| reroute 验证（20260528） | `reroute_full_validation.py`、`reroute_meaningful_prompt.py`、`run_reroute_validation.sh`、`run_reroute_validation2.sh`、`run_reroute_meaningful.sh` | docs/reroute_full_validation_20260528.md:50-52 |
| cache/prefetch 验证（20260601） | `lfu_rankguard_cache_validation.py`、`verify_miss_policy_validation.py`、`predictive_prefetch_validation.py`、`run_predictive_prefetch_matrix.sbatch` | docs/lfu_rankguard_cache_validation_20260601.md:64-65 等 |
| PCIe/底层探测 | `test_pcie_contention.py`、`test_pcie_contention2.py`、`debug_prefetch_submit.py` | 一次性机制验证 |
| 失效路径杂项 | `small_bench.py`、`run_all_pre_exps.sh`、`run_pre_exps_cont.sh`、`run_topc_graph_matrix.sh` | 硬编码 `/home/mumura/...`（small_bench.py:14-15；run_all_pre_exps.sh:8-15） |
| 阶段 profile 工具 | `scripts/verify_profile/`（4 个文件）、`scripts/draft_profile/` | verify/draft 剖析阶段产物 |

## 9. k12_transfer_step 调用链速查

```text
suite preset（uncertainty=0.0、v3 路径、seed）    run_eval_workload_tpot_suite.py:251-328
→ apply_optimized_config                          bench_eval_workload_tpot.py:316-357
→ resolve_acceptance_predictor                    bench_eval_workload_tpot.py:360-391
→ validate_runtime_config（锁 v3 路径/predictive）bench_eval_workload_tpot.py:448-485
→ configure_optimized_env（3 个 env）             bench_eval_workload_tpot.py:488-567
→ create_llm → LLM(...)                           bench_eval_workload_tpot.py:1447-1586
→ LLMEngine 过滤 kwargs → Config                  nanovllm/engine/llm_engine.py:19-23
→ Config transfer_aware_step 强校验               nanovllm/config.py:354-380
→ ModelRunner：predictor 加载 :336-367；
  v3 加载 _configure_verify_cost_proxy :2712-2746；
  verify graph capture :4848+                     nanovllm/engine/model_runner.py
→ SpeculativeEngine.speculative_step
  transfer_aware_step 停止分支                    nanovllm/engine/speculative/spec_engine.py:553-738
→ run_draft：α 预测 + v3 predict_pair             nanovllm/engine/model_runner.py:3203-3387
```
