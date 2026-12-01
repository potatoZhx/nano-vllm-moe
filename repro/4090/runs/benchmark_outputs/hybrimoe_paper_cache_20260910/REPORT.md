# HybriMoE-paper 单卡缓存对照

GPU2 RTX4090 24GB；CPU64–95、16计算线程；本地Q4_K_M GGUF + 原生Marlin W4；关闭CUDA Graph。使用仓库现有HSS和cache实现及上一轮已记录的最小兼容/索引修复，本轮没有修改调度算法。

每个配置运行MMLU-Pro validation、MT-Bench首轮、HumanEval各第一条，共3条请求。greedy、raw prompt、自然结束、最多512 tokens，prefetch_size=0。两组在GPU2先后运行，不同时争用GPU。

本次按照用户明确要求，**仅对hybrimoe-paper撤销输出质量门槛**；仍要求请求完成、生成至少2个token、TPOT有限且为正。原始输出保留，不将运行通过表述成答案正确。

| 数据集 | cache16 TPOT ms | cache64 TPOT ms | cache16 tokens | cache64 tokens |
|---|---:|---:|---:|---:|
| mmlu_pro | 108.93 | 102.92 | 512 | 512 |
| mt_bench | 111.60 | 102.91 | 512 | 435 |
| humaneval | 112.00 | 101.54 | 128 | 71 |

| cache_size | 加载后设备显存 GiB | 请求后最大观测显存 GiB | GPU权重缓存命中率 | 运行验收 |
|---|---:|---:|---:|---|
| 16 | 11.50 | 11.57 | 64.34% | True |
| 64 | 16.52 | 16.59 | 100.00% | True |

显存设备占用来自cuda.mem_get_info的阶段性采样，不是连续采样的设备峰值；Torch推理期峰值reserved单独记录在comparison.json。

64是每层全部路由专家数，26个MoE层共1664个有效专家槽；配置数组还包含首个dense层，不能把该层当成MoE层。GPU中缓存的是Marlin量化权重，不是BF16的整模型。空余显存不意味着需要把cache_size设成大于64。

全缓存时仍保留原生HSS的CPU分配；GPU权重查询100%命中不等于全部专家计算都在GPU。prefetch_size=0时预取方法可能仍被调用，但不能解释成实际预取专家。

这是单次、小样本、自然输出长度不固定的对照，不能据此宣称统计显著的加速比。两组解码token序列可能不同；GPU0上同时段的外部任务状态也有变化，未控制整个主机负载。

推荐后续hybrimoe-paper使用cache_size=64，已覆盖全部路由专家；3请求烟测通过不保证更长上下文或全量数据集不OOM。原有约25ms CPU-only/CUDA Graph基准与此路径精度及计时不同，单独保留。

复现：`bash /home/linke/HybriMoE-paper/tests_local/run_cache_bench.sh 64 <新输出目录>`。CSV/JSON与两组完整输出均在本目录。
