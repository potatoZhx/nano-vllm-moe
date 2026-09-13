# 当前方案为何没有超过历史基线

原窗口ABBA显示，当前完整增量方案的缓存指标有所改善，verify阶段总耗时也有所减少，
但draft阶段增加的时间更大；H2D完成的显式等待下降，权重发布和metadata的成本仍然暴露。
这解释了本批 **24.743→25.291 ms/token** 的均值变化，不构成对每项改动的因果归因。
总体慢2.22%的区间跨零，实验规模与限制见 [基线复核](historical_baseline_recheck_20260913.md)。

本次没有新增TPOT筛选：分析原来的32条请求观测、8个不同prompt、历史/当前各两遍，
再为两个版本分别采集source16、1×128的CUDA诊断。模型实现和配置保持不变。

![原窗口时间归因](../../experiments/cache_update_optimization_20260911/plots/historical_attribution_20260913.png)

## CPU experts确实减少了，但总量与单次成本要分开

下表除特别注明外，都是每8请求的两遍均值。CPU experts是各层、各次verify中
被送往CPU的逻辑专家激活数量之和，同一专家可重复计数，不是模型中不同专家的总数，
也不是直接测得的CPU GEMM时间。

| 指标 | 历史版 | 当前增量方案 | 变化 |
|---|---:|---:|---:|
| verify CPU experts累计 | 63,625.5 | 58,416.5 | -8.19% |
| verify CPU routes累计 | 86,723 | 80,705.5 | -6.94% |
| CPU route比例 | 19.56% | 18.16% | -1.40个百分点 |
| verify逻辑输入tokens | 1,154.5 | 1,157.5 | +0.26% |
| CPU experts / 逻辑输入token | 55.11 | 50.47 | -8.42% |
| verify次数 | 291.5 | 260.5 | -10.63% |
| CPU experts / verify调用 | 218.27 | 224.25 | +2.74% |
| draft次数 | 863 | 897 | +3.94% |
| accepted draft tokens | 724.5 | 755.5 | +4.28% |
| accepted / drafted | 83.95% | 84.23% | +0.27个百分点 |

逻辑输入量基本不变，按输入token归一化后仍减少8.42%，所以总CPU工作量下降
不能只用“verify次数少了”解释。但Dynamic K同时改变了形状分布：平均每轮draft
2.961→3.443步（+16.31%），单次verify反而涉及更多CPU专家。

8个prompt的配对bootstrap中，CPU experts总量变化的95%区间为[-15.17%, +0.22%]，
每逻辑token的变化区间为[-15.11%, -1.29%]。这是本窗口的局部观测；区间是事后分析、
未作多指标校正，不推广为跨数据集稳定收益。

逐调用分析将1104次verify的 `spec_step_traces.verify_call_index` 与
`model_verify_call_records.call_index` 对齐。所有调用均有48层metadata，
按调用累加的CPU experts、CPU routes和完整verify时间分别与逐请求profile总量一致。
使用异步完成后补填的 `metadata_*` 字段，不能使用提交时尚为0的 `delta_*` 字段。

## verify有局部收益，但被draft开销抵消

`run_verify`返回logits时，GPU执行通常尚未完成，记录也明确为 `outputs_ready=false`。
大量实际等待发生在acceptance中的采样/回读。因此 `verify_forward_ms` 或
`spec_verify_ms` 主要是主机提交时间，不能当作完整verify GPU延迟。
这里采用从verify入口到acceptance完成的 `verify_accept_ready_ms`：它包括verify计算、
结果依赖等待和acceptance本身，并非纯verify kernel时间。

| 顺序执行的墙钟阶段 | 历史版 | 当前方案 | 每8请求差值 |
|---|---:|---:|---:|
| draft完整阶段 | 12.935 s | 14.168 s | **+1.233 s** |
| verify至acceptance完成 | 12.128 s | 11.467 s | **-0.661 s** |
| step内其余工作 | 0.045 s | 0.036 s | -0.009 s |
| speculative step合计 | 25.108 s | 25.671 s | **+0.563 s** |

这三行是按同一主线程时序划分的互斥阶段，可以相加。其合计与TPOT墙钟还相差
少量step外工作；不是把重叠的worker、copy和锁等待计时直接相加。

verify总成本下降5.45%，但每次调用为 **41.61→44.02 ms（+5.80%）**。
它做得更少、每次处理得更长；不能说“每次verify都更快”。按相同bucket观察：

| verify输入长度 | 历史/当前调用数 | CPU experts/次：历史→当前 | 完整时间：历史→当前 |
|---|---:|---:|---:|
| 3 tokens | 280 / 86 | 179.2→185.8 | 37.05→39.53 ms |
| 4 tokens | 189 / 201 | 217.8→182.0 | 41.20→37.67 ms |
| 5 tokens | 36 / 85 | 278.0→258.5 | 47.58→47.04 ms |

4-token bucket中两项同时改善，3-token bucket则同时变差。再按相同prompt与bucket
重加权、排除padding调用，描述性均值为CPU experts233.30→210.64，完整时间
43.13→41.87 ms。这个分析支持部分形状有收益，但生成路由、cache状态与调用位置
仍不同，不能由此把延迟变化全部归因于CPU experts减少。

draft损失由两个因素共同构成：调用数增加3.94%，单次draft推理主机墙钟
**14.458→15.199 ms（+5.12%）**。其推理总时间增加1.156 s，加上边界等工作，
达到完整draft阶段的1.233 s增量。缓存指标改善没有抵消这个成本。

## H2D等待降低了，整个发布链路没有被隐藏

正式ABBA里的主机指标如下。这些指标会互相包含或与主线程阶段重叠，不能相加为总延迟。

| 指标，均为每8请求 | 历史版 | 当前方案 |
|---|---:|---:|
| 主线程等待H2D ready event | 217.7 ms | **16.1 ms** |
| draft入口drain（含publish等） | 629.6 ms | 470.2 ms |
| 权重publication主机时间 | 759.1 ms | **1,959.8 ms** |
| 权重传输host enqueue | 916.9 ms | 1,080.9 ms |
| draft metadata host-buffer复用等待 | 93.7 ms | **257.0 ms** |
| 已发布预取权重字节 | 126.857 GiB | 125.653 GiB |

显式ready-event等待下降92.6%，但传输量只下降约0.95%。这能说明主线程较少阻塞在
这个同步点；不能单凭它证明传输全部按时完成，更不能证明总传输相关开销消失。
如果主线程在其他工作上花得更久，抵达同步点时copy也更可能已经完成。

为避免混用此前cyclic控制的trace，本次对历史版和当前版各采一次source16、1×128，
同GPU2、CPU64–96、KV25，其余GPU全程无任务。Nsight范围覆盖整个speculative step，
包括最后一次verify返回后的acceptance/回读，避免漏掉尚未结束的GPU工作。

| CUDA诊断，单请求 | 历史版 | 当前方案 |
|---|---:|---:|
| 专家H2D调用数 | 3,492（6/3 MiB） | 1,736（9 MiB） |
| 专家H2D busy | 623.33 ms | 615.21 ms |
| H2D与其他kernel重叠比例 | **58.87%** | **56.83%** |
| H2D未与其他kernel重叠的时间 | 256.38 ms | 265.60 ms |
| 专家权重D2D busy | 0 | **22.52 ms** |
| H2D事件同步host时间（按record来源关联） | 11.01 ms | 0.40 ms |
| publication主机NVTX范围 | 104.44 ms | 298.15 ms |
| 其中当前 `_commit_deferred_weights` 主机范围 | 不存在此helper | 155.27 ms |
| metadata D2H busy | 2.79 ms | 5.63 ms |
| metadata提交返回→DMA开始，均值 | 6.89 ms/次 | 5.01 ms/次 |

这条trace没有显示更高的H2D重叠比例。packed减少调用数，但没有显著减少同量数据的
物理传输时间。未与kernel重叠不等于全部处于关键路径，因为也可能与CPU工作重叠；
与kernel重叠也不保证赶上消费deadline。单请求CUPTI/NVTX诊断改变调度，不能用其
TPOT替代ABBA，更不能把2.04个百分点的变化宣称为稳定的重叠退化。

历史版将H2D直接写入active权重，而当前方案必须先写独立存储，待ready后在reader
compute stream上执行D2D，再发布LUT。这是此前权重/旧reader正确性修复的一部分。
因此本次比较包含正确性修复、cyclic+C、packed/slab及快照整套改变，不能把额外成本
全部记在增量排序算法上，也不能用删除安全依赖来追求旧性能。

新增D2D的GPU时间约22.52 ms，而该helper的主机范围为155.27 ms，提示应重点研究
每专家提交、事件/lease管理和发布次数。两者不是互斥阶段，不能相减得到精确Python成本。
同一诊断中publication调用数331→717，进一步表明不仅有copy本体的变化。

## metadata仍有可削减的主机工作

正式profile中的draft collect为 **0.768→2.204 s/8请求**；verify collect为
1.764→2.008 s。verify observe从1.656降为0.613 s，但新路径在该计时范围外还有
约1.330 s的verify snapshot build，draft snapshot build另约0.281 s。
不能把observe降低63%当作整个worker开销降低63%。这些都是worker墙钟，包括线程调度
影响，不等于CPU活跃执行时间，也不能全部算作主线程停顿。

源码还定位到一项具体额外工作：开启C后，`runtime_meta.py` 的
`_attach_reroute_confidence` 对每层分别执行两个NumPy mean。draft通常只有1个token，
此时均值可直接读取。CPU0、48层×1token的独立诊断中，原方法中位数358.35 µs，
直接读取12.29 µs，结果一致。它只验证局部工作可消除，尚未修改生产实现或验证TPOT收益，
不能把该倍率外推到整个collect或模型。

后续优先顺序：

1. **降低安全publication的主机成本。** 按layer/segment批量组织copy和LUT发布，减少
   重复扫描、事件和每专家Python提交；保留旧reader、ready、D2D、LUT的顺序。
2. **缩短metadata host-buffer租期。** 审计collect输出的storage所有权，只有在需要的
   数据已独立持有后才提前归还slot，让后续snapshot build和统计不阻塞下一次offload。
   同时消除单token C统计的重复归约，并批量处理多token情况；保留C的语义。
3. **分离Dynamic K与prefetch政策的影响。** 先按固定verify长度做小规模机制消融，
   再用原协议Dynamic K端到端确认，避免仅凭更低CPU experts或更少verify次数选配置。

本轮只做分析和诊断，当前生产配置未改变。所有新优化仍应先与原窗口历史/安全基线
直接比较；此前的局部7.48%不能作为这批后续优化的验收基线。

## 可复算产物

- `experiments/cache_update_optimization_20260911/analyze_historical_attribution.py`：
  逐请求/调用匹配、分母、互斥阶段核对及配对区间。
- 同目录 `historical_incremental_attribution_20260913.json`：32份profile的SHA、
  所有1104条调用记录、bucket及prompt-bucket重加权结果。
- `benchmark_reroute_attachment.py` 与 `reroute_attachment_microbench_20260913.json`：
  单token C统计微测入口和本次结果；重放使用 `CUDA_VISIBLE_DEVICES='' taskset -c 0`。
- `plots/historical_attribution_20260913.{png,pdf,svg}` 及输入SHA记录。
- `archives/historical_incremental_cuda_attribution_20260913_r2.tar.gz`：两个版本的
  Nsight报告、SQLite、分析结果及资源/源码记录；附逐文件SHA manifest。
- r1是旧类缺少新helper导致的诊断入口初始化失败，尚未创建模型；作为失败记录归档，
  修正适配器后运行r2，没有根据性能结果筛选trace。
