# Qwen cache update：验证结果与配置选择

当前完整方案的独立说明见 [技术报告：架构、算法、正确性与性能](qwen_incremental_cache_update_report_20260913.md)，包含实际配置与三数据集复现命令。

历史最优记录为 **24.257 ms/token**（MMLU-Pro offset16、8×128）。
9月13日补做原窗口直接ABBA：**历史版24.743 → 当前增量方案25.291 ms**，
当前方案平均慢2.22%，95%区间[-1.02%, +6.22%]，未验证额外TPOT收益。
完整数据、源码核对与结论修正见 [原基线复核](historical_baseline_recheck_20260913.md)。
进一步逐调用分析发现verify总阶段省0.661 s/8请求，draft多1.233 s；新trace也未显示
更高的H2D重叠比例，见 [原窗口时间归因](historical_attribution_20260913.md)。
默认 benchmark 采用 **增量快照发布**；其 **27.113→25.086 ms/token、降低7.48%**
来自 offset24、8×128，相对的是安全 cyclic 控制 `qwen_cache_update`。
**这个局部收益没有证明超过历史最优，也不能替代原协议的基线恢复验收。**
此前交付摘要省略了样本窗口和控制版本的区别，不能据此称当前方案为新的性能最优。
该配置保留为实验默认；设计选择遵循用户优先结构清晰方案的偏好，
不代表通过了历史最优性能验收，也不能据小样本区间跨零断言没有回退。
模型源码冻结为 `c0b1da3`，工作分支为 `research/cache-update-20260911`。
基础 Config 默认值保留，benchmark 选择完整增量 profile，其他选项继续支持消融。此报告汇总结论；完整逐批记录见
[实验历史](idle_recovery_20260912.md)，metadata 实现与语义见
[metadata 专题](metadata_pipeline_optimization_20260912.md)。

## 基线及比较方式

9月12日历史生产版本 `31e8c0c` 的新鲜 ABBA 重放为 **25.156 ms/token**，正确性修复基线
`e2526df` 为 **25.206 ms/token**，差异 -0.20%，95% prompt CI [-4.26%, +3.77%]。
历史记录 24.257 来自另一时段，该次历史代码自身也高约 3.7%；绝对差值的原因尚未分离，
既不能直接归为环境噪声，也不能把全部差值归为新代码，
也不能通过回退权重/LUT 修复来追求旧数值。此前 GPU0 的 28–29 ms 与本次 GPU2
存在时钟、KV 和负载差别，不能直接作优化对照。

所有正式比较均在 GPU2、CPU64–96、KT16、Qwen3-30B-A3B、ratio 0.3125、KV25 上串行运行。
Dynamic K 为 1–9，实际 warmup verify buckets 2–10；temperature 0.8，按源索引重置 seed。
筛选为 MMLU-Pro validation 8×128、offset16。独立确认最初为 32×128、offset24，
使用安全 cyclic 控制 `qwen_cache_update`，每个候选各有一套新鲜 ABBA。
完成 lazy 与 lazy+target-wait 两组后，用户要求减少请求数、尽快完成；增量快照
改为新鲜 8×128、offset24。刚启动的32请求基线在加载期停止，尚无测量请求，
它不进入新组。不同请求数的均值不直接比较。
三候选及初始选择规则已先于独立结果提交到 `593b623`，没有根据新样本重新调参。
13:52 UTC，用户在 lazy 首项结果之后、另两项结果完成之前明确补充：无明显性能提升或回退时，
默认选择设计最清晰的算法。因此新增选择偏好为完整增量快照发布方案；原始结果和区间
全部保留，性能门槛检查不变。该偏好单独记录于 `confirmation_selection_preference_20260912.json`，
不把未显著差异冒充等价证明。

每组要求源码、实际配置、KV、GPU/CPU 一致，首尾对照漂移 ≤5%，外部 GPU 任务集合一致。
运行期间每 5 秒记录资源状态；出现本方目标 GPU 的其他进程即停止本方实验。
共享主机的连续负载波动仍无法由这些检查全部消除；配对 prompt bootstrap 也不能保证
系统噪声独立。区间为每组 95%，未对多候选选择作同时置信保证。
新窗口不同于筛选窗口，因此两者的绝对 TPOT 也不直接横比。

## 独立确认与默认选择

| 配置 | 请求数 | 对照 TPOT | 候选 TPOT | 降低 | 95% prompt CI | 对照漂移 |
|---|---:|---:|---:|---:|---:|---:|
| packed + slab + lazy rank | 32 | 26.287 | 26.371 | -0.32% | [-2.43%, +1.67%] | 0.02% |
| lazy rank + target-stream wait | 32 | 26.685 | 25.794 | +3.34% | [+1.17%, +5.40%] | 0.77% |
| 增量快照发布（默认） | 8 | 27.113 | 25.086 | +7.48% | [+3.67%, +10.36%] | 2.46% |

单位 ms/token，全部通过本轮协议检查。默认方案是
`qwen_cache_update_packed_slab_snapshots_incremental`：旧的完整候选视图始终可消费，
worker 复用未变对象、仅排序变化项并合并旧顺序，再原子发布；查询按实际预算消费。
该 profile 已在源码 `c0b1da3` 中冻结，默认入口在全部GPU实验结束后更新，运行中的对照未改变。

用户要求缩短实验后，增量方案仅测8条。为比较设计，另将已完成32条中的固定前8条
（24..31）汇总，未修改完整结果：target-wait 为26.148→24.898 ms（+4.78%），
增量为27.113→25.086 ms（+7.48%）。两组各有新鲜控制，不能直接按这两个候选均值排名。
共享 prompt 的“target-wait 相对收益 − 增量相对收益”为 -2.70 个百分点，
95% prompt bootstrap 区间[-6.83,+1.96]个百分点，未显示 target-wait 明确优于增量。
因此按用户偏好默认采用发布结构更清晰的增量方案。

这一补充分析不是直接 head-to-head ABBA，也不是另一份独立确认；8条样本仍有较大
外推限制，不能宣布普遍最优或性能等价。尤其 lazy 在前8条中降低2.22%，但完整32条
没有明确收益。target-wait 的完整32条 +3.34% 结果仍作为独立可选方案保留。

![独立窗口确认](../../experiments/cache_update_optimization_20260911/plots/independent_confirmation_20260912.png)

增量方案的 profile 同时显示：draft calls923.5→831.5，verify255→294，
accepted761→722，CPU route20.49%→21.68%，published131.603→120.177 GiB/8请求。
边界锁等待115→50 ms，但 draft host-buffer reuse wait38→338 ms，verify snapshot
build约1601 ms/8请求。更多接受、较低CPU route、较少worker时间都不是单独的优化目标；
最终TPOT依赖完整调度轨迹。worker的GIL、buffer生命周期与吞吐仍有进一步优化空间。

## 两阶段 prefetch 与缓存更新

Qwen 的 48 层分为 4 个 12 层 segment。draft 和 verify 均在边界发布 ready ticket，
并为下一段提交预取：S0→S1→S2→S3→S0。主线程控制提交，worker 发布候选信息；
跨 token / draft-verify 边界的 ticket 仍服从同一发布协议。

每个目标层优先消费本轮已就绪 draft，否则 verify history，再否则 prefill history。
all-hit draft 本身是有效信息，默认不会因候选为空而回退。新 round 清除 draft，
历史跨轮保留。晚到 metadata 只能补未更新层，不能覆盖更高 generation。
最终所有候选保留 causal reroute confidence C：只由当前 token 严格更早层的
原始路由与实际 reroute 偏差计算；C 是启发式置信度，不是校准的接受概率。

默认优先级为 `C * (source_weight * score + 0.1 * count) - 0.02 * age`，
prefill/verify/draft 权重 1.0/1.2/1.5，历史 decay 0.9、TTL64。
Draft 数量上限 16，但通常先受到 3 ms / 12 GB/s 的估计预算约束：9 MiB/专家时约 3 个。
Verify 上限 4；全局 inflight16，每层 staging2，单 H2D stream。
预算带宽是调度参数，不是实测 PCIe 带宽或已经隐藏的传输时间。

Victim 默认 LRU：空槽优先，pending 槽不可用，然后选择最久未访问、未保护的专家；
全部保护时旧路径允许软保护兜底。可选 backfill 使用严格保护、不能沿用这一兜底。
普通 admission 使用正分门槛和这些容量约束；signal/margin 是独立策略，实测不宜默认启用。

Packed 路径把每专家 gate/up 6 MiB 与 down 3 MiB 合成一次 9 MiB H2D。
slab7 将 7 专家的 63 MiB host 存储放入一个 pinned 分配，避免逐专家 9→16 MiB 的分配器取整。
已有活跃 GEMM 布局保持不变；若 host gate/down 对象身份改变，退回分开复制。

权重顺序为 **H2D 到独立存储 → ready 依赖 → compute stream D2D → LUT → 后续 reader**。
旧 reader 必须先于覆盖；staging/private lease 持续到 consumed event；取消不提前复用，
generation 防旧 ticket 发布。target-stream wait 仅把等待放到真正消费的 stream，
不删除必要依赖；配对 D2D kernel 也不把 LUT 融入普通跨 CTA copy kernel。

## 各方向的筛选结果

下表均为有效的各自新鲜对照；正数表示 TPOT 降低。不同对照的收益不能累加。
完整区间与无效重复见图及可复算 JSON。

| 方向 | 实验结果 | 决策依据 |
|---|---|---|
| Packed H2D | 25.474→24.451 ms，+4.02%，CI [+0.84%, +6.38%] | 有筛选收益；主机 enqueue 总计并未下降，不能仅归因于 API 减半 |
| Host slab7 | 对 packed：24.665→24.531 ms，+0.54%，CI 跨零 | 明确降低 pinned 内存；尚无单独速度收益 |
| Lazy rank | 对 slab：24.971→24.053 ms，+3.68%，CI [+0.44%, +6.80%] | 简单地省掉重复排序，进入独立确认 |
| Target-stream wait | 对 slab：24.891→24.015 ms，+3.52%，CI [-0.09%, +6.65%] | entry drain 可降为 0；TPOT 单项尚不确定，确认与 lazy 的组合 |
| Streaming / early publish | 有效 streaming -2.14%；early +0.98%，均跨零 | 单独更快的查询或更早发布未保证 TPOT 收益 |
| 全量 snapshots | 对 early：24.461→31.170 ms，-27.43% | 全量 Python 对象复制/排序抵消锁等待改善 |
| 复用对象 / 增量顺序 | 各自相对父配置 +16.91% / +5.75%，区间均正 | 修复全量快照回退；完整路径另对原始控制确认 |
| History resident retention | 24.228→24.367 ms，-0.57%，CI 跨零 | 更新鲜 history 不等于更好 TPOT，默认关闭 |
| 观测时 history expiry | 23.806→24.577 ms，-3.24%，CI [-6.31%, -0.49%] | CPU build 更少但 TPOT 变慢，默认关闭 |
| LFU eviction | 25.265→29.815 ms，-18.01% | CPU route 17.8%→31.1%，此工作量不适合用长期频率替代时序局部性 |
| LRU frequency tie-break | +1.50%，CI 跨零 | 没有充分证据替换普通 LRU |
| Signal admission | -6.96%，CI 完全为负 | 更复杂评分和替换没有产生净收益 |
| LRU margin 0.25 | -13.19%，CI 完全为负 | 少传约 24% 权重仍更慢；大量拒绝/评分及更多 verify 工作抵消节流 |
| Margin 剪枝 | 相对 margin +6.88%，CI 完全为正 | admission checks 125,411→21,622，修复昂贵父配置，不证明优于普通 LRU |
| Draft budget 2 / 4 | -0.90% / -0.90%，CI 均跨零 | 增减预取量都未给出净收益；未继续盲目扩至 6 |
| GPU histogram / NumPy statistics | +0.09% / -3.00%，CI 均跨零 | 微测数倍加速没有转化成整机收益 |
| CPU/copy 组合 + worker yield | -4.14%，CI 完全为负 | worker 的局部优化及让出 GIL 不能按单项效果相加 |

![策略与传输筛选](../../experiments/cache_update_optimization_20260911/plots/policy_transfer_ablation_20260912.png)

retained-history + backfill 的 r4 完整 ABBA 因首尾对照漂移 7.70% 被排除，不能据此判断加速或回退。此前 r2 的漂移为 6.04%，r3 因用户中断不完整；这些批次全部归档。普通 slab backfill 的有效筛选降低 +0.41%、区间跨零，因此本轮仍保持 backfill 关闭，不无限重复小样本筛选。

完整 snapshot 路径当前 TTL 只过滤可见性，过期历史累计可在再观测时继续使用；
与 eager 查询删除访问到的过期项存在政策差异。观测时清理提供独立开关，默认关闭。
因此不能把整条 streaming/snapshot 路径称为长期策略完全等价的实现优化。

![Metadata 筛选](../../experiments/cache_update_optimization_20260911/plots/metadata_ablation_20260912.png)

## 内存与传输诊断

默认增量方案的模型存活阶段（bucket warmup后），两遍平均 pinned allocated 为
**72.049→54.924 GiB**，节省 **17.125 GiB**；RSS约128.398→111.247 GiB。
KV仍固定25，GPU expert cache ratio仍为0.3125，没有用减少模型容量换内存。
逐专家packed的9 MiB被pinned分配器取整到16 MiB，slab7把63 MiB放入64 MiB块；
相对该中间packed实现约96.049 GiB，slab节省41.125 GiB。这个41 GiB差值不能冒充
相对原始split基线的收益。teardown后的allocator数字不用于模型存活内存比较。

最后为原安全控制与默认方案各采1×64的CUDA/NVTX trace，与性能运行分开：

| 观测 | 安全控制 | 默认增量方案 |
|---|---:|---:|
| 权重H2D调用 | 6/3 MiB各914次 | 9 MiB共881次 |
| 权重H2D busy | 326.012 ms | 312.124 ms |
| H2D与其他kernel重叠 | 54.92% | 56.60% |
| metadata D2H次数 | 876 | 924 |
| metadata D2H busy | 2.616 ms | 2.754 ms |
| metadata API返回至DMA启动，均值 | 5.490 ms/次 | 5.310 ms/次 |
| 同上p95 | 24.984 ms/次 | 24.733 ms/次 |
| worker等待metadata event的host时间 | 877.947 ms | 740.306 ms |
| weight drain内等待H2D event的host时间 | 0.164 ms | 0.196 ms |

单专家传输由两次变一次，但两条trace的实际传输专家数也不同。重叠统计包含其他
辅助kernel，不证明传输都赶上使用deadline。worker等待发生在不同线程，多个DMA
还可能等待同一个生产者；API返回至启动的总和、host等待、CPU锁时间不能相加为
关键路径，也不能将worker的等待全部解释为主线程停顿。

结果支持将metadata的物理DMA与生产者依赖、排队、CPU处理和buffer归还分别优化，
没有显示metadata物理传输显著加速。默认方案仍存在host-buffer复用等待，不能宣称
worker已经完全退出关键路径。原始Nsight报告、SQLite、分析JSON和SHA-256 manifest
归档于 `archives/idle_gpu2_confirmation_cuda_traces_r1.tar.gz`。

![内存与传输诊断](../../experiments/cache_update_optimization_20260911/plots/confirmation_diagnostics_20260912.png)


## 验证与复现

最终源码 `c0b1da3` 的相关 GPU/CPU 测试为 **225 passed、20 subtests**。
覆盖 old graph reader、未完成 H2D、staging/private/target wait、取消与 slot 复用、
位模式复制、快照版本/epoch、变化/空/all-hit/late metadata、TTL 边界、配置互斥。
新增五配置的完整 Qwen probes 累计检查 232,314,624 个采样权重字与
56,125,440 个 LUT 项，均零不一致；早先 probe 另有独立归档。
测试/采样诊断不能证明所有可能交错，但没有通过删除 fence 来换取速度。

所有正式结果都关闭权重探针和 CUDA 同步计时。探针和 Nsight 仅用于诊断，
其 TPOT 不参与性能结论。压缩原始批次逐文件校验 SHA-256，manifest 保留失败、
中断和未启动状态；不会把不完整 ABBA 拼接成完整结果。

三数据集入口和环境参数见 [运行命令](../optimize_ops/qwen_cache_update_benchmark_20260912.md)。
全量 MMLU-Pro / MT-Bench / HumanEval 的 512-token 命令已经准备；本轮独立确认
覆盖 MMLU-Pro 两组32×128及一组8×128，未声称跨三个数据集验证，也不测答案准确率或 pass@k。

## 后续开发优先级

默认选择已依据上述结果和用户偏好确定；其他方案继续保留以便消融。
若继续开发，优先处理短确认中上升的 host-buffer reuse 等待，并检查主线程实际等待的 metadata collect/canonical 更新/GIL 路径，
考虑已有连续数组和 native publisher；它需要明确拥有型数据和版本协议，不能直接增加 worker。
其次把“history 已就绪但没被提交”的原因细分为 source precedence、resident/pending、
C 和预算，按避免的 CPU expert 工作评价信息价值。传输方面沿具体 producer event 和
消费依赖寻找可移出的等待，保持 reader、LUT 和存储复用的顺序。已测过的更大预算、
LFU、复杂 admission 和全量快照都没有支持继续叠加复杂度的证据。
