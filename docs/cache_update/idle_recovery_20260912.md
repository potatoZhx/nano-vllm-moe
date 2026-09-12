# 空闲 GPU 下的基线恢复与 cache update 优化

最终结论与默认配置见 [结果报告](cache_update_results_20260912.md)。本文按实验推进记录，保留各阶段当时的状态。

## 实验约束

2026-09-12 UTC 重新测试。GPU 占位服务已停止，不再启动假任务；所有性能测试串行运行。
沿用历史最优的 GPU2、CPU 64–96、KT 16 threads，而不是把此前共享主机上的 GPU0
结果直接与 GPU2 的 24 ms 相比。ratio 为 0.3125，性能比较的 KV 固定为 25 blocks。
新增 packed probe 的自动分配曾达到 27 blocks（自动 KV 容量多出 48 MiB）；因此 r3 起
显式使用 `--kv-block-cap 25`，wrapper 在保留原 runtime reserve 后只缩减容量，
不增加容量。若可用 KV 少于 25 则拒绝运行。该上限和实际分配均进入启动校验。

固定协议：Qwen3-30B-A3B，MMLU-Pro validation offset 16，8 条请求，每条强制 128
输出 token，temperature 0.8，真实 verify bucket 2–10 warmup，Dynamic K 1–9。
命令、随机种子、resolved config、warmup prior、逐请求结果、逐请求 profile、每 5 秒
所有 GPU 状态和 CPU counters 均保存。正式 TPOT 不开启额外权重探针。

每个候选使用独立 ABBA。配置差异必须在允许范围内，启动后的实际值必须符合 profile；
运行前、中、后核验源文件快照，GPU 上出现外部任务立即停止本方实验。
首尾对照漂移超过 5%、KV 不同、源文件不一致的批次不用于性能结论。
8 个 prompt 的配对 bootstrap 不能消除异步调度和生成路径变化，也不是跨数据集证据。

## 先重放历史性能

历史生产版本 `31e8c0c` 使用独立 checkout
`/home/linke/nano-vllm-moe-cache-historical-baseline`，冻结 commit `ddceb33`。
后者只把历史未跟踪的 benchmark wrapper 纳入版本控制，生产代码与 `31e8c0c` 相同。
正确性基线是独立 checkout 的 `e2526df`。

| 版本 | 第一次 TPOT | 第二次 TPOT | 均值 |
|---|---:|---:|---:|
| 历史最优重放 | 25.315 | 24.998 | 25.156 ms/token |
| 正确性修复基线 | 25.545 | 24.867 | 25.206 ms/token |

ABBA 对照漂移 1.26%；修复版相对降低 -0.20%，95% prompt bootstrap 区间
[-4.26%, +3.77%]。没有证据表明正确性修复使整机性能显著退化。
历史记录 24.257 是另一次两遍均值；此次历史版本本身为 25.156，仍高约 3.7%，
因此不能把全部差值归因于新代码，也不能声称已经精确复现 24.257。
此前 GPU0 的约 28–29 ms 也不能作为此次优化的对照。

补查此前 `gpu0_refined_abba_r1` 的资源日志，budget1 ABBA 四次运行的 GPU0 SM
时钟 min/median/max 均为 2235 MHz；本轮 GPU2 可以达到 2760–2775 MHz。
GPU0 当前空闲时也报告 P0 / 2235 MHz。尚未确定这一设备状态由何处设置，未修改
其他卡的时钟设置。旧跨卡差异同时混有时钟、KV 容量和主机环境因素，不能只归因于负载。

历史版存在已审计的权重/LUT 发布边界问题，只作为性能锚点，不作为回退目标。
修复后主机 publication 累计约 1.518 s/8 请求，历史约 0.769 s；该计时有重叠，
不是等量新增关键路径。entry drain 约 0.969 s 对历史 0.685 s。
verify 次数、接收 token 和异步预取会改变，必须同时看完整 TPOT。

原始结果与复算：

- `experiments/cache_update_optimization_20260911/idle_gpu2_historical_correctness_abba_r1/`
- 同目录 `comparison.json`、`profile_summary.json`
- `archives/idle_gpu2_historical_correctness_abba_r1.tar.gz` 及 SHA-256 manifest。

## 可插拔候选实现

实现 commit `52eebf7`。所有新选项默认关闭，原有对照行为保留。

| 方向 | 选项 | 要验证的机制 |
|---|---|---|
| 权重发布 | `deferred_weight_copy="triton"` | 一次 kernel 复制 gate/up 与 down，减少两次 D2D memcpy 的主机提交 |
| metadata / index | `predictive_index_fast_path=true` | 批量替换同 segment 的 draft 快照；一次扫描建立 pending 集合 |
| admission | `predictive_admission_policy="lru_margin"` | 原 LRU/LFU 选 victim，只评分 incoming 和该 victim，再决定是否传输 |
| admission 强度 | `predictive_admission_margin=0.25` | 新价值必须大于旧价值的 1.25 倍；缺失/负的 resident 价值按 0 |
| eviction | `cache_strategy="lfu"` | 与原 LRU 独立比较；影响预取与 demand cache fill |
| prefetch 预算 | `draft_prefetch_max_per_boundary=2` | 测中间预算，避免从通常 3 个专家直接压至 1 个 |

进一步候选在隔离的 `nano-vllm-moe-cache-metadata-stats` worktree 开发，commit
`284112a` / `43a69bf`，随后合入主实验 worktree；每批正式运行各自冻结源文件快照。
`prefetch_metadata_stats_backend="numpy"` 独立于 collect backend，优化 verify 路由统计
与 draft M3 统计。只对完整 CPU 整数 histogram 使用 NumPy；raw、诊断覆盖和其他
表示走原路径。logical/含 padding execution 两种统计及 Dynamic K 的全部输入保留。
int64 `.tolist()` 已得到 Python int，因此避免再次逐项 `int()`；已拥有的整数列表
用 `map(add, ...)` 合并，不删减统计内容。48 层、35 logical / 48 execution tokens
微测从 3459→1588 µs（2.18×）。该结果仍只是 CPU 方法，不是 TPOT 收益。

`budget4` / `budget6` 同时调整专家数上限与 visible budget 为 4/4 ms、6/6 ms，
并从 benchmark CLI 显式透传、启动后校验，避免 profile 被 CLI 的 3 ms 覆盖。
这是探索更多预取能否提高 acceptance；不是假定减少传输一定更快。

配对 D2D kernel **不合并 LUT 发布**。保持 H2D ready event → compute stream
D2D → LUT → 后续 reader 的顺序；前一 graph reader 在同 compute stream 的 D2D 之前。
staging/private storage 仍由 consumed event 管理，取消和 supersede 的生命周期不变。
跨 CTA 的普通 store 没有全局栅栏，不能在一个普通 copy kernel 的某个 CTA 中随意
提前发布 LUT。此候选只减少提交次数，不改变该边界。

快速索引使用每次调用的 pending 快照，不维护易失效的跨调用集合。保留候选分值、
排序和过滤语义；有上限的 ranked 查询仍保留原路径，避免只取少数候选时额外扫描。
12 层、128 专家、40 slots、每层 96 个 verify unique + 8 个 draft unique 的 CPU
微测中，LRU 路径中位数 2768→2572 µs（1.076×）；signal 为 1.013×，lru_margin
为 1.005×。这不是 TPOT 收益，完整输入和源码哈希见 `index_update_cpu_20260912.json`。
上述微测输入是 raw routes；另用已聚合 histogram 测量 LRU 为 2319→2097 µs（1.106×），
signal 1.016×，lru_margin 1.007×，见 `index_update_histogram_cpu_20260912.json`。

`lru_margin` 保留原 eviction 的软保护兜底，先选 victim 再做准入判断；
`signal` 会按预测价值重新选择 victim，且在全部保护时拒绝替换。两者语义不同。
`signal` 的原阈值也可通过同一个 margin 调整，默认 0 保留原行为。

## 正确性验证

- GPU2：cache ordering、paired copy、cyclic prefetch、index 等价性和配置测试
  首轮 78 passed；新增配置测试另测 11 passed、3 subtests passed。
- copy 对 BF16/FP16/FP32 随机原始位模式逐位比较，覆盖尾部和 Qwen 6+3 MiB 大小。
- ordering 覆盖 old graph reader、未完成 H2D、无 staging / 有 staging、target wait。
- index 对 60 次部分 metadata、late metadata、pending 变化逐项比较完整三个索引和候选，
  覆盖 LRU、signal、lru_margin。
- 新配置拒绝未知 backend/admission 与负 margin；cyclic 模式前置条件保持有效。
- metadata statistics：90 passed、4 subtests passed；后续整数列表合并优化后相关
  31 passed、4 subtests passed。逐字段比较完整累计 profile 与逐 step 统计，包含
  partial/empty/duplicate histograms、padding、可选字段缺失和 diagnostic fallback。

## 初步性能结果

配对 D2D kernel 的独立 ABBA（`idle_gpu2_baseline_paths_abba_r1` 首组）：
正确性基线 25.122 / 24.780，kernel 24.617 / 24.357 ms/token。
均值 24.951→24.487，降低 1.86%，95% prompt bootstrap [-1.61%, +6.29%]，
control drift 1.37%，KV 均为 25。已回到约 24.5 ms 的安全实现，但小样本区间
跨零，不能声称 1.86% 是稳定加速，更不能把历史 24.257 当作本轮对照。

cyclic + causal confidence 的独立 ABBA：正确性基线 25.523 / 25.575，候选
25.061 / 24.781，均值 25.549→24.921 ms/token（+2.46%，95% CI [-1.00%, +6.05%]），
首尾对照漂移 0.20%，同为 KV 25。也未达到稳定显著收益的证据强度。

只启用 `prefetch_metadata_stats_backend="numpy"` 的新 ABBA 均值
24.694→25.434 ms/token（-3.00%，95% CI [-6.68%, +0.65%]），对照漂移 0.86%。
CPU 微测更快并没有转化为 TPOT 改善，因此不能直接把该选项设为默认。
原批次 `idle_gpu2_optimization_abba_r1` 在 LFU 启动校验时停止：benchmark CLI 默认
LRU 覆盖了 profile 的 LFU，保护器在接纳性能结果前终止运行。`79eb96a` 显式透传
`--cache-strategy`，保留完整配置校验。该失败及未启动命令原样保存在
`archives/idle_gpu2_optimization_abba_r1_stopped.tar.gz`，manifest 逐项记录状态。
同批 system 组首尾对照漂移 6.70%，不作为性能证据；不能只保留其中较快的一次对照。

修复后 `idle_gpu2_optimization_abba_r2` 的已完成独立 ABBA：

| 方向 | 对照→候选 TPOT | 相对降低 | 95% prompt CI | 对照漂移 |
|---|---:|---:|---:|---:|
| LFU | 25.265→29.815 | -18.01% | [-22.32%, -13.83%] | 3.88% |
| LRU victim + margin 0.25 | 25.378→28.727 | -13.19% | [-15.58%, -11.03%] | 1.07% |
| draft budget 2 | 24.905→25.129 | -0.90% | [-4.53%, +2.32%] | 0.02% |
| draft budget 4（无效，待重跑） | 24.645→25.579 | — | — | **8.56%** |
| signal admission | 24.967→26.705 | -6.96% | [-9.54%, -4.54%] | 1.73% |

r2 在 overlap 启动阶段因 TCP rendezvous 端口 59710 被占用而停止；21 次有效运行、
1 次失败、2 次未运行全部保留于 `idle_gpu2_optimization_abba_r2_stopped.tar.gz`。
overlap 没有完整对照；budget4 漂移超限，两组均需重跑。运行器现于每次启动前
检测端口占用并选择空闲端口，实际命令同时写入 batch 与 invocation。端口 bind
最终仍由 PyTorch 完成，预检查不能原子预留到子进程绑定。

LFU 的 verify CPU 路由比例由 17.8% 增至 31.1%，CPU 专家累计 58,388→98,529.5，
published 127.762→137.562 GiB；主要证据指向更差的驻留集合，而不是更省传输。
累计频次跨请求保留、带有初始化频次，可能迟滞于当前局部需求；此因果细分仍需消融。

margin 使 published 127.784→96.917 GiB，约减少 24.2%，但每 8 请求 admission
检查约 120,244.5 次、拒绝 108,855 次；draft victim 主机计时 159.4→1593.0 ms，
rank 1.275→2.205 ms/draft call。accepted token 707→641，verify calls 309→375。
CPU 搜索开销与更差的生成轨迹一起抵消了少传输的收益，不能只以 bytes 评价 admission。

## 等容量的第二轮新实现比较（r3）

`idle_gpu2_optimization_abba_r3` 对 A/B 都显式设置 KV cap 25；8×128 协议不变。
以下八组独立 ABBA 均已完成；32 次运行及完整资源记录已归档：

| 方向 | 对照→候选 TPOT | 相对降低 | 95% prompt CI | 对照漂移 |
|---|---:|---:|---:|---:|
| 融合 GPU histogram | 25.015→24.993 | +0.09% | [-5.21%, +4.50%] | 2.56% |
| packed H2D | 25.474→24.451 | +4.02% | [+0.84%, +6.38%] | 0.55% |
| LRU + frequency ties | 25.204→24.827 | +1.50% | [-2.24%, +5.49%] | 2.57% |
| latest history window | 25.192→24.984 | +0.83% | [-2.77%, +3.89%] | 0.57% |
| system + worker yield | 24.978→26.011 | -4.14% | [-7.71%, -1.27%] | 1.13% |
| system + yield + early verify history | 25.386→26.028 | -2.53% | [-4.88%, +0.32%] | 0.96% |
| target stream wait | 25.359→24.944 | +1.64% | [-0.87%, +3.80%] | 1.02% |
| draft budget 4（本次有效） | 25.649→25.879 | -0.90% | [-6.62%, +3.43%] | 1.09% |

GPU histogram 微基准的 6–8× 没有转化为当前小样本 TPOT 加速。
packed 是目前需要扩大样本确认的候选；8 prompt 筛选多个配置有选择偏差，
不能以单次正区间直接宣布新的最终最优。

packed 的 per-run 主机 transfer enqueue 累计均值并未下降（1074.8→1126.5 ms），
因此不能把 4% TPOT 差值全部归因于 copy API 数减半。观察到 draft calls
882→846.5、verify calls 289→300.5、verify CPU route 比例 17.69%→17.00%、
published 130.957→128.580 GiB；异步 cache 路径和生成轨迹也发生变化。
实际带宽、复制条数和主机计时需分别解释，最终收益以更大样本对照为准。

## 新的 CUDA 诊断

`idle_gpu2_cuda_traces_r1` 含三条独立的 1×64 请求，`nsys` 在 warmup 后开始捕获；
额外 NVTX 覆盖 draft、verify、metadata collect/统计/观察、H2D enqueue、权重发布和 drain。
保存 `.nsys-rep`、只读导出的 SQLite、原始日志、调用计数和派生 `trace_summary.json`。
本次没有 native CPU body 探针，也不以空白区间推断具体等待原因。

| 诊断指标 | cyclic | + paired copy | system + target wait |
|---|---:|---:|---:|
| 权重 H2D 与其他 kernel 重叠 | 48.77% | 53.92% | 57.92% |
| metadata D2H 实际 busy 累计 | 2.20 ms | 2.57 ms | 3.30 ms |
| 每个 metadata copy 提交返回→DMA 开始均值 | 5.68 ms | 5.61 ms | 5.96 ms |
| 每专家 D2D GPU 时间 | 约 13.04 µs（两个 DMA） | 13.66 µs（一个 kernel） | 13.70 µs |

这些比值来自不同生成轨迹，不能代替正式 TPOT 对照。GPU 区间裁到首个 host draft
至最后一个 host verify 的包络；包络外延迟完成的工作未计入。H2D 专家权重按 Qwen
6/3 MiB 大小识别，重叠不代表已经赶上消费时刻，也不代表这些传输都有效。
metadata D2H 通过 CUDA runtime correlation 与同线程 `offload_async` NVTX 范围关联。
同一 offload 的多个 DMA 可等待同一前置依赖，不能把逐 DMA 排队时长相加当关键路径。
三个 trace 的权重 H2D payload / DMA busy 约为 26.46–26.47 GB/s；基线权重 H2D
busy 为 332.27 ms / 2150.4 ms host decode 包络。仅看忙碌时段的吞吐不是持续吞吐，
也不能据此直接把策略的保守 12 GB/s 预算估计改成物理峰值。

配对 copy 没有显示更快的 GPU 复制速度；无 profiler 的 publication 主机累计计时
也从对照约 1505 ms 增至约 1626 ms/8 请求。不能把前面的 1.86% 均值差直接解释为
copy kernel 加速。CUDA graph 内部 copy 对应的是 parent `cudaGraphLaunch`，分析器
仅对显式 `cudaMemcpy*` API 去重计时，避免把一个 graph launch 乘以节点数。

图见 `experiments/cache_update_optimization_20260911/plots/idle_baseline_and_transfer_20260912.png`，
同目录有 PDF/SVG。绘图使用单独的历史 plot venv，未修改 benchmark Python 环境。

## metadata worker 调度：新的可验证假设

独立 CPU 双线程实验：一条线程连续处理 12 层 histogram，另一条每 1 ms 请求唤醒。
Torch 统计约 1103 segment/s；NumPy 约 2374 segment/s，但 observer 的唤醒可能长时间
延迟。每个 segment 后 `sleep(0)` 时，NumPy 仍约 2083 segment/s，observer 的 p95
唤醒延迟中位数约 0.44 ms。单独将 Python switch interval 从 5 改为 1 ms 没解决该现象。
这支持检验“细小 C 操作反复取得 GIL、连续处理队列使主线程迟迟得不到执行机会”这一机制。

这是无限积压的合成队列；真实引擎队列有限，且有 CUDA event 等待，不能把合成实验中
数百 ms 的延迟当作引擎实测。NumPy 某些组 observer 样本数很少，p95 只是该组记录的
分位值，不能看成稳定尾延迟估计。原始数据用 `metadata_scheduling_cpu_20260912_r2.json`；
初版 r1 的吞吐分母漏计 thread.start 返回延迟，保留原始文件但不用其吞吐结论。

隔离 worktree 的 `7ea6501`（主实验 worktree `a16c0c2`）新增 `prefetch_metadata_worker_yield=false`，可在 item
处理完、runtime lock 与 host-buffer lease/condition lock 都释放后 `sleep(0)`。
计数在 outstanding 降为零前记录，避免跨请求 reset 串计数；不改变 metadata 内容、
消费顺序、LUT 顺序或 Python 的全局 switch interval。41 passed、4 subtests passed，
包括成功/异常两条路径上锁和 lease 均已释放的检查。合入后相关组合测试
86 passed、4 subtests passed；端到端效果仍待公平比较。

`idle_gpu2_yield_probe_r1`：system + target wait + worker yield 的独立 Qwen 探针覆盖
49,443,072 个抽样权重值、12,063,744 个 LUT 项，均零错误；数目含 verify bucket warmup。
该短探针 draft 的 195 次 history 提交目标层均已更新到最新 verify，但额外 GEMM 前后
探针会改变时序，这个 100% 不能外推为正式运行的新鲜度。

新增 `2d62d75` 直接计数成功 H2D 提交的 phase、source、layer generation 和 expert
last-seen generation。无探针正式 LFU 对照组的两次基线 draft history 提交分别
3,780 / 4,794 次，其中目标层最新的为 696 / 822 次；合并仅 17.7%。因此当前算法
确实在 draft 消费 history，但多数提交发生时最新 verify history 尚未发布。
同一个层已更新，不代表其中每个保留的衰减专家都来自最新轮；两种新鲜度分别报告。

## 根据退化原因追加的候选

开发 worktree：`/home/linke/nano-vllm-moe-cache-packed-transfer`。以下在当前 r2 批次
之外开发，尚未合入其冻结源文件；所有默认关闭，最终是否采用以 GPU 验证和新 ABBA 为准。

| 选项 | 实现及约束 |
|---|---|
| `prefetch_packed_transfer=true` | 加载时让 CPU gate/up、down 成为同一 flat allocation 的两个 view；staging 同样按专家连续布局，预取一次 H2D。active GEMM buffers 和之后的 D2D/LUT 发布不变。 |
| `predictive_lru_frequency_tiebreak=true` | 仅在预取 LRU recency 相同时按频次选 victim，recency 仍有绝对优先级；pending、round protection 和软兜底不变。demand cache fill 保持原策略。 |
| `predictive_verify_history_window="latest"` | 每个更新到达的层只保留该轮预测，避免旧专家分值长期累加；重复/迟到 generation 不回滚，空/all-hit 观察也替换旧预测，不清 ground-truth access count。它不解决 worker 本身迟到的问题。 |
| `prefetch_metadata_gpu_backend="triton"` | 小 decode histogram 一次 kernel 写 logical count、score、可选 execution count/status 和 token count；支持 ≤32 tokens、≤16 top-k、≤256 experts 的连续 CUDA 输入，其他路径回退 Torch。 |
| `predictive_admission_prune=true` | signal/margin 拒绝某层最高剩余候选后，后续同层更低分候选无需再次选 victim。仍先执行原 transfer-budget stop 检查，并保留 round-loaded rollback 副作用。 |

packed transfer 不保留另一份长期 CPU 权重副本，加载过程中也不先 pin 一整份临时
未打包权重。CPU backend 若把 pool 替换为 NUMA shards，则旧 packed wrapper 被移除；
runtime 还核验 wrapper 与当前 gate/down 的对象身份，不会使用旧的 packed snapshot。
零 staging 时分配单个 private flat buffer，其两部分 view 沿用 ready/consumed event
和 allocator stream tracking。实际 pinned allocator/RSS 与 GPU KV 分配仍须实测记录。

LRU tie-break 当前不支持 transfer-aware shadow profile/stop model，配置校验会拒绝
该组合；该模型尚未实现相同的 tie-break 预测。Qwen 当前 model-free 配置不受此限制。

融合 histogram 沿用每专家 cached status 一致的路由约束。CUDA graph replay 直接读取
当前 logical-count device scalar，padding execution count 与 logical count 分离。
保留 capture 中 `weight * mask` 的 NaN 行为；FP32 reduction 次序可能产生舍入差，
按明确容差与原 scatter 结果比较，不声称 score 逐位相同。因果 reroute confidence
原本已经是单个 Triton kernel，本次保持其定义及计算不变。

admission pruning 的单次提交循环由现有 runtime lock 保护；同层没有后续成功提交前，
victim 阈值和驻留专家的保护状态不变，因此更低分不能越过刚刚拒绝的阈值。
CPU 差分覆盖 160 对场景（draft/verify、signal/margin、LRU/LFU、draft/history source），
逐项比较实际 reservation 顺序、slot generation、pending 和 round protection。
主机耗时降低可能使原 adaptive budget 在后续边界作出不同调整，这不等于跨运行轨迹相同。

目前 packed transfer 相关 CPU 测试 41 passed、8 GPU tests skipped；LRU tie-break 相关
92 passed、8 subtests passed；latest history 相关 79 passed、8 subtests passed；
融合 histogram 及已有接口的 CPU 回归 33 passed、53 GPU tests skipped，另 32 项实际
Triton kernel 的 CPU interpreter 测试通过（只验证代数，不代替 CUDA 编译/graph replay）；
admission pruning 相关 72 passed、8 subtests passed。以上测试集合有交集，不相加。

## 新增 CUDA 实现验证

上述五个方向已合入实验分支，均通过独立配置启用。GPU2 首次相关回归 220 passed、
8 subtests passed、1 failed；失败来自 packed 测试的首次 Triton 指针对齐特化编译
超过人为 GPU sleep。`b8b8779` 让测试预热真实 packed source 对齐与目标 slot，
完整 packed 文件随后 18 passed。未改动生产发布逻辑来规避断言；初次失败日志保留。
融合 histogram 的 CUDA 数值与动态 graph replay 测试在首次运行中全部通过。

独立微基准（CPU64–96、GPU2，模型实验之间串行）：

| 方法 | 原路径 | 候选 | 范围 |
|---|---:|---:|---|
| 48 层 draft histogram graph | 0.395 ms | 0.051 ms | 7.78×；不含模型 |
| 48 层 verify 8/5 logical histogram | 0.591 ms | 0.079 ms | 7.52×；不含模型 |
| 48 层 verify 10/7 logical histogram | 0.594 ms | 0.094 ms | 6.30×；不含模型 |
| 256 个专家 H2D host enqueue | 1.584 ms | 0.800 ms | 两次→一次 copy API；同一源/目标布局 |
| 同一 H2D GPU stream | 90.912 ms | 90.485 ms | 26.57→26.70 GB/s，传输速度基本不变 |

packed 的可见收益主要是减少主机提交，而不是使 PCIe 带宽翻倍。metadata 融合
减少 graph 内 bookkeeping kernel，仍须完整 Qwen 运行判断是否改善 TPOT 和历史及时性。
原始测试日志、失败与修复说明、微基准结果见 `idle_gpu2_new_kernels_validation_r1/`。

Qwen 探针均包含真实 verify bucket warmup：GPU metadata 检查 56,105,984 个
BF16 采样字与 13,741,056 个 LUT 项；packed 检查 47,032,576 个采样字与
11,257,344 个 LUT 项，全部零不一致。两项原始探针及配置归档于
`archives/idle_gpu2_new_kernels_probes_r1.tar.gz`；它们不作为 TPOT 数据。

admission pruning 的独立 CPU 微基准使用 12 层、每层 40 resident slots、88 个低分
miss，所有候选都被拒绝：margin 每边界 16.984→3.143 ms（5.40×），signal
46.173→3.526 ms（13.09×）。没有模拟 H2D，也没有据此估计真实 workload 中该情形
的比例或 TPOT 收益；结果在 `admission_pruning_cpu_20260912.json`。

## 后续隔离开发

在 `nano-vllm-moe-cache-history-backfill` 中完成三个独立选项，尚未加入正在运行的
r3 源文件快照，也尚未验证完整 Qwen 性能：

- `75f3fa3`：`predictive_history_backfill`，已有 draft snapshot 但无可传输预测时，
  在原候选之后补充最近 verify generation 中实际出现的专家。沿用该层最新 draft
  snapshot 的因果 C，并严格保护其已命中专家；不绕过零 C，不污染 ground-truth 频次。
- `7676283`：`predictive_rank_cache_lazy`，只在有数量上限的查询需要时重建 dirty
  排序缓存。候选和过滤语义保持一致，避免每个更新生成尚未使用就被替换的排序结果。
- `96bfd01`：`prefetch_packed_host_slab_experts=7`，7 个 9 MiB 专家共用一个 63 MiB
  pinned storage，实际取整为 64 MiB。解决单专家 9→16 MiB 取整造成的 24 GiB RSS
  增量。原始 packed ABBA 中最后 RSS 为对照约 128.414 GiB、候选约 152.410 GiB。
  理论权重池 pinned 分配由 96 降到 54.875 GiB，整个 Qwen 的实测占用仍待验证。

各自的边界、测试和微基准说明在对应开发分支的 `history_backfill_20260912.md`、
`lazy_rank_20260912.md`、`packed_host_slabs_20260912.md`。后续合入后与公平对照串行验证。

## event 等待的额外归因

旧 cyclic trace 的 host API 与 event record 按
`globalPid/contextId/eventId/eventSyncId` 唯一关联，403 次 EventSynchronize
全部找到对应 record。显式权重 drain 的 45 次等待来自 H2D enqueue event，
累计 0.073 ms；worker 处理 metadata 的 196 次等待来自 offload event，累计
776.993 ms。另有主线程 draft 内 129.593 ms 及其他调用 587.308 ms 尚未归因。
这些是可重叠的 host API 时长，不能称作 GPU 空转时间，也不能推出 H2D 不在 GPU
依赖链上。CUPTI 对 start/end 的定义见
[官方 synchronization record 文档](https://docs.nvidia.com/cupti/13.1.0/api/structCUpti__ActivitySynchronization2.html)。
该版本 Nsight 导出的 syncType 数字标签将不同实际 API 混在一起，因此按关联的
runtime API 名称分类；没有用 `Stream wait sync` 标签直接估算 GPU 阻塞。
补充结果在 `idle_trace_sync_attribution_20260912.json`，原 trace 归档保持不变。

## 运行入口

```bash
cd /home/linke/nano-vllm-moe-cache-update
task_python=/home/linke/miniconda3/envs/nano_moe_refactor/bin/python
task_dir=experiments/cache_update_optimization_20260911

# 精确历史锚点与正确性基线。
"$task_python" "$task_dir/run_comparison.py" --gpu 2 --cpu-list 64-96 \
  --control historical_best --profiles baseline --repeats 2 \
  --output "$PWD/$task_dir/idle_historical_new_run"

# 分别检查安全发布优化与 cyclic + confidence 算法。
"$task_python" "$task_dir/run_comparison.py" --gpu 2 --cpu-list 64-96 \
  --control baseline --profiles qwen_cache_correctness_copy qwen_cache_update --repeats 2 \
  --output "$PWD/$task_dir/idle_baseline_paths_new_run"
```

输出目录必须不存在；不传 `--lease-socket`。完整实验完成后补充候选效果与最终配置，
当前尚不能把任何新选项称为新的最优配置。


## 用户补充的 metadata 优化方向（03:55 进展）

已在隔离开发分支实现 `4e0b2e2` / `e9373db`，当前正式 r3 的源码仍冻结。
候选按需迭代复用静态年龄顺序、draft/verify 候选先于后续统计发布，并可选在锁外
构建独立的候选视图。prepare 期间消费上一份完整视图；短暂锁内原子替换整个
segment 的候选和 generation，epoch/sequence 拒绝跨轮与较旧结果。

CPU 查询微测整体 update+top3 1844→1190 µs，查询 691→43 µs；191 项等价检查及
后续 184 项快照/并发检查通过。只证明 CPU 行为与边界，尚未证明 GPU TPOT 改善。
已增加 actual draft previous/current/older/future call 的成功提交计数、主线程 boundary
锁等待以及 worker 锁等待/占用计时，避免用 canonical 更新进度冒充已发布信息。
细节见 `published_candidates_20260912.md`、`candidate_snapshots_20260912.md`。
下一轮将与 packed slab、lazy rank、fresh-history backfill 分别配对消融。


## r3 完成与新实现 GPU 验证（04:01）

32 次正式运行全部通过源文件、KV cap 25 与启动配置检查；八组均通过同 GPU/CPU、
外部 GPU 任务集合与 5% control drift 规则。原始 676 个文件逐字节校验后归档为
`archives/idle_gpu2_optimization_abba_r3.tar.gz`（39,426,222 bytes）。
budget4 重跑消除了旧无效对照；仍无收益证据，published 从 131.757 增至 157.135 GiB，
accepted 从 737.5 降至 714，故当前不继续无依据地增大至 budget6。

system + yield 的 draft collect 2.223→0.852 ms/call、rank 1.065→0.766 ms/call，
但 TPOT 回退 4.14%；其 draft calls 875.5→928.5。加 early history 后 accepted
745.5→795.5，draft calls 890→955.5，TPOT 仍未改善。单项计时或 acceptance 不能
代替最终 TPOT。target wait 消除了 host entry drain（467→0 ms/8 请求），但其
1.64% TPOT 差值区间跨零；删除主机等待并不等于消除了 GPU 数据依赖。

新增六个开发 commit 已合入实验分支，HEAD `b0df09f`。GPU2 相关回归 200 passed、
17 subtests passed，覆盖 slab 非零 storage offset、异步 H2D/D2D、旧 reader 与 LUT。
三种独立新进程的 host allocator 微测：14 个 Qwen 专家共 126 MiB 逻辑数据，
split 实际 168 MiB，单专家 packed 224 MiB，7 专家 slab 128 MiB；完整 H2D 数据均相等。
原始日志、XML、allocator counters、源码与 GPU provenance 直接保存在
`idle_gpu2_candidate_validation_r1/`。完整 Qwen slab/backfill/snapshot probes 随后串行运行。

GPU0 新出现外部实验；没有终止它。后续继续 GPU2、CPU64–96，并为每个候选重跑
新鲜 ABBA 控制，记录外部任务与 CPU counters；不同批次的绝对值不直接相减。


## Packed slab 的独立对照与 memory snapshot 语义

`idle_gpu2_slab_abba_r1`：packed 24.665→slab 24.531 ms/token，降低 0.54%，
95% prompt CI [-2.18%, +3.20%]，control drift 3.98%，各项协议检查通过。
尚无额外 TPOT 收益证据；init/warmup 后 pinned reserved 为 96.048→54.924 GiB，
相差 41.125 GiB；RSS 约 152.41→111.25 GiB。

`runtime_memory.json` 的 `after_workload` 在整个 benchmark runner 返回后记录，此时
runner 已可能执行 llm.exit，不能把这个阶段的 allocated_bytes 当成存活模型的全部
pinned 大小。其 reserved_bytes 仍含 allocator cache。存活模型的占用对照使用
`after_llm_init` / `after_bucket_warmup`，另辅以资源日志中的 RSS/HWM；不把 allocated、
reserved、RSS 混为同一含义。原始数据保持不变。

metadata 专项机制及后续判定见 [metadata_pipeline_optimization_20260912.md](metadata_pipeline_optimization_20260912.md)。


## r4 完成结果

- streaming：slab control 25.213→24.950 ms/token，但首尾控制漂移 **9.43%**，
  不用于性能收益结论，计划重跑。actual draft source 的 previous_call 分别为
  5861/5588/3861/7145，current/older/future 均为显式 0。
- lazy rank：同为 slab，24.971→24.053 ms/token，降低 **3.68%**，95% prompt
  CI [+0.44%, +6.80%]，control drift **4.78%**，各项比较规则通过。它是待独立
  32 prompt 确认的候选，8 prompt 筛选和接近门限的漂移不足以宣布最终最优。
- fresh history backfill：24.970→24.866 ms/token，降低 0.41%，95% prompt CI
  [-4.63%, +5.46%]，control drift 0.03%。实际新增 backfill 提交为 93 / 120 次，
  暂无 TPOT 改善证据。保留驻留专家 history 的后续选项会另行消融。
- target wait：24.891→24.015 ms/token，降低 3.52%，95% prompt CI
  [-0.09%, +6.65%]，control drift 1.95%。host entry drain 从均值 456.5 ms
  降到 0，publication 1890.9→1881.4 ms/8 请求；GPU ready 依赖仍保留。
  TPOT 区间略跨零，尚不能视为稳定收益。

四组共 16 次运行已完整归档（356 files，19,642,758 bytes）：
`archives/idle_gpu2_candidate_abba_r4.tar.gz` 及逐文件 SHA-256 manifest。
early publication、snapshot build、admission prune 仍按已冻结计划串行运行。

上述三组随后全部完成：early publication +0.98%（区间跨零）；snapshot 明确回退
27.43%；margin admission 剪枝从 28.577→26.611 ms/token，改善 6.88%，95% prompt
CI [+5.15%, +8.43%]，control drift 0.24%。全部 guard 通过，三组分别完整归档。
margin 的 admission 检查均值 125,410.5→21,621.5 次，draft victim 1655.5→337.2 ms；
生成轨迹和 published bytes 也变化，因此不能把完整 TPOT 差值仅归因于 CPU 搜索。
这证明剪枝能改善 margin 父策略，尚未证明应取代原 LRU。

首批后续 suite 于 05:26:55 UTC 完成，随后合入 history retention、独立三数据集入口
与 snapshot incremental order，模型源码 `388fa0d`。相关 GPU/CPU 回归 218 passed、
20 subtests（15.11 s）。后续 `history_ablation_plan_20260912.json` 将依次运行三个
Qwen probes 与五组 ABBA，候选均保留 causal C，新选项默认关闭。

runtime profile 的 candidate cursor/snapshot 指标导出已在 slab ABBA 完整结束后修复，
再启动 r4；未中途修改模型测量源码。驱动器暂停/恢复记录保存在
`idle_gpu2_followup_suite_r1/driver_pause.json`，四次 slab 测量源码保持一致。

## 13:26 UTC 恢复后的有限收尾

用户中断后，最后 backfill r3 仅有首个对照完成，模型及 suite 进程均已退出。原始不完整
批次保留为 `archives/idle_gpu2_history_backfill_abba_r3.tar.gz`（29 files、1,272,584 bytes）。
恢复计划与预先冻结的独立确认候选已提交 `593b623`；不复用中断前的控制。

此前有效 retention r2：24.228→24.367 ms，降低 -0.57%，95% CI [-5.21%, +3.11%]，
对照漂移 1.89%，各项 guard 通过。最新 history layer/expert 消费比例上升，但没有明确 TPOT 收益。
归档 92 files、4,901,341 bytes；保留选项默认关闭。

完整 backfill r4 重跑在 13:26:29 UTC 结束，源文件、配置、KV、外部 GPU 任务集合一致，
但 control drift 7.70%，因此排除，不宣称收益。归档 92 files、4,870,976 bytes。
GPU0 的外部 PID 3585168 在本组持续存在，未终止该任务；GPU2 全程仅运行本方模型。

独立确认在同一时刻开始：32×128、offset24，各候选独立 fresh ABBA，均对
`qwen_cache_update`。候选为 packed_slab_lazy、packed_slab_lazy_target_wait、
packed_slab_snapshots_incremental；不把筛选收益相加，不根据独立样本调参。

13:44 UTC：独立确认首组 lazy 完成，全部 guard 通过。26.2873817→26.3709977 ms，
降低 -0.3181%，95% prompt CI [-2.4300%, +1.6680%]，对照漂移仅 0.0209%。
筛选的速度收益没有在新窗口获得确认；不调参、不改判定门槛。原始控制与 slab 候选
warmup 后 pinned allocated 分别约 72.0486 / 54.9236 GiB，节省 17.125 GiB。
模型仍存活时采样，不能与 teardown 后 allocator 数字混用。后两项按冻结计划继续。

## 14:01 UTC：确认 target-wait 收益，并按用户要求缩短剩余实验

第二组 32×128、offset24 完整 ABBA：安全控制 26.6848975→lazy+target-wait
25.7937378 ms，降低 **3.3396%**，95% CI **[1.1725%, 5.3968%]**，control drift
0.7727%，全部 guard 通过。两遍平均 entry drain 1897.94→0 ms/32 请求，
publication 8029.57→7455.20 ms；target waits 0→27582，draft calls3450→3493，
verify1198→1146.5，published523.402→520.704 GiB。累计 host 时间不相加为关键路径。

用户要求更快完成、减少请求数。第三组刚进入模型加载且没有生成任何测量请求，
于 14:01:46 UTC 只停止本方 PID3705161；GPU2 释放后启动独立 8×128、offset24 ABBA。
前两组 32 请求完整结果保留于 `idle_gpu2_confirmation_abba_r1/completed_comparisons.json`，
未完成的第三组及停止原因保留，归档379 files、38,025,121 bytes。suite 的原始非零
退出状态也保留，状态中另注明这是用户要求缩短的主动停止，而非已完成组的失败。

在看到短增量快照结果前，固定将已完成组的前8条（24..31）作补充同窗口汇总：
lazy25.685→25.114 ms，+2.22%，CI[+0.30%,+4.43%]，drift0.26%；
lazy+target-wait26.148→24.898 ms，+4.78%，CI[+2.04%,+7.12%]，drift2.77%。
这不是第二份独立确认，不能替代完整32条结果。尤其 lazy 在8条中正向、完整32条
却无明确收益，说明短窗口的外推限制。原始数据和完整区间均不删除。

## 14:12 UTC：短确认完成，选择默认设计

增量快照8×128、offset24：27.113356→25.086386 ms，降低7.4759%，95% CI
[3.6679%,10.3587%]，control drift2.4552%，全部guard通过。归档92 files、4,944,138 bytes。
按提前记录的同窗口相对收益比较，target-wait减增量为-2.6955个百分点，95%区间
[-6.8286,+1.9588]个百分点，未显示target-wait的明确优势。该分析仅为辅助设计选择，
不是直接head-to-head或新的独立确认。按用户偏好默认选择完整增量快照profile。
实际两遍增量draft来源 previous/current/older/future=8751/0/21/0；无future提交。
最后仅为原安全控制和默认方案各采1×64的Nsight诊断，不再增加性能实验。

14:18 UTC：最后两条1×64 trace及SQLite导出完成，全部配置/源码/资源检查通过。
metadata D2H busy2.616→2.754 ms，API返回至DMA启动均值5.490→5.310 ms；H2D
重叠54.92%→56.60%。诊断没有用作TPOT比较，未把host等待相加为关键路径。
GPU实验全部结束后才修改benchmark脚本默认profile；模型源码仍为c0b1da3的实现。
