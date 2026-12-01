# Metadata worker 与已发布候选：机制、效果和边界

模型源码已冻结到 `c0b1da3`；基础 Config 默认值保留，benchmark 默认选择完整增量快照 profile。
最终选择、不同样本量和完整区间见 [结果报告](cache_update_results_20260912.md)。
完整实验历史见 [基线恢复与消融记录](idle_recovery_20260912.md)，
独立确认计划见 [预先冻结的计划](../../experiments/cache_update_optimization_20260911/independent_confirmation_plan_20260912.json)。
该计划先于任何独立样本结果提交，确认窗口为 MMLU-Pro 24–55，筛选窗口为 16–23。

## 根因：上一份 metadata 也可能被间接阻塞

普通 cyclic 路径已能在当前 round 尚无 draft snapshot 时消费 verify history。
但“没有显式等待本次 metadata 完成”不等于主线程不会受 worker 影响：

1. 候选更新、排序、GT/控制器统计与预取提交使用共同的 runtime 锁；worker 的长临界区会延迟边界提交。
2. 原更新路径重建排序缓存，部分 draft 路径又收集、过滤、排序，重复处理同一观测。
3. 全量复制快照虽然缩短主线程取锁等待，却显著增加 Python 对象构建和 GIL 竞争，也拖延 host buffer 归还。
4. draft snapshot 的来源优先级会抑制 history，包括 all-hit draft。即使 history 已就绪，资格、C、预算和源选择也可能让它没有实际提交。
5. metadata D2H 需要等 GPU 生产者和 stream 前置工作。旧 trace 中 D2H busy 仅约 2.2–3.3 ms，而 API 返回至 DMA 启动均值约 5.6–6.0 ms/次；后者主要描述排队/依赖，不能视为 PCIe 小包本体耗时。

因此不能把“不见 prefetch”单独归因为 metadata 传输，也不能把多次排队等待相加成关键路径。
稳态目标是消费最新已完成候选；轮首另行检查上一轮 verify history 的发布与实际资格。

## 对建议的实现对应

| 建议 | 已实现 | 保留的限制 |
|---|---|---|
| 始终保留可消费候选 | `predictive_candidate_snapshots`：构建新版时保留完整旧视图，检查版本后原子替换 | 可读旧视图；不保证每次恰好是 i−1，也不能绕过共享锁或 GIL 的全部影响 |
| 只处理变化专家 | `predictive_snapshot_reuse_unchanged` 复用独立候选对象，`predictive_snapshot_incremental_order` 只计算和排序变化项 | 每个变更 segment 仍扫描小型字典、合并旧顺序；不是全过程 O(变化数) |
| 维护候选资格 | resident 映射增量维护，pending 按层建立一次快照；保留历史观测是独立选项 | 尚未维护一份跨调用的、随每次 cache 事件变化的全局可用候选队列 |
| 按实际预算取少量候选 | `predictive_candidate_streaming` 合并已有有序流，预算耗尽即停 | admission 拒绝后继续取，不能固定 top-k 后过早耗尽候选；本轮资格冻结，reservation 前实时复查 |
| 必需信息先发布 | `predictive_metadata_early_publish` 让 draft/verify 候选先于其余统计发布 | host lease、outstanding 和控制器完成边界仍等全部工作完成 |
| 去掉更新后重复排序 | `predictive_rank_cache_lazy` 更新只标 dirty；无界 draft 已有排序时不再提前排一次 | 这是简单路径；有界查询仍按需重建缓存 |
| 时间推进不重排 | 静态键复用；TTL 与正分条件在消费时检查 | 历史累计的删除语义需要单独定义，见下文 |

```mermaid
flowchart TD
    M[metadata D2H 完成] --> C[collect 为独立 CPU 数据]
    C --> U[锁内更新 canonical 观测并捕获版本]
    U --> B[锁外复用未变候选并合并增量顺序]
    B --> V[锁内检查 epoch / sequence 并替换完整视图]
    V --> S[已发布候选]
    S --> Q[draft / verify 边界查询]
    Q --> K[冻结资格并按预算取候选]
    K --> R[实时复查资格并 reservation]
    R --> H[H2D 到 staging / private storage]
    H --> W[消费边界建立 ready 依赖]
    W --> D[compute stream 上 D2D 再发布 LUT]
    D --> G[后续 graph reader]
    V --> A[完成 GT / controller / diagnostic 统计]
    A --> L[释放 host lease 并减少 outstanding]
    S -. 新版构建时继续读旧版 .-> Q
```

## 顺序、版本与正确性

正常查询 t 不早于 observation step t_e 时，优先级可写为：

`p_e(t) = C_e * (source_weight * score_sum + count_weight * count) + age_penalty * t_e - age_penalty * t`

最后一项对所有专家相同。静态 rank 保留精确 tie-break，未变对象沿用原顺序，变化项排序后 merge。
若运行中改变 scoring 配置，必须整体失效 rank；当前配置在模型运行期间固定。
未来 observation 的诊断查询回退到 clamped-age 排序，正常路径不读取未来观测。

快照按 source/segment 发布，data、order、rank 和 readiness 同一临界区更新。
新 round 清除 draft 视图并推进 epoch；旧 round 的 prepared 结果无法装回。
sequence 拒绝更旧的安装；空/all-hit 观测也推进 readiness，避免错误复用旧 draft。
已发布对象不被 canonical 后续观测原地修改；当前假设只有一个 metadata writer。
如果将来增加 worker 并发，必须先改为拥有完整捕获值或提供新的写入隔离，不能直接扩线程数。

一次查询先冻结 resident/pending 资格，防止本次驱逐把原本 resident 的专家插入同一批候选；
reservation 前再检查实时状态。confidence C 仍来自当前 token 严格更早的层，保留 causal 约束。
previous/current/older/future 来源计数记录实际成功提交；普通路径和快照路径都可能出现少量
current/older，不能把早先某组全部 previous 的结果推广为严格 i−1 时序。
已完成探针/筛选及独立确认的首对运行均未观察到 future 提交。首对中基线为
previous/current/older/future = 21366/12/0/0，lazy 候选为 26248/3/35/0；
这些只描述实际时序，不作为尚未完成 ABBA 的性能收益证据。

H2D 只写独立 staging/private storage，compute stream 建立 ready 依赖后执行 D2D，
再发布 LUT，再允许后续 reader。旧 reader 先于覆盖；storage lease 持续到 consumed event。
取消不会提前复用仍有 H2D 的存储，generation 拒绝旧 ticket。target-stream wait 保留同一顺序。
快照、资格和排序优化没有放宽这些边界。

启动校验拒绝尚未证明的组合：streaming/snapshots + history backfill、snapshots + admission prune、
snapshots + transfer-aware shadow。后两者的候选顺序与 canonical 分值可能来自不同代，
不能沿用旧的单调剪枝证明或 shadow 模型。不是所有开关都可以任意叠加。

## History 生命周期是策略选择

旧 eager 查询会删除访问到的过期项；streaming 查询只过滤可见性，保留累计。
跨 TTL 后再观测的反例中，两侧分数分别为 1.0 和 1.688646。
因此单次排序等价不代表长期 history 策略等价，streaming/snapshot 实验包括这项差异。

`predictive_history_expire_on_observe` 提供独立的显式清理策略：在 verify/prefill 的已观测层
累加前删除 age > TTL 的项，含空/all-hit 观测；age == TTL 保留，未观测层不动。
晚到/重复 verify 先过滤 generation，清理不修改 cache ticket 或 LUT。
该选项的正式比较为 23.806→24.577 ms/token，降低 -3.24%，95% prompt CI
[-6.31%, -0.49%]，全部 guard 通过，保持关闭。
verify build 1433→568 ms/8 请求、draft buffer reuse wait 220→52 ms，但发布量
119.773→127.090 GiB、draft calls 832.5→859，最终 TPOT 回退；CPU route fraction
还从 17.92% 降至 16.95%。单看任一 CPU 计时、route 比例或传输量都不足以预测 TPOT。

`predictive_history_retain_residents` 保留 verify/prefill 中 resident/pending 专家的观测，
让它们被驱逐或取消 pending 后立即具备历史信息；消费时仍过滤资格。
有效 retention r2 为 24.228→24.367 ms，降低 -0.57%，95% CI [-5.21%, +3.11%]，无明确收益。
实际 draft history 提交中最新 layer 比例约 5.32%→22.78%、最新 expert 3.53%→8.85%；
新鲜度改善并未转化为 TPOT 改善。它改变分值累计和候选政策，默认关闭。

`predictive_history_backfill` 只为无正分可用 draft 候选的层补最新 verify history，
primary 优先，history C 乘最新 draft C，并严格保护 draft routed experts。
原 slab backfill 筛选降低 +0.41%，区间跨零。retained-history 的 r2 因 6.04% 对照漂移排除，
r3 被用户中断后仅完成首个对照；r4 完整重跑仍出现 7.70% 对照漂移，因此也被排除。
全部原始记录保留；本轮不继续重复筛选，backfill 保持关闭，其有效增益仍未确认。

## 性能证据：减少 metadata 工作不等于降低 TPOT

以下为各自新鲜 ABBA，Qwen ratio 0.3125、GPU2/CPU64–96/KT16、KV25，8×128、offset16。
区间为 95% paired-prompt bootstrap；正数表示 TPOT 降低，各行对照不同，不能累计收益。

| 改动及对照 | TPOT ms/token | 降低 | 95% CI | 判定 |
|---|---:|---:|---:|---|
| slab → lazy rank | 24.971→24.053 | +3.68% | [+0.44%, +6.80%] | 后续32请求未确认速度收益 |
| slab → streaming，有效重复 | 24.445→24.968 | -2.14% | [-5.59%, +0.97%] | 未证明收益 |
| streaming → early publication | 24.919→24.676 | +0.98% | [-2.50%, +3.91%] | 未证明收益 |
| early publication → 全量 snapshots | 24.461→31.170 | -27.43% | [-30.84%, -24.11%] | 全量复制明显回退 |
| 全量 snapshots → 复用未变对象 | 30.229→25.118 | +16.91% | [+12.22%, +21.65%] | 修复昂贵父配置 |
| 复用对象 → 增量顺序 | 26.190→24.683 | +5.75% | [+4.08%, +8.00%] | 后续8请求对原基线确认见下 |

全量 snapshots 降低了 draft boundary 取锁等待（136→58 ms/8 请求），但每轮 verify
复制约 4893 个候选，build 约 20.21 ms/verify。复用后约 197 个、6.97 ms/verify。
再增量排序将 verify build 2070→1407 ms/8 请求、draft host buffer 等待 496→179 ms。
锁外工作仍受 Python/GIL 和 host lease 周期影响，不能只据取锁时间宣称 worker 不再是瓶颈。

CPU 微测中，12 层、每层 128 专家、变化 8/32/64 时，完整 publisher 中位数
2417→585、2438→1071、2455→1706 µs。128 候选取四项的 sort/heap/已有 NumPy array/
临时转换后 NumPy 分别约 15.2/12.9/7.2/27.3 µs：数组已存在才有优势。
当前采用已有顺序的按需 merge，没有因微测而强行引入全局 Python 堆。

这些 CPU 时间跨 worker/handle 可能重叠。`history_publish_ms` 含前移的工作和取锁等待，
不能只比较后续 `runtime_lock_hold_ms`；candidate cursor 的实际迭代时间另有计数，
不能只读创建 iterator 的时间。published bytes 是预取发布量，不是唯一有效流量。

最终集成回归为 **225 passed、20 subtests**（源码 `c0b1da3`）。新增 reuse / incremental /
lazy+history+backfill 的 Qwen probes 累计 140,324,608 个采样权重字与 33,965,568 个 LUT 项；
expiry / lazy+target-wait probes 累计 91,990,016 与 22,159,872，全部零不一致。
探针每配置 2×32、含实际 verify bucket warmup；这些是诊断覆盖，不是全状态形式化证明，
其延迟不进入正式 TPOT 比较。

## 独立样本中的首项确认

32×128、offset24 的 lazy 完整 ABBA 通过全部 guard：安全基线 26.287→lazy 26.371 ms，
降低 -0.32%，95% CI [-2.43%, +1.67%]，control drift 仅 0.02%。没有确认筛选的速度收益。
Draft rank 1.394→1.083 ms/call，boundary lock wait 527→206 ms/32 请求；
verify metadata observe 4853→2696 ms/32 请求。与此同时 draft calls 3323.5→3515.5、
verify calls 1216→1145、accepted tokens 2848→2919、published 510.842→521.477 GiB。
CPU expert 次数 270437→263822、CPU route fraction 20.98%→20.31%，仍未降低 TPOT。
这些量描述调度/生成轨迹的共同变化，不证明单项因果；accepted 与 verify 数在固定输出
工作量下相互关联，不能算作两份独立的质量改善证据。累计 CPU 时间也不能相加为节省的墙钟时间。

两遍合计实际 draft 来源：控制 previous/current/older/future = 41933/21/0/0，
lazy = 54551/3/56/0。模型 warmup 后 pinned 内存约 72.049→54.924 GiB，节省 17.125 GiB。
target-wait 组合的 32 请求确认随后完成：26.685→25.794 ms，降低 3.34%，
95% CI [1.17%, 5.40%]，drift0.77%，各项 guard 通过。entry drain 1898→0 ms/32 请求，
publication8030→7455 ms；这些累计时间仍不能作为可相加的关键路径收益。
用户要求尽快完成后，完整增量快照改为独立 8×128、offset24，前两组32请求原始结果保留。

原历史基线的后续直接复测未验证增量方案的额外TPOT收益，见
[9月13日原基线复核](historical_baseline_recheck_20260913.md)。以下7.48%仅相对offset24的cyclic阶段控制。
增量快照的短确认最终为27.113→25.086 ms，降低7.48%，95% CI[3.67%,10.36%]，
drift2.46%，全部 guard通过。边界锁等待115→50 ms/8请求，但draft host-buffer reuse
wait38→338 ms，verify snapshot build1601 ms/8请求；worker影响仍未完全消除。
实际draft提交两遍合计 previous/current/older/future = 8751/0/21/0。
完整发布设计按用户偏好成为默认benchmark配置，选择过程及小样本限制见结果报告。

## 进一步优化的判据

确认已完成，默认选择完整增量快照；32请求target-wait作为有较大样本收益证据的可选配置。
下一步应由实际profile和trace定位，优先处理新增的host-buffer复用等待：

- worker 的 collect / canonical 更新仍占主要 CPU 时间时，考虑固定布局的拥有型数组、批量更新，避免每次 Python 对象转换；原 NumPy/GPU histogram 微测加速未带来 TPOT 收益，不能直接重推。
- runtime 锁或 GIL 仍阻塞边界时，测量发布延迟分位数及实际消费版本，再考虑 native publisher；多 worker 需要先重新证明捕获值的所有权。
- 已就绪但未消费的 history 很多时，先区分 resident、pending、C、预算及 source precedence；保留观测和受保护 backfill 已可独立消融，不以“更多/更新”作为目标。
- metadata D2H 排队仍长时，沿生产者 event 和 stream 依赖继续定位；增加 stream/优先级不保证绕过前置计算。不得提前释放 host buffer 或删除必要 fence。
- eviction/admission 继续优化时，用实际避免的 CPU expert 工作与额外传输/决策成本评价；LFU、margin、signal 的已有回退不支持直接增加更复杂评分。

## 最后一次传输诊断

原安全控制/默认增量方案各1×64的Nsight诊断中，metadata D2H busy为2.616/2.754 ms，
API返回至DMA启动均值5.490/5.310 ms，p95为24.984/24.733 ms。H2D与其他kernel
重叠54.92%/56.60%；worker等待metadata event的host累计877.947/740.306 ms。
物理DMA、队列依赖与CPU消费必须分开；这些量跨线程、跨handle重叠，不能相加为
关键路径。这次没有证实metadata物理传输显著加速，默认设计主要改变发布与消费组织，
并减少重复构建。详细表、图和原始归档见结果报告。
