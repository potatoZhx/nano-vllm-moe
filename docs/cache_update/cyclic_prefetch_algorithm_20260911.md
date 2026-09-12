# 两阶段循环预取与因果 reroute 置信度

后续默认设计、独立窗口确认和metadata发布改进见 [2026-09-12结果报告](cache_update_results_20260912.md)。本文保留原算法及当时的实验记录。

本文描述 `research/cache-update-20260911` 的 Qwen cache-update 算法。正确性基线为
`e2526df`；原最优配置快照为 `31e8c0c`。`qwen_cache_update` 实验配置继承 Qwen auto
的模型、cache ratio、dynamic-K、CPU backend、mapped output 与 pinned readback 参数，
打开 `predictive_next_segment` 和 `predictive_reroute_confidence`。
原 `qwen_best_20260911` 仍用于独立对照。

本轮完成了权重/LUT 更新协议修复、循环预取、history 回退和必需的 reroute 置信度，
并提供独立的 admission、预算、metadata backend 与传输等待开关。最终 GPU0 同期
ABBA 为正确性基线 **28.67**、所选算法 **28.62 ms/token**；改善区间包含零，
**未证明稳定 TPOT 收益**。完整结果与无效组说明见第 11 节和
[消融记录](gpu0_ablation_20260911.md)。权重/LUT 诊断与性能测量分开执行。

## 1. 权重和映射的一致性

更新协议详见 [正确性修复](../optimize_ops/cache_update_correctness_fix_20260911.md)。
算法只在 CPU 上选择候选和 victim；尚未发布的 H2D 写入独立 staging，不覆盖旧 active
权重。compute stream 在 segment 边界执行已经完成 H2D 的 staging→active D2D，然后
发布 expert↔slot LUT 和 cached mask，再执行后续 graph。此前 graph 的 route plan 和
两次 grouped GEMM 排在 D2D 前；新 graph 的 plan 排在 LUT 发布后。

基础配置没有 ready 的 ticket 不发布，不等待时继续使用旧 cache 是正确的。可选的
target wait 将等待放到 compute stream，详见第 7 节。staging 直到 D2D
consumed event 完成才能复用；取消 H2D 也不提前复用目标存储。generation 防止过期 ticket
提交，stream 顺序保护 GPU reader；二者作用不同，不能互相替代。

## 2. Draft 和 verify 采用相同的 segment 环

Qwen 有 48 层，segment size=12：S0=[0,12)、S1=[12,24)、S2=[24,36)、S3=[36,48)。
两阶段在每个 segment 的 compute 边界先发布 ready ticket，再为下一个 segment 提交 H2D：

| 当前计算段 | 预取目标 |
|---|---|
| S0 | S1 |
| S1 | S2 |
| S2 | S3 |
| S3 | S0 |

预取写 staging，可与当前段的计算重叠；没有依赖“目标层已经计算过”来保证权重安全。
S3→S0 的传输可以跨 draft token 或 draft/verify 边界存活，发布仍服从上述协议。
分段 graph 的主线程控制提交，metadata worker 只发布预测快照；不再由 worker 的完成时刻
决定是否执行下一段预取。原每轮固定 S3 的 phase-1 cold start 在此模式关闭，由相同的
循环规则和 history 回退承担冷启动。这里的“两阶段”指 draft 与 verify。

## 3. 预取信号的选择和生命周期

每个目标层独立选择：

1. 本轮该层的 draft metadata 已到达：使用最新 draft token 的该层快照。
2. 否则，已有 verify history：使用 verify history。
3. 否则，使用 prefill history。

信号就绪与候选队列非空分别记录。如果 draft 信号全是 cache hit，代表“不需要换入”，
不会因 miss 队列为空回退到 history。新一轮清空 draft 快照和就绪状态，history 跨轮保留。
同一轮晚到的旧 token 信号只补充尚未有更新版本的层；不能覆盖更新 token 的快照。
跨轮旧 draft metadata 被拒绝。verify 阶段继续消费本轮 draft 快照，直到下一轮重置。

Draft 快照逐层替换，不跨 token 累积旧候选。verify/prefill index 延续已有历史衰减：
`score <- decay * score + new_score`、`count <- round(decay * count) + new_count`。
同一 verify step 的同一层只发布一次；旧 verify step 不能覆盖较新 history。候选受现有
TTL、cache/pending/inflight 过滤。就绪依据是已收到 metadata，不承诺该 history 为上一轮
完整信号；worker 落后时仍可能使用更旧的有效 history。

## 4. 必须保留的因果置信度

对 draft token t、MoE 层 l，记原始 top-k 路由为归一化稀疏分布 P，实际执行的 reroute
为归一化稀疏分布 Q。Q 来自实际 execution plan 的 effective expert IDs 和 execution
weights；重复 expert ID 的质量合并，不能只比较 top-k 位置。

$$D_{t,l}=\tfrac12\sum_e|P_{t,l}(e)-Q_{t,l}(e)|,\qquad 0\le D_{t,l}\le1.$$

若输入或执行总质量为零，按 D=1 处理。偏差同时反映 expert 替换和权重重新分配。
当前层的信号置信度只使用**同一 token 在本层之前**的 MoE 层：

$$C_{t,l}=\begin{cases}1,&l=0,\\
1-\frac{1}{l}\sum_{j<l}D_{t,j},&l>0.
\end{cases}$$

实现以 prefix sum/count 支持前序 MoE 层计数。本层先读取 prefix 得到 C，再把本层 D
加入 prefix。本层 reroute 不影响自己的 C，后续层和 verify 的真实路由不参与计算。
每个 draft token 的 recorder.arm 清零 prefix；CUDA Graph replay 不跨 token 累积。
容量中的 padding 行独立计算，不影响有效 token；回传后按 logical token count 聚合。
多 token 时使用该层有效 token 的平均 C 对聚合信号折扣，属于层级近似，未逐 expert
计算 token-confidence 加权分数。当前评测为单请求串行 decode。

C 是路由保真度启发式，不是经过校准的接受概率，也不等价于深层 hidden-state 误差。
该定义选择平均偏差，避免连乘在深层很快衰减到零。无论 TPOT 是否改善，最终实验算法
都保留这一信号和开关，不能以纯 route score 版本代替最终算法。

同层 draft 候选共享 C，因此在 age 相同且 C>0 时，它不会重排该层内部专家；其主要
作用是跨层预算竞争，以及与 age penalty、非正准入阈值共同决定是否值得提交。
在同来源、同 age 的 resident/incoming 比较中，共同的正比例折扣也可能不改变胜负。
这解释了为什么“置信度实际小于 1”本身不足以证明 admission 更准或 TPOT 更低。

计算用一个 Triton kernel/层，GPU 上记录 `[layer, token, (D,C)]`，附带在现有 metadata
stream 的 D2H 中，完成事件覆盖全部字段。没有增加同步 `.item()` GPU 读回；每段增加
一次很小的异步复制。CPU 返回独立标量，不引用可复用 pinned host buffer。

## 5. 优先级、预算和发布

候选 e 的优先级为：

$$A_e=C_l(w_s\,score_e+w_n\,count_e)-\lambda_{age}\,age_e.$$

History 的 C=1；draft 使用第 4 节的 C。激活次数项一起折扣，避免它绕过置信度。
Qwen 当前参数为 `w_prefill=1.0`、`w_verify=1.2`、`w_draft=1.5`、`w_n=0.1`、
`lambda_age=0.02`、history decay=0.9、TTL=64 step。C clamp 到 [0,1]；age 使用
非负 step 差。来源先逐层选定，因此来源权重不代表把三个来源同时相加。
非正优先级不准入。按 A 降序、layer/expert ID 确定性打破平局。verify 的 rank limit
在按层 source 选择后应用，避免被无效来源提前占据截断位置。每个来源 index 最多
扫描一次，非选中层先过滤；候选顺序与完整扫描一致。相关 CPU 微基准见
[候选排序优化](candidate_ranking_20260911.md)，不将其倍率解释为 TPOT 倍率。

继承原配置的每边界 expert 数限制、全局 inflight 上限、估计传输时间预算和 staging
容量限制。估计传输时间为两块权重总 bytes / 配置带宽，不把它误称为实测可隐藏时间。
Draft 保留根据 CPU submission 开销调整每边界数目上限的机制；verify 使用固定上限。
传输失败、无 victim 或 staging 不足不发布 LUT，候选可以在后续边界再次评估。
Qwen 当前为 1 条 transfer stream、每层 2 个 staging slots、全局最多 16 个 inflight；
draft 每边界最多 16、估计预算 3 ms、带宽估计 12 GB/s，verify 每边界最多 4。
这些是 resolved config 的值，具体提交量还受候选、保护和剩余 inflight 限制。

当前基础 eviction 为原策略的 LRU/LFU：排除 pending slot，优先空位，再选择未受本轮
保护的最旧/最低频专家；所有可选项都受保护时使用原 fallback。本轮换入专家受软保护，
verify 到达该层后释放，新一轮也清空保护。cache access 统计仍只来自 prefill/verify
真实路由，draft 不污染 ground-truth 频率。收益 admission 与传输等待的候选优化将分别
记录消融结果，再决定是否纳入最终配置。

## 6. 验证和实验状态

已通过相关回归 **227 项、3 subtests**；排除的 3 个旧 integration setup 错误也存在于
原基线。覆盖旧权重读者、延迟发布、staging lease、取消和 supersede，以及严格前序层
置信度、重复 ID、零质量、graph token 重置、partial metadata/host reuse、按层 history
回退、S3→S0、迟到信号和 rank-limit 下的完整折扣。
后续加入 target wait 后的 GPU0 专项回归为 180 passed、3 subtests passed、
3 deselected，另有 8 个双向 LUT 故障注入用例。两次测试集合不同，不将通过数量相加。

真实 Qwen 插桩检查与 TPOT 对照分开。插桩在每次 grouped GEMM 前后校验 LUT 指向 expert
的权重抽样；其耗时不作为性能指标。正式 TPOT 协议：cache ratio 0.3125，MMLU-Pro
validation offset16，8×128，seed20260719，temperature0.8，真实 verify buckets2..10
warmup，重置 sampling seed。当前正式比较使用 GPU0 与 CPU0–32/KT16 线程，
具体同期对照协议见第 10 节。此前 GPU2 与 CPU64–96 的插桩诊断不用于 TPOT 结论。

## 7. Eviction、admission 与跨 token 重叠的消融方案

`predictive_admission_policy="signal"` 时，index 同时保留 resident 和 nonresident 专家的
信号，但候选查询仍过滤 cache hit/pending。保留 resident 分数是必要条件，否则“没有
保存该专家的分数”会被错误当成“该专家不值得保留”。目标层的预测来源与第 3 节一致。

对每个非 pending、未受本轮保护的 resident，计算第 5 节同一优先级 A；缺失或负分按 0。
victim 按 `(A, LRU/LFU value, slot ID)` 升序选择。只有 incoming A 严格大于 victim A
且大于零才允许换入；相等不支付传输成本。空位优先，所有 slot 都受保护时拒绝当前换入，
不采用原软保护 fallback。传输失败或未能 reservation 时回滚 incoming 的本轮保护。
该规则最大化单次替换的预测分数增量，未声称预测分数是毫秒收益，也不保证提升 TPOT。

评分实现只对本层 resident 和 incoming 查表，不逐 victim 扫描整个 segment。
这保持 victim/admission 结果不变；600 个随机状态与原完整评分一致，局部 CPU 方法
由 231.61 降到 36.15 μs/call，详见 [等价评分优化](signal_victim_lookup_20260911.md)。

`predictive_draft_drain=false` 时，draft token 入口不再 synchronize 全部 inflight H2D，
只发布已经 ready 的更新。未完成 ticket 保持 staging lease，跨 token/round 仍受 pending
slot、generation 和 ready 检查保护；旧 active 权重继续可用。segment 边界仍尝试发布。
这消除了必须在新 token 前结束上一 token 传输的主机等待，代价是更新可能更晚生效。

`predictive_target_wait=true` 进一步允许在当前目标 segment 边界，为尚未 ready 的
deferred ticket 排入 compute stream 的 `wait_event(H2D) → D2D → LUT → graph`。
CPU 不同步等待，但 GPU 仍可能等待剩余传输时间；仅当前段可以这样提前排队，其他层
仍只发布 ready。已排队 ticket 保留 inflight 预算至实际观察 ready，staging 保留至
D2D consumed，不重复 commit。此模式与 `batch_deferred_publish` 互斥，避免从 CPU
列表物化 batch LUT 索引时引入隐式主机等待。完整依赖和 supersede 边界见
[目标段发布](target_stream_wait_20260911.md)。默认关闭，独立比较 control 为 overlap。

`draft_prefetch_max_per_boundary=1` 是独立的带宽预算消融：限制原最高 16、另受 3ms
估计传输预算约束的 draft 提交数，评估增加 draft 内预取后的带宽/收益平衡。

| 配置 | 置信度与循环 | Admission | draft 入口 drain | draft 数目上限 |
|---|---|---|---|---|
| qwen_best_20260911 | 旧算法 | 原 LRU/LFU | 有 | 16 |
| qwen_cache_update | 有 | 原 LRU/LFU | 有 | 16 |
| qwen_cache_update_signal | 有 | 预测收益、严格保护 | 有 | 16 |
| qwen_cache_update_overlap | 有 | 原 LRU/LFU | 仅 ready | 16 |
| qwen_cache_update_signal_overlap | 有 | 预测收益、严格保护 | 仅 ready | 16 |
| qwen_cache_update_budget1 | 有 | 原 LRU/LFU | 有 | 1 |
| qwen_cache_update_signal_overlap_numpy | 有 | 预测收益、严格保护 | 仅 ready | 16 |
| qwen_cache_update_numpy | 有 | 原 LRU/LFU | 有 | 16 |
| qwen_cache_update_target_wait | 有 | 原 LRU/LFU | 仅 ready，目标段排队 wait | 16 |

`qwen_cache_update_numpy` 只切换 metadata CPU backend 为已有的 NumPy 实现，隔离
大量小张量 CPU 操作的影响；`signal_overlap_numpy` 是组合配置。两者不改变 metadata 内容。

这些配置均保留 reroute 置信度。可选方案暂不晋升为默认最优配置；需要空闲 GPU 上的
独立消融和组合复测，防止把减少传输字节直接解释为端到端延迟改善。

无需修改实现即可组合以下配置项；同名 CLI 使用连字符，如
`--predictive-reroute-confidence false`。关闭置信度只用于消融，最终算法保留开启。

| 配置项 | 可选值 | 作用 |
|---|---|---|
| `predictive_next_segment` | false / true | 原策略 / draft、verify 共用下一段环 |
| `predictive_reroute_confidence` | false / true | route score / 严格前序层 reroute 折扣 |
| `predictive_admission_policy` | lru / signal | 原 eviction / 同来源预测收益与严格保护 |
| `predictive_draft_drain` | true / false | token 入口等待 / 只发布 ready |
| `predictive_target_wait` | false / true | 只发布 ready / 当前目标段排入 stream wait |
| `prefetch_metadata_cpu_backend` | torch / numpy | 相同 metadata 的 CPU 聚合实现 |
| `draft_prefetch_max_per_boundary` | 非负整数 | draft 边界的提交数量上限 |

`signal` 和关闭 draft drain 都要求开启循环模式；循环和置信度要求 predictive runtime。
配置解析会拒绝不受支持的组合。History 回退是循环策略的一部分，目前没有单独的禁用
开关；做无 history 消融需要新增策略项，不能把“没有 miss 候选”伪装成信号未就绪。

## 8. 真实模型诊断结果

此前两组诊断都是 Qwen、ratio0.3125、MMLU-Pro offset16、2×32 输出、verify buckets2..10
warmup。它们有权重插桩和外部 GPU 负载，KV blocks=3，不属于正式 TPOT 比较：

| 诊断 | 检查 BF16 words（含 warmup） | 权重/LUT 不一致 | 2 条请求发布 bytes | draft 提交数 | 入口 drain 的 synchronize ticket 数 |
|---|---:|---:|---:|---:|---:|
| cyclic_probe_r1 | 52,568,320 | 0 | 9,484,369,920 | 660 | 127 |
| signal_overlap_probe_r1 | 49,362,176 | 0 | 6,247,415,808 | 316 | 0 |

表中 drain 指调用 ticket event.synchronize 的数量，不是 drain 函数调用次数；ticket
可能已经完成，因此该数量也不等于实际阻塞次数。

基础循环算法观察到 2,640 个 draft 层信号，平均置信度约 0.75035；组合方案观察到 2,352
个层信号，平均置信度约 0.66732。基础算法两条请求实际提交 363 个 verify-history 来源
的预取，profile 也记录了 draft-live 来源的候选。说明置信度和 history 回退已经进入实际
运行路径；这些统计不是质量或吞吐提升证明。组合方案只有 1 次 signal admission 拒绝，
因此不能把全部流量变化归因于拒绝准入；victim 选择、未强制等待、inflight 饱和以及
不同的 draft/accept 路径均可能影响结果。

原始结果和每次运行的源码 diff、新增源码快照、完整参数、resolved config 位于：
`experiments/cache_update_optimization_20260911/{cyclic_probe_r1,signal_overlap_probe_r1}`。
后续 GPU0 正式 TPOT 结果单独记录，不引用诊断耗时作为性能结论。

最终按来源过滤排序并使用 NumPy collect 的 `partition_numpy_probe_r1` 在初始化 KV cache
时失败：available_bytes=31,000,412，raw_blocks=1，小于 runtime_reserve_blocks=2；当时
外部 GPU2 进程占用约 618 MiB。这不是成功的真实模型验证。该排序改动通过等价性测试，
NumPy 的置信度字段通过 partial offload/host reuse 测试，仍需空闲 GPU 复测整条组合路径。
三组运行的文件校验值保存在 `algorithm_probe_manifest.json`。

### GPU0 完整 Qwen 双向 LUT 诊断

最新插桩除了上述 active 权重抽样，还在每次 grouped GEMM 前后完整扫描本层两张 LUT
与 cached mask，检查 reciprocal mapping、mask 与有效 slot 一致，以及非法负数或
越界索引。故障注入先验证检查器能识别错误，包括 graph replay 中的 mask 变化。

| 配置 | BF16 抽样值 | LUT/mask 检查项 | 两类不一致 |
|---|---:|---:|---:|
| signal + overlap + NumPy，使用直接查表评分 | 48,408,064 | 11,870,208 | 0 / 0 |
| target wait | 48,025,600 | 11,644,416 | 0 / 0 |
| target wait，补齐公共 profile 导出后 | 51,174,144 | 12,515,328 | 0 / 0 |

两组使用相同占位 context，KV blocks=8，2×32 请求且包含 verify bucket warmup；
其 TPOT 不参与比较。组合组在请求中实际执行 935 次 signal admission 检查。
这里的权重检查仍是每个 active expert 的 64 words 抽样，不是所有权重逐元素验证，
也不是输出质量或分布等价性证明。

首轮 target wait 的内部计数遗漏于 `get_profile()` 导出，因此原 profile 缺少该字段，
不能解释为零次等待或据此声称覆盖了提前发布分支。导出修复在隔离 worktree 通过了
公共 profile/reset API 回归，在整批性能实验退出后以 `6221e49` 合入。补测
`gpu0_full_lut_target_r2` 在两条请求中记录 **503 次**未 ready ticket 的目标段排队
发布，入口 drain 为 0；该计数证明分支实际执行，不等于 GPU 真实 stall 次数。
原始诊断字节见归档 `archives/gpu0_full_lut_probes_r1.tar.gz` 及 SHA-256 manifest。
补测对应 `archives/gpu0_full_lut_target_r2.tar.gz` 与独立 manifest。


## 9. 正式对照命令

脚本保存实际配置、warmup prior、逐请求 token/profile、源码 commit 和 GPU 状态。
源代码必须已提交。每个变体单独安排 A→B→B→A；除已验证的占位进程外，选定 GPU
不能有其他计算进程。运行中发现外部作业只停止自己的 benchmark，将该次结果标为无效。

```bash
cd /home/linke/nano-vllm-moe-cache-update
PY=/home/linke/miniconda3/envs/nano_moe_refactor/bin/python
LEASE=/tmp/nano-moe-gpu0-lease-$(id -u).sock
$PY experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 0 --cpu-list 0-32 --control baseline --profiles qwen_cache_update \
  --lease-socket "$LEASE" --repeats 2 --dry-run
# 删除 --dry-run 执行；下一组隔离 NumPy backend：
$PY experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 0 --cpu-list 0-32 --control qwen_cache_update --profiles qwen_cache_update_numpy \
  --lease-socket "$LEASE" --repeats 2
```

正确性基线 checkout：`/home/linke/nano-vllm-moe-cache-correctness-baseline`，detached
`e2526df`。无插桩基线的 8×128 参数模板保存在
`experiments/cache_update_optimization_20260911/correctness_baseline_r1/invocation.json`。
模板源于修复后的首次基线尝试；那次因外部 GPU 占用导致 KV 分配失败，不是成功性能结果。


## 10. GPU0 同期对照协议（用户指定资源后的更新）

GPU0 已获准使用，CPU 绑定对应 NUMA0 的 0–32，KT 仍为16线程。由于其他 GPU 上仍有
作业共享 CPU/内存资源，不能将 GPU2 上早先约24ms的结果当作本轮对照。每个优化配置
使用同 GPU、同 CPU 绑定、同模型与 cache ratio 的同期控制组，按 A→B→B→A 执行。
每5秒记录全部 GPU 的利用率、显存、时钟、其他 GPU 进程及主机 CPU 计数器。

先建立 `baseline`（e2526df）与循环算法的对照；后续消融用循环算法作为 control，
逐个配置安排独立 ABBA 组。前后控制组平均 TPOT 的相对极差大于5%时，重跑该组；
同时检查其他任务变化和逐请求差异。5%是预先指定的稳定性筛选阈值，不是统计显著性
证明，也不能保证排除全部共享负载噪声。

```bash
$PY experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 0 --cpu-list 0-32 --lease-socket "$LEASE" \
  --control baseline --profiles qwen_cache_update --repeats 2
$PY experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 0 --cpu-list 0-32 --lease-socket "$LEASE" \
  --control qwen_cache_update --repeats 2 \
  --profiles qwen_cache_update_signal qwen_cache_update_overlap \
  qwen_cache_update_signal_overlap qwen_cache_update_budget1 \
  qwen_cache_update_signal_overlap_numpy
```

`analyze_comparison.py` 检查8条固定长度输出、offset16–23、真实 warmup buckets2–10、
配置差异白名单及 GPU/CPU 绑定一致性，并计算控制组漂移与按 prompt 配对的 bootstrap
区间。Bootstrap 只重采样 prompt，不证明背景负载彼此独立。多消融批次需要按每个
variant 对应的独立 ABBA 组分析。

### GPU 0 常驻占位与同条件对照

按用户要求，`experiments/cache_update_optimization_20260911/gpu_lease.py` 使用 CUDA
Driver API 建立空闲占位进程，不提交计算 kernel。空闲时申请 20 GiB；benchmark
通过私有 Unix socket 同步释放这部分显存，仅保留 64 KiB sentinel 和 CUDA context。
实测 `nvidia-smi` 显存分别为 20,868 MiB / 388 MiB。占位进程与 benchmark 有独立
context，释放只同步占位 context，不同步模型计算。benchmark 正常结束后重新占位；
持有者退出后服务也会自动恢复占位。它不提供调度器级独占保证。

后续 paired benchmark 统一传入 `--lease-socket /tmp/nano-moe-gpu0-lease-$(id -u).sock`。
runner 校验服务 UUID、GPU PID 和持有者，只有已验证的占位 PID 被排除出外部任务检查；
其他新增 GPU 进程仍使结果失效。对照与变体都保留相同 context 开销，记录实际 KV blocks，
不把无占位基线直接用于带占位变体的性能结论。

```bash
python experiments/cache_update_optimization_20260911/gpu_lease.py status
python experiments/cache_update_optimization_20260911/gpu_lease.py stop
# 新终端启动（同一 GPU 不要重复启动）：
nohup python experiments/cache_update_optimization_20260911/gpu_lease.py serve \
  > experiments/cache_update_optimization_20260911/gpu0_lease.log 2>&1 &
```

首个不带占位的 GPU 0 ABBA (`gpu0_baseline_cyclic_abba_r1`) 四次 TPOT 为
27.9440 / 27.3994 / 27.4766 / 28.5779 ms。正确性基线均值 28.2610，新算法 27.4380，
均值下降 2.91%；对照漂移 2.24%。按 prompt bootstrap 的 95% 改善区间为
[-1.48%, 6.98%]，包含零，因此不能宣称已经获得稳定的性能提升。8 个请求都输出
128 token，四次 KV blocks 均为 25。后续单独增加 `qwen_cache_update_numpy`，仅改变
metadata CPU backend，以隔离 CPU 元数据处理收益，避免同时改变 admission 和 drain。

## 11. 本轮配置选择与后续消融入口

本轮保留 `qwen_cache_update` 作为最终算法配置：draft/verify 共用下一段环，逐层
优先 draft、否则 verify/prefill history，开启因果 reroute 置信度；使用原 LRU、
Torch metadata、入口 drain 和原 draft 预算 16，target wait 关闭。

可选配置的同期对照结果为：NumPy 无 TPOT 收益；取消入口 drain
无明确收益；实际预算 1 慢 5.57%；等价评分优化后的 signal 无收益证据；新 signal、
NumPy 与无 drain 的组合慢 6.52%。target wait 平均改善 2.74%，但区间包含零，暂不
晋升为基础配置。详细 ABBA、漂移、置信区间、无效组原因与原始归档见
[GPU0 消融记录](gpu0_ablation_20260911.md)。这些结果不证明基础配置是全局最优。

最终独立复测 `gpu0_final_baseline_abba_r1` 使用相同 GPU0/CPU0–32、相同占位 context
和 KV blocks=9，A 为 `e2526df` 正确性基线、B 为所选算法。ABBA 四次 TPOT 为
28.3961 / 28.7670 / 28.4774 / 28.9427 ms/token。A/B 均值 **28.6694 / 28.6222**，
均值改善 **0.16%**，控制漂移 **1.91%**；95% 改善区间 **[-4.78%, 5.00%]**。
配置、源码与固定输出校验通过，未证明稳定 TPOT 提升。按用户要求保留因果 reroute
置信度；本轮交付的是经过正确性验证、可继续消融的算法实现。

后续可以独立切换第 7 节的配置；target wait 使用 overlap 为 control，其余候选使用
cyclic 为 control。reroute 置信度可以关闭作消融，但用户要求的最终算法始终开启。
候选排序与 signal victim 的等价 CPU 优化已保留；局部 CPU 加速不能替代 TPOT 结论。

当前性能样本为 MMLU 8×128，未执行三数据集完整输出质量或吞吐验证。权重/LUT 检查、
固定输出长度校验和接受 token 统计都不能替代输出质量评估。进一步优化的优先方向是
对 target wait 增加独立重复，以及把 resident 信号评分与 miss 候选排序的 CPU 成本
分开测量；不根据当前小样本声称降低传输量就必然提升性能。
