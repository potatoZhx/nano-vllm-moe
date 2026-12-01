# Qwen MoE 增量候选快照与安全 Cache Update 技术报告

日期：2026-09-13。工作目录：`nano-vllm-moe-cache-update`，分支：`research/cache-update-20260911`。
本文描述截至提交 `960dcb9` 的实现与测量；其中模型执行、缓存与预取实现仍为 `c0b1da3` 冻结的版本。
实验配置名称为 `qwen_cache_update_packed_slab_snapshots_incremental`。下文简称“当前方案”。

本文从运行背景、算法、数据所有权、并发顺序到性能证据完整说明当前方案。所有性能结论均限定到对应工作量；末尾提供配置、复现命令和源码索引。

阅读顺序：第 1～3 节建立整体认识，第 4～7 节解释算法与正确性，第 8～10 节给出实际配置、测量和限制，第 11～13 节说明后续实现与复现方法。

## 1. 结论与当前状态

当前方案将 MoE 专家预取组织为：**主线程在 draft/verify 的 segment 边界消费最新已发布候选；单个 metadata worker 在后台构建下一版候选；专家权重异步传入独立 GPU 存储，再按安全顺序写入活动缓存并发布 LUT。**

它包含四组改动：

1. **预取调度：** draft、verify 都在当前 segment 开始时预取下一个 segment；优先使用本轮已就绪 draft 信息，否则使用 verify history，再退到 prefill history。draft 候选使用因果 reroute confidence 调整优先级。
2. **metadata：** 必需候选早发布、canonical 索引延迟排序、发布视图与可变观测分离、复用未变候选对象、只对变化项重新排序，并按实际预算逐项消费。
3. **传输与内存：** 每专家两次 H2D 合并为一次；每 7 个 Qwen 专家共用一块 pinned host slab，减少分配器内部浪费。
4. **权重正确性：** H2D 不覆盖旧 reader 仍可能读取的活动权重；使用 staging、事件、generation 和 compute stream 顺序，保证权重与 LUT 对应。

截至本报告，**尚未证明当前方案超过原最优基线**：

| 判断 | 证据与边界 |
|---|---|
| 历史最优约 24 ms 的记录有效 | 原记录均值 **24.257 ms/token** |
| 原窗口同场直接比较没有确认加速 | 历史版 **24.743**，当前 **25.291 ms/token**；当前均值慢 **2.22%**，95% 配对区间为慢速比例 **[-1.02%, +6.22%]** |
| verify CPU 工作量有局部改善 | 每逻辑 verify 输入 token 的 CPU experts **55.11→50.47，减少 8.42%** |
| 完整 verify 阶段总耗时下降，但单次调用未变快 | 每 8 请求 **12.128→11.467 s**；每次 verify 至 acceptance 完成 **41.61→44.02 ms** |
| 显式 H2D 等待明显下降，但传输链路未整体隐藏 | 主线程 H2D ready-event 等待 **217.7→16.1 ms/8 请求**；publication 主机时间 **759.1→1,959.8 ms** |
| draft 增量抵消 verify 收益 | draft 完整阶段增加 **1.233 s/8 请求**，verify 完整阶段节省 **0.661 s** |
| pinned host 内存收益明确 | 相对安全 cyclic 对照，模型 warmup 后 **72.049→54.924 GiB**，减少 **17.125 GiB** |

当前方案是 **benchmark 脚本的默认实验配置**，不是已经验证的新性能最优。直接使用 Qwen 的 `auto` 配置，不会自动启用 cyclic+C、packed/slab 和增量快照这些开关。权重/LUT 的底层正确性修复则已进入实现，不依赖是否选择当前实验 profile。

## 2. 运行背景与术语

### 2.1 为什么需要缓存更新

Qwen3-30B-A3B 有 48 个 MoE 层，每层 128 个专家，每个 token 每层选择 8 个专家。当前模型使用 BF16，hidden size 为 2048，MoE intermediate size 为 768。

每个专家包含 gate、up、down 三组权重：gate/up 合并后约 6 MiB，down 约 3 MiB，合计 **9 MiB/专家**。全模型 6,144 个专家的有效权重约 54 GiB。GPU 无法容纳全部专家，CPU 保存专家权重，GPU 缓存其中一部分。

本报告工作量使用 cache ratio `0.3125`。名义平均容量为每层 40/128 个专家，实际使用 `profile_weighted` 分配，因此每层容量不必都等于 40。verify 遇到未缓存的真实路由专家时，使用 CPU 专家计算；预取的价值是让后续真正需要的专家及时进入 GPU 缓存，减少这部分 CPU 工作。

draft 使用较便宜的缓存感知路由生成候选 token；verify 使用真实路由验证一批候选。Dynamic K 决定一轮执行多少次 draft，当前最大 K 为 9。缓存状态会影响 draft 路由和控制器观测，进而改变 K、接受结果、verify 批量形状和总调用次数。因此缓存算法变化可能同时改变“每次调用成本”和“要调用多少次”。

### 2.2 术语表

| 术语 | 本文含义 |
|---|---|
| round | 一轮 speculative decoding：若干次 draft，随后 verify 与 acceptance |
| draft call | 生成一个 draft token 的模型调用；一轮可包含多个 call |
| segment | 连续若干 MoE 层组成的调度单元；当前 12 层一个 segment |
| metadata | 专家 ID、路由分数、次数、CPU/cache 状态、reroute confidence 等统计；不是专家权重 |
| canonical 索引 | worker 更新的权威观测数据，可变，包含累计分数和最后观测时刻 |
| 已发布候选快照 | 主线程可消费的、独立持有候选对象及其顺序的版本化视图 |
| resident / pending | 已在活动缓存中的专家 / 已预留并正在传输或等待发布的专家 |
| active slot | GPU 上供模型直接读取的专家权重槽位 |
| staging | 接收异步 H2D 的独立 GPU 暂存区，尚不对模型路由可见 |
| LUT | 查找表，包括 expert→slot、slot→expert 与缓存资格信息 |
| H2D / D2H / D2D | CPU→GPU / GPU→CPU / GPU 内存之间的数据复制 |
| lease | 对一块存储的使用权；异步使用结束前不能复用该存储 |
| TPOT | benchmark 统计的输出 token 平均生成延迟，单位 ms/token |

需要始终区分三个“完成”：**候选已发布，只表示可以据此决定预取；H2D 已完成，只表示新权重到达独立存储；LUT 已安全发布，才表示后续模型 reader 可以使用新活动权重。**

## 3. 总体架构与两阶段预取

### 3.1 谁负责什么

| 执行方 | 责任 | 不应跨越的边界 |
|---|---|---|
| 主线程 | segment 边界查询、预算控制、reservation、提交 H2D、发布已就绪权重、模型调度 | 不能因为候选存在就提前把 LUT 指向未完成的权重 |
| 单个 metadata worker | 等待 D2H、解析统计、更新 canonical、构建并安装候选快照、完成其余统计 | 不直接把半构建视图暴露给主线程；当前不能直接扩为多 writer |
| GPU compute stream | 模型计算，以及安全的活动权重 D2D 和 LUT 更新 | 覆盖活动权重必须晚于旧 reader，早于新 reader |
| GPU transfer stream | 专家权重 H2D；当前 1 条 | staging 未释放前不能复用 |
| metadata offload 路径 | 在生产者完成后把统计 D2H 到 pinned host buffer | worker 仍使用 buffer 时不能覆盖或归还 |

```mermaid
flowchart TD
    M[GPU 产生路由 metadata] --> H[异步 D2H 到 host buffer]
    H --> C[worker 等待 ready 并 collect]
    C --> U[锁内更新 canonical 并捕获版本]
    U --> B[锁外构建增量候选视图]
    B --> P[锁内校验版本并替换已发布视图]
    P --> Q[主线程在 segment 边界消费]
    Q --> R[资格检查 / 预算 / admission / reservation]
    R --> T[H2D 到独立 GPU staging]
    T --> D[compute stream 上 D2D 到 active]
    D --> L[更新 LUT]
    L --> G[后续模型 reader]
    P --> S[worker 完成其余统计]
    S --> F[归还 metadata host buffer]
    P -. 构建新版时旧版仍可消费 .-> Q
```

图中的箭头表示必要先后关系；CPU、GPU 和 worker 的计时区间可能重叠，不能直接相加。

### 3.2 draft 与 verify 的环形调度

48 层划分为四段：S0=[0,12)、S1=[12,24)、S2=[24,36)、S3=[36,48)。两阶段指 **draft 阶段与 verify 阶段**，两者都使用下一段预取：

| 当前即将执行的 segment | 本边界预取的目标 |
|---|---|
| S0 | S1 |
| S1 | S2 |
| S2 | S3 |
| S3 | S0，为后续调用准备 |

动作发生在 **segment 入口、graph replay 之前**。主要顺序可以写为：

```text
进入 segment s：
    发布已经 ready、仍有效的预取 ticket
    从已发布候选中选择目标 segment (s + 1) % 4 的专家
    按资格、预算和槽位情况提交异步 H2D
    提交当前 segment s 的 graph
```

目的是让下一段的权重传输与当前段计算重叠。跨 S3→S0 的预取可能为下一次 draft 或后续阶段服务，实际收益取决于是否赶上使用时刻。

当前 cyclic 模式不再执行旧的 round 级 phase-1 cold-start 提交。与此同时，`predictive_draft_drain=true` 仍会在 draft 调用入口执行 drain/publish 路径，可能包含主机等待。当前设计并没有消除所有 draft 入口同步。

### 3.3 为什么不必等本次 metadata，以及为什么仍可能不发预取

每层选择一个候选来源，优先级为：

```text
本轮该层已有已发布 draft 观测？
    是：使用 draft
    否：已有 verify history？
            是：使用 verify history
            否：使用 prefill history
```

一轮开始时清除 draft 视图和 readiness，verify/prefill history 保留。因此本轮新 draft metadata 尚未就绪时，可以消费上一轮已发布的 verify history；不需要等本次 metadata 才首次拥有候选。

消费规则是“最新已就绪版本”，并不保证每次 draft i 恰好消费 draft i−1。worker 落后时可能消费更旧版本，处理很快时也可能消费已经就绪的当前版本。版本检查保证不接受过期安装，C 的计算保证不使用未来层信息。

**readiness 与候选非空是两个状态。** 若本轮某层 draft 的真实观测为 all-hit，即所需专家都在缓存中，发布的空候选仍然是有效新观测。该层会选择 draft 来源，不能假装“没有 draft 观测”再自动退回 history。当前 `predictive_history_backfill=false`，不会在 draft 来源无可用候选后补另一来源。

即使 history 已发布，仍可能因 resident、pending、TTL、非正分、C、预算或无可用槽位而没有成功提交。“没有 prefetch”需要沿这些原因计数诊断，不能仅凭时间线上没有 H2D 就判定 worker 未消费 history。

## 4. 候选评分、资格、admission 与 eviction

### 4.1 分数模型

专家 e 在调度时刻 t 的优先级为：

```text
p_e(t) = C_e × (w_source × score_sum_e + 0.1 × activation_count_e)
         − 0.02 × max(0, t − last_seen_e)
```

`score_sum` 为该来源累计的路由分数，`activation_count` 为激活次数。source 权重分别为 prefill=1.0、verify=1.2、draft=1.5。调度时刻使用实现中的 step ID，不能把 TTL=64 理解为 64 ms。

verify history 更新使用衰减累计：分数约为 `0.9 × 旧分数 + 新观测分数`，次数使用 `round(0.9 × 旧次数) + 新次数`。重复或晚到 verify 观测先按层、step 检查，避免同一观测重复累计或旧值覆盖新值。

候选 age > 64 时不可见；age == 64 仍可参与。当前 streaming 路径消费时过滤过期项，但不因查询而删除历史累计。后来再次观测到该专家时，旧累计可能继续参与。这与旧 eager 查询删除过期项的长期行为存在区别，**增量方案并非只改了排序实现，也包含这一 history 生命周期差异**。

`predictive_history_expire_on_observe` 可显式控制观测时清理，当前关闭。`predictive_history_retain_residents` 也关闭，因此 history 并不是一份始终完整保留所有 resident/pending 专家观测的全量数据库。

### 4.2 draft 的因果置信度 C

draft 会把原路由改为更偏向缓存的实际执行路由。设某层的原归一化稀疏路由分布为 P、实际执行分布为 Q，重复 expert ID 先合并其权重，定义：

```text
D = 0.5 × Σ_e |P(e) − Q(e)|
C_l = 1 − mean(D_j，j 为当前 token 中严格早于层 l 的 MoE 层)
```

无先前 MoE 层时 C=1；分布总质量为零的防御分支取 D=1。C 限制在 [0,1]。GPU 为每个 draft token 维护前缀统计，在加入当前层 D 之前生成当前层 C，因此不使用当前层之后的信息，也不使用将来 verify 的真实路由。

draft 候选乘该层 C；verify/prefill history 的 C 为 1。同一层一次 draft 观测中的候选共享 C，所以它主要影响跨层预算竞争和是否仍有正分，不是一个经过校准的 token 接受概率模型。

该功能也有成本：GPU 产生额外 D/C 统计，D2H 后 CPU 需要附加这些字段。它与快照一起启用，历史版直接比较不能把其成本算成增量排序的单项成本。

### 4.3 按预算消费，而非每次全量排序

候选视图保存已有顺序。查询合并选定来源的有序流，逐个检查资格，预算用完即可停止；admission 失败时继续找下一个候选。这样无需为了取 3～4 个专家而每次收集、过滤、全量排序整个 segment。

每次查询先按层冻结 resident/pending 资格，避免本批次驱逐出来的专家立即回流到同一批候选中；真正 reservation 前再检查实时状态，防止重复传输和使用失效槽位。

当前仍会扫描部分数据并跳过不合格候选。没有维护一份跨调用、随每次入缓存/开始传输/完成传输事件自动更新的全局可用专家队列。

| 预算或容量 | 当前值 | 含义 |
|---|---:|---|
| draft visible budget | 3.0 ms | 按传输成本估计控制可发数量，不是实测隐藏时长 |
| draft 每边界专家数上限 | 16 | 仍受 visible budget 和实际资格约束 |
| draft 每边界专家数下限 | 0 | 不强制发无价值预取 |
| verify visible budget | 12.0 ms | 与专家数上限共同限制 |
| verify 每边界专家数上限 | 4 | 当前常是较紧约束 |
| 传输带宽估计 | 12.0 GB/s | 配置字段 `prefetch_verify_layer_transfer_bandwidth_gbps` |
| 全局 inflight 上限 | 16 | 限制未完成传输 |
| 每层 staging slots | 2 | 限制该层同时保有的暂存权重 |
| 专家 H2D streams | 1 | 当前未启用多路权重传输 |

按 9 MiB/专家与 12 GB/s 粗估，一次权重传输约 0.786 ms，3 ms 预算大致允许 3 个专家。真实提交数还受调度、pending、槽位和分数影响；这个计算不能替代 CUDA trace，也不能证明传输已被计算隐藏。

### 4.4 当前仍采用普通 LRU 与软保护

admission 决定“是否允许新专家进入”；eviction 决定“替换哪个 resident 专家”。当前的默认组合是：

1. 候选通过正分、TTL、resident/pending 和预算检查。
2. 优先选择未被 pending 占用的空槽。
3. 否则，在非 pending、未受本轮保护的槽位中，按 `last_access_step` 选择最久未用的专家。
4. 如果只剩软保护专家，允许按原 fallback 规则选择；本轮保护不是绝对禁止驱逐。

本轮预取加载的专家记入 `_round_loaded`，避免刚载入就反复被替换；verify 到达对应层时释放该层保护，新 round 也重置相关状态。LRU 的真实访问统计来自 prefill/verify，draft 不把推测访问当成同等的 ground-truth 访问。

默认 `predictive_admission_policy="lru"` 不比较“新专家收益”与“被驱逐专家收益”，也不估算完整的传输盈亏。signal、lru_margin、LFU、频次 tie-break 和 history backfill 是独立实验方向，当前未作为默认启用。已有消融中更复杂评分没有形成稳定优势，因此保留简单策略。

## 5. 增量候选快照如何工作

### 5.1 原问题：重复排序与共享临界区

原路径更新 metadata 后会重建排序缓存，部分查询又重新收集候选、过滤和排序。更新、统计和边界查询还会竞争同一 runtime 锁。即使主线程逻辑上允许消费上一版 history，worker 的锁持有、Python 工作和 host-buffer 租期仍可能延迟实际预取。

把全部候选复制到锁外也不能自动解决问题：早期全量快照每次 verify 大量构造 Python 对象，增加 GIL 竞争、worker 工作和 host-buffer 占用，曾出现明显 TPOT 回退。当前方案是在独立发布视图的基础上消除这种重复构建。

### 5.2 capture → build → install

**Capture，锁内：** worker 更新 canonical 观测后，捕获受影响 segment 的字典、层版本、source、epoch、sequence，以及上一版已发布对象、顺序和静态 rank。拷贝的是必要容器；构建期间仍允许读旧发布视图。

**Build，锁外：** 对未发生变化、且不是当前观测步正在写入的候选，复用上一版独立拥有的对象。变化候选通过复制生成新对象；只重算这些对象的 rank。旧有序列中仍有效的未变对象保留相对顺序，变化项排序后与之合并，形成完整新视图。

**Install，锁内：** 检查 draft epoch 和 segment 的 publication sequence；只接受当前 round 中足够新的结果。在同一临界区替换 entries、order、rank 与 readiness。发布按 source/segment 进行，不要求整个 48 层模型在同一个全局瞬间更新。

旧视图不会被 canonical 后续更新原地改变。这里的“不可变”是实现遵守的所有权约定：已发布候选对象不再被修改；并非所有内部 Python 对象都由语言强制只读。

### 5.3 为什么时间推进不需要重排

正常消费时 t 不早于已观测时刻，上述评分可重写为：

```text
B_e = C_e × (w_source × score_sum_e + 0.1 × activation_count_e)
      + 0.02 × last_seen_e
p_e(t) = B_e − 0.02 × t
```

最后一项对所有专家相同，所以时间推进不会改变未变候选的相对次序。实现保存静态排序键 `(-B_e, layer_id, expert_id)`，后两项提供确定性 tie-break。TTL 和正分资格仍在消费时检查。

如果评分配置运行中变化，必须让缓存 rank 整体失效；当前配置在模型生命周期内固定。对人为查询早于观测时刻的诊断情况，使用保留 `max(0, age)` 语义的回退排序，不能套用上述常数消去。

### 5.4 复杂度与已经消除的工作

设一个变化 segment 含 N 个候选，其中 d 个需要更新：

| 工作 | 全量快照/排序 | 当前增量实现 |
|---|---|---|
| 候选对象构造 | 约 N 个 | 主要为变化项；未变对象复用 |
| rank 计算 | 全量 | 重算变化项，复用未变项 |
| 排序 | O(N log N) | 变化项 O(d log d)，随后有序合并 |
| 容器扫描、合并与新顺序生成 | 存在 | **仍为 O(N) 量级，未消除** |
| 查询 | 可能重复收集、排序 | 消费已有有序流，预算满足时停止 |

因此“增量”指减少对象复制、rank 计算和全量排序，并不表示全部更新只有 O(d)，也不表示每次只访问最终发出的几个专家。

当前使用已有顺序的流式合并，没有引入一个全局 Python 堆。局部微测表明已有连续数组的 top-k 可能较快，但若每次先把 Python 候选转换为数组，转换成本可能抵消收益；目前没有据此替换生产结构。

### 5.5 版本与并发边界

| 机制 | 保护对象 | 不能替代什么 |
|---|---|---|
| draft epoch | round 生命周期；阻止旧 round 构建结果重新安装 | 不能保证权重 DMA 完成 |
| publication sequence / 层 step | metadata 的新旧顺序；阻止晚到旧版本覆盖新值 | 不能保护 active slot 的 GPU reader |
| 空观测 readiness | all-hit/空候选仍是一份新观测 | 不能把空集合当作未观测 |
| 独立拥有的候选对象 | 旧发布视图不被 canonical 后续写入污染 | 不能单独支持多个并发 canonical writer |
| cache ticket generation | 槽位预留、取消与旧 ticket 的逻辑有效性 | 不能替代 stream/event 的物理存储顺序 |

当前只有一个 metadata writer。锁外 build 依赖于它不会与另一个 writer 同时修改捕获到的 canonical 条目。未来若增加 worker 数量，必须先改变捕获值所有权或写入隔离方式，不能仅扩线程池。

### 5.6 early publication 的实际边界

当前先完成预取必需的 canonical 更新和候选视图安装，再做其余 ground-truth、控制器与诊断统计。这样主线程可以更早读到候选。

但 **候选发布不会提前结束整个 metadata handle**。host buffer lease、outstanding 计数和控制器完成边界仍等后续工作结束。worker 可能在快照已发布后继续持有 host buffer，下一次 offload 仍可能等复用。

所以当前已实现“新候选不必等全部统计”，尚未实现“候选发布后立即归还所有 host 存储”。减少 worker 工作、缩短存储租期与消除主线程等待是三个不同目标。

## 6. 权重与 LUT 发布正确性

### 6.1 旧风险：LUT 尚旧，权重已被覆盖

若异步 H2D 直接写 active slot，主线程即使尚未把 LUT 切到新专家，也不能保证安全：此前提交的 CUDA graph 可能仍通过旧 LUT 读取该 slot，而 H2D 已开始把旧权重改成新专家权重。延迟发布 LUT 或检查 ticket generation 都不能阻止这个物理读写冲突。

当前默认先把新权重传入独立 staging。GPU 活动缓存与 LUT 在发布前继续代表旧专家，旧 reader 可以完成其读取。

### 6.2 默认安全状态机

```text
FREE / 旧专家 RESIDENT
    → 预留 active slot，标记 pending，保留旧映射和旧权重
    → H2D 将新权重写入独立 staging
    → H2D ready event 完成
    → 主线程校验 ticket generation 与槽位状态
    → 在 reader 所在 compute stream 上建立 ready 依赖
    → D2D：staging → active gate/up、down
    → 在同一执行顺序中更新 LUT / cache mask
    → 后续 graph 可以读取新专家
    → consumed event 完成后释放 staging lease
```

核心 GPU 顺序为：

```text
旧 reader → 活动权重覆盖 → 新 LUT → 新 reader
                 ↑
           H2D 必须已完成
```

默认 `deferred_weight_copy="torch"`，gate/up 与 down 仍各有一次 D2D。`fused_cache_lut_updates=true` 合并 LUT 更新，不等于 H2D、D2D 或所有专家的 publication 都合并成一次。

当前 `predictive_target_wait=false`，边界主要发布已经 ready 的 ticket。可选 target-wait 把部分主机等待改为目标 compute stream 的依赖，但必要 GPU 等待仍存在，并不是删除了数据依赖。

### 6.3 取消、复用与异常路径

| 情况 | 必须保持的行为 |
|---|---|
| H2D 尚未完成时取消 | 逻辑 ticket 可失效，存储仍须保留到异步写入结束；旧映射继续有效 |
| active slot 被新的显式 fill 接管 | 旧 generation 的 ticket 不能随后覆盖新内容或发布旧 LUT |
| D2D 已入队，CPU 函数已返回 | staging 仍可能被 GPU 读取，必须等 consumed event 才复用 |
| staging 数设为 0 的兼容路径 | 使用独立 private storage，并通过 stream 生命周期管理保护；不是当前默认 |
| direct-active 兼容路径 | 先确保旧 reader 完成并解除旧映射，再允许 transfer 写 active，完成后发布新映射；不是默认快速路径 |

正确性条件是：任何 reader 看到的缓存资格、expert→slot 与 slot 中的专家权重必须一致。CPU 状态更新返回、CUDA API 返回、H2D event ready 和新 reader 可见，不能混为同一时刻。

## 7. Packed H2D 与 pinned slab

### 7.1 Packed 改了什么

加载模型时，把每专家 gate/up 和 down 放在一段连续 CPU 存储中。gate/up、down 保留为该连续存储的视图。预取时一次复制 9 MiB 到 GPU staging，取代原先 6 MiB 与 3 MiB 两次 H2D。

这减少 H2D 调用与提交次数，不减少有效权重字节，也不改变 active 权重布局。默认安全发布仍需要两次 D2D。flat 权重视图与当前 gate/up、down 对象不匹配时，实现不能盲用旧 flat 指针，需退回兼容复制路径。

### 7.2 为什么还需要 slab7

在本环境的 pinned 分配器中，分配块存在取整浪费：

| 布局 | 有效数据与分配粒度 | 6,144 专家的估算 reserved |
|---|---|---:|
| split | 6 MiB 取整至 8 MiB，3 MiB 至 4 MiB | 72 GiB |
| 每专家独立 packed | 9 MiB 取整至 16 MiB | 96 GiB |
| packed + slab7 | 7×9=63 MiB 共用约 64 MiB 分配块 | 54.875 GiB |

因此只做 packed 可能增加 host reserved 内存。slab7 将 7 个专家组合分配，视图维持各自权重访问，不额外保留完整第二份专家权重。末尾不满 slab 的情况已包括在 `ceil(6144/7)` 的估算中。

实际模型存活、真实 verify bucket warmup 后，相对安全 cyclic 控制，pinned reserved **72.049→54.924 GiB**，RSS 约 **128.398→111.247 GiB**。这组是内存收益证据，参照不同于第 9 节的历史版本直接 ABBA。它也不意味着 PCIe 带宽提高。

## 8. 当前配置与默认行为

### 8.1 实验 profile 的完整内容

配置文件：`configs/experiments/qwen_cache_update_packed_slab_snapshots_incremental.toml`。

```toml
[profile]
name = "qwen_cache_update_packed_slab_snapshots_incremental"
kind = "experiment"
base = "auto"
model_types = ["qwen3_moe"]

[values]
kt_graph_output_copy = "mapped"
cuda_readback_mode = "pinned"
prefetch_metadata_cpu_backend = "torch"
predictive_verify_history_early_publish = false
verify_defer_segment_metadata = true
predictive_next_segment = true
predictive_reroute_confidence = true
prefetch_packed_transfer = true
prefetch_packed_host_slab_experts = 7
predictive_candidate_streaming = true
predictive_rank_cache_lazy = true
predictive_metadata_early_publish = true
predictive_candidate_snapshots = true
predictive_snapshot_reuse_unchanged = true
predictive_snapshot_incremental_order = true
```

`predictive_verify_history_early_publish=false` 是旧 verify 专用选项；通用的 `predictive_metadata_early_publish=true` 已覆盖 draft/verify 候选早发布，二者不矛盾。

该 profile 继承 Qwen `auto`；完整实验还受 benchmark CLI 影响。复制这个 TOML 不等于冻结全部运行环境，复现时必须保留源码版本和实际生成的 `resolved_config.json`。

### 8.2 与结果有关的继承参数及关闭项

| 项目 | 当前实际设置 |
|---|---|
| 模型 / 精度 | Qwen3-30B-A3B / BF16 |
| cache | ratio 0.3125，profile_weighted，LRU |
| draft | entropy_cache_bias；Dynamic K 1–9；segment=12 |
| controller | depth_safe_hedge；joint_work；active；signal interval=3；prior alpha=0.8991537376586742；prior weight=32 |
| CPU 专家 | KT 16 线程，avx2_bf16 |
| metadata host pool | `prefetch_metadata_host_buffer_pool_size=3`；draft segment pool=0 表示继承，不是无 buffer |
| history | decay=0.9，TTL=64，age penalty=0.02 |
| draft drain / target wait | true / false |
| 权重发布 | staging=2/层，torch deferred D2D，fused LUT updates=true |
| 批量 deferred publication | `batch_deferred_publish=false` |
| history backfill / retain residents / expire on observe | 均 false |
| signal 或 margin admission、LFU | 未启用 |
| verify bucket | 2～10，真实 warmup |
| 本报告性能实验 KV | 25 blocks，block size=256；保持版本间一致 |

这里的 KV 容量是本次比较条件，不应推导为模型固有上下文长度；benchmark 的 `max_model_len=8192` 也不能单独保证在任意资源条件下分配足够 KV。

### 8.3 “默认”究竟指哪里

| 入口 | 是否默认当前方案 |
|---|---|
| `scripts/bench_qwen_cache_update_20260912.sh` 不传 profile | **是** |
| 显式指定当前 TOML | **是** |
| 普通 Qwen `auto` / 基础 Config | **否**；相关新算法开关仍为 false/0 |
| 当前实现中的权重/LUT 安全修复 | 已生效，不属于仅该实验 profile 的选项 |

benchmark 默认选择体现了候选发布设计的组织方式与可消融性；9 月 13 日直接复测后尚未撤回这个默认，但不能把它解释为已通过“超过历史最优”的验收。

配置也不是任意组合都有效。例如 streaming/snapshots 与 history backfill、snapshots 与 admission prune、snapshots 与 transfer-aware shadow 的未证明组合会被启动校验拒绝。新旧候选代际不同可能破坏剪枝或预测假设，不能仅打开开关绕过校验。

## 9. 性能证据：先区分三种基线

### 9.1 比较对象与实验条件

| 名称 | 版本或 profile | 用途 |
|---|---|---|
| 历史最优 | 生产源码 `31e8c0c`，harness 名 `historical_best` | 原始约 24 ms 性能参照，包含旧活动权重发布路径 |
| 正确性修复基线 | `e2526df`，harness 名 `baseline` | 隔离安全发布修复后的基础实现 |
| 安全 cyclic 阶段对照 | `qwen_cache_update` | 在 cyclic+C 基础上评价后续 packed/slab、metadata 等改变 |
| 当前方案 | `qwen_cache_update_packed_slab_snapshots_incremental` | 完整集成的实验设计 |

最终历史直接 ABBA 条件：单张 RTX 4090 GPU2，CPU affinity 64–96，KT16；MMLU-Pro validation 的 source offset16，8 请求，每请求强制 128 输出 tokens；cache ratio0.3125，KV25，Dynamic K1–9，真实 warmup verify buckets2～10；temperature0.8，seed=`20260719+源索引`。warmup 不计入正式请求。

四次独立进程依次运行历史 A0、当前 B0、当前 B1、历史 A1。32/32 请求完成，源码、实际配置、KV 和资源 guard 均通过，其余 GPU 全程没有计算任务。这里是 **8 个不同 prompt，每个版本两遍**，不是 32 个独立 prompt。

### 9.2 端到端 TPOT

| 版本 / 记录 | 第一遍 | 第二遍 | 均值，ms/token |
|---|---:|---:|---:|
| 9 月 11 日历史记录 | 24.470 | 24.044 | **24.257** |
| 9 月 13 日同场历史重放 | 24.814 | 24.671 | **24.743** |
| 9 月 13 日当前方案 | 24.739 | 25.843 | **25.291** |

同场当前方案慢 0.548 ms/token，即 **2.22%**。按 prompt 配对 bootstrap 的 95% 慢速比例区间为 **[-1.02%, +6.22%]**；历史控制首尾漂移 0.58%。小样本没有确认显著回退，也不能排除回退，更不能证明等价或加速。

同场历史版比原记录高约 0.486 ms。跨时段差异未被单独隔离，不能全部归因于环境，也不能把这部分都算作当前改动的损失。

另一组 offset24、8×128 的实验曾得到 **27.113→25.086 ms/token，降低 7.48%**。其对照是安全 cyclic 阶段 profile，并非原历史版本，而且样本窗口不同。因此这个局部收益不能取代上面的直接比较，也不能沿多轮消融逐项相加。

安全修复本身也有单独比较：9 月 12 日同场历史版与正确性修复基线为 **25.156→25.206 ms/token**，约慢 0.20%，区间跨零。该组与本节最终比较不同时段，不能直接相减分摊成本；它至少说明不能把当前整套方案的损失全部归因于安全修复。

### 9.3 CPU experts 是否减少

以下除注明外为上述直接 ABBA 的每 8 请求两遍均值。CPU experts 是各层、各次 verify 送往 CPU 的逻辑专家激活数累计，同一专家可以重复计数；CPU routes 是 token→expert 路由边数。两者都不是直接测得的 CPU GEMM 时间。

| 指标 | 历史版 | 当前方案 | 变化 |
|---|---:|---:|---:|
| verify CPU experts 累计 | 63,625.5 | 58,416.5 | -8.19% |
| verify CPU routes 累计 | 86,723 | 80,705.5 | -6.94% |
| CPU route 比例 | 19.56% | 18.16% | -1.40 个百分点 |
| verify 逻辑输入 tokens | 1,154.5 | 1,157.5 | +0.26% |
| CPU experts / 逻辑输入 token | 55.11 | 50.47 | **-8.42%** |
| verify 调用数 | 291.5 | 260.5 | -10.63% |
| CPU experts / verify 调用 | 218.27 | 224.25 | +2.74% |
| draft 调用数 | 863 | 897 | +3.94% |
| accepted draft tokens | 724.5 | 755.5 | +4.28% |
| accepted / drafted | 83.95% | 84.23% | +0.27 个百分点 |

逻辑输入 token 总量基本相同，按 token 归一化后仍改善，所以 CPU 工作量降低不能只用 verify 次数减少解释。不过 Dynamic K 改变了形状分布：平均每轮 draft **2.961→3.443 步**，单次 verify 工作量更大。

CPU experts 累计变化的 95% 配对区间为 [-15.17%, +0.22%]，每逻辑 token 变化为 [-15.11%, -1.29%]。这是当前窗口的事后分析，未作多指标校正，不能直接推广为跨数据集收益。

分析将 1,104 次 verify 的 step trace 与异步完成后填入的调用 metadata 对齐，所有调用均有 48 层统计，逐调用累计与逐请求总量相符。提交时尚未补填的 `delta_*` 可能为 0，不能据此认定没有 CPU experts；此处采用完成后的 `metadata_*` 字段。

### 9.4 verify 节省了多少，为什么仍未加速

`run_verify` 返回 logits 时 GPU 通常尚未完成执行，后续 acceptance 中还有采样、回读和依赖等待。仅看 verify host forward 会漏掉大量成本。本报告采用 **verify 入口至 acceptance 完成** 的墙钟范围，它包含 verify 计算、结果等待和 acceptance，并非纯 GPU kernel 时间。

| 互斥主线程阶段，每 8 请求 | 历史版 | 当前方案 | 差值 |
|---|---:|---:|---:|
| draft 完整阶段 | 12.935 s | 14.168 s | **+1.233 s** |
| verify 至 acceptance 完成 | 12.128 s | 11.467 s | **-0.661 s** |
| step 内其余工作 | 0.045 s | 0.036 s | -0.009 s |
| speculative step 合计 | 25.108 s | 25.671 s | **+0.563 s** |

这三种阶段互斥，合计可用于解释总变化；与 TPOT 对应墙钟还存在少量 step 外工作。不能把下面的 worker、copy、publication 计时再次加到此表中。

verify 总时间下降 5.45%，但每次调用 **41.61→44.02 ms，增加 5.80%**。draft 调用更多，单次 draft 推理主机墙钟又从 **14.458→15.199 ms，增加 5.12%**，共同导致 draft 阶段增加 1.233 s，超过 verify 的 0.661 s 节省。

按 verify 输入长度观察，收益也不一致：

| 输入长度 | 历史/当前调用数 | CPU experts/次：历史→当前 | verify 至 acceptance：历史→当前 |
|---|---:|---:|---:|
| 3 tokens | 280 / 86 | 179.2→185.8 | 37.05→39.53 ms |
| 4 tokens | 189 / 201 | 217.8→182.0 | 41.20→37.67 ms |
| 5 tokens | 36 / 85 | 278.0→258.5 | 47.58→47.04 ms |

相同 prompt 与 bucket 重加权、排除 padding 后，描述性均值为 CPU experts **233.30→210.64**、完整时间 **43.13→41.87 ms**。它支持部分形状收益，但生成路由、cache 状态与调用位置仍不同，不能当作只改变 CPU experts 的因果实验。

### 9.5 H2D 开销是否被隐藏

| 主机 profile 指标，每 8 请求 | 历史版 | 当前方案 |
|---|---:|---:|
| H2D ready-event 显式等待 | 217.7 ms | **16.1 ms** |
| draft 入口 drain，含 publication 等 | 629.6 ms | 470.2 ms |
| 权重 publication | 759.1 ms | **1,959.8 ms** |
| 权重传输 enqueue | 916.9 ms | 1,080.9 ms |
| draft metadata host-buffer 复用等待 | 93.7 ms | **257.0 ms** |
| 已发布预取权重字节 | 126.857 GiB | 125.653 GiB |

显式 ready 等待下降约 92.6%，发布传输量只下降约 0.95%。这说明主线程较少停在该同步点；主线程也可能因为其他工作更慢而更晚到达等待点，不能据此证明权重都更早到达或传输成本全部消失。

为直接观察 GPU，两版另各采集 source16、1×128 的 Nsight 诊断；范围覆盖完整 speculative step，包含最后一次 verify host 返回后的 acceptance。结果如下：

| CUDA 诊断，单请求 | 历史版 | 当前方案 |
|---|---:|---:|
| 专家 H2D 调用数 | 3,492，6/3 MiB 分开 | 1,736，9 MiB packed |
| 专家 H2D busy | 623.33 ms | 615.21 ms |
| H2D 与其他 kernel 重叠比例 | 58.87% | 56.83% |
| H2D 未与其他 kernel 重叠的时间 | 256.38 ms | 265.60 ms |
| 专家权重 D2D busy | 0 | **22.52 ms** |
| 按 H2D event 来源关联的 host 同步 | 11.01 ms | 0.40 ms |
| publication 主机 NVTX 范围 | 104.44 ms | 298.15 ms |
| publication 调用数 | 331 | 717 |
| 当前 deferred weight commit helper 的主机范围 | 旧类无该 helper | 155.27 ms |

packed 确实减少 H2D 调用数，但同量数据的 DMA 时间没有明显缩短。这条 trace 也没有显示更高的 H2D/kernel 重叠比例。未与 kernel 重叠的 H2D 仍可能与 CPU 工作重叠；已经与 kernel 重叠的 H2D 也可能错过实际消费 deadline。

历史版直接 H2D 写 active；当前安全方案新增 D2D 与发布管理。22.52 ms 的 D2D GPU 时间和 155.27 ms 的 helper 主机范围提示每专家提交、事件与 lease 管理值得优化，但二者有重叠，不能相减得到精确 Python 成本。

该单请求 trace 带 CUPTI/NVTX 开销，只用于机制诊断，不能替代无额外 CUDA 同步的正式 ABBA，也不能把 2.04 个百分点的重叠变化宣称为稳定回退。

### 9.6 metadata 的主要问题仍在依赖与主机工作

同一组诊断中：

| metadata 指标 | 历史版 | 当前方案 |
|---|---:|---:|
| D2H DMA busy，单请求 | 2.79 ms | 5.63 ms |
| D2H API 返回至 DMA 启动，平均每次 | 6.89 ms | 5.01 ms |
| 上述排队/依赖延迟 p95 | 24.90 ms | 16.83 ms |
| draft collect，每 8 正式请求 | 0.768 s | **2.204 s** |
| verify collect，每 8 正式请求 | 1.764 s | 2.008 s |
| verify observe，每 8 正式请求 | 1.656 s | 0.613 s |
| verify snapshot build，每 8 正式请求 | 无当前快照路径 | **约 1.330 s** |
| draft snapshot build，每 8 正式请求 | 无当前快照路径 | 约 0.281 s |

小块 metadata 的物理 DMA busy 只有数毫秒，而单次启动前延迟就可达数毫秒，说明生产者依赖、stream 排队、worker 调度及处理时序必须分开研究。启动前延迟不是 PCIe 搬运 metadata 本身的耗时，多次延迟也不能简单相加为关键路径。

verify observe 下降不代表整套 worker 同幅下降：新增 snapshot build 在该范围之外。worker 墙钟还包括 GIL 竞争和线程调度，并不等于纯 CPU 活跃时间；但 host-buffer 复用等待增大说明 worker/存储生命周期仍能反向阻塞前端。

源码中已定位一项可消除工作：`_attach_reroute_confidence` 对每层分别做两个 NumPy mean，draft 通常只有一个 token，此时均值可直接读取。CPU0 的 48 层×1 token 独立微测中，中位数 **358.35→12.29 µs**，测试值一致。该改动尚未进入生产实现，也没有 TPOT 验证，不能把局部倍率外推为模型加速。

### 9.7 已有消融支持什么选择

下列为各自新鲜配对实验，控制版本不相同，数值不代表统一排名，也不能累加：

| 变化 | TPOT 观测，ms/token | 对当前设计的含义 |
|---|---:|---|
| packed，相对其当时控制 | 25.474→24.451 | H2D 提交合并有局部收益证据 |
| slab7，相对 packed | 24.665→24.531 | 速度差异区间跨零；保留主要因为内存收益 |
| early publication→全量 snapshots | 24.461→31.170 | 全量复制明显过重 |
| 全量 snapshots→复用未变对象 | 30.229→25.118 | 修复昂贵父配置，不是超过历史最优的证据 |
| 复用对象→增量顺序 | 26.190→24.683 | 对该父配置有效；最终仍需历史直接回归 |
| 显式 history 过期清理 | 23.806→24.577 | 即使 worker/路由局部指标改善，TPOT 仍可回退；保持关闭 |
| 保留 resident history | 24.228→24.367 | 新鲜度提高未形成明确 TPOT 收益；保持关闭 |

LFU、signal 与 lru_margin 的已有筛选均出现回退，频次 tie-break 和普通 backfill 未确认明确收益。32 请求独立窗口中，lazy 方案 **26.287→26.371** 未确认加速；lazy+target-wait 组合 **26.685→25.794** 有相对阶段控制的收益证据，但既不是当前默认，也未据此证明超过原历史最优。

这些结果支持保留可插拔开关与简单默认策略，同时说明“减少扫描”“更多新鲜 history”“更低 CPU route 比例”均不足以作为端到端验收标准。

## 10. 正确性验证与尚存限制

冻结生产实现的集成验证为 **225 tests passed、20 subtests**。五组最终 Qwen 诊断配置各执行 2×32 tokens 并做真实 bucket warmup，累计核对 **232,314,624 个采样 BF16 权重字**与 **56,125,440 个 LUT 项**，零不一致。

覆盖重点包括旧 graph reader、staging/private 存储、延迟 H2D、取消、generation、槽位复用、位模式、snapshot epoch/sequence、空观测与 history TTL。采样覆盖不同实验组合，不意味着每一种参数组合都已验证，也不是所有权重、所有并发时序的形式化证明。正式性能实验关闭权重探针；没有把探针延迟纳入 TPOT。

当前主要限制如下：

| 限制 | 影响 |
|---|---|
| 单 metadata writer 与共享 GIL | 锁外 build 仍可能拖慢主线程；直接多 worker 不安全 |
| host lease 未随候选早发布提前释放 | 下一次 metadata offload 仍可能阻塞于 buffer 复用 |
| 未变项仍需容器扫描与合并 | 不能把实现描述为完全按变化专家 O(d) 更新 |
| 资格按查询快照过滤 | 尚无随 cache 事件持续维护的完整 eligible index |
| all-hit draft 仍压过 history | 保持来源语义，但可能留下未使用预算 |
| streaming 的 history 生命周期不同 | 排序等价不代表整段生成策略严格等价 |
| 每专家安全发布仍有主机管理成本 | 降低 H2D event 等待后，D2D 提交与 LUT 管理可能更显眼 |
| Dynamic K 与缓存策略耦合 | 总量、单次成本和形状变化需要共同分析 |
| 小样本、单模型/单机性能证据 | 未完成全量三数据集验证，不能保证跨任务收益 |
| benchmark 仅测生成性能 | 不计算 MMLU 准确率或 HumanEval pass@k，也不证明质量不变 |

本报告编写只整合现有源码与记录，没有改动配置、模型执行或重新运行 GPU 实验。

## 11. 后续优化路线与验收方法

### 11.1 优先降低安全 publication 的主机成本

当前 H2D event 显式等待已较低，而 publication 主机时间显著增加。优先按 layer/segment 聚合可发布 ticket，减少重复扫描、每专家 Python 调用、事件查询和 LUT 提交。保持旧 reader→D2D→LUT→新 reader 顺序，staging lease 仍以 consumed event 为释放边界。

建议保留独立开关。先验证权重/LUT 探针，再看每专家、每次 publication 主机成本以及 draft 单次时间，最后用历史与安全基线的同条件 ABBA 检验 TPOT。不能通过恢复不安全的 direct-active 覆盖来获得旧延迟。

### 11.2 缩短 metadata 的存储租期与必要 CPU 工作

先审计 collect 结果是否仍引用 pinned host buffer。只有必需数据已经由独立 CPU 对象/数组持有，且剩余消费者不再访问旧 buffer，才可提前归还 lease；不能只因候选已发布就释放。

随后实现单 token C 直接读取、多 token 批量归约，减少逐层 Python/NumPy 调用；把非必要统计留在后面，同时维持控制器的消费时序。验收重点为 host-buffer 等待、候选发布时间与实际消费版本，而不是只看某个 observe 范围缩短。

### 11.3 逐步改善候选、admission 与 eviction

先记录候选被 resident、pending、过期、C、预算、admission 各因素拒绝的比例，以及“已发布权重是否在被驱逐前真正使用”。若大部分候选扫描用于重复资格过滤，再考虑每层 128 专家的连续数组或事件维护的位图；若低收益预取挤掉高价值 resident，再设计轻量的收益/成本 admission。

评分目标应接近“在消费时刻前避免多少 CPU 专家工作，相对额外传输与驱逐损失是否划算”。保留简单 LRU 对照，不把更多预取字节或更低 miss 比例本身作为优化目标。history backfill、保留 resident、过期策略需分别消融，不能同时改动后解释为单项算法收益。

### 11.4 分离 Dynamic K 与传输重叠

先在固定 verify 长度下做少量机制实验，观察同形状的 CPU experts、完整 verify 延迟、publication 和 deadline miss；再恢复 Dynamic K 进行原协议端到端比较。固定 K 的局部收益不能替代最终 Dynamic K 验收。

传输方面需要关注“目标 segment 开始时权重是否可用”，而非仅提高全局 H2D/kernel 重叠比例。target-wait、预算和 stream 数可独立实验，但任何方案都必须保留生产者、旧 reader、H2D ready、D2D 与 LUT 之间的必要依赖。

在 TPOT 没有明确改善、也没有明确回退时，优先选择状态更少、所有权更清楚、易测试的实现。但当前原历史直接比较区间仍允许约 6% 回退，尚不能据此宣称性能等价。

## 12. 复现与三数据集 benchmark

### 12.1 环境与资源

本地 Python：`/home/linke/miniconda3/envs/nano_moe_refactor/bin/python`；已记录环境为 Python 3.12.13、PyTorch 2.9.1+cu128、KT 0.6.2.post4、flash-attn 2.8.3。

模型路径：`/data1/models/Qwen3-30B-A3B`。MMLU 输入默认使用 `/home/linke/nano-vllm-moe-unified/results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl`；另两数据集使用 `/data1/datasets` 入口。下列命令使用 GPU2、CPU64–96、KT16；换 GPU 或 CPU affinity 后必须同步重跑对照。

全量三数据集脚本默认 MMLU-Pro validation 70 条、MT-Bench 80 条、HumanEval 164 条，每请求强制生成 512 tokens。**这三组完整运行尚未执行，仅验证过 dry run；本报告的性能数据来自上述较小 MMLU 工作量。**

### 12.2 显式运行当前配置

```bash
cd /home/linke/nano-vllm-moe-cache-update

# 顺序运行全部三个数据集。
bash scripts/bench_qwen_cache_update_20260912.sh \
  qwen_cache_update_packed_slab_snapshots_incremental

# 或逐个运行。
bash scripts/bench_qwen_cache_update_20260912.sh \
  qwen_cache_update_packed_slab_snapshots_incremental mmlu_pro
bash scripts/bench_qwen_cache_update_20260912.sh \
  qwen_cache_update_packed_slab_snapshots_incremental mt_bench
bash scripts/bench_qwen_cache_update_20260912.sh \
  qwen_cache_update_packed_slab_snapshots_incremental humaneval
```

上面“全部”与“逐个”是两种调用方式，无需重复执行两套。默认输出为 `results/qwen_cache_update_20260912_<UTC>/<profile>/<dataset>/`，包含实际配置、逐请求结果、profile、warmup prior 等。入口固定 KV cap25，资源不足以提供该容量时失败。它测 TPOT，不执行答案质量评测。

短实验建议沿用历史窗口，便于快速筛查：

```bash
QWEN_BENCH_NUM_SAMPLES=8 QWEN_BENCH_SAMPLE_OFFSET=16 \
QWEN_BENCH_OUTPUT_TOKENS=128 \
bash scripts/bench_qwen_cache_update_20260912.sh \
  qwen_cache_update_packed_slab_snapshots_incremental mmlu_pro

# 只检查命令配置和数据集 case，不创建模型，也不检查实际 KV 容量。
bash scripts/bench_qwen_cache_update_20260912.sh --dry-run \
  qwen_cache_update_packed_slab_snapshots_incremental
```

可用 `CUDA_VISIBLE_DEVICES`、`QWEN_BENCH_CPU_LIST`、`QWEN_BENCH_PYTHON`、`QWEN_BENCH_OUTPUT`、`QWEN_BENCH_KV_BLOCK_CAP` 和 `QWEN_BENCH_MMLU_PATH` 指定资源或输入。结果比较必须记录这些改变，128-token 短实验与 512-token 全量结果不能混比。

### 12.3 与历史最优直接 ABBA

历史冻结 checkout 为 `/home/linke/nano-vllm-moe-cache-historical-baseline` 的 `ddceb33`，生产源码与 `31e8c0c` 相同。wrapper 自动分配的 KV 必须通过 25-block 检查，不能为凑数修改冻结版本。

以下输出目录必须尚不存在：

```bash
cd /home/linke/nano-vllm-moe-cache-update
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 2 --cpu-list 64-96 --kv-block-cap 25 \
  --control historical_best \
  --profiles qwen_cache_update_packed_slab_snapshots_incremental \
  --repeats 2 --num-samples 8 --sample-offset 16 \
  --output experiments/cache_update_optimization_20260911/report_historical_abba_new
```

若评估单项实现，应另用 `--control baseline` 或明确的父 profile 做消融；历史比较仍需保留。单独运行一次三数据集脚本不自动构成公平对照。

harness 保留源码/配置 hash、实际 KV、命令与资源记录，执行新鲜 ABBA。控制漂移超过 5% 或资源 guard 无效的结果不进入收益结论，并保留失败原始记录。主机出现其他任务时，在同设备和 CPU 设置下重新配对运行；不能只重测候选或挑选最快一次。

## 13. 源码与证据索引

以下索引用于定位实现和复算，不替代本文的机制与结论说明。链接相对仓库目录，版本依据为本报告首页记录。

| 内容 | 文件 |
|---|---|
| 当前完整 profile | [qwen_cache_update_packed_slab_snapshots_incremental.toml](../../configs/experiments/qwen_cache_update_packed_slab_snapshots_incremental.toml) |
| Qwen auto 与全局默认 | [qwen3-30b-a3b.toml](../../configs/models/qwen3-30b-a3b.toml)、[config](../../nanovllm/config/__init__.py) |
| draft 入口与 segment 调度 | [model_runner.py](../../nanovllm/engine/model_runner.py) |
| verify segment 边界 | [verify.py](../../nanovllm/engine/execution/cudagraph/verify.py) |
| worker、早发布及 lease 完成 | [prefetch_wiring.py](../../nanovllm/engine/prefetch_wiring.py) |
| 来源、round、候选安装、victim | [predictive.py](../../nanovllm/expert/prefetcher/predictive.py) |
| 分数、history 与有序查询 | [indexes.py](../../nanovllm/expert/prefetcher/indexes.py) |
| 对象复用与增量顺序 | [candidate_snapshot.py](../../nanovllm/expert/prefetcher/candidate_snapshot.py) |
| H2D、预算、drain 与 publication | [base.py](../../nanovllm/expert/prefetcher/base.py) |
| 权重槽位、fence、D2D 与 LUT | [cache.py](../../nanovllm/expert/cache.py) |
| packed/slab 加载与视图 | [cpu_weights.py](../../nanovllm/expert/cpu_weights.py)、[heterogeneous_loader.py](../../nanovllm/utils/heterogeneous_loader.py) |
| metadata collect 与 C 附加 | [runtime_meta.py](../../nanovllm/expert/runtime_meta.py) |
| GPU causal C | [reroute_confidence.py](../../nanovllm/expert/reroute_confidence.py) |
| Dynamic K 与完整 step 计时 | [spec_engine.py](../../nanovllm/engine/speculative/spec_engine.py) |
| benchmark 入口 | [bench_qwen_cache_update_20260912.sh](../../scripts/bench_qwen_cache_update_20260912.sh) |
| ABBA harness | [run_comparison.py](../../experiments/cache_update_optimization_20260911/run_comparison.py) |
| 逐调用归因与 32 份 profile hash | [analyze_historical_attribution.py](../../experiments/cache_update_optimization_20260911/analyze_historical_attribution.py)、[归因 JSON](../../experiments/cache_update_optimization_20260911/historical_incremental_attribution_20260913.json) |
| C 附加微测 | [benchmark_reroute_attachment.py](../../experiments/cache_update_optimization_20260911/benchmark_reroute_attachment.py)、[结果](../../experiments/cache_update_optimization_20260911/reroute_attachment_microbench_20260913.json) |

完整历史 ABBA payload 与逐文件 SHA-256 manifest 位于 `experiments/cache_update_optimization_20260911/archives/idle_gpu2_historical_incremental_abba_20260913_r1.tar.gz` 及同名 `.tar.manifest.json`。CUDA 诊断归档为同目录 `historical_incremental_cuda_attribution_20260913_r2.tar.gz` 及 manifest；诊断 r1 因旧类缺少新 helper 在模型创建前失败，修复适配后重跑，未按性能筛选 trace。

旧 24.257 ms 记录位于 `/home/linke/nano-vllm-moe-h2d-analysis/experiments/baseline_recovery_20260911/comparison.json`。原测量保存的配置与历史重放仅通信端口不同；冻结提交与原测量保存源码有少量格式/import 和 publication 计时差异，已归档 diff，因此不将其声称为逐字节相同副本。

可交叉查阅的专题文档：[权重/LUT 修复](../optimize_ops/cache_update_correctness_fix_20260911.md)、[metadata 实现与消融](metadata_pipeline_optimization_20260912.md)、[历史基线复核](historical_baseline_recheck_20260913.md)、[历史版本直接性能归因](historical_attribution_20260913.md)。
