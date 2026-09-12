# Metadata worker 与已发布候选：优化机制及验证边界

本文聚焦 metadata 路径；全部 TPOT 结果及环境约束见
[idle_recovery_20260912.md](idle_recovery_20260912.md)。代码按独立选项启用，新增选项默认关闭。

## 当前证据

- r4 首个已完成 ABBA 的四次运行中，所有 draft_live 成功提交来自 previous draft call；
  current/older/future 均为显式记录的 0。各次 previous 数量分别为 5861、5588、3861、7145。
  此组首尾 TPOT 对照漂移 9.43%，不用于收益结论；这些来源计数只描述实际执行的时序。
- 普通 cyclic 路径在没有当前 round 的 draft snapshot 时，本来就会使用 verify history。
  候选发布与预取提交共享 runtime 锁，所以未等待新 metadata 的完成事件，并不代表
  主线程无法被 metadata 工作间接阻塞。
- 原 Nsight 诊断中 metadata D2H busy 约 2.2–3.3 ms，而提交返回到 DMA 启动均值
  约 5.6–6.0 ms/次。排队和生产者依赖是必要诊断对象，不能把后者当成 PCIe 小包传输时长。
  各 DMA 可等待同一个前置条件，不能逐个相加为关键路径。

因此稳态 draft 的设计目标是立即消费上一份完整候选；轮首则关注上一轮 verify history
何时真正可用。统计吞吐、取锁等待、host buffer 复用等待与 GPU 数据依赖要分开测量。

## 实现的发布和消费流程

```mermaid
flowchart TD
    M[metadata D2H 完成] --> C[collect 成为独立 CPU 数据]
    C --> U[锁内更新 canonical 观测并捕获版本]
    U --> B[锁外克隆或复用候选并构建静态顺序]
    B --> V[锁内检查 epoch / sequence 并替换完整视图]
    V --> S[已发布候选视图]
    S --> Q[draft / verify 边界立即查询]
    Q --> K[冻结资格并按预算取候选]
    K --> R[实时复查缓存和 pending 后 reservation]
    R --> H[H2D 到 staging / private storage]
    H --> W[消费边界建立 ready 依赖]
    W --> D[compute stream 上 D2D 再发布 LUT]
    D --> G[后续 graph reader]
    V --> A[完成 GT / controller / diagnostic 统计]
    A --> L[释放 metadata host lease 并减少 outstanding]
    S -. 新版本构建时继续读取旧视图 .-> Q
```

`predictive_candidate_snapshots` 保留一份完整已发布的 segment view。worker 构建下一版
时，主线程仍可查询旧 view；短暂锁内一起替换 candidate data、顺序和 readiness version。
新 round 清除 draft view 并改变 epoch，旧 round 的 prepared 结果不能装回；segment
sequence 拒绝较旧的安装结果。空/all-hit 的 snapshot 也推进 readiness。

此方案没有把所有 CPU 工作移出锁：canonical 观测更新、GT 计数等仍有必要的临界区，
锁外 Python 构建也可能争用 GIL。是否改善主线程进度以正式 profile 和 TPOT 为准。

`predictive_metadata_early_publish` 让 draft 与 verify 的必需候选先于后续统计发布；
主机 buffer 的 lease 和 worker outstanding 仍等全部统计完成才释放，控制器的
消费/完成边界未提前。旧 `predictive_verify_history_early_publish` 继续作为独立历史选项。

## 年龄、增量观测与少量候选

当查询步 t 不早于 observation step t_e 时，原优先级可写为：

`p_e(t) = C_e * (source_weight * score_sum + count_weight * count) + age_penalty * t_e - age_penalty * t`

最后一项对全部 expert 相同。原 bounded index 已利用这个静态排序公式；新增 streaming
路径让 draft 也复用该顺序，而不再每次重新收集和全量排序。TTL 与正分门槛在取用时
检查，时间推进不要求重建排序。未来 observation step 的诊断调用回退到 clamped-age
排序，正常执行只使用已经完成的观测。

`predictive_candidate_streaming` 对已选 source 的有序流作小规模 merge，提交预算
耗尽即停止。候选被 admission 拒绝后继续取下一项，避免固定过小的 top-k 导致预算
本可使用却被过早截断。资格在一次查询开始时冻结，防止本轮驱逐把原本 resident 的
expert 新增到同一批候选；最终 reservation 前仍做实时资格检查。

resident 资格已有 `expert_to_slot` 字典增量维护；pending 每层仅收集一次，避免对每个
候选扫描所有槽位。`predictive_snapshot_reuse_unchanged` 进一步复用旧 view 中尚未被
新观测更新的独立 candidate 值，减少全量 Python 对象复制。其前提是 canonical 每次
预测字段更新都会写 last_seen_step；已发布值不能被后续观测原地修改。

`predictive_history_retain_residents` 取消 verify/prefill 入索引时的
cached/pending 过滤。驻留不是“没有历史观测”的理由；保留观测后，expert 被驱逐或
pending 取消时即可重新成为候选。消费时的过滤和实际提交检查保留。该选项改变策略，
需独立验证新增信息是否值得更大的索引和可能更多的传输，尚不能由机制直接推断收益。

## CPU 微测说明

| 工作 | 原路径 | 候选 | 解释 |
|---|---:|---:|---|
| 12 层更新后取前三候选 | 1844 µs | 1190 µs | 一次更新一次查询，混合 draft/history |
| 其中查询 | 691 µs | 43 µs | 复用已有顺序并按需取用 |
| 每层更新 8 专家的 snapshot publisher | 2317 µs | 960 µs | 复用未变候选，含 capture/build/install |
| 每层更新 32 专家 | 2356 µs | 1291 µs | 同上 |
| 每层更新 64 专家 | 2381 µs | 1707 µs | 同上 |

128 个候选取前四，Python sort、Python heap、已有 NumPy array、临时转换后再选，
分别约 15.2 / 12.9 / 7.2 / 27.3 µs。连续数组已经存在时有优势；每次从 Python 对象
新建数组则可能抵消收益。当前使用已有顺序的小型 merge，没有把全量 Python heap
当作必然更快，也没有把 tie 不稳定的 argpartition 直接作为等价排序替代。

以上都是 CPU 微测，不代表模型 TPOT 加速。三个完整 Qwen slab/backfill/snapshot
探针累计检查 135,028,480 个采样权重字与 32,546,304 个 LUT 项，全部零不一致；
这些是正确性诊断，开启额外检查后的延迟不进入性能比较。

## 消融与判定

已记录串行运行计划 `candidate_ablation_plan_20260912.json`：slab、streaming、lazy rank、
backfill、target wait、early publication、snapshot build、admission prune 分别配对。
后两项使用相邻配置作为控制，分开估计提前发布与锁外准备的效果。

需同时看 TPOT、接受 token / draft / verify 次数、实际 source generation、latest verify
layer/expert 比例、worker 和主线程取锁等待、host buffer 复用等待、H2D 发布 bytes。
只在 metadata 自身更快、或只在 acceptance 更高时，不宣告性能改善。每个候选必须
通过新鲜 ABBA 的源文件、配置、KV、GPU/CPU 和 drift 检查；最终配置另用独立的
32 个 prompt 窗口确认，避免在原 8 prompt 多次筛选后直接宣称最优。
确认窗口为 offset 24、索引 24–55；筛选窗口为 16–23，互不重叠。输入 validation
JSONL 实际共 70 条，最初计划文字中的 offset 48 会不足 32 条，已在任何确认运行
启动前纠正；已执行的筛选实验及原始计划副本保持原样。

r4 的 lazy rank 单项为 24.971→24.053 ms/token（+3.68%，95% prompt CI
[+0.44%, +6.80%]），是待扩大样本确认的候选。history backfill 为 +0.41%，区间
跨零；streaming 因 control drift 9.43% 被排除。后续的有限计划保存在
`history_ablation_plan_20260912.json`：先验证复用快照和保留 history 的完整 Qwen
权重/LUT，再重跑 streaming、单测 snapshot reuse，以及在 lazy rank 上分开测
history retention / backfill。每个步骤均有独立的新鲜对照，不直接累计单项加速。

streaming 第二次完整 ABBA（`idle_gpu2_streaming_abba_r2`）通过全部检查：
24.445→24.968 ms/token，-2.14%，95% prompt CI [-5.59%, +0.97%]，control drift
0.17%，没有收益证据。draft rank 约 1.162→0.183 ms/call，同时候选的实际 cursor
工作约 202 ms/8 请求（跨 draft/verify）；不能只读旧 rank timer。published
127.125→120.212 GiB，verify CPU route fraction 17.94%→19.64%，CPU expert
57,746→62,084.5。两侧平均 verify calls 均为 292、accepted tokens 均为 724；
仍不能把路由/时机变化简化成某一个累计计时的变化。

early publication 独立 ABBA 为 24.919→24.676 ms/token（+0.98%，95% prompt CI
[-2.50%, +3.91%]），control drift 3.03%，协议检查均通过。实际 draft 中 verify
history 最新 layer 比例约 40.0%→36.2%、最新 expert 比例 27.8%→25.4%；此组未显示
消费新鲜度稳定提高。生成轨迹不同，因此这些是描述性比例，不能归因于一个 CPU
计时变化。early 路径的 `runtime_lock_hold_ms` 不包含前移的 `history_publish_ms`，
后者还含取锁等待；不能只比较前者，就声称 metadata 的全部持锁工作减少。

snapshot 的独立 ABBA 明确回退：24.461→31.170 ms/token（-27.43%，95% prompt
CI [-30.84%, -24.11%]），control drift 1.15%，各项检查通过。verify 候选克隆
约 196 万 / 236 万次，锁外 build 累计 7.95 / 9.21 秒；draft boundary 锁等待从
均值 135.7→57.7 ms，仍未弥补全部复制排序的成本。draft buffer reuse 等待从
105.7→449.0 ms，async turnaround 累计 35.65→62.37 秒；后者跨多份 handle
叠加，不能视为 8 请求的墙钟延迟。

snapshot 第一次候选运行出现 previous/current/older/future draft submit
2733/3/6/0，第二次为 1448/0/0/0。此前普通路径的全部 previous_call 计数不能
推广为所有配置恒定时序；版本化视图会容许继续消费旧的已完成版本。没有 future
信息，但 worker 变慢和发布时机变化需要同时检查，不能只看候选锁等待。
该 profile 同时启用了 snapshots 必需的 lazy canonical rank，避免 canonical
和发布 view 各排序一遍；此处比较的是完整 snapshot 实现，不能把差值称为纯锁开销。

后续两项独立 ABBA 均通过检查：

- unchanged object reuse：30.229→25.118 ms/token，+16.91%，95% prompt CI
  [+12.22%, +21.65%]，control drift 1.56%。verify 每次平均克隆约 4893→197 个
  候选，build 约 20.21→6.97 ms/verify call。相对的是全量 snapshot 父配置。
- incremental order：26.190→24.683 ms/token，+5.75%，95% prompt CI
  [+4.08%, +8.00%]，control drift 2.80%。verify build 总计约 2070→1407 ms/8 请求；
  draft host-buffer reuse 等待 496→179 ms。相对的是仅复用对象的 snapshot。

这些差值来自不同的新鲜对照，不能串联成一个总加速比。完整快照实现已在小样本
中恢复到 24–25 ms 范围，最终仍需对原始 cyclic 控制作独立样本确认。

跨 TTL 的补充审计还发现：旧 eager query 会删除部分过期项，而 cursor 只过滤
其可见性、保留累计；再观测时测试得到 1.0 与 1.688646 的不同分数。因此单次
查询/事务等价不能推广为长期 history 生命周期等价，既有 streaming/snapshot
结果包括这一策略差异。开发提交 `fd2fa3c` 增加默认关闭的观测时过期清理，相关
129 项 CPU 测试通过，现已由 `c0b1da3` 合入；其 Qwen probe 和独立 ABBA 记录在
`expiry_ablation_plan_20260912.json`，history 批次完整结束后才启动。

history retention r1 的最后一次对照前，GPU0 外部 PID 3298743 结束；前三次运行
记录该任务，最后一次为空。虽然 control drift 仅 0.68%，`same_external_gpu_jobs`
为 false，本组不用于性能收益判断。原始四次结果完整保留，新的独立 retention
ABBA 已追加到后续计划。无须也没有终止外部任务。

随后 retained-history + backfill r2 的 external-job signatures 均为空，但 control
25.835→24.321 ms，drift 6.04%，也被排除；新的完整 ABBA 已加入收尾计划。
最终集成检查 225 passed、20 subtests（15.28 s）；expiry 与 lazy+target-wait
两个 Qwen probes 累计 91,990,016 个采样权重字、22,159,872 个 LUT 项，零不一致。
模型源码冻结为 `c0b1da3`，性能实验继续保持关闭诊断探针。

观测时 expiry 的独立比较为 23.806→24.577 ms/token（-3.24%，95% prompt CI
[-6.31%, -0.49%]），control drift 3.61%，全部 guard 通过。verify build 1433→568 ms，
draft buffer reuse wait 220→52 ms，但 published 119.773→127.090 GiB，draft calls
832.5→859，最终 TPOT 回退。CPU route fraction 同时从 17.92% 降到 16.95%，说明
不能只按 CPU 工作、route 比例或传输量其中一项评价整机效果。expiry 保持关闭；
incremental 路径的 TTL 当前控制可见性，长期累计仍可在新观测时再次利用。

针对这一新证据，提交 `388fa0d`（开发提交 `a22cdc5`）增加仅重排变化项、合并旧有序流的独立选项，
在原 unchanged object reuse 上继续减少全量排序。CPU 12 层、每层变化 8 / 32 / 64
专家时，完整 publisher 中位数分别为 2417→585、2438→1071、2455→1706 µs。
首批 GPU 实验保持原源码直到全部结束；随后合入本项并开始 Qwen probe / ABBA。

组合边界：snapshot + history backfill 尚未实现合并顺序，现有配置校验会拒绝。
snapshot + admission prune 的候选顺序和 canonical admission 分数可能来自不同代，
不能沿用原单调拒绝证明；对此组合及 transfer-aware shadow 的新增启动校验已由
commit `183cf8a`（开发提交 `fd3ad38`）合入。当前所有正式 profile 均不使用这些组合。
H2D、D2D、LUT 与 storage lease 仍由已有 cache runtime 管理。最终合入后的相关
GPU/CPU 回归为 218 passed、20 subtests，源码 `388fa0d`；日志与 provenance 位于
`idle_gpu2_history_validation_r1/`，后续 metadata 实验继续冻结这份模型源码。

新增三个完整 Qwen probes（reuse / incremental / lazy+history+backfill）已完成：
累计 140,324,608 个采样权重字、33,965,568 个 LUT 项，均零不一致；每配置 2×32、
含实际 verify bucket warmup、KV25。原始 batch 为 `idle_gpu2_history_reuse_probes_r1`，
56 files、530,447 bytes 的压缩包与 SHA-256 manifest 已归档。探针时延不进入性能结论。
