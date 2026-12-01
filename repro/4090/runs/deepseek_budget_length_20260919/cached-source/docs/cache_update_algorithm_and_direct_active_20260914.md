# Cache update 完整流程、算法与 direct-active 讨论

本文描述 `qwen_dynamic_k_cache_update_adaptive_budget` 当前的 **MoE expert 权重缓存**更新流程。这里的 cache 指 GPU expert-weight cache，不是 KV cache。

## 1. 当前系统形态

Qwen3-30B-A3B 有 48 个 MoE 层，每层 128 个专家。修改前基线的 GPU active cache 按 profile 分配共 1,920 个 slot，平均每层 40 个；每 12 层组成一个 segment，共 `S0..S3` 四段。最终 direct-active 配置删除每层两个 staging slot，并把同样的 864 MiB 权重显存投入 active cache：总容量变为 2,016，平均每层 42 个。运行时沿 `S0→S1→S2→S3→S0` 循环，在计算当前段时预取下一段。

每层 cache 的关键状态如下：

- `gate_up_buffer`、`down_buffer`：计算 kernel 真正读取的 active 权重；两者是独立连续张量。
- `expert_to_slot_lut`、`slot_to_expert_lut`、`cached_expert_mask`：GPU graph 每次 replay 使用的映射。
- CPU 镜像映射、`last_access_step`、`access_count`：候选过滤和 LRU 选 victim 使用。
- `active_slot_pending_expert`、`slot_generation`：防止同一 slot 被重复预约，并拒绝过期 ticket。
- baseline 的每层两个 packed staging slot：每个可容纳一个完整专家。Qwen 单专家为 9 MiB，因此固定 staging 共 `48×2×9 MiB = 864 MiB`。最终配置的 staging 数为 0。

## 2. 端到端流程

```mermaid
flowchart LR
    A[Draft / Verify 路由元数据] --> B[异步 D2H 到 pinned buffer]
    B --> C[worker 更新候选索引]
    C --> D[构建不可变 segment snapshot]
    D --> E[原子安装最新 snapshot]
    E --> F[当前 segment 边界]
    F --> G[先发布当前目标段的到期 ticket]
    G --> H[记录 compute fence 和预算上下文]
    H --> I[选择下一 segment 候选]
    I --> J[预算过滤 + victim 选择 + slot 预约]
    J --> K[transfer stream 等待 source fence]
    K --> L[H2D 直接写目标 active slot]
    L --> M[下一 segment 边界等待 ready event]
    M --> N[更新 CPU 映射并 fused 更新 GPU LUT]
    N --> O[replay 目标 segment graph]
    O --> P[记录 compute / transfer 反馈]
    P --> H
```

### 2.1 收集路由信号

Prefill 和 verify 是 ground truth，会更新 `last_access_step`、`access_count` 和历史候选。Draft route 是预测信号，只更新 draft 候选，**不会污染 ground-truth LRU**。

当前每层选择一个最新可用来源：

1. 本轮该层已有最新 draft snapshot：用 `draft_live`；
2. 否则有 verify history：用 `verify_history`；
3. 否则用 prefill history。

同一候选再次出现时，分数和次数按 `0.9` 衰减后累加；超过 64 step 的候选失效。候选优先级为：

```text
priority = confidence × (source_weight × score_sum + 0.1 × activation_count)
           - 0.02 × age

source_weight: draft=1.5, verify=1.2, prefill=1.0
```

Draft 的 `confidence` 来自 reroute 后 route 的可信度；verify/prefill 的 confidence 为 1。

元数据 worker 只在短临界区复制输入和安装结果。排序、复制候选等工作在 runtime lock 外进行；未变化候选直接复用，变化候选增量排序，最后按 `epoch + sequence` 原子安装。过期轮次不能覆盖新 snapshot。

### 2.2 在 segment 边界建立安全窗口

进入 segment `s` 时，计算流依次执行：

1. 发布所有目标层属于 `s` 的 ticket；未完成的 ticket 通过 CUDA event 把 wait 排进计算流，不做 host synchronize。
2. 在计算流记录 boundary event；所有 transfer stream 等待该 event。
3. 把 `(phase, bucket, s)` 设为当前预算上下文。
4. 选择目标段 `(s+1) mod 4` 并提交预取。

Draft 在当前 graph replay 入队前提交 H2D；verify 的当前配置在 replay 已入队后提交。两种方式都让当前段计算与下一段 H2D 重叠。`S3→S0` 也安全，因为同一 forward 的 S0 已经计算完。

### 2.3 计算本次传输预算

Warmup 测量单专家 packed H2D 时间 `H₀`、publication D2D 时间 `P₀`，并为每个 `(phase, bucket, segment)` 测量计算时间 `C`。之后 `C` 以 `alpha=0.2` 做 EMA。

Draft 的等价容量近似为：

```text
capacity_draft ≈ floor(r_draft × C / (H₀ + P₀))
r_draft = 0.45
```

最后还受 `draft max=3`、`prefetch_step_budget=32` 和 `max_inflight=48` 限制。

Verify 使用在线反馈修正：

```text
window = max(0, 0.8 × C - launch_ema) × multiplier
capacity_verify = floor(window / (H_ema + P₀))
```

提交循环同时计算 host 已用时间、已排队 DMA、下一专家 H2D 和逐专家 publication 成本；当前 graph 已结束或预计超过 window 时立即停止。实际 transfer 完成后更新 `H_ema` 和 `launch_ema`。超过 deadline 0.05 ms 时，`multiplier *= 0.8`，最低 0.25；连续四次满容量且按时完成后增加 0.05，最高 1.0。Verify 还受 `max=32` 和全局 inflight 上限限制。

### 2.4 候选过滤和 victim 选择

候选按 `(-priority, layer, expert)` 排序，并依次过滤：已 resident、已 pending、已 inflight、无 CPU 权重、非正分数和 TTL 过期项。

当前 admission policy 是 LRU：

1. 有空 slot 时先用空 slot；
2. 跳过 pending slot；
3. 从其余 slot 选择 `last_access_step` 最小的专家；
4. 本轮刚预取的专家受 round protection，直到 verify 到达该层；若所有可用 slot 都受保护，允许 fallback，避免预取完全停住。

### 2.5 baseline staging 写入与发布

当前 baseline 的预约不会改旧 LUT：

1. 预约 active victim 和一个 staging slot，记录 generation；
2. 把 packed CPU 专家一次 H2D 写到 staging；旧 active 权重和 LUT 仍可读；
3. 到目标段边界，计算流等待 H2D ready event；
4. `gate_up`、`down` 分别 D2D 到 active slot；
5. 更新 CPU 映射，然后用 fused LUT kernel 同时撤销旧专家并发布新专家；
6. D2D consumer event 完成后才释放 staging。

因此，每层两个 staging slot 最多支持两个尚未完成 publication 的更新；12 层目标段的理论硬上限是 24 个，低于 verify 配置的 32。当前计数器把 staging 满和 active pending 都记为 `skipped_by_pending`，诊断时需要结合 reservation 状态判断。

把 staging 数设为 0 在旧路径中也不等于真正直写：旧实现会为每个 inflight ticket 临时分配 private GPU buffer，仍然执行 H2D→D2D，并在 KV sizing 前预留最坏情况显存。

## 3. Draft route 能否用于计算时间预算

可以，而且方向是对的。当前 draft route 已参与候选选择和 confidence，但**没有进入当前轮的 segment 计算时间预测**；预算主要使用 `(phase,bucket,segment)` 的历史 EMA。Dynamic K 的 route-conditioned verify-cost 模型则预测整次 verify，用于选择 K，不能直接把它的总时间当成单个 segment 的 overlap window。

建议复用其方法，单独训练或在线更新 per-segment 预测器：

```text
x_seg = [token_count,
         gpu_route_count,
         cpu_route_count,
         weighted_cpu_route_count,
         unique_cpu_experts,
         reroute_gap,
         phase, bucket, segment]

C_hat_seg = max(C_floor, base[phase,bucket,segment] + beta · x_seg)
window = ratio × C_hat_seg - launch_guard
capacity = floor(window / measured_update_cost)
```

这样可在 route 较重时多搬，在 route 较轻时提前收缩；真实 boundary→graph-end 时间继续作为监督和安全反馈。实现时应保留 EMA fallback，并对冷启动、缺失 route、预测残差使用下置信界，避免过估窗口。

复用前需要修正一个现有信号语义：SVIP 路径在更新 verify-cost learner 的 `latest_reroute_overlap` 时写入的是 `route_factor`，而 `reroute_gap_work` 按 `1-overlap` 解释该字段。两者相关但不等价；应先传递真正的 overlap，再把该特征用于 cache budget。

## 4. 为什么 segment-safe 时可以不用 staging

用户提出的判断成立：已知接下来计算哪个 segment 后，只要严格控制物理写入和 LUT 发布的顺序，staging 不是正确性的必要条件。

全部直写必须同时满足：

1. 当前计算段与目标 slot 所属层范围不相交；
2. 目标段旧权重的所有 reader 都排在 source boundary 之前；
3. transfer stream 等待该 boundary；
4. 目标段计算流等待对应 ticket 的 ready event；
5. H2D 完成后才更新 LUT，LUT 更新又先于目标 graph；
6. 同一 slot 只有一个 generation 有效；
7. 已开始 H2D 的 ticket 若取消，必须等待 DMA 后使旧映射失效，因为旧物理权重已被覆盖。

“停止后续传输”本身不够；关键是等待**这个 slot 对应的 ready event**。后面的无关传输可以继续排队，不需要全局停流。

本次新增的 segment-safe 状态机如下：

```text
reserve:
  保留旧 LUT/CPU mapping
  slot.pending = new_expert
  slot.generation++

source boundary:
  transfer.wait(boundary)
  H2D gate_up -> active.gate_up[slot]
  H2D down    -> active.down[slot]
  record ready

target boundary:
  compute.wait(ready)
  删除旧 host mapping，安装新 mapping
  fused LUT: evict(old), map(new -> slot)
  clear pending
  replay target graph
```

传输期间 LUT 仍指向旧专家，但调度规则保证此时不存在合法 reader；到目标段时，LUT 和物理权重一起切换到新版本。

新增两个实验模式：

- `empty`：只有 victim slot 为空时直写，其余更新仍走 staging。
- `all`：所有 cyclic next-segment 更新走 segment-safe 直写，可把 staging 配为 0。

## 5. 保留 1/2 个 staging 但不限制传输数是否可行

分两种实现看：

**保持当前“到目标边界才 D2D”语义时不可行。** 一个 staging buffer 在旧 ticket 的 D2D consumer 完成前不能被下一次 H2D 覆盖，因此 1/2 个 buffer 必然仍是同时 outstanding ticket 的硬上限。

**改成全局 relay buffer 时可行：**

```text
H2D packed -> staging
D2D staging -> segment-safe active slot
立即记录 ready 并允许 staging 被下一 ticket 复用
目标边界只 wait ready + 更新 LUT
```

单 transfer stream 可用 stream ordering 安全地串行复用一个 buffer；它跨 48 层共享，不属于任何 layer cache，也不限制一轮的 ticket 总数。两块 buffer 在单流上不能增加并发；多流时才可能有意义，并且需要每块 buffer 的 consumer event。relay 仍会提前覆盖 active 权重，因此需要与 direct-active 完全相同的 segment-safe 条件，而且多了一次 D2D。

另一个简单方案是 hybrid：有空 staging 时走原路径，staging 满时回退到 segment-safe direct active。这样 staging 只作优化 buffer，不再决定提交上限；但两套 publication 生命周期会增加实现和诊断复杂度。

## 6. 测试结果与最终选择

测试环境为同一张空闲 RTX 4090 GPU0、batch=1、相同 38-token prompt 和 64-token 输出、temperature=0、共同 KV cap=25。每个主配置运行三个请求。CPU affinity 64–96 触发了 KT runtime 的“受限 affinity 性能较差”警告，因此这些数字只用于快速看方向，不作为正式性能门槛。

| 配置 | staging/层 | 平均 TPOT | 相对 baseline | 提交/跳过 | 原始 KV blocks | 权重检查 |
|---|---:|---:|---:|---:|---:|---:|
| baseline staging | 2 | 24.239 ms | — | 4,127；pending skip 369 | 60 | 通过 |
| 仅空 slot 直写 | 2 | 24.187 ms | -0.21% | 额外 1-request 观测：直写 0、deferred 1,489 | 60 | 通过 |
| 全部 segment-safe 直写，40 active/层 | 0 | 23.577 ms | -2.73% | 直写 4,242；pending skip 0 | 96 | 通过 |

“空 slot 直写”没有实际触发，因为模型初始化后 active cache 已填满。它能覆盖冷启动或显式留下空洞的场景，但不能解决 steady-state staging 上限。

40-slot 直写短测释放了 864 MiB staging，未把显存转投 active cache 时，原始 KV 容量从 60 增到 96 个 24-MiB block。最终配置把这 864 MiB 全部转投 active cache，使容量从 1,920 增到 2,016 个专家 slot；原始 KV blocks 为 61，仍不低于基线 60。

另做了 9-MiB Qwen 专家的 200 次传输微基准：

| 路径 | median GPU time | median host enqueue |
|---|---:|---:|
| packed H2D only | 0.3568 ms | 0.00394 ms |
| 两次 H2D 直接写 active | 0.3584 ms | 0.00745 ms |
| packed H2D + 两次 D2D | 0.3708 ms | 0.01253 ms |

直接写虽有两个 H2D API 调用，但总 GPU 时间仅比 packed H2D 多约 0.0016 ms，并比完整 staging 路径少 3.34%。

随后实现了真正跨层共享、循环复用的 1-buffer 和 2-buffer relay 原型。每个 ticket 在同一 transfer stream 上连续排入 `H2D(relay)→D2D(active)`，所以 buffer 数不限制累计提交数。端到端筛选和长测结果如下：

| 配置 | active slots 总数 | 请求数 | 平均 TPOT | 去首轮平均 | 相对最终直写 | 权重检查 |
|---|---:|---:|---:|---:|---:|---:|
| 修改前 staging 基线 | 1,920 | 10 | 24.083 ms | 24.016 ms | +7.08% | 126,720 项通过 |
| 最终纯直写 | 2,016 | 10 | **22.492 ms** | **22.325 ms** | — | 133,056 项通过 |
| 全局 1-buffer relay | 2,016 | 10 | 23.285 ms | 23.313 ms | +3.52% | 133,056 项通过 |
| 全局 2-buffer relay（筛选） | 2,016 | 3 | 23.244 ms | 23.141 ms | 筛选值 | 133,056 项通过 |

最终纯直写相对修改前基线降低 TPOT 6.61%；去掉首轮后降低 7.04%。所有运行结束时 pending transfer 和 feedback 都为 0。1-buffer 的早期三次筛选曾得到 22.161 ms，但 10 次长测未复现；结合微基准和单流依赖关系，可确认 relay 的额外 D2D 是负收益。按 fallback 原则，最终代码已回退 1/2-buffer 运行路径，只在实验结果中保留记录。

回退 buffer 代码后又以最终源码运行三次冒烟，TPOT 为 24.320/22.228/21.568 ms，均值 22.705 ms；3,856 次提交全部走 segment-safe active，deferred/staging 提交均为 0，133,056 项权重检查通过。这确认回退没有改变直写正确性或性能方向。

这两个 direct-active 实验配置有意沿用 baseline 的预算标定，以隔离“传输目的地”这一变量。因此 `all` 当前仍按 `H₀+P₀` 预留已经不存在的 D2D publication 成本，属于保守估计。后续可按模式测量“两次 H2D + LUT”成本；这可能继续增加可安全提交的专家数。

原始结果位于 `experiments/prefetch_pipeline/direct_active_cache_update_20260914/quick_r1/`、`quick_r2/`、`relay_screen/` 和 `final_compare/`。最终配置是 `all + staging=0 + 平均42 active slots/层`。它已提升为 RTX 4090 上 Qwen3-30B-A3B 的 `auto` 模型默认值；`generic` 仍保持原 staging 路径，便于不具备 segment fence 条件的模型安全回退。`qwen_dynamic_k_cache_update_adaptive_budget` 和 `qwen_dynamic_k_cache_update_direct_empty` 显式保留旧 staging/cache 容量，继续提供可复现对照。
