# Conditioned SVIP Dynamic K on Reroute Signals 技术报告

日期：2026-09-14  
实现版本：`d41f003`（`feat: condition SVIP Dynamic K on reroute signals`）  
适用 profile：`configs/experiments/qwen_dynamic_k_cache_update_adaptive_budget.toml`  
当前状态：Qwen3-30B-A3B、batch size 1 的实验候选；两请求测试尚未证明 TPOT 超过固定系数 SVIP entropy

## 0. 阅读前先建立直观认识

### 0.1 这个算法解决什么问题

大语言模型通常一次只生成一个 token。Speculative decoding（推测解码）先用一个更便宜的
**draft 路径**连续猜若干 token，再用准确的 **target 路径**一次并行检查这些 token。检查通过的
token 可以直接成为输出；遇到第一个错误 token 时，target 路径给出正确 token，本轮结束。

本报告中的 `K` 就是“一轮先猜多少个 token”。例如 `K=4` 表示：

1. draft 路径依次猜 4 个 token；
2. target 路径一次计算 5 个位置，其中额外一个位置用于保证本轮至少产生一个正确输出 token；
3. 接受从第一个 draft token 开始的连续正确前缀；
4. 然后开始下一轮。

选择 K 存在两类相反的成本：

- K 太小会频繁启动 target verify，固定开销很难摊薄；
- K 太大时，一旦前面发生拒绝，后面已经计算的 draft token 都会浪费。

Dynamic K 的任务就是在每一轮生成过程中，根据当下 token 的不确定性、expert 替换程度、GPU
cache 状态和实际运行时间，选择这轮何时停止猜测并开始准确验证。

### 0.2 MoE、route 和 reroute 是什么

Qwen3-30B-A3B 是 Mixture-of-Experts（MoE，专家混合）模型。一个 MoE 层包含多个
**expert（专家子网络）**，但每个 token 只执行其中少数几个。模型中的 **router（路由器）**会为
当前 token 输出一组 expert ID 和对应权重。例如：

```text
router 原始选择 = {expert 3: 0.7, expert 8: 0.3}
```

这组“选择了哪些 expert、每个 expert 占多少权重”的稀疏概率分布称为 **route（路由）**。

本系统无法把所有 expert 同时放在 GPU。若 router 选中的 expert 不在 GPU cache 中，draft 路径
为了保持低延迟，可以把它替换为已经驻留的近似 expert。例如：

```text
router 原始 route = {expert 3: 0.7, expert 8: 0.3}
draft 执行 route  = {expert 3: 0.7, expert 5: 0.3}
```

把 expert 8 替换为 expert 5 的过程称为 **reroute（重路由）**。target verify 不接受这个近似，
它会重新计算并执行准确 expert。因此 reroute 越大，draft 输出与 target 输出不一致的风险通常越大。

### 0.3 三条信号分别回答什么问题

当前控制器同时使用三类信号。它们都与 route 有关，但回答的问题不同：

| 信号 | 易懂含义 | 用在哪里 |
|---|---|---|
| draft entropy | draft 对“下一个 token 是什么”有多犹豫 | acceptance 估计 |
| original/executed route gap | draft 为快速执行，实际替换了多少 expert 权重 | acceptance 估计；设计上也应进入 verify 成本估计 |
| runtime-cache miss | 原始 route 所需的 expert 有多少不在 GPU | 独立 acceptance guard、verify 成本估计和 expert 预取 |

第一条描述输出不确定性，第二条描述 draft 近似带来的模型偏差，第三条描述准确 verify 可能遇到的
硬件数据搬运压力。算法不会把它们当成同一个数。

### 0.4 `reroute_gap_work` 用一句话怎么理解

`reroute_gap_work` 是 verify 成本模型的一个**输入特征**。它不是一个额外 kernel、不是实际耗时，
也不是 token 接受概率。它试图用一个数表达：

> 即将验证的 token 数量很多，并且 draft 原始 route 与实际执行 route 相差很大时，本次 verify
> 可能暴露更多由 expert 路径差异引起的工作和成本变化。

它的定义是：

```text
reroute_gap_work
    = reroute 差异比例
      * 本次 verify 的 token 数
      * 信号新鲜度

    = (1 - reroute_overlap)
      * verify_tokens
      / sqrt(1 + signal_age)
```

例如原始 route 与执行 route 有 30% 不重合、verify 5 个 token、信号没有延迟，则：

```text
reroute_gap_work = 0.30 * 5 = 1.5
```

这个 1.5 没有毫秒单位。在线成本模型观察多轮真实 verify 时间后，才会学习“该特征每增加 1，
verify 时间通常变化多少毫秒”。

当前代码存在一个接线问题：计算该特征时收到的是恒等于 1 的 `route_factor`，而不是真实的
`reroute_overlap`，所以当前 profile 中实际得到：

```text
reroute_gap_work = (1 - 1) * verify_tokens * freshness = 0
```

这只让 verify 成本模型失去这一项输入；用于 Dynamic K acceptance 的真实 reroute risk、独立
runtime-cache guard，以及其余 CPU/cache miss 成本特征仍正常工作。第 6.3 节给出完整数据流。

### 0.5 术语与符号表

| 术语或符号 | 本报告中的含义 |
|---|---|
| token | 模型一次生成或验证的离散文本单位 |
| draft | 使用 cache-aware expert 替换的快速近似生成路径 |
| target / verify | 重新计算 hidden state 和 router、执行准确 expert 的验证路径 |
| speculative round | 连续 draft 若干 token，再统一 verify 的一轮过程 |
| K | 一轮中的 draft token 数；当前可选 1 到 9 |
| acceptance | draft token 通过 target 检查并保留 |
| rejection | draft token 未通过检查；它之后的 draft token 在本轮不可再接受 |
| MoE expert | MoE 层中的一个前馈专家子网络 |
| router | 为每个 token 选择少数 expert 并给出权重的网络 |
| route | expert ID 与归一化权重组成的稀疏分布 |
| reroute | draft 执行时用其他 expert 替换 router 原始选择 |
| overlap | 两个稀疏 route 共同拥有的概率质量，范围 0 到 1；越大越相似 |
| route risk / route gap | `1-overlap`，范围 0 到 1；越大表示 reroute 越强 |
| entropy，`H(q)` | draft token 概率分布的不确定性；概率越分散，entropy 越高 |
| `alpha_t` | 控制器预测第 t 个 draft token 被接受的概率代理，范围 0 到 1 |
| TV | total variation distance，两个概率分布差异的一种度量；对本报告的 route 有 `TV=1-overlap` |
| KL | KL divergence，衡量两个概率分布差异；当前代码中的 `KL_hat` 只是代理值 |
| cache | 当前已经驻留在 GPU、无需从 CPU 搬运的 expert 集合 |
| guard | 0 到 1 的保护乘数；风险高时降低 alpha，信号缺失时取 1 |
| factor | 代码中的乘数型信号；它可能由 overlap 除以阈值得到，不等同于原始 overlap |
| feature | 在线模型的一项输入变量，例如 `CPU miss 比例 × verify token 数` |
| work | 本报告中表示“比例 × token 数”的相对工作量，没有毫秒单位 |
| TPOT | time per output token，每产生一个实际输出 token 的平均时间，单位 ms/token |
| CUDA Graph bucket | 预先捕获的一种固定 batch/token shape；控制器只能选择已有 shape |
| EWMA | 指数加权移动平均，使近期耗时样本权重更大 |
| online | 边运行边更新，只使用当前时刻之前已经完成的观测 |
| prequential | 先预测、再看到真实结果、最后更新，保证评估不偷看当前结果 |
| ensemble | 同时维护多个简单预测器，并按历史误差组合它们 |
| Hedge | 根据累计损失为多个预测器分配权重的在线组合方法 |
| cold start | 尚无足够历史成本数据的启动阶段 |
| fail-open | 信号缺失时不施加额外惩罚，即 guard 取 1 |
| batch size | 一次并行处理的请求条数；当前 Dynamic K 只验证 batch size 1 |
| greedy decoding | 每步直接选择概率最高的 token，不随机采样 |
| sampling decoding | 按 token 概率随机抽样，可受 temperature、top-k、top-p 调整 |
| temperature | 调整 token 概率分布平坦程度的采样参数；越高通常越分散 |
| top-k / top-p sampling | 采样前只保留概率最高的 k 个 token，或累计概率达到 p 的最小 token 集合 |
| router top-k | MoE router 选出的 k 个 expert；它与 token sampling 的 top-k 不是同一概念 |
| softmax | 把任意 logits 转换成总和为 1 的概率分布的函数 |
| logits | LM head 为词表中每个 token 输出的未归一化分数 |
| hidden state | 模型在某一层为当前 token 维护的内部向量表示 |
| LM head | 把最后一层 hidden state 映射成全词表 logits 的输出层 |
| metadata | 主计算产生的辅助信息，例如 route、cache hit/miss 和 producer step |
| causal / 因果 | 当前决策只使用在它之前已经产生并完成的数据，不读取未来结果 |
| profile | 本文中若指配置，表示一组可复用参数；若指运行结果，表示耗时与计数诊断 |
| checkpoint | 训练后保存的模型参数文件；当前 acceptance 算法不需要它 |
| shadow | 只计算和记录、不参与实际 K 决策的对照信号 |
| calibration | 用 warmup 或实验数据把预测值与真实硬件行为对齐 |
| residual | 真实耗时减去基础预测耗时；在线成本模型要学习的剩余误差 |
| standard error | 根据已有样本估计“平均值还有多不确定”的统计量 |
| Brier score | 概率预测与 0/1 结果之差的平方均值；越小表示概率校准越好 |
| bias | 平均预测概率减去平均真实接受结果；正数表示总体偏乐观 |
| FP32 | 32 位浮点数，用于比低精度格式更稳定地计算概率和 entropy |
| kernel / backend | GPU 上的具体计算程序及其执行实现 |
| D2H readback | device-to-host readback，把 GPU buffer 中的小量结果复制到 CPU |
| graph capture | 预先记录一组 GPU 操作，之后以较低 CPU 启动开销重复执行 |

## 摘要

本文记录当前 Qwen self-speculative MoE 路径使用的完整 Dynamic K 算法。算法以
[SVIP](https://arxiv.org/abs/2411.18462) 的 entropy acceptance proxy 为出发点，但不再使用
对所有 token 固定的系数 `c`。本框架的 draft 与 target 共享同一套模型参数，结构性近似只发生在
draft MoE expert 的实际执行路由上，因此算法用“router 原始 route 与 draft 实际执行 route 的偏差”
构造逐 token 系数：

```text
c_t          = lambda * route_risk_t
KL_hat_t     = 2 * c_t * H(q_t)
alpha_base_t = clamp(1 - sqrt(c_t * H(q_t)), 0, 1)
```

其中 `route_risk_t` 是所有 MoE 层 sparse route total variation 的均值，`H(q_t)` 是 sampler
实际使用的 draft token 分布熵，当前 `lambda=1.25`。当 draft 没有改写 expert route 时，
`route_risk_t=0`，从而 `alpha_base_t=1`；只有 route 发生偏移时，entropy 才会降低预测接受率。

上述 base alpha 之后仍会施加独立、请求内因果的 runtime-cache guard。控制器不会直接用 alpha
阈值停止，而是在每个可执行的 CUDA Graph 边界上枚举全部更长 K，结合接受概率、实测 draft
成本、各 verify bucket 成本和 route-conditioned verify-cost correction，选择预测 TPOT 最低的
候选；若继续 drafting 的风险调整后 TPOT 不优于当前 K，则立即 verify。

算法不加载 acceptance predictor 或离线校准 checkpoint，也不使用历史 accepted-prefix 结果估计
下一轮 acceptance。历史数据只用于在线估计硬件成本及检查 route-conditioned cost model 是否比
基础成本模型准确。标准 verify 和 accept/correct 流程保持不变，因此 Dynamic K 只改变何时发起
verify，不改变 speculative decoding 的输出分布正确性。

## 1. 问题定义

一次 speculative round 先自回归生成 K 个 draft token，再用 target 路径并行 verify `K+1` 个
位置。K 太小时，verify 启动和固定成本不能充分摊薄；K 太大时，首次拒绝后的 draft token 都是
无效工作，还可能增加 CPU expert、传输和 CUDA Graph 成本。因此目标不是单独最大化接受率，而是
最小化每个实际输出 token 的时间：

```text
K* = argmin_K expected_round_latency(K) / expected_output_tokens(K)
```

当前 profile 允许每个整数 `K=1..9`，对应 batch size 1 下的 verify graph bucket `2..10`。
控制器只在这些已捕获 graph shape 上决策。

## 2. 本框架中的 draft/target 偏差来源

SVIP 原论文面向一般的独立 draft 模型 `q` 和 target 模型 `p`。本仓库的 Qwen self-speculative
路径只实例化一套模型，draft 和 verify 共享：

- token embedding、attention、normalization 和 LM head；
- router 参数；
- dense 层与全部 expert 参数。

两条路径的结构性差别是 MoE expert 的执行计划。router 首先给出原始 top-k expert 及权重；
draft 为避免访问未驻留的 expert，可以将 route 改写成 cache-aware 的实际执行 route；verify 则从
最后一个 accepted token 重新计算 hidden state 和 router，并执行精确 target expert 路径。

因此，在相同 hidden state 上没有 reroute 时，draft 和 target 的直接结构性差异为零。忽略不同
kernel/backend 的数值舍入，可写为：

```text
original route == executed route
=> draft computation == target computation at this position
=> q_t == p_t
=> KL(q_t || p_t) == 0
=> expected acceptance == 1
```

一旦早期 expert 被替换，expert 输出误差会进入后续 hidden state，并继续影响 attention、router 和
后续 expert 选择。因此“只有 expert 不同”描述的是干预起点，不表示偏差只局限在单层 expert
输出。当前 route risk 是这个干预的即时代理，没有完整建模跨层、跨 token 的误差传播。

## 3. 从 SVIP 到 route-conditioned SVIP

### 3.1 SVIP 的接受率下界

令 `q_t(x)` 和 `p_t(x)` 分别是给定当前 prefix 时 draft 与 target 的 token 分布。标准 sampling
speculative decoding 对 `x~q_t` 的期望接受概率为：

```text
beta_t = sum_x min(p_t(x), q_t(x))
       = 1 - TV(p_t, q_t)
```

由 Pinsker 不等式：

```text
beta_t >= 1 - sqrt(KL(q_t || p_t) / 2)
```

SVIP 用 draft entropy `H(q_t)` 近似不可在 drafting 阶段取得的 cross entropy，最终使用：

```text
beta_t_hat = 1 - sqrt(c * H(q_t))
```

这里论文中的 `c` 近似 `(gamma-1)/2`。本仓库配置项
`acceptance_model_free_entropy_gamma` 的数值实际对应这个 `c`，而不是论文中
`H(q,p)/H(q)` 的 `gamma`。

固定 `c` 对独立 draft/target 模型是可部署的全局近似，但对本仓库同模型 self speculation 存在
零点不匹配：即使没有 reroute，高 entropy 也会让 `1-sqrt(cH)` 小于 1，而此时模型结构上并没有
产生 draft/target 偏差。

### 3.2 Sampler entropy

draft forward 产生 logits 后，sampler 在 FP32 中计算实际 token 分布 `q_t` 的自然对数熵：

```text
H(q_t) = -sum_x q_t(x) * log(q_t(x))
```

- sampling 时，`q_t` 包含 temperature、top-k 和 top-p 过滤；
- greedy 时，实际采样分布是退化分布，无法表达模型不确定性，因此诊断熵使用 temperature=1 的
  原始 softmax 分布；
- 常见小 batch 路径直接计算 full-vocabulary softmax；超出临时张量阈值时按 4096 vocabulary
  chunk 累计 partition 和一阶矩，避免建立过大的 FP32 softmax workspace；
- sampler 已经得到 entropy 时直接复用，不启动第二次 full-vocabulary softmax。

固定系数 shadow 指标仍计算：

```text
alpha_entropy_shadow_t = clamp(1 - sqrt(0.2 * H(q_t)), 0, 1)
```

在当前 `reroute_entropy` 模式中，它只用于诊断和对照，不进入 K 决策。

### 3.3 原始 route、执行 route 与 overlap

对 draft token `t` 的第 `l` 个 MoE 层，记 router 原始 sparse distribution 为 `u_l,t(e)`，
draft 实际执行的 sparse distribution 为 `v_l,t(e)`。二者先分别归一化。实现按 expert ID 显式
匹配，所以 top-k 顺序变化不会被错误计为 reroute。

逐层 overlap 为：

```text
overlap_l,t = sum_e min(u_l,t(e), v_l,t(e))
```

对归一化离散分布有 `overlap_l,t = 1-TV(u_l,t,v_l,t)`。跨全部 L 个 MoE 层取均值：

```text
route_overlap_t = (1/L) * sum_l overlap_l,t
route_risk_t    = 1 - route_overlap_t
                = (1/L) * sum_l TV(u_l,t, v_l,t)
```

`v_l,t` 记录真实执行 route。即使没有显式 `DraftReroutePolicy`，底层 draft plan 通过 LUT 替换
cache miss expert 时也会被记录，避免把“没有显式 policy”误判为“没有 reroute”。

### 3.4 动态系数和 base acceptance

当前模式为 `acceptance_model_free_svip_mode="reroute_entropy"`。它保留 entropy 作为输出分布对
expert perturbation 的敏感度，用逐 token route risk 替代全局常数 `c`：

```text
c_t              = lambda * route_risk_t
KL_route_hat_t   = 2 * c_t * H(q_t)
                  = 2 * lambda * route_risk_t * H(q_t)
alpha_base_t     = clamp(1 - sqrt(c_t * H(q_t)), 0, 1)
                  = clamp(1 - sqrt(lambda * route_risk_t * H(q_t)), 0, 1)
```

当前 Qwen profile 使用 `lambda=1.25`。该值来自两请求快速筛选：它使第一版 trace 上的平均
动态 `c_t` 接近旧固定值 0.2，以便尽量分离“整体保守程度”和“逐 token 动态性”。它不是理论
常数，也没有被证明能让 `KL_route_hat_t` 上界真实 vocabulary KL。

该组合有四个直接性质：

1. `route_risk_t=0` 时 `alpha_base_t=1`，满足同模型路径的结构零点；
2. route risk 固定时，entropy 越高，alpha 越低；
3. entropy 固定时，reroute 越多，alpha 越低；
4. 只有高 entropy 与明显 reroute 同时出现时才产生强折扣。

因此它不把 entropy 解释成独立的拒绝原因，而把 entropy 解释成“当前输出分布对 expert
扰动可能有多敏感”。

### 3.5 与第一版 `reroute_kl` 的区别

实现保留三个 mode，便于消融和回退：

| mode | KL proxy | base alpha | 用途 |
|---|---|---|---|
| `entropy` | `2*c*H(q)` | `1-sqrt(cH(q))` | 原固定系数 SVIP |
| `reroute_kl` | `lambda*r^2` | `1-sqrt(lambda*r^2/2)` | 纯 route TV 第一版 |
| `reroute_entropy` | `2*lambda*r*H(q)` | `1-sqrt(lambda*rH(q))` | 当前方法 |

第一版 `reroute_kl` 在 `lambda=2` 时恰好有 `alpha_base=1-r=route_overlap`。GPU trace 表明
raw route TV 有动态范围，但单独预测 rejection 的能力弱于 entropy，因此当前方法重新加入
entropy，同时保留 `r=0 => alpha=1`。

## 4. 独立的 runtime-cache 因果 guard

route-conditioned SVIP 比较“原始 route 与 draft 实际 route”，用于估计准确性风险。
runtime-cache guard 比较“原始 route 所需 expert 与当前 GPU residency”，用于描述 target route
的驻留质量。两者含义不同，代码分别保存，不能用同一个 overlap 字段相互覆盖。

异步 runtime metadata 给出原始 route 中的 cached mass 和 total mass：

```text
cache_overlap_t = cached_mass_t / total_mass_t
cache_factor_t  = clamp(cache_overlap_t / route_floor, 0, 1)
```

当前 `route_floor=0.5`。因此 cache overlap 不低于 0.5 时不折扣，低于 0.5 时按比例下降。

metadata 可能晚于 producer draft step 到达。只有满足以下条件时才允许进入当前请求的决策：

```text
first_request_step <= signal_step <= observation_step
```

若信号缺失、来自前一请求或尚未完成，guard fail-open 为 1。当前 profile 使用
`acceptance_model_free_route_source="runtime_cache"`，所以最终逐 token alpha 为：

```text
cache_guard_t = sqrt(cache_factor_t)       # causal signal 可用时
cache_guard_t = 1                          # 否则
alpha_t       = clamp(alpha_base_t * cache_guard_t, 0, 1)
```

平方根延续已有 route guard 的软组合策略，避免相关的准确性风险和 cache 风险都以完整强度重复
计费。当前配置中 original-vs-executed reroute 已经进入 `alpha_base_t`，不会再通过 estimator 的
`route_factor` 乘第二次。

## 5. 从逐 token alpha 到期望输出量

设 batch 中第 `s` 条序列第 `i` 个 draft token 的条件接受率估计为 `alpha_i,s`。只有前 `i`
个 token 全部接受，第 `i` 个 draft token 才会成为输出，因此：

```text
P(first i draft tokens accepted) = product_(j=1..i) alpha_j,s
```

一个 speculative round 即使第一个 draft token 被拒绝，也会由 target 产生一个 correct/next
token。于是长度 K 的期望输出 token 数为：

```text
E[N(K)] = B + sum_(s=1..B) sum_(i=1..K) product_(j=1..i) alpha_j,s
```

当前仅验证 `B=1`。这是 K 规划的收益项；实际 accept/correct 仍由 target verify 结果决定，
`alpha_t` 不参与 token 正确性判断。

## 6. 硬件成本模型

### 6.1 Draft cost

每次 draft forward 完成后记录 wall time，以 `draft_tpot_history_alpha=0.2` 做 EWMA：

```text
td_hat <- (1-0.2) * td_hat + 0.2 * observed_draft_ms
```

冷启动时优先使用 warmup 冻结的 system-local cost prior，再回退配置静态值。只把持续的正向
prediction bias 作为 underprediction uncertainty；已经高估的成本本身是保守的，不再追加风险。

### 6.2 Verify bucket cost

verify 实际处理 `K+1` 个 token。当前 profile 启动时对每个 graph bucket 做三次成本校准，冻结
system-local prior；请求内的真实 verify latency 再按 bucket 维护 EWMA，并与 system prior 按
观测数加权。未见过的 bucket 回退 aggregate verify EWMA 或静态配置。

由于 CUDA Graph shape、CPU expert batching 和 metadata 工作，`tv_hat(K)` 不要求随 K 单调。
这也是控制器必须搜索所有未来 bucket，而不能看到相邻 bucket 变慢就立即停止的原因。

### 6.3 Route-conditioned verify cost

基础 verify 成本模型只区分 CUDA Graph bucket。例如它可以学到“验证 5 个 token 通常需要
25 ms”，但不知道这 5 个 token 本轮需要访问多少未驻留 expert。Route-conditioned verify cost
在基础值之外，再用 route/cache metadata 预测一个修正量。

`draft_tpot_model_free_route_cost_feature="joint_work"` 启用一个请求内在线 ensemble（多个简单成本
预测器的组合）。它从已经完成且属于当前请求的 runtime metadata 构造四个输入特征：

```text
cpu_route_work      = cpu_route_ratio       * verify_tokens
weighted_cpu_work   = weighted_cpu_ratio    * verify_tokens
unique_miss_work    = unique_miss_ratio     * verify_tokens
reroute_gap_work    = (1-reroute_overlap)   * verify_tokens / sqrt(1+signal_age)
```

这些名字可以按以下方式理解：

| 特征 | 输入数据 | 想表达的成本来源 |
|---|---|---|
| `cpu_route_work` | 未驻留 route 条目比例 × verify token 数 | 可能需要 CPU expert 执行的 route 工作量 |
| `weighted_cpu_work` | 未驻留 route 的概率权重占比 × verify token 数 | 按 router 权重计算的 CPU 路径压力 |
| `unique_miss_work` | 未驻留的不同 expert 占比 × verify token 数 | 需要处理多少种不同的缺失 expert |
| `reroute_gap_work` | draft reroute 差异 × verify token 数 × 新鲜度 | draft 近似路径和原始路径分歧的规模 |

`verify_tokens` 等于 `(K+1)×batch_size`。把比例乘 token 数是为了区分两种情形：即使 CPU miss
比例都是 20%，验证 10 个 token 通常也比验证 2 个 token 暴露更多 CPU/expert 工作。

`signal_age` 表示 metadata 从产生到被控制器使用经历了多少个 step。旧信号的代表性较弱，因此
`reroute_gap_work` 乘以 `1/sqrt(1+signal_age)`：年龄为 0 时权重为 1，年龄为 3 时权重为 1/2。

对每一个特征，代码维护一个简单线性预测器。它先取得基础 bucket 成本：

```text
base_verify_ms = 当前 K 对应 graph bucket 的历史平均耗时
```

然后学习：

```text
真实 verify 时间 - base_verify_ms
    ≈ 截距 + 非负斜率 * 当前 feature
```

斜率被限制为非负，含义是“预测工作更多”不能反而让修正后的 verify 成本更低。每个 bucket 的
样本很少，因此 bucket-local 统计会向当前请求的 global 统计收缩：样本少时更多相信所有 bucket
的共同趋势，样本多后才更多相信该 bucket 自身。

四个 feature predictor 加上完全不做 route 修正的 base predictor，共同组成 ensemble。Hedge 根据
截至当前时刻每个 predictor 的 clipped relative absolute error 分配权重。这里：

- `absolute error` 是 `|预测毫秒数-真实毫秒数|`；
- `relative` 表示再除以当前耗时尺度，使不同 GPU 上的数值可比较；
- `clipped` 表示最大按 1 计，避免单个异常样本支配所有后续权重。

每一轮必须先生成成本预测，verify 完成后才能用本轮真实耗时更新模型。这就是术语
`prequential` 的具体含义，也保证当前决策没有使用未来信息。

route-conditioned prediction 只有在 paired one-standard-error gate 判断它相对无条件 base cost
没有正 regret 时才能改变 K。这里的 `regret` 是“route-conditioned prediction 的相对绝对误差
减去 base prediction 的相对绝对误差”；小于等于 0 表示前者没有更差。为了避免一两个幸运样本就
启用新模型，gate 要求“平均 regret + 一倍标准误差 <= 0”。bucket 内至少有两个结果时优先使用
该 bucket 的证据，否则使用当前请求的 global 证据；证据不足时只使用 base verify cost。

#### 6.3.1 五个容易混淆的字段

当前代码中有几个名字接近但含义不同的变量：

| 字段 | 正常含义 | 当前 profile 中的典型值 |
|---|---|---|
| `acceptance_model_free_route_overlap` | router 原始 route 与 draft 实际执行 route 的原始重合度 | 可在 0 到 1 之间变化 |
| `acceptance_model_free_route_risk` | 上一项的补数 `1-overlap` | 可在 0 到 1 之间变化，并进入 `dynamic_c` |
| `acceptance_model_free_route_factor` | estimator 内部可选的乘法 guard | 因 source 是 `runtime_cache`，固定为 1 |
| `model_free_runtime_route_factor` | 原始 route 的 GPU cache 驻留保护乘数 | 可在 0 到 1 之间变化，并乘到 alpha |
| `_model_free_latest_reroute_overlap` | verify-cost snapshot 希望保存的最近 reroute overlap | 设计上应复制第一项，当前错误复制第三项 |

为什么 `acceptance_model_free_route_factor` 在当前配置中固定为 1？因为 reroute 已经通过
`route_risk` 进入 `alpha_base`。若 estimator 再把 route overlap 当 guard 乘一次，同一个 reroute
会被重复惩罚。于是 ModelRunner 在 `route_source="runtime_cache"` 时关闭 estimator 内部 route
discount，并让这个 factor 保持中性值 1。这个中性值本身没有问题。

#### 6.3.2 接线问题如何让 `reroute_gap_work` 变成零

Estimator 同时输出真实 `route_overlap` 和中性的 `route_factor=1`。SpecEngine 也正确读到了两者：

```text
route_overlap = acceptance_model_free_route_overlap   # 真实值
route_factor  = acceptance_model_free_route_factor    # 当前为 1
```

但在更新 verify-cost 状态时，当前代码错误地执行了相当于：

```text
latest_reroute_overlap = route_factor
```

于是 verify-cost snapshot 看到的永远是：

```text
latest_reroute_overlap = 1
reroute gap            = 1 - latest_reroute_overlap = 0
reroute_gap_work       = 0 * verify_tokens * freshness = 0
```

用一个完整数值例子说明：假设本轮真实 original/executed route overlap 为 0.70，验证 5 个 token，
信号年龄为 0。设计期望是：

```text
真实 reroute gap       = 1 - 0.70 = 0.30
期望 reroute_gap_work  = 0.30 * 5 = 1.50
```

当前接线却得到：

```text
route_factor           = 1.00
被保存的 overlap       = 1.00
实际 reroute_gap_work  = (1 - 1.00) * 5 = 0
```

所以“退化为零”的准确含义是：这个输入变量失去了变化，无论真实 reroute 是 5% 还是 50%，成本
模型都收到 0。对应的 feature predictor 最多只能学到一个普通的平均 residual，无法学习 verify
成本如何随 reroute 强弱变化。

修复时应只改 verify-cost 的数据接线：把真实诊断字段
`acceptance_model_free_route_overlap` 写入 `_model_free_latest_reroute_overlap`。用于 acceptance 的
`route_factor` 和独立的 `model_free_runtime_route_factor` 应继续保持各自现有职责。修复后还需要用
单元测试确认不同真实 overlap 会生成不同 `reroute_gap_work`，并重新运行端到端 TPOT 对照。

这个问题的影响范围严格如下：

- acceptance 主公式仍读取真实 `route_risk`，所以 `dynamic_c` 和 `alpha_base` 正常；
- 独立 cache guard 读取 `model_free_runtime_route_factor`，所以 cache 风险保护正常；
- verify-cost ensemble 的前三个 CPU/cache miss 特征正常；
- 只有第四个 `reroute_gap_work` 失去 reroute 信息；
- 全局 K 搜索仍运行，但它使用的 route-conditioned verify cost 少了一项本应可用的输入；
- 第 12 节的所有两请求结果都包含这一现状。

## 7. 全局 CUDA Graph bucket 搜索

### 7.1 可行 action

`verify_cuda_graph_bucket_steps=[2,3,...,10]` 表示 batch size 1 下可执行 `K=1..9`。通用映射为：

```text
K_boundary = verify_bucket_tokens // batch_size - 1
```

控制器还会受请求剩余输出预算限制，始终为 target verify 产生的一个 token 保留空间。

### 7.2 Future alpha forecast

在当前 boundary `k`，取最近 `W=3` 个已观测 alpha。对每条序列使用窗口最小值作为保守短期
forecast：

```text
alpha_forecast_s = min(alpha_i,s for i in last W drafted positions)
```

对候选 `K>k`，未知位置暂时重复该值。SVIP 路径不使用 accepted-prefix posterior，也不从上一轮
verify 成败更新 acceptance；在下一个真实 draft token 或 graph boundary 到来后重新计算并规划。

### 7.3 枚举全部未来 K

对每个可行的未来 bucket `K`，先计算 nominal objective：

```text
J_nominal(K) = (K * td_hat + tv_route_hat(K)) / E[N(K)]
```

选择：

```text
K_lookahead = argmin_(K in future buckets) J_nominal(K)
```

这一步搜索所有更长 bucket，而非只比较相邻 K。目标 K 选出后，再加入 draft 与 verify 的正向
underprediction uncertainty：

```text
J_now = (k * td_hat + tv_route_hat(k)) / E[N(k)]

J_next = (
    k * td_hat
    + (K_lookahead-k) * (td_hat + uncertainty_draft)
    + tv_route_hat(K_lookahead)
    + uncertainty_verify(K_lookahead)
) / E[N(K_lookahead)]
```

当前 profile 的 margin 和 minimum improvement 都为零：

```text
stop if J_next > J_now
continue otherwise
```

更一般的代码条件为：

```text
J_next + continue_min_improve_ms > J_now * (1 + stop_margin)
```

若当前和候选 bucket 都没有请求内或 warmup verify cost，控制器在 cost cold start 时停止，避免在
未知 graph 成本下盲目扩展。到达 `Kmax` 或输出预算上限时自然结束 draft。

## 8. 完整在线流程

```mermaid
flowchart TD
    A[开始 speculative round] --> B[生成一个 draft token]
    B --> C[Sampler 计算 q_t 与 H(q_t)]
    B --> D[各 MoE 层记录原始 route 与实际执行 route]
    D --> E[计算 route overlap 与 route risk]
    C --> F[计算 c_t=lambda*r_t 和 alpha_base]
    E --> F
    F --> G{请求内因果的 runtime-cache 信号可用?}
    G -- 是 --> H[乘 sqrt cache factor]
    G -- 否 --> I[guard=1, fail-open]
    H --> J[追加 alpha_t]
    I --> J
    J --> K{到达 CUDA Graph boundary?}
    K -- 否 --> B
    K -- 是 --> L[枚举所有未来 K bucket]
    L --> M[估计期望输出量和 route-conditioned 成本]
    M --> N{风险调整后的继续 TPOT 更低?}
    N -- 是 --> B
    N -- 否 --> O[Target verify K+1 positions]
    O --> P[标准 accept/correct 与 KV commit]
    P --> Q[更新 draft/verify 成本与 prefetch 状态]
```

等价伪代码如下：

```text
input:
    Kmax = 9
    boundaries = {1,2,...,9}
    lambda = 1.25
    route_floor = 0.5
    forecast_window = 3

for each speculative round:
    alpha_history = []

    for k in 1..Kmax:
        token, q, original_routes, executed_routes = draft_one_token()
        H = entropy(q)

        overlap = mean_over_layers(sparse_overlap(original_routes,
                                                  executed_routes))
        risk = clamp(1 - overlap, 0, 1)
        dynamic_c = lambda * risk
        alpha_base = clamp(1 - sqrt(dynamic_c * H), 0, 1)

        if causal_runtime_cache_signal_available():
            cache_factor = clamp(cache_overlap / route_floor, 0, 1)
            alpha = alpha_base * sqrt(cache_factor)
        else:
            alpha = alpha_base
        alpha_history.append(alpha)

        if k not in boundaries or k == Kmax:
            continue

        forecast = min(last forecast_window values in alpha_history)
        candidates = all K in boundaries where K > k
        for K in candidates:
            projected = alpha_history + repeat(forecast, K-k)
            score[K] = (K * estimated_draft_ms
                        + estimated_route_conditioned_verify_ms(K)) \
                       / expected_output_tokens(projected)

        K_star = argmin(score)
        current_tpot = estimated_current_tpot(k, alpha_history)
        continue_tpot = risk_adjusted_tpot(K_star, projected)

        if costs_are_cold or continue_tpot > current_tpot:
            break

    target_verify(k + 1 positions)
    standard_accept_or_correct()
    update_request_local_cost_statistics()
    update_predictive_cache_and_adaptive_transfer_budgets()
```

### 8.1 一个从 route 到停止决策的完整数值例子

下面的数字只用于解释计算过程，不是实际 benchmark 样本。

假设模型为了便于展示只有两个 MoE 层，每层选择两个 expert。当前 draft token 的 route 为：

```text
第 1 层：
    原始 route = {expert 3: 0.7, expert 8: 0.3}
    执行 route = {expert 3: 0.6, expert 5: 0.4}

第 2 层：
    原始 route = {expert 2: 0.5, expert 4: 0.5}
    执行 route = {expert 2: 0.5, expert 4: 0.5}
```

第 1 层只有 expert 3 重合，共同概率质量为 `min(0.7,0.6)=0.6`；第 2 层完全相同，overlap
为 1。跨层平均后：

```text
route_overlap = (0.6 + 1.0) / 2 = 0.8
route_risk    = 1 - 0.8 = 0.2
```

假设 sampler entropy 为 `H(q)=0.8`，当前 `lambda=1.25`：

```text
dynamic_c = 1.25 * 0.2 = 0.25
alpha_base = 1 - sqrt(0.25 * 0.8)
           = 1 - sqrt(0.20)
           ≈ 0.5528
```

再假设来自当前请求的 runtime-cache overlap 为 0.4，而 `route_floor=0.5`：

```text
cache_factor = 0.4 / 0.5 = 0.8
cache_guard  = sqrt(0.8) ≈ 0.8944
final alpha  = 0.5528 * 0.8944 ≈ 0.4944
```

控制器因此认为这个 draft token 的条件接受率代理约为 49.4%。这不会直接拒绝 token；它只影响
“是否值得继续生成更多 draft token”。target verify 最终仍决定 token 是否真正接受。

再假设本轮前三个 token 的最终 alpha 依次为：

```text
alpha_1 = 0.90
alpha_2 = 0.75
alpha_3 = 0.4944
```

`K=3` 时三个 draft token 被保留的概率分别是：

```text
第 1 个被保留：0.90
第 2 个被保留：0.90 * 0.75 = 0.675
第 3 个被保留：0.90 * 0.75 * 0.4944 ≈ 0.3337
```

加上 target 保证产生的一个 token，本轮期望输出量为：

```text
E[N(3)] = 1 + 0.90 + 0.675 + 0.3337 ≈ 2.9087 tokens
```

假设每个 draft step 预计 4 ms，`K=3` 的 verify 预计 22 ms：

```text
J_now = (3 * 4 + 22) / 2.9087
      ≈ 11.69 ms/output-token
```

控制器接着枚举所有更长 graph bucket。假设它预测 `K=5` 最好，但未知的第 4、5 个位置都使用
近期最小 alpha `0.4944`：

```text
第 4 个被保留的累计概率 ≈ 0.3337 * 0.4944 = 0.1650
第 5 个被保留的累计概率 ≈ 0.1650 * 0.4944 = 0.0816
E[N(5)] ≈ 1 + 0.90 + 0.675 + 0.3337 + 0.1650 + 0.0816
        ≈ 3.1553 tokens
```

若 `K=5` 的 route-conditioned verify cost 预计 24 ms，暂时忽略 uncertainty：

```text
J_next = (5 * 4 + 24) / 3.1553
       ≈ 13.94 ms/output-token
```

因为 `13.94 > 11.69`，继续 draft 会让预计 TPOT 变差，控制器在 `K=3` 停止并启动 verify。
真实代码还会向 `J_next` 加上正向成本低估 uncertainty，所以在证据不足时会更倾向及时 verify。

## 9. 与 reroute confidence 和自适应 cache update 的关系

Dynamic K 没有替换已有 reroute confidence。runtime metadata 对每个 token、每个 MoE 层计算
原始与执行 sparse route 的 TV deviation，并将严格前序层的平均 deviation 转成 confidence：

```text
confidence_l,t = 1 - mean_(j<l) route_TV_j,t
```

该 confidence 用于降低 `draft_live` prefetch candidate 的 priority：

```text
priority = confidence * (source_weight * score_sum
                         + activation_weight * activation_count)
           - age_penalty * age
```

它控制“哪些 expert 值得预取”；route-conditioned SVIP 控制“本轮还值得继续 draft 多久”。两者
共享底层 reroute 事实，但位于不同控制环中。

当前 profile 也保留动态传输预算：

- draft/verify segment 的可见计算窗口由 CUDA event 校准；
- 预算按 `predictive_draft_budget_ratio=0.45` 和
  `predictive_verify_budget_ratio=0.8` 只使用窗口的一部分；
- verify admission 用实测单 expert transfer time、publication time 和 host/DMA 进度计算容量；
- deadline overrun 超过 0.05 ms 时 multiplier 乘 0.8；连续四次按容量提交且按时完成后加 0.05，
  上限为 1；
- 单 boundary 仍受 draft 3、verify 32、全局 step 32 和 inflight 48 的硬上限约束。

这些 cache update 控制器会改变未来的 cache residency、reroute 和 verify 成本，因此与 K 存在闭环
耦合，但它们不直接改写 `alpha_base` 公式。

## 10. CUDA Graph 与数据搬运

`DraftModelFreeAcceptanceEstimator` 为 graph capture 预分配：

- `[L, max_batch, top_k]` 的原始/执行 expert ID 与 weight buffer；
- entropy、overlap、risk、KL proxy、dynamic c、base alpha 和 final alpha buffer；
- 包含 9 个诊断字段的 packed output buffer；
- 可选原始 route ID readback，用于 verify-cost estimator。

所有逐 token 核心计算留在 GPU graph 内。alpha 和诊断值在 sampler 已经需要同步后通过一次合并
D2H readback 取回。当前模式强制挂接 draft route recorder，即使独立 guard 的 source 配置为
`runtime_cache`，也不会再漏掉 original-to-executed route gap。

## 11. 配置说明

当前算法的核心配置为：

```toml
max_draft_tokens = 9
verify_cuda_graph_bucket_steps = [2, 3, 4, 5, 6, 7, 8, 9, 10]

acceptance_predictor_enabled = true
acceptance_predictor_kind = "model_free"
acceptance_predictor_path = ""
acceptance_model_free_source = "svip_entropy"
acceptance_model_free_entropy_gamma = 0.2       # 固定 entropy shadow
acceptance_model_free_svip_mode = "reroute_entropy"
acceptance_model_free_route_kl_scale = 1.25     # lambda
acceptance_model_free_route_discount = true
acceptance_model_free_route_source = "runtime_cache"

draft_stop_policy = "tpot"
draft_tpot_cost_model = "history"
draft_tpot_stop_rule = "model_free_boundary"
draft_tpot_min_steps = 1
draft_tpot_stop_margin = 0.0
draft_tpot_continue_min_improve_ms = 0.0
draft_tpot_model_free_route_cost_mode = "active"
draft_tpot_model_free_route_cost_feature = "joint_work"
draft_tpot_verify_model_mode = "off"
draft_tpot_alpha_calibration_path = ""
```

`acceptance_model_free_expert_policy="depth_safe_hedge"` 也由 profile 设置，但当前
`source="svip_entropy"` 分支不会进入 online/history acceptance mixer，因此它不影响当前 alpha。

## 12. 两请求快速实验

实验固定 Qwen3-30B-A3B、GPU2、MMLU-Pro 前两个请求、seed 20260719、batch size 1、temperature
0.8、输出 128 token、cache ratio 0.3125、`K=1..9`、verify bucket `2..10`。

| 方法 | 参数 | TPOT ms | 相对固定 entropy | accepted/drafted | draft accept | mean K |
|---|---:|---:|---:|---:|---:|---:|
| 固定 entropy | `c=0.2` | **24.675** | 基线 | 168/181 | 92.82% | 2.10 |
| `reroute_kl` | `lambda=2.0` | 25.016 | +1.38% | 158/174 | 90.80% | 1.81 |
| `reroute_kl` | `lambda=0.5` | 27.098 | +9.82% | 175/199 | 87.94% | 2.52 |
| `reroute_entropy` | `lambda=1.25` | **24.841** | **+0.67%** | 178/198 | 89.90% | 2.61 |
| `reroute_entropy` | `lambda=2.0` | 25.684 | +4.09% | 185/200 | 92.50% | 2.90 |

当前方法在自身 194 个可观测 token 上的 acceptance calibration 为：

| 预测 | mean alpha | Brier | bias |
|---|---:|---:|---:|
| reroute-conditioned entropy | 0.9295 | **0.0460** | +0.0120 |
| 固定 entropy shadow | 0.9325 | 0.0520 | +0.0150 |

同一 trace 中 rejected token 的平均 route risk 为 0.266，accepted token 为 0.186，说明 route
risk 对 entropy 提供了增量信息。新方法 Brier 更低，但 mean K 从 2.10 增至 2.61，最终 TPOT
仍比固定 entropy 慢 0.67%。这说明 acceptance calibration 改善不会自动转化成端到端 TPOT 改善；
graph bucket 成本、无效 draft 数和 route/cache cost 都参与最终 action。

两请求只能用于快速淘汰明显较差的候选。约 1% 的差异容易受 warmup bucket cost 和运行噪声影响，
当前结果不能证明新方法劣于或优于固定 entropy，更不能作为生产默认切换依据。

## 13. 正确性、不变量与失败策略

当前实现保持以下不变量：

1. **输出正确性**：alpha 只控制 draft 长度，所有 draft token 仍由 target verify；sampling 使用标准
   accept/correct，greedy 使用 target 对照。
2. **无 checkpoint**：acceptance 路径不读取 predictor 或 alpha calibration artifact。
3. **请求隔离**：请求 ID 变化时清空 route signal、acceptance 诊断和请求内成本 learner；硬件
   warmup prior 单独保留。
4. **因果 metadata**：异步 cache route 只有在 producer 已完成且属于当前请求时才生效。
5. **信号缺失 fail-open**：没有可用 cache metadata 时 guard 为 1；route-cost gate 没有证据时回退
   base bucket cost。
6. **边界可执行**：K 只选已捕获的 verify CUDA Graph bucket，并服从剩余输出预算。
7. **数值范围**：entropy、route risk、guard 和 alpha 都做非负或 `[0,1]` clamp。

回归测试覆盖：route top-k 重排不产生虚假差异、无 reroute 且高 entropy 时 alpha 为 1、
`reroute_kl(lambda=2)` 与 overlap 的对应关系、当前 `reroute_entropy` 动态系数、runtime-cache
因果 guard、全局 bucket 搜索越过昂贵相邻 bucket，以及配置校验和 trace 字段。

## 14. 结论边界与后续工作

当前方法的主要优点是把同模型 self speculation 的结构先验写入 SVIP：没有 expert reroute 就没有
由该近似引起的模型差异，高 entropy 只有在 reroute 存在时才降低 acceptance。它仍是
training-free、逐 token、CUDA Graph compatible 的信号，并保留 runtime-cache guard、reroute
confidence、route-aware verify cost 和 adaptive cache update。

主要限制为：

- `KL_route_hat` 是风险 proxy，不是由 route TV 推导出的 vocabulary KL 上界，因此
  `alpha_base` 应称为 acceptance proxy，不能当作严格数学下界；
- 所有层简单平均会丢失层位置、expert 语义距离和误差传播信息；
- 当前 token 的 route gap 没有显式累计同一 draft span 内此前 token 的扰动；
- `lambda=1.25` 只经两请求筛选，存在明显过拟合和测量噪声风险；
- runtime metadata 异步到达，guard 与成本 feature 可能滞后，虽然 step 检查保证因果性；
- verify-cost 的 `reroute_gap_work` 当前存在上述数据接线退化，尚未真正参与当前 profile 的成本修正；
- `model_free_boundary` 当前明确只验证 batch size 1；
- 当前两请求 TPOT 为基线的 `+0.67%`，尚未达到“超过原方法”的证据标准。

下一轮建议按以下顺序推进：

1. 将 verify-cost snapshot 的 reroute overlap 改接
   `acceptance_model_free_route_overlap`，补回归测试后重新跑相同两请求；
2. 用已有 expert substitute similarity / error 指标对 route moved mass 加权，区分语义接近和语义
   相差较大的替换；
3. 加入 layer depth 权重与 draft-span 累计风险，建模 expert 误差向后传播；
4. 固定 warmup cost snapshot，扩大到 paired ABBA 多请求评估，分别报告 TPOT、mean K、无效 draft、
   Brier、CPU expert work 和 cache transfer；
5. 以端到端 TPOT 和 paired variance 选择 lambda，避免只优化 Brier。

## 15. 实现索引与实验来源

- acceptance estimator：`nanovllm/engine/speculative/model_free_acceptance.py`
- sampler entropy：`nanovllm/layers/sampler.py`
- Dynamic K planner：`nanovllm/engine/speculative/spec_engine.py`
- TPOT 与 graph bucket：`nanovllm/engine/speculative/tpot_tracker.py`
- request-local route-cost ensemble：`nanovllm/engine/speculative/model_free_controller.py`
- estimator/route metadata 接线：`nanovllm/engine/model_runner.py`
- Qwen 原始与执行 route recorder：`nanovllm/models/qwen3_moe.py`
- runtime-cache guard：`nanovllm/engine/prefetch_wiring.py`
- reroute confidence：`nanovllm/expert/reroute_confidence.py`
- adaptive verify budget：`nanovllm/expert/prefetcher/adaptive_budget.py`
- 当前 profile：`configs/experiments/qwen_dynamic_k_cache_update_adaptive_budget.toml`
- 设计与两请求过程记录：`docs/optimize_ops/svip_dynamic_reroute_kl_20260914.md`
- 原始两请求输出：`/home/linke/benchmark_outputs/qwen_svip_routekl_2req_20260914/`

参考文献：

1. Ziyin Zhang et al., “Draft Model Knows When to Stop: Self-Verification Speculative Decoding
   for Long-Form Generation,” arXiv:2411.18462, v2, 2025.
