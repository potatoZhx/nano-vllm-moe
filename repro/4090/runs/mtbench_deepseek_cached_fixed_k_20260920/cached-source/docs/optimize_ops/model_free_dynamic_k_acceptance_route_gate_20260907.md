# Training-Free Dynamic-K：接受率路由双专家门控（2026-09-07）

## 1. 本节点解决的问题

上一节点已经证明同一 continuous dynamic-K 在 Qwen/DeepSeek 约 10% cache 容量能接近
fixed-K1，但完整 20% continuous fixed-oracle matrix 暴露出一个泛化缺口：Qwen 仍在 5% 合同
内，DeepSeek 则刚好失败。

| 模型 / 实际 cache ratio | dynamic TPOT | repeat oracle | paired delta | 几何 delta | 结论 |
|---|---:|---|---|---:|---|
| Qwen / 0.203125，E122 | 36.422225 ms | K4, K2 | +0.424%, +4.899% | +2.637% | 通过 |
| DeepSeek / 0.203125，E123 | 42.064751 ms | K2, K1 | +7.025%, +4.080% | **+5.542%** | 失败 |

E122/E123 都在干净的 `481922a` 上运行，自动扫描了 Qwen K1..9、DeepSeek K1..6 的每个
整数 fixed K，并与普通 `model_free` case 做正反顺序 paired repeats。DeepSeek 的 acceptance
prediction/outcome mean 为 `0.516570/0.696847`，bias `-0.180277`；将 route factor 直接乘入
online×entropy 后过度保守，K1 占 1029/1154 rounds，错过了本轮 K2 的收益。

本节点的目标不是为 DeepSeek 或 20% cache 加补丁，而是让路由信号也服从可测准确性：同一算法
在模型、cache ratio、GPU 容量和服务器变化时，根据当前请求已经完成的 verify outcome 自动判断
route 是否值得影响接受率。

## 2. 统一算法

每个新 logits/route 信号点同时形成两个 training-free expert：

```text
base[d]  = alpha_online[d] * G_entropy[d]
route[d] = base[d] * G_route[d]

use_route_before_current_verify =
    no_observed_signal_outcome
    or cumulative_abs_error(route) <= cumulative_abs_error(base)
```

- 冷启动继续选较保守的 route expert；不是默认放长 K。
- 选择发生在当前 verify 之前，误差只在 verify 完成后更新，严格 prequential。
- 接受前缀记 outcome=1，首次拒绝记 0；拒绝后的未知后缀仍作为 censored data 忽略。
- 累计 MAE 只比较真正采样了 logits/route 的点；复用旧 guard 的边界不伪造 route 证据。
- 状态随请求重置。没有模型名、cache ratio、GPU id、毫秒阈值或新超参数。
- 每四个连续整数 K 边界采一次信号的开销策略不变；采样间隔内复用最近一次被选中的 guard。

route 并未被删除。它仍是 acceptance 的候选 expert；只要请求内误差重新追平 base 就会自动
重新启用。更重要的是，step-aligned route CPU/GPU 比例继续进入独立的 accuracy-gated verify-cost
模型。本节点只是避免同一路由折扣在 acceptance 上无条件重复惩罚。

Qwen 与 DeepSeek 仍使用同一 controller、先验、损失、门控和 MPC。唯一不同是模型本来就已验证
的可执行上限：Qwen 连续 K1..9，DeepSeek 连续 K1..6；两个 profile 的 verify graph 都覆盖每个
`K+1` bucket，不存在人为只允许两个 length 的情况。

## 3. 性能结果

### 3.1 20% 中容量

E124/E125 使用与 E122/E123 相同 dataset slice，并从完整 sweep 取出实际竞争的 fixed 候选做两轮
正反顺序复验。

| 模型 | 实际 ratio | fixed oracle TPOT | dynamic TPOT | paired delta | 几何 delta | 5% aggregate |
|---|---:|---:|---:|---|---:|---|
| Qwen E124 | 0.203125 | K2 37.723551 | **37.692173** | -7.477%, +7.902% | **-0.083%** | 通过 |
| DeepSeek E125 | 0.203125 | K1 40.906566 | 41.297236 | +4.095%, -2.091% | **+0.955%** | 通过 |

Qwen 第二轮抖动超过 5%，但用户约定的 paired geometric-mean 合同通过；本文不把它描述为逐轮
稳定。DeepSeek 则从 E123 的 `+5.542%` aggregate failure 降到 `+0.955%`，最坏 repeat 也从
`+7.025%` 降到 `+4.095%`。所有 dynamic/fixed 请求均通过输出和长度校验。

### 3.2 约 10% 低容量回归

低容量使用此前完整 sweep 已确定的 fixed-K1 oracle，不针对 ratio 改任何算法参数。

| 模型 | 实际 ratio | fixed-K1 TPOT | dynamic TPOT | paired delta | 几何 delta | 结果 |
|---|---:|---:|---:|---|---:|---|
| Qwen E130 | 0.1015625 | 48.068787 | **47.548656** | -0.555%, -1.606% | **-1.082%** | 两轮均通过 |
| DeepSeek E129 | 0.09375 | 49.175565 | 51.606455 | +4.047%, +5.847% | **+4.943%** | aggregate 通过 |

DeepSeek 第二轮仍略超 5%，且 aggregate 距边界较近；所以该点是有效但需要更多服务器/repeat
复验的结果，不是生产默认依据。Qwen 则两轮都优于 fixed-K1。

四组 dynamic K histogram 进一步说明 controller 会连续调节，而不是换成另一个 fixed K：

| 模型 / ratio | 两轮 K histogram |
|---|---|
| Qwen / 0.20 | `{0:4,1:475,2:143,3:76,4:38,5:23,6:10,7:9,8:16,9:12}` |
| DeepSeek / 0.20 | `{0:19,1:936,2:90,3:38,4:18,5:7,6:4}` |
| Qwen / 0.10 | `{0:6,1:843,2:157,3:51,4:10,5:11,6:4}` |
| DeepSeek / 0.10 | `{0:25,1:1195,2:53,3:20,4:2,5:6}` |

K0 是请求尾部不足以继续 draft 的轮次。20% 时两模型分别实际覆盖完整 K1..9/K1..6；10% 时
成本面自动把分布收缩到短 K，但仍保留若干中间整数选择。

## 4. 组件准确性

新增 analyzer 同时报告最终被选 prediction，以及 base/route 两个 acceptance expert 在相同可观测
signal outcome 上的 Brier、ECE、bias 和 MAE；也报告 route gate 的 signal/action 比例。下表为
两轮 count-weighted 合并：

| 模型 / ratio | selected bias / MAE | base MAE | route MAE | route gate / signals |
|---|---:|---:|---:|---:|
| Qwen / 0.20 | -0.057351 / 0.278732 | **0.274910** | 0.306413 | 81 / 403 |
| DeepSeek / 0.20 | -0.074565 / 0.423267 | **0.397975** | 0.460037 | 122 / 347 |
| Qwen / 0.10 | -0.071299 / 0.428679 | **0.422471** | 0.477601 | 100 / 360 |
| DeepSeek / 0.10 | -0.115339 / 0.483496 | **0.444279** | 0.493904 | 175 / 359 |

四个 cell 都观测到 base 更准，门控因而多数时候避免过强 route acceptance discount。最终
selected bias 仍为负，保留对用户指出的“预测偏乐观导致 length 过高”的保护。特别是 20%
DeepSeek 的最终 bias 从 E123 `-0.180277` 改善到 `-0.074565`，MAE 从 `0.483474` 改善到
`0.423267`。

路由对 verify cost 仍有独立价值：

| 模型 / ratio | base verify-cost MAE | route-conditioned MAE | 改善 |
|---|---:|---:|---:|
| Qwen / 0.20 | 22.741903 ms | 21.480885 ms | 5.54% |
| DeepSeek / 0.20 | 12.343150 ms | 11.059615 ms | 10.40% |
| Qwen / 0.10 | 14.373254 ms | 12.730947 ms | 11.43% |
| DeepSeek / 0.10 | 12.665470 ms | 11.876934 ms | 6.23% |

因此最终组合不是“去掉 route”，而是 route 在两个位置都用 accuracy gate：接受率比较 base/route
expert，verify cost 比较 history/route-conditioned expert。每个组件都能在信号失配时自动回退。

## 5. 自动 capacity/oracle runner

新增 `scripts/run_model_free_dynamic_k_capacity_matrix.py`，用于替代手工逐 ratio 调优：

1. 对每个模型/ratio 将请求 ratio 映射为实际整数 expert slots，并拒绝映射到同一容量的重复点；
2. 自动扫描模型全部连续 fixed-K 空间与普通 `model_free` case；
3. 每个 cell 运行正反顺序 paired repeats 和真实 verify-bucket warmup；
4. 自动选择每个 repeat 的 fixed oracle，聚合 K histogram、acceptance/verify/route accuracy；
5. 只执行一个跨模型/容量的 aggregate 5% gate，失败时 exit code 为 2，并保留 partial/status/log。

默认矩阵为 Qwen+DeepSeek、cache ratio 0.10/0.20/0.30、两轮 repeat。示例：

```bash
python scripts/run_model_free_dynamic_k_capacity_matrix.py \
  --model-families qwen,deepseek --cache-ratios 0.10,0.20,0.30 \
  --paired-repeats 2 --warmup-verify-buckets \
  --output-root results/model_free_dynamic_k_capacity_matrix
```

E122/E123 是该 runner 的首批完整 20% baseline：

```text
results/model_free_dynamic_k_optimization_20260907/e122_qwen_capacity020_full_oracle_matrix/
results/model_free_dynamic_k_optimization_20260907/e123_deepseek_capacity020_full_oracle_matrix/
```

本节点有效闭环路径：

```text
results/model_free_dynamic_k_optimization_20260907/e124_qwen_capacity020_acceptance_route_gate_paired/
results/model_free_dynamic_k_optimization_20260907/e125_deepseek_capacity020_acceptance_route_gate_paired/
results/model_free_dynamic_k_optimization_20260907/e129_deepseek_capacity010_acceptance_route_gate_paired/
results/model_free_dynamic_k_optimization_20260907/e130_qwen_capacity010_acceptance_route_gate_paired/
```

E124/E125/E129/E130 的 manifest 记录 parent `481922a` 且 tracked worktree dirty，因为新门控先在
工作树中验证后才提交；本 commit 精确收录该 runtime/analyzer patch。E126/E127 因外部 CPU 核
繁忙被 resource guard 阻止，E128 因 guard 要求至少 32 个逻辑核被阻止，E131 首次 30% matrix
也在加载模型前被同一 guard 阻止；这些目录只有失败状态，不参与性能结论。

## 6. 测试与决策

- 核心定向 suite：`144 passed, 4 subtests passed`；覆盖严格因果门控、censored suffix、重新启用、
  request reset、真实 engine 两轮 action 改变、analyzer 与 capacity-matrix aggregation。
- 扩展相关 suite：`309 passed, 4 failed, 3 errors, 7 subtests passed`；三个 failure 是仓库已删除的
  旧 example/benchmark 文件，三个 error 是旧测试直接调用缺少必填 `model` 的 `Config()`。
  另一个异步 `wait=False` metadata 时序测试单独复跑通过，并包含在 144-pass suite。
- `compileall` 与 `git diff --check` 通过。

接受请求内、prequential、无阈值的 acceptance route expert gate 进入 Qwen/DeepSeek 共用 opt-in
profile。生产 `auto` 仍保持 fixed K6/K4。下一节点在干净 commit 上继续跑 30% 完整 continuous
fixed-oracle matrix；若服务器或 GPU 不同，只允许运行上述自动矩阵/warmup，不增加环境专属规则。
