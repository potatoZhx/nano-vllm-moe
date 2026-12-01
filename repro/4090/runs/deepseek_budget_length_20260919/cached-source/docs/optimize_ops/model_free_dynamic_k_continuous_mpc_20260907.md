# Training-Free Dynamic-K：连续 Graph MPC 与组件准确性（2026-09-07）

状态：实现、双模型多容量回归与测试通过；提交主题
`perf(spec): generalize model-free K with continuous MPC`。

分支：`research/model-free-dynamic-k`

## 1. 本节点解决的问题

上一节点的 `online_guarded` 已经不需要训练，但只允许 Qwen K=6/9、DeepSeek K=4/6。
这不足以排除“dynamic K 的收益来自人为框定候选”这一解释，也不能观察 predictor、成本模型和
route workload proxy 各自是否准确。本节点把两模型改成同一套连续整数 K 控制器：

- Qwen 可以选 K=1..9，对应 verify graph bucket 2..10；
- DeepSeek 可以选 K=1..6，对应 verify graph bucket 2..7；
- 每个边界都能停止，但会一次比较所有更长的可行 bucket，不会被相邻 bucket 的局部 TPOT 峰值
  卡住；
- benchmark 可选择在计时前真实执行每个 verify bucket，建立本机、本进程的成本先验；
- acceptance、draft/verify cost 和 route workload 都输出独立准确性指标；
- gate 以相同 workload/cache/hardware 的 matched fixed K 为对照；若同轮提供 fixed sweep，则再
  自动对最优 fixed oracle 检查，均允许最多 5% TPOT fallback。

没有改动生产 `auto`，没有增加模型名、GPU 型号、cache ratio 或 prompt 对应的经验阈值。

## 2. 最终算法

### 2.1 Acceptance：online + logits + route

基础 predictor 仍是两个模型共用的 `online_guarded`：请求内按 depth 维护 censored acceptance
posterior，并乘相对 logit-entropy guard 与异步 runtime route-cache resident-mass guard。首次
拒绝之后的 draft token 不可观测，不参与 predictor 准确性或在线更新。

旧实现直接使用 acceptance 的 95% lower confidence bound。高 acceptance 的 DeepSeek 上，这会
把大量本来应该继续到 K4 的决策压回 K1。最终 action 改为：

```text
raw_bias = mean(predicted_acceptance - observable_outcome)
optimism_bias = max(0, error_sum / (observable_count + online_prior_weight))
alpha_action = clamp(alpha_nominal - optimism_bias, 0, 1)
```

只修正真实观测到的乐观方向；悲观 predictor 不再被二次降低。`online_prior_weight=8` 与原
posterior 共用，避免一次早期拒绝把整条请求的未来 alpha 从 0.9 瞬间降为 0。原 95% lower
bound 继续输出为诊断字段，不再控制 action。

### 2.2 全局 bucket MPC

在当前边界 K，控制器为每个更长的 graph bucket `b` 构造未来 alpha，并计算：

```text
T_nominal(b) = (K * draft_mean + (b-K) * draft_mean + verify_mean[b])
               / expected_output_tokens(alpha_nominal[1:b])
target = argmin_b T_nominal(b)
```

当前 token 的 entropy/route 异常只影响紧邻的未知 token；更远位置使用请求内 online posterior，
不会把一次异常按连乘外推到整个 horizon。选出全局 target 后才计算风险 action，并在下一个整数
边界重新规划。这既允许跨过局部峰值，也保留每个整数 K 的退出机会。

### 2.3 本机成本先验与有方向的风险

普通 prefill warmup 不会执行 speculative verify graph，因此不能完成 verify bucket warmup。
`--warmup-verify-buckets` 会在计时前对每个 bucket 运行三次短 speculative request：第一次只热
shape，后两次形成 system-local bucket mean/error。每次只采目标 full shape，tail verify 不会
误入 bucket。该表跨请求保留；普通 draft/verify EWMA 和 semantic state 仍按请求重置。

成本模型把 system bucket prior 与请求内同 bucket observation 按样本数融合。组件准确性继续
记录 absolute error、rectified underprediction error、bias、MAE、RMSE 和 MAPE；action 风险只
使用持续的正向 signed residual：

```text
signed_bias_ema = EMA(actual_cost - previous_prediction)
risk_of_mean = max(0, signed_bias_ema) / sqrt(effective_EWMA_samples)
T_action(target) = (draft_mean + draft_positive_bias_risk
                    + verify_mean[target] + verify_positive_bias_risk)
                   / expected_output_tokens(alpha_action)
```

成本被高估时，名义 action 已经偏保守，不能再因 absolute jitter 重复收费；随机正负残差也不应
稳定产生正罚项。若服务器负载持续升高，signed bias 会转正并恢复保护。EWMA 有效样本数由
`history_alpha` 自动决定，不随服务器运行时长无限增长。

## 3. 性能结果

所有路径均相对于：

```text
results/model_free_dynamic_k_optimization_20260906/
```

### 3.1 接受的最终节点

| 模型 / cache ratio | dynamic TPOT | fixed 对照 | delta | 输出 | 路径 |
|---|---:|---:|---:|---:|---|
| Qwen / 0.30（实际 38/128） | **28.691899** | fixed K6 28.289825 | `+1.421%` | 8/8 | `e104_qwen_capacity030_signed_bias_risk_mpc/` |
| Qwen / 0.10（实际 13/128） | **46.373468** | fixed K1 45.812117 | `+1.225%` | 8/8 | `e105_qwen_capacity010_signed_bias_risk_mpc/` |
| DeepSeek / 0.65625（42/64） | **22.474185** | fixed K4 21.683014 | `+3.649%` | 16/16 | `deepseek_e102_capacity066_signed_bias_risk_mpc/` |
| DeepSeek / 0.10（实际 6/64） | **49.700473** | fixed K1 49.092269 | `+1.239%` | 16/16 | `deepseek_e103_capacity010_signed_bias_risk_mpc/` |

四项都在相同系统设置的 fixed 对照 5% 以内。此前同一全局 MPC、修改成本风险前的低容量结果
也分别为 Qwen `45.367689 vs fixed K1 45.812117`（`-0.970%`，E96）和 DeepSeek
`48.382477 vs fixed K1 49.092269`（`-1.446%`，E97），说明低容量自动收缩不是某个模型的
固定 K 特例。

低容量另有独立 fixed sweep：E81 的 Qwen K1/K2/K4/K9 为
`44.967458/45.921343/51.164896/69.008965`，E79 的 DeepSeek K1/K2/K6 为
`49.145256/52.418558/75.206985`，已测 oracle 都是 K1。高容量表格使用当前固定默认 K6/K4
作为 matched baseline，不把未运行的全 K sweep 描述成 oracle。

chosen-K 分布证明策略没有被两个端点人为框定：

- Qwen 0.30：`{0:2, 1:23, 2:26, 3:75, 4:40, 5:22, 6:27, 7:21, 8:15}`；
- Qwen 0.10：`{0:3, 1:556, 2:11, 3:5, 4:4}`；
- DeepSeek 0.65625：`{0:6, 1:200, 2:29, 3:92, 4:14, 5:6, 6:22}`；
- DeepSeek 0.10：`{0:9, 1:635, 2:1, 3:1}`，高 CPU execution 比例下自动收缩到 K1。

### 3.2 关键消融与失败节点

| ID | 改动 | TPOT / delta | 决策 |
|---|---|---:|---|
| E82/E83 | 首次连续 K，Qwen ratio 0.10 顺序平衡 | dynamic/fixed `44.699127/45.527924`，`-1.821%` | 证明连续 K 可在低容量收缩 |
| E84/E91 | 连续 K，Qwen ratio 0.30 顺序平衡 | dynamic/fixed `30.627717/29.566009`，`+3.591%` | 在 5% 合同内，但继续优化 |
| E92 | 只增加真实 verify bucket warmup | `+8.029%` | warmup 必要但不等于好 controller |
| E93 | system bucket cost prior | `+6.694%` | 成本面可用，但相邻决策仍过保守 |
| E94 | mean uncertainty + targeted warmup | `+8.114%` | absolute jitter 罚项过大 |
| E95 | 全局 bucket MPC，Qwen ratio 0.30 | `+1.942%` | 接受全局搜索设计 |
| E98 | 全局 MPC，DeepSeek ratio 0.65625 | `+10.286%` | 425 个 K1 决策中 182 次 risk flip |
| E100 | 只用在线 optimism correction | `+8.848%` | 改善但未过 5% |
| E101 | rectified underprediction risk | `+7.219%` | 普通噪声仍总会产生正罚项 |
| E102 | signed positive-bias risk | **`+3.649%`** | 接受 |

E100 的 690 次边界中有 152 次从 nominal continue 被 absolute cost risk 翻成 stop；K1 边界就有
87 次。E102 把平均 lookahead risk penalty 降至 0.514 ms，同时仍保留持续低估保护和每次边界
重规划，最终跨过 DeepSeek 的 5% gate。

## 4. 组件准确性

`scripts/analyze_model_free_dynamic_k.py` 现在同时报告：

- acceptance：只对可观测 prefix/首次拒绝计算 bias、MAE、Brier、ECE、confidence bins 和
  by-depth；
- draft/verify cost：all/warm bias、MAE、RMSE、MAPE、by-verify-length，以及 action 使用的
  signed-bias EMA；
- route workload：`1-runtime_cached_mass` 预测的 CPU route ratio 对实际 verify CPU route
  ratio 的误差/相关性，以及二者与 verify cost 的原始和 bucket-centered correlation；
- planner：全局 lookahead 次数、跨局部峰值次数、target histogram、acceptance/cost risk。

代表性结果：

| 组件 | Qwen ratio 0.30（E104） | DeepSeek ratio 0.65625（E102） |
|---|---:|---:|
| acceptance bias | -0.03919 | -0.05242 |
| acceptance Brier / ECE | 0.08651 / 0.06063 | 0.08992 / 0.06122 |
| warm draft MAE | 0.60193 ms | 0.45843 ms |
| warm verify MAPE | 15.17% | 9.55% |
| route predicted-vs-actual Pearson | 0.38209 | 0.25882 |
| bucket-centered predicted CPU ratio vs verify cost | 0.37363 | 0.20929 |
| bucket-centered actual CPU ratio vs verify cost | 0.89561 | 0.86613 |

两个 acceptance predictor 都是保守 bias，避免了原 trained predictor 的乐观 length 失控。实际
CPU/GPU execution ratio 与 verify cost 高度相关，证明“用 draft route 预测 verify 成本”方向
有价值；但当前异步 route-cache proxy 对实际 ratio 的相关性仍弱，不足以安全启用线性成本
修正。因此本节点保留 route 对 acceptance 的异常 guard 和完整 shadow 准确性评估，没有为了
当前分数把噪声 route proxy 硬塞进 verify latency 公式。

## 5. 复现

以 DeepSeek 高容量回归为例：

```bash
conda run -n nano_moe_refactor --no-capture-output python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen --cases model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --cache-ratio 0.65625 --warmup-verify-buckets \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e98_capacity066_global_bucket_mpc/fixed_k4/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e102_capacity066_signed_bias_risk_mpc
```

单独重算组件报告：

```bash
python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e102_capacity066_signed_bias_risk_mpc/model_free \
  --output /tmp/deepseek_e102_analysis.json
```

runner 的 `comparison.json` 同时保留 exact win、旧 2% 审计字段和当前 5% fallback gate；只有
workload、sample count、output length、batch size 与 cache ratio 全部一致的 fixed case 才能
成为 oracle。完整命令、环境 manifest、逐请求 CSV、profile 和 analyzer JSON 都在上述目录。

## 6. 验证

核心 dynamic-K 定向 suite 覆盖 predictor、sampler、spec engine、成本模型、真实 warmup、两模型
配置、runner/oracle 和 analyzer：

```text
177 passed, 4 subtests passed
```

沿用历史排除清单的全仓维护选择为：

```text
692 passed, 7 skipped, 8 deselected, 7 subtests passed
```

raw broad suite 为 `715 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`；8 个 failure
与 33 个 collection/setup error 和前一节点记录的历史指纹相同，没有新增失败类型。另有
`compileall`、`git diff --check`、配置解析和四个真实 GPU workload 全部通过。环境没有安装
`ruff`，因此没有把未执行的 lint 冒充通过结果。

## 7. 决策

接受 continuous global-bucket MPC、真实 verify bucket warmup、先验收缩的在线 optimism
correction、system/request cost 融合和 signed positive-bias risk，作为 Qwen/DeepSeek 共用的
下一版 opt-in `online_guarded` 实现。旧 `analytic`、`online_history`、`hybrid` 和 coarse
bucket 配置仍可作为显式消融使用，但不再是最终推荐配置。

生产 `auto` 继续 fixed K6/K4；当前证据覆盖同服务器、同 GPU class、多个物理设备和多个 cache
容量，但还不足以把 opt-in 实验策略提升为自动默认。
