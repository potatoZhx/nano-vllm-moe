# B7a：recent verify phase1，budget 2

日期：2026-08-27

来源：

- `41008d4 perf(prefetch): reuse recent verify routes in phase1`；
- `1602a85 perf(prefetch): retain recent phase1 budget two`。

状态：RTX 4090 迁移保留

## 结论

单独把 phase1 的 lifetime-frequency selector 换成 recent verify、仍使用 budget4 时，TPOT
回退 2.07%。来源后续的 budget2 正好针对新增 publication/cache 竞争：当前分支把每轮 recent
候选上限从 4 收紧为 2 后，两轮为 26.892673、27.026729 ms/token。相对最近 B4 control
27.311064 分别改善 1.53%、1.04%；两轮同方向，合并 26.959701 ms/token，相对同日两次
taskset control 合并 27.489272 改善 1.93%，因此保留。

## 设计与边界

`PredictivePrefetchRuntime.submit_phase1_prefetch()` 仍只针对最后一个 segment：

1. opt-in 时从现有 `verify_segment_index.candidates_for_layer_range()` 读取上一轮 verify 的
   score/count/age 排名；
2. recent index 为空的首轮回退 lifetime access frequency；
3. 两条路径共享原来的 cache/pending/inflight、victim selection、reservation 和 transfer
   语义；
4. `predictive_phase1_budget=2` 同时限制 selector 返回量和实际 submit 量；
5. standard sampling、dynamic draft length、verify vpb4、cache slot 数和 B4 LUT fusion 不变。

通用 `Config` 保持 budget4、recent=false，避免改变未测部署。明确标注为 Local 4090
evaluation default 的 `k12_transfer_step` 和 `scripts/refactor_baseline.sh` 才使用 budget2、
recent=true；两者都允许显式恢复 budget4/frequency。

## 前置条件

B6 lifecycle 样本的 phase1 publication 共 308 次、39 个唯一 `(layer, expert)`，重复率
87.34%；282 个可追踪驻留窗口的中位数为 8 steps。recent selector 因而有真实历史可用，
不是空开关。budget4 正式轮的 recent candidate/round 为 335/83.75，frequency fallback 为
0，证明上一轮 verify index 在每个 phase1 round 都生效。

## 正确性与接线

目标测试结果：

```text
61 passed, 3 subtests passed
```

覆盖：recent 候选压过 lifetime 高频项、空 index 回退、Config 默认、benchmark CLI/runtime
接线、B4 cache lifecycle。两轮 budget2 正式请求均为 24/24、固定 512 output token、无
validation error。

## 性能与机制

| 指标 | B4 control | recent budget4 | recent budget2 首轮 | recent budget2 复验 |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 27.311064 | 27.455956 | **26.892673** | **27.026729** |
| TPOT p50 | 27.045790 | 26.984694 | 26.820262 | 26.818988 |
| TPOT p90 | 28.864197 | 30.263844 | 28.745765 | 29.311641 |
| TPOT p99 | 31.284412 | 32.146813 | 29.261423 | 30.376467 |
| decode tok/s | 36.719388 | 36.610734 | 37.270475 | 37.131072 |
| decode steps | 84.1667 | 83.7500 | 82.3333 | 82.6250 |
| mean step wall | 166.0018 ms | 167.8012 ms | 167.0295 ms | 167.4374 ms |
| acceptance | 0.769123 | 0.770654 | 0.783078 | 0.776673 |
| phase1 submit/request | 336.17 | 335.00 | **164.33** | **164.92** |
| publication/request | 7727.50 | 7795.63 | **7467.42** | **7548.50** |
| prefetch wait/request | 55.39 ms | 55.31 ms | **52.86 ms** | **53.23 ms** |
| verify forward | 11.1413 ms | 11.4143 ms | **10.9126 ms** | 11.1599 ms |

budget2 将 phase1 submit 稳定减半，并把 budget4 增加的 publication 反向压到 B4 control
以下；prefetch wait 也在两轮都下降。它相对 budget4 的两轮 TPOT 改善为 2.05%、1.56%，
机制与端到端方向一致。

结果目录：

- `results/opt/swport_b7_budget2_20260827/`；
- `results/opt/swport_b7_budget2_repeat_20260827/`。

直接 fallback：

```bash
REFACTOR_PREDICTIVE_PHASE1_RECENT_VERIFY=false \
REFACTOR_PREDICTIVE_PHASE1_BUDGET=4 \
  bash scripts/refactor_baseline.sh k12
```
