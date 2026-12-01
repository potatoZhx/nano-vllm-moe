# qwen_cache_update_adaptive_budget：固定 K=4 prefetch pipeline

本实验按上一轮相同的固定 K=4 口径，重跑 `qwen_cache_update_adaptive_budget` 的 prefetch OFF/ON 延迟、逐段 Nsight profile、接受 token 重建、真实 DMA 归因和 paper plots。源代码身份是 HEAD `1e0440b3c8fdc73fefe00ac98946df99b1d42823` 加当前未提交的 adaptive-budget 工作树实现；profile 文件本身不在 commit 对象中。配置 SHA256 为 `0343fd20e8417a2bf65da09b7ce494629b99729e637b68de1f9f4c26fca12cf8`，精确 tracked diff 和源码 hash 已保留在 `initial_tracked_changes.patch`、`initial_state.json` 与 `provenance.json`。

## 结论

无 profiler 的 OFF/ON/ON/OFF 交错实验中，ON 的平均 TPOT 为 **21.424 ms/token**，OFF 为 **41.796 ms/token**，下降 **48.74%**。首请求下降 44.81%，进程内复用请求下降 50.72%；两个 OFF 控制进程均值仅漂移 0.40%。

| 无 profiler TPOT | OFF ms/token | ON ms/token | ON 降幅 |
|---|---:|---:|---:|
| 全部 6 请求/模式 | 41.796 | 21.424 | 48.74% |
| 首请求 | 42.070 | 23.217 | 44.81% |
| 复用请求 | 41.659 | 20.528 | 50.72% |

每个模式有 2 个独立进程，每进程依次运行 3 个相同请求。固定 38-token prompt、64-token 输出、temperature=0、seed=42、GPU2、CPU64–96、KT16、KV block 上限 25；`draft_stop_policy=none`、`max_draft_tokens=4`、acceptance predictor 关闭，所以 speculative Dynamic-K 没有参与。配置中的 `predictive_dynamic_budget=true` 属于待测的 prefetch 自适应预算。

新 profile 在 `spec_enable_prefetch=false` 时不能通过配置校验，因为 segment fence、dynamic budget、post-replay submit 和 adaptive feedback 都要求 prefetch。OFF 因此额外关闭这四个只服务于 prefetch 的依赖开关；ON 逐项断言完整 profile 原值。首次被校验拒绝的空样本保存在 `latency_failed_off_validation/`，未加载模型、未进入汇总。

## 为什么变快

独立 Nsight 首请求中，只比较完整 K=4 round，ON 把 verify 的平均 CPU expert body 从 67.494 ms 降到 19.628 ms，CPU routes 从 1270.1 降到 229.9。代价是 verify 内真实 H2D 从约 0 增到 14.313 ms，GPU kernel busy 从 18.900 增到 21.578 ms；资源区间存在重叠，不能相加成调用时延。

| 完整 K=4 verify 均值 | OFF | ON | ON 变化 |
|---|---:|---:|---:|
| verify call | 87.921 ms | 43.019 ms | -51.07% |
| CPU expert body | 67.494 ms | 19.628 ms | -70.92% |
| CPU result sync | 57.326 ms | 9.627 ms | -83.21% |
| CPU routes | 1270.1 | 229.9 | -81.90% |
| H2D DMA busy | 0.002 ms | 14.313 ms | 新增预取传输 |

因此这次收益与预期一致：更多 H2D/GPU 工作换掉了大部分 verify CPU experts 和等待。profile 插桩会改变调度与自适应反馈，只用于机制归因；性能数字以上面的无 profiler ABBA 为准。

## 自适应预算行为

ON profile 捕获 232 个 draft boundary batch，共提交 690 个 expert，平均 2.97 个；捕获 60 个 verify boundary batch，共提交 597 个，平均 9.95 个。verify source S0–S3 的平均实际提交数为 9.80、10.40、7.47、12.13，对应 H2D busy 为 3.476、3.690、2.651、4.343 ms。

时间模型给出的 verify 平均容量为 14.68，但候选、slot、inflight 与剩余窗口会继续缩小实际批量。60 个在线反馈有 3 次 deadline miss（5%，累计 overrun 3.234 ms），另有 20 次在提交循环中因剩余窗口停止。常用 bucket 5 的 S0/S1/S2/S3 容量从 warmup 末的 10/14/14/16 调到请求末的 11/17/17/22；S0 multiplier 从 0.8 恢复到 0.9，其余保持 1.0。

真实权重搬运共 1,287 条 H2D，每条 9 MiB；2,574 条 D2D 对应每次 commit 的 3 MiB 与 6 MiB 两段。所有 H2D 都与 audit transfer 相关，所有 commit 都闭合。能取得前驱 segment 的 1,284 条 H2D 中提前跨界为 0；余下 3 条属于捕获窗口首段，没有窗口内前驱。逐批数据见 `profile/prefetch_batches.csv`、`profile/prefetch_dma.csv`、`profile/weight_d2d.csv` 和 `profile/boundary_validation.json`。

## 接受 token 与输出差异

profile 的 OFF 共 21 轮，接受 42/79 个 draft token；ON 共 15 轮，接受 48/58 个，接受率分别为 53.16% 与 82.76%。这解释了端到端轮数也从约 21 降到 13–15；它是当前执行轨迹的一部分，不能把全部 TPOT 收益只归到单轮 verify 缩短。

12 个无 profiler 请求中，8 个最终 token 序列与首个 OFF 完全相同；4 个 ON 请求在第 61 个生成 token 首次分歧，另外 2 个 ON 请求与 OFF 完全相同。所有请求都生成 64 token 且内部逐轮 prefix/budget 重建通过，但本实验不能给出跨模式 bitwise 输出等价结论。

## Paper plots

paper 目录为 `../../cache_update_optimization_20260911/plots/paper_plots/adaptive_budget_k4_20260913_122250/`。主图选择 OFF R13 与 ON R5，两轮都固定 draft 4 次并接受 4 个 draft token，完整窗口包含 D1–D4 的 16 个 segment 和 verify 的 4 个 segment。完整轮 144.245 → 109.758 ms，verify 88.188 → 36.538 ms，CPU experts 72.444 → 15.294 ms。

同目录的 `round_acceptance.*` 给出全部逐轮接受数以及对应的 verify/CPU 时间，使用自包含的 `round_acceptance.csv`；`adaptive_budget_evolution.*` 给出 S0–S3 的容量和实际提交数。

这两个窗口来自独立进程且起始上下文长度为 78 与 64，主图用于展示最明显且接受数相同的 pipeline 形态，不是同一上下文的成对因果估计。图中的 H2D/D2H 宽度是 CUPTI device interval；灰色空隙是真实轨道空闲，顶部是 20 个 GPU segment 包络。

## 文件与复现

- `analysis_summary.json`：汇总的 latency、profile、接受率、adaptive feedback、边界验证和历史上下文。
- `latency/requests.csv`、`latency/comparison.json`：12 个无 profiler 请求与 ABBA 汇总。
- `profile/off.sqlite`、`profile/on.sqlite`：原始 SQLite；`.nsys-rep` 保留在同目录。
- `profile/*_segments.csv`、`*_phases.csv`、`*_gaps*.csv`：逐 segment 执行时间和等待空隙。
- `plots/timeline_corrected.html`：完整交互时间线，可缩放并跳转 prefetch batch。
- `validation.json`：400 个 OFF 与 292 个 ON segment 的结构及 native CPU 计时验证。

重新汇总和验证不需要 GPU：

```bash
python summarize_latency.py
python analyze_results.py
python summarize_profile.py
python analyze_boundary.py
python summarize_experiment.py
python validate.py
node check_viewer.cjs
```

从空目录重跑 GPU 实验时，先确认 GPU2 空闲，再运行 `python run_latency_abba.py` 和 `./run_profiles.sh`。脚本会串行使用物理 GPU2 与 CPU64–96。
