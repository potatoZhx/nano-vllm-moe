# Adaptive-budget fixed-K=4 paper plots

本目录保存 `qwen_cache_update_adaptive_budget` 重跑实验的自包含数据、绘图脚本和 PNG/PDF/SVG 输出。

`adaptive_budget_k4_pipeline.*` 是四轨道完整轮 pipeline 主图。选择 OFF R13 与 ON R5，两轮都执行 4 次 draft、1 次 verify，并接受 4 个 draft token、生成 5 个新 token。窗口各包含 20 个 GPU segment：D1–D4 各 4 个，verify 4 个。

| 选中完整轮 | OFF R13 | ON R5 | ON 相对变化 |
|---|---:|---:|---:|
| full round | 144.245 ms | 109.758 ms | -23.91% |
| verify | 88.188 ms | 36.538 ms | -58.57% |
| CPU experts | 72.444 ms | 15.294 ms | -78.89% |
| GPU kernel busy | 66.375 ms | 71.671 ms | +7.98% |
| H2D busy | 0.010 ms | 27.012 ms | 新增预取传输 |
| D2H busy | 0.226 ms | 0.516 ms | 新增记录区间 |

GPU/CPU/H2D/D2H 会并行，busy time 不能相加成 full-round latency。H2D 与 D2H 使用实际 CUPTI device interval；GPU 轨道包含 mapped CPU-output read kernel；CPU 轨道只包含 native expert forward body。两个窗口来自独立 profile 进程，起始上下文不同，所以这是接受数相同的代表性 pipeline 图，不是同上下文配对测量。

`adaptive_budget_evolution.*` 展示 profile 中 14 个完整 K=4 round 的 verify source S0–S3 时间容量与实际提交量。32 是资源上限，实际容量和提交量都没有固定发满。原始数据在 `adaptive_budget_states.json`。

`round_acceptance.*` 展示每一轮的 verify 时延、CPU expert 计算时间和接受 draft token 数。完整 K=4 轮中，OFF 平均接受 **2.16/4**，ON 平均接受 **3.29/4**；ON 有 10/14 轮接受满 4 个，OFF 为 4/19。OFF/ON 是独立轨迹，接受长度分歧后相同 round index 不代表相同上下文；阴影柱和空心方框标记 K<4 的输出尾轮。

主图的自包含数据：

- `pipeline_intervals.csv`：四条资源轨道的 40,065 个逐事件区间、字节数、原始 lane 和事件名；
- `pipeline_segments.csv`：OFF/ON 各 20 个 segment 包络；
- `selection.json`：选择规则、完整窗口、接受数与资源 busy time；
- `validation.json`：完整 K=4 结构和四资源轨道检查；
- `round_acceptance.csv`：OFF 21 轮、ON 15 轮的逐轮接受数和 profile 时间；
- `acceptance_summary.json`：完整 K=4 分布、均值与总接受率；
- `provenance.json`：commit、working-tree diff、配置与原始 profile hash。

只用本目录数据重新绘图和验证：

```bash
python plot_adaptive_budget_pipeline.py
python plot_adaptive_budget_evolution.py
python plot_round_acceptance.py
python validate_paper_plots.py
```

若要从原始 Nsight profile 重新抽取主图：

```bash
python plot_adaptive_budget_pipeline.py --extract \
  --source /home/linke/nano-vllm-moe-cache-update/experiments/prefetch_pipeline/qwen_adaptive_budget_k4_20260913_122250
```
