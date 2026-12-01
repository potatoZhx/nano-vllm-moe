# Fixed-K=4 pipeline figure

新 adaptive-budget 配置的完整实验图、数据和脚本见 [adaptive_budget_k4_20260913_122250](adaptive_budget_k4_20260913_122250/README.md)。该版本选择 OFF R13 / ON R5，完整轮 144.245 → 109.758 ms，并另附逐 verify segment 的自适应容量图。

这是 paper 用的四轨道完整轮次 pipeline 图，数据、脚本和输出都在本目录。选择规则是 `selected_pairs.json` 中的 `both_accept_4`：OFF 的 R13 与 ON 的 R14。每个窗口都包含 4 次 draft（每次 4 个 segment）和 1 次 verify（4 个 segment）；两次 verify 都接受 4 个 draft token，并生成 5 个新 token。完整轮次 OFF 为 141.460 ms，ON 为 106.729 ms；其中 verify 分别为 85.418 ms 与 37.132 ms，CPU experts 分别为 69.355 ms 与 16.212 ms。

配对来自独立 profile 进程，起始上下文不同，因此图用于展示一个代表性 pipeline 形态，不作为严格配对的端到端因果估计。H2D 和 D2H 是 CUPTI 记录的实际设备传输区间；GPU 轨道包含全部 GPU kernel（包括 mapped CPU-output read），CPU 轨道只包含原生 CPU expert forward body。

源数据是 `/home/linke/nano-vllm-moe-cache-update/experiments/prefetch_pipeline/qwen_incremental_k4_20260913_0320` 的 Nsight timeline，抽取后的自包含数据为：

- `pipeline_intervals.csv`：四条资源轨道的逐事件起止时间、字节数和原始事件名；
- `pipeline_segments.csv`：完整轮次 20 个 segment（D1–D4、V）的 GPU 执行包络；
- `selection.json`：选择依据、窗口、总 busy time 和数据来源。

重新绘图（不需要 GPU）：

```bash
python plot_k4_pipeline.py
```

若需要从原始 profile 重新抽取并绘图：

```bash
python plot_k4_pipeline.py --extract \
  --source /home/linke/nano-vllm-moe-cache-update/experiments/prefetch_pipeline/qwen_incremental_k4_20260913_0320
```

输出为 `k4_best_pipeline.png`、`k4_best_pipeline.pdf` 和 `k4_best_pipeline.svg`。图顶部按时间展示 D1、D2、D3、D4 后接 V；轨道右侧的数值是该资源在完整轮次窗口内的事件 duration 之和。不同轨道存在重叠，不能将这些数值相加得到调用时延。
