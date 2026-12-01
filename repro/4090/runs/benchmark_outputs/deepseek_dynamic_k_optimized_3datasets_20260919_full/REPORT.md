# DeepSeek 三数据集 TPOT benchmark（2026-09-19）

版本：`45bf1da161bc823a55a1e87cb60320c4d88b03c8`。314/314 请求通过，生成 160768 tokens；运行前后已跟踪源码 SHA256 一致。

协议：DeepSeek-V2-Lite，direct-active auto，dynamic K=3–6，batch=1，temperature=0.8，seed=20260719，每条固定生成 512 tokens（ignore EOS），CPUInfer 16 线程，NUMA 0，CPU 0–63，单张 RTX 4090（物理 GPU 1）。三个数据集串行、各自独立进程；三个 DeepSeek 优化开关均为 1。

| 数据集 | 样本 | 平均 TPOT (ms) | P50 (ms) | P90 (ms) | 历史均值 (ms) | 降幅 |
|---|---:|---:|---:|---:|---:|---:|
| mmlu_pro | 70 | 17.139 | 17.084 | 18.763 | 19.358 | 11.46% |
| mt_bench | 80 | 16.901 | 16.770 | 18.426 | 18.789 | 10.05% |
| humaneval | 164 | 17.197 | 17.116 | 18.132 | 19.379 | 11.26% |

按请求数加权平均：**17.109 ms**；历史 19.224 ms，降低 **11.00%**。

历史数据来自 `../deepseek_dynamic_k_direct_default_20260915_full/`，benchmark 参数一致，但历史使用 GPU 0，本次使用 GPU 1，因此该对比不代表严格隔离的 kernel 增益。之前的 14.09 ms 使用 greedy、MT-Bench 前 40 条，不能直接比较。当前测试度量生成性能，未测量 MMLU 准确率或 HumanEval pass@1。

TPOT 为每条请求 decode 时间除以 511 个 token 间隔，再对请求取均值。三个数据集所有样本均未截断输入。

原始逐请求数据：[tpot_rows.csv](tpot_rows.csv)；汇总：[tpot_summary.csv](tpot_summary.csv)；验证及对比：[validation_comparison.json](validation_comparison.json)；完整执行命令：[suite_status.json](suite_status.json)。输出文本和 token IDs 保存在 `datasets/`，运行日志位于 `logs/`。
