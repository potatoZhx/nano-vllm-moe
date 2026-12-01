# DeepSeek-V2-Lite 已有实验结果快照

截止 UTC 20260910T080601Z。后台任务继续运行，本目录为独立快照。

## 当前有效数据集结果

TPOT 为每请求 TPOT 的算术平均/中位数/P95；仅统计有效计时记录。完整与部分结果分开标识。ok 表示请求和计时成功，不代表答案正确。
| Baseline | 数据集 | 已完成/应有 | 覆盖 | TPOT 均值 ms | 中位数 ms | P95 ms | TTFT 均值 ms | 平均输出 tokens | 达512条数 |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|
| hybrimoe | mt_bench | 80/80 | complete | 24.48 | 24.46 | 24.65 | 293.98 | 462.19 | 66 |
| hybrimoe | humaneval | 164/164 | complete | 24.47 | 24.48 | 24.59 | 431.37 | 429.57 | 127 |
| hybrimoe | mmlu_pro | 70/70 | complete | 24.45 | 24.48 | 24.59 | 424.20 | 463.97 | 61 |
| mixtral_offloading | mt_bench | 80/80 | complete | 186.91 | 189.83 | 200.49 | 1845.69 | 495.14 | 76 |
| mixtral_offloading | humaneval | 164/164 | complete | 191.33 | 197.62 | 206.86 | 2159.70 | 459.70 | 141 |
| mixtral_offloading | mmlu_pro | 70/70 | complete | 190.97 | 192.74 | 207.11 | 2099.02 | 491.59 | 66 |
| moe_infinity | mt_bench | 80/80 | complete | 72.38 | 74.25 | 81.23 | 820.69 | 479.51 | 73 |
| moe_infinity | humaneval | 164/164 | complete | 83.62 | 85.22 | 95.40 | 1015.99 | 366.73 | 109 |
| moe_infinity | mmlu_pro | 70/70 | complete | 71.03 | 72.23 | 81.54 | 972.35 | 452.90 | 59 |

## 口径与可比性

- 模型 DeepSeek-V2-Lite base；batch=1；greedy；raw prompt；自然停止，最多512 tokens；总上下文预算4096。MMLU-Pro 为 validation 70条，MT-Bench 为80题首轮，HumanEval为164题。
- HybriMoE 是已适配的 CPU 路由专家变体，不是完整论文方法：GPU BF16、CPU专家 F16权重/BF16接口。此处没有使用撤回的4-bit草稿。
- HybriMoE TPOT 仅统计 CUDA Graph replay；其他两者为首token后的decode。不得称为完全相同计时口径。
- 三个baseline并行启动，各自独立推进；部分数据集发生在其他baseline加载/不同数据集阶段，不能视为逐题同步的严格并发对照实验。
- 已观察到相同原始题目的prompt token数不一致（首个MT-Bench：HybriMoE/MoE-Infinity=24，Mixtral=23），表明tokenizer/特殊token处理尚未完全对齐。输出也不同；当前仅能比较各自现有适配的性能，不能声称数值等价或准确率相同。
- below_512仅表示未达到长度上限；不能仅凭长度确认每条请求的具体停止原因。全量任务未运行答案评分，不报告MMLU准确率、MT-Bench质量分或HumanEval全量pass@1。

资源：HybriMoE GPU2/CPU64–95/NUMA1；Mixtral GPU0/CPU0–31/NUMA0；MoE-Infinity GPU1/CPU32–63/NUMA0。均16计算线程，绑定NUMA内存。

## 相同样本集合（仅阶段性参考）

使用三者均已有有效记录的sample_id交集，详见 common_samples.csv。它只统一题目集合，并未统一token序列、输出长度或执行时刻。

## 排除与失败记录

- hybrimoe：错误MMLU-Pro test结果 243 条，完全排除。
- mixtral_offloading：错误MMLU-Pro test结果 0 条，完全排除。
- moe_infinity：错误MMLU-Pro test结果 51 条，完全排除。
- moe_infinity/humaneval此前进程退出码-11（SIGSEGV），历史失败状态：recovered；本次有效结果仅统计恢复后的记录。

## 历史单请求实验（不混入本次512-token统计）

| Baseline | 旧DeepSeek TPOT | 旧Qwen TPOT | 同资源串行DeepSeek | 同资源并行DeepSeek |
|---|---:|---:|---:|---:|
| hybrimoe | 36.19 | 52.29 | 24.44 | 24.36 |
| mixtral_offloading | 208.05 | 296.48 | 207.66 | 206.92 |
| moe_infinity | 91.29 | 148.84 | 90.53 | 92.23 |

单位ms/token。历史请求上限64，DeepSeek目标函数经提取后通过HumanEval/0原始测试；不代表完整输出必然未截断。旧HybriMoE基准与后续NUMA绑定不同，不可把36→24ms解释为并发带来的提升。单请求并发重叠不覆盖整个decode，不能据此推断持续并发无影响。

文件：summary.csv汇总；records.csv逐请求指标；*_results.jsonl原始输出快照；summary.json含排除/失败记录。未修改原始结果。
