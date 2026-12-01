> 更正：MMLU-Pro 应为原脚本默认 validation 全量 70 条。错误 test 结果已移至 excluded_test_split，不纳入汇总。每个 baseline 共 314 条，三者共 942 条。当前恢复协调器为 resume_deepseek_validation_parallel.py。

# DeepSeek-V2-Lite 三 baseline 全量并行任务

启动：2026-09-09 10:59 UTC。任务正在后台执行，本文不表示运行完成。

沿用已验收实现与精度；HybriMoE 是 CPU 路由专家变体，不是论文混合专家路径。新 wrapper 只负责资源绑定和检查，不修改模型、调度算法或权重类型。

| Baseline | GPU | CPU 允许范围 | NUMA | 计算线程 |
|---|---:|---|---:|---:|
| HybriMoE | 2 | 64–95 | 1 | 16 |
| Mixtral-Offloading | 0 | 0–31 | 0 | 16 |
| MoE-Infinity | 1 | 32–63 | 0 | 16 |

各模型加载前绑定 NUMA 内存策略。模型加载后及每条请求前后核验线程亲和性；MoE-Infinity 内部越界的辅助线程重新绑定。CPU 范围为 32 个物理核的允许集合，计算线程数为 16，不是 32。

三个 baseline 并行，各自依次跑 MT-Bench（80 条首轮请求）、HumanEval（164 条）、MMLU-Pro validation（70 条）。每个 baseline 314 条，总计 942 条。沿用现有 MT-Bench 首轮口径，没有执行第二轮对话。不运行 test 集。

参数：limit=-1，offset=0，max_new_tokens=512，greedy，raw prompt，seed=123；允许 EOS 自然结束，不强制生成满 512。沿用总上下文预算 4096 和左截断设置。每个数据集独立子进程，单模型串行处理该数据集全部请求。

- coordinator.json：后台协调器、suite PID、命令和完成状态。
- 各 baseline/suite_status.json：数据集状态。
- 各 baseline/datasets/<dataset>/results.jsonl：逐条输出/计时，持续写入。
- 各数据集 resources.json、resource_health.json：线程数与亲和性核验。
- 各 baseline/logs/：日志；完成后 suite 自动汇总 CSV。

状态命令：`python /home/linke/baseline_docs/status_deepseek_full_parallel.py`。

该任务可能持续数日，具体取决于自然输出长度；后台协调器与 worker 不依赖聊天会话存活。原始记录保留失败项，不能将任务启动或进程退出视为全部请求通过。
