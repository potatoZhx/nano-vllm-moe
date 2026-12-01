> 2026-09-09 调用路径审计更正：本文 HybriMoE 测量实际使用 CPU 路由专家配置（KExpertsCPU、GPU 专家缓存为 0），未执行论文动态 CPU/GPU 专家调度，不能作为完整论文方法的复现结果。输出通过的是提取目标函数后的 HumanEval/0 测试，64 token 原始输出末尾有截断。[审计报告](/home/linke/benchmark_outputs/hybrimoe_path_audit_20260909/REPORT.md)。

# DeepSeek-V2-Lite 三 baseline 验收（2026-09-09）

三个模型适配、三个数据集的 benchmark/suite 入口均已完成。每个 baseline 完成一条 DeepSeek 请求及一条 Qwen 对照，最终均串行运行。

| Baseline | DeepSeek TPOT (ms/token) | Qwen TPOT (ms/token) | 降低 | DeepSeek 输出测试 |
|---|---:|---:|---:|---|
| HybriMoE | 36.19 | 52.29 | 30.8% | HumanEval/0 原始测试通过 |
| Mixtral-Offloading | 208.05 | 296.48 | 29.8% | HumanEval/0 原始测试通过 |
| MoE-Infinity | 91.29 | 148.84 | 38.7% | HumanEval/0 原始测试通过 |

## 条件与证据

- 同一 HumanEval/0 题目，batch=1、greedy、最多生成 64 tokens、上下文预算 4096；每个系统固定单 GPU 和 16 CPU inference threads。
- DeepSeek 是 base，使用 raw completion；Qwen 沿用原有 chat template，输入 token 数因此不同。Qwen 对照检查连贯输出，不声称其截断文本通过代码测试。
- HybriMoE 沿用 graph replay TPOT，原始 JSONL 同时保存含 capture 统计；另两个系统按首 token 后 N−1 次 decode 计算。
- 完整生成内容、逐 token 时间、run_config 和日志在各模型子目录。`output_validation.json` 记录 DeepSeek 函数测试结果。
- 64-token 上限可能截断函数之后的新顶层语句；验证提取目标函数执行原始测试，未修改 results.jsonl 中的输出。
- 三个数据集 MMLU-Pro、MT-Bench、HumanEval 的九个 dry run 均通过；本次没有运行全量数据集。
- Mixtral 实际 LRU cache miss 的数值检查通过，覆盖 prefill/decode 与非归一化路由权重。

## HybriMoE 性能根因与修复

初测 Qwen 约 490 ms/token 明显偏离部署文档 50–70 ms 的参考。定位到 `third_party/llamafile/iqk_mul_mat.inc` 中每次 F16 SGEMM fallback 都执行的 `printf("case:%d", typeA)`。`python -u` / `PYTHONUNBUFFERED=1` 使这些高频日志成为大量阻塞写操作。

同一单层专家测试：未修复且无缓冲输出时 graph 约 7.16 ms；仅恢复 stdout 缓冲约 0.62 ms；移除热路径打印并重编译 cpuinfer_ext 后，无缓冲模式约 0.49 ms。完整 Qwen 回到 52.29 ms/token，DeepSeek 为 36.19 ms/token。模型数学计算与精度未因该日志修复改变。

旧动态库备份：`../cpuinfer_ext.before_silent_kernel.so`；编译日志 `../hybrimoe_rebuild.log`；诊断日志 `../hybrimoe_latency_*.log`；修复前结果保留在 `../hybrimoe_before_stdio_fix/`，不作为最终验收依据。最终 HybriMoE 运行日志为 `../hybrimoe_fixed_acceptance.log`。

## 运行入口

参见 [DeepSeek 运行说明](/home/linke/baseline_docs/README_deepseek_v2_lite_tpot.md)。机器可读结果：[acceptance.csv](acceptance.csv)、[acceptance.json](acceptance.json)。
