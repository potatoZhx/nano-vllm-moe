# 当前默认入口重新审计

2026-09-09 10:44 UTC。此次独立重跑，没有沿用旧的运行时数据，没有修改被测实现。尚未收到其他适配入口的位置，因此结论仅覆盖 `/home/linke/baseline_docs/bench_hybrimoe_tpot.py` 的 DeepSeek 默认配置。

## 输出

HumanEval/0，DeepSeek-V2-Lite base，F16 GGUF，raw prompt，greedy，最多 128 tokens；CPU64–95、16 计算线程、GPU2、CUDA Graph。实际生成 84 tokens 后结束。目标函数通过原始 HumanEval 测试；prompt 加完整生成代码可通过 Python 语法解析。末尾完整生成 `if __name__ == "__main__": ... doctest.testmod()`，消除了之前 64 token 上限的截断。

本次诊断 TPOT 24.268 ms/token（graph replay only，插桩运行），不作为新的严格性能对比。单例测试不等同于全数据集准确率或 logits 对齐。

## 方法路径

26 个 MoE 层生成后端均为 KExpertsCPU，模式 GENERATE。所有层 load_size 为 0、prefetch_size 为 0。KExpertsCache 请求前后均未创建。

| 观测 | Python 调用次数 |
|---|---:|
| KExpertsCPU.forward | 52 |
| KExpertsCPU.submit_for_one_decode | 26 |
| KExpertsMarlin.forward | 0 |
| KExpertsTorch.forward | 0 |
| KExpertsCache.calc_experts | 0 |
| KExpertsCache.prefetch_expert | 0 |
| KScoreAwareCache.update_priority_scores | 78 |
| CUDAGraphRunner.capture | 1 |
| CUDAGraphRunner.forward | 82 |

计数涵盖请求内 Python 调用（含图捕获/预热）；图重放不重新进入专家 Python 方法，不能据此推算全部 C++ kernel 次数。分数更新不代表专家缓存替换已启用。

实际为 KDeepseekV2MoE → KExpertsCPU → CPUInfer，共享专家/attention 位于 GPU；图捕获走 CPU 专家 CUDA stream 回调。仓库动态 CPU/GPU 路由专家分配位于 KExpertsMarlin.forward → KExpertsCache.calc_experts，本次未进入。当前入口仍不符合论文核心动态调度、专家缓存及预取的完整方法路径。

参考：[论文](https://arxiv.org/html/2504.05897v1)及[前次源码对照报告](/home/linke/benchmark_outputs/hybrimoe_path_audit_20260909/REPORT.md)。

## 可复核证据

- [原始输出和计时](results.jsonl)
- [输出验证](output_validation.json)
- [运行时路径计数](path_audit.json)
- [运行配置](run_config.json)
- [被测源码 SHA256](source_sha256.json)

若用户的新适配在其他目录、规则或启动命令下，本报告不能用于判定该未测试入口。
