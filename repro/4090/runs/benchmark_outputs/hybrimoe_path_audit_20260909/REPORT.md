# HybriMoE 输出和论文调用路径审计

日期：2026-09-09。对象：现有 DeepSeek-V2-Lite F16 GGUF benchmark。

结论：当前目标函数输出正确，但整段输出被 token 上限截断；当前运行的是 HybriMoE 仓库的 CPU 路由专家配置，不是完整论文方法。此前标为 HybriMoE 的 24.36/24.44 ms 数据必须按此限定解释，不能作为论文方法的复现性能。

## 输出验证

重新运行一个 HumanEval/0 请求（greedy，64 tokens，16 CPU 计算线程，CPU64–95、GPU2），并重验此前串行、并行的原始输出。三次输出完全一致，提取目标函数后均通过数据集原始测试。完整输出末尾为 `if __name__ ==`，因达到 64 token 上限而截断，拼接 prompt 后整段代码有 SyntaxError。因此只能确认本条请求的目标函数正常，不能声称完整代码可直接执行，也不能据此证明全数据集正确或与 HF logits 一致。

证据：[output_audit.json](output_audit.json)、[原始结果](results.jsonl)。

## 实际调用路径

[脚本](/home/linke/baseline_docs/bench_hybrimoe_tpot.py:104)设置所有层 `load_size=0`、`prefetch_size=0`。
[规则](/home/linke/HybriMoE/ktransformers/optimize/optimize_rules/DeepSeek-V2-Lite-BF16.yaml:40)将生成专家设为 `KExpertsCPU`，关闭逐层 prefill 切换。
26 个 MoE 层运行时均处于 GENERATE 状态，生成后端全为 KExpertsCPU；声明的 KExpertsTorch prefill 后端本次未调用。

普通调用：KDeepseekV2MoE → KTransformersExperts → KExpertsCPU.forward → CPUInfer。
CUDA Graph 捕获：KDeepseekV2MoE → KExpertsCPU.submit_for_one_decode → CPUInfer CUDA stream 回调；GPU 计算共享专家，sync 后合并；后续重放图。
注意：GPU 上有 attention/shared experts，并不等于路由专家采用论文动态 CPU/GPU 分配。

| 运行时观测项 | 次数或状态 |
|---|---:|
| KExpertsCPU.forward / submit | 各 52 |
| KExpertsCPU.submit_for_one_decode / sync_for_one_decode | 各 26 |
| KExpertsTorch.forward | 0 |
| KExpertsMarlin.forward | 0 |
| KExpertsCache.calc_experts | 0 |
| KExpertsCache.prefetch_expert | 0 |
| KExpertsCache 实例（请求前后） | 均不存在 |
| KScoreAwareCache.update_priority_scores | 78 |
| CUDAGraphRunner.capture / forward | 1 / 62 |

计数为模型加载后的一次请求内 Python 调用，包括捕获/预热；CUDA Graph 重放不会重新进入 Python 专家方法，不能将这些数字解释成全部 token 的 C++ kernel 次数。路由分数更新确实存在，但没有专家缓存消费这些分数完成替换，不能据此宣称 score-aware 专家缓存启用。

证据：[path_audit.json](path_audit.json)。插桩脚本：[audit_hybrimoe_path.py](/home/linke/baseline_docs/audit_hybrimoe_path.py)。插桩本次 TPOT 约 24.45 ms，仅作诊断，不替代此前性能数据。

## 与论文及作者入口对照

论文核心为层内动态 CPU/GPU 调度、跨层 impact-driven 预取、score-aware 专家缓存，见[论文 IV-B / IV-C / IV-D](https://arxiv.org/html/2504.05897v1)。
作者仓库 [README](/home/linke/HybriMoE/README.md) 的示例配置使用非零 cache_size 和 [DeepSeek-V2-Chat-gpu.yaml](/home/linke/HybriMoE/ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-gpu.yaml)，其专家后端为 KExpertsMarlin。
本地 [KExpertsMarlin.forward](/home/linke/HybriMoE/ktransformers/operators/experts.py:423) 进入 KExpertsCache.calc_experts 分配 CPU/GPU 专家并执行缓存/预取相关路径。当前规则完全绕过这一分支。
作者 README 示例自身也把 prefetch_size 设为 0；因此不能只凭预取关闭判定方法不符。本次判定依据是动态调度分支未进入、GPU 路由专家缓存不存在、全部路由专家固定使用 CPU 的联合证据。

## 结果使用与后续要求

保留原始测量，不改写 token、输出或计时。此前文档中的 HybriMoE 应解释为“基于 HybriMoE 仓库的 CPU 路由专家变体”。本次审计没有切换后端或改动模型数学计算。
若要作为论文 baseline，需要适配并启用动态调度及非零 GPU 专家缓存，明确预取配置；验证实际专家分配、缓存命中/替换和输出，再重新测量。不能把 YAML 后端名字改掉就视为完成适配，尤其现有权重为 F16。
