# HybriMoE 当前 DeepSeek 路径 dtype 核验

结论：不是统一 BF16 权重/计算路径；实际为 GPU BF16 + CPU 路由专家 FP16 权重、BF16 接口及 FP32 中间结果的混合精度路径。

运行时加载当前默认模型和规则后检查，并完成一条 16-token 诊断请求。没有修改模型实现或精度设置。

- config.torch_dtype 与 torch 默认 dtype 均为 torch.bfloat16。
- CPU 专家 26 层的 gate/up/down 类型全部为 GGML_TYPE_F16（1），加载器以 NumPy uint8 原始字节视图传给内核，由类型码按 FP16 解释；不是 GGML_TYPE_BF16（30）。
- GPU KLinearTorch 权重为 torch.bfloat16（完整模块清单见 JSON）。加载时将 GGUF 权重转换为默认 dtype。
- CPU 专家输入和输出缓冲为 torch.bfloat16；路由权重缓冲为 torch.float32。
- CPU MOEConfig 的 hidden_type 为 30（BF16），权重类型独立使用 GGUF 中的类型。
- CPU forward_one 将 BF16 输入经 FP32 转为 F16 点积输入；gate/up/down 的中间输出和路由加权汇总为 FP32，最终写回 BF16。依据 moe.cpp 和 ggml.c 的 F16 vec_dot_type。
- GGUF 的全部张量类型分布见 JSON；该分布没有低比特量化类型。

因此 YAML 名称 DeepSeek-V2-Lite-BF16.yaml 和模型 config 的 bfloat16 不能证明专家权重为 BF16。不能将该路径描述成统一 BF16 baseline。GPU 算子内部累加类型未做硬件指令级追踪，本报告只确认加载权重 dtype 及可核实的 CPU 内核类型。

证据：[运行时 dtype](dtype_audit.json)、[配置](run_config.json)、[请求结果](results.jsonl)。源码：[专家配置](/home/linke/HybriMoE/ktransformers/operators/experts.py:171)、[GPU 线性层](/home/linke/HybriMoE/ktransformers/operators/linear.py:123)、[CPU 专家计算](/home/linke/HybriMoE/ktransformers/ktransformers_ext/operators/llamafile/moe.cpp:137)、[F16 点积类型](/home/linke/HybriMoE/third_party/llama.cpp/ggml.c:601)。
