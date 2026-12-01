> 2026-09-09 调用路径审计更正：本文 HybriMoE 测量实际使用 CPU 路由专家配置（KExpertsCPU、GPU 专家缓存为 0），未执行论文动态 CPU/GPU 专家调度，不能作为完整论文方法的复现结果。输出通过的是提取目标函数后的 HumanEval/0 测试，64 token 原始输出末尾有截断。[审计报告](/home/linke/benchmark_outputs/hybrimoe_path_audit_20260909/REPORT.md)。

# DeepSeek-V2-Lite baseline benchmarks

模型：`/data1/models/DeepSeek-V2-Lite`（base，默认 raw completion prompt）。
三个 baseline 各自使用已有独立 conda 环境，沿用现有 MMLU-Pro、MT-Bench、HumanEval
数据加载、截断、采样及 TPOT 统计逻辑。Qwen 原有入口和默认模型保留。

## 运行三个数据集

```bash
python /home/linke/baseline_docs/run_hybrimoe_deepseek_v2_lite_tpot_suite.py
python /home/linke/baseline_docs/run_mixtral_offloading_deepseek_v2_lite_tpot_suite.py
python /home/linke/baseline_docs/run_moe_infinity_deepseek_v2_lite_tpot_suite.py
```

默认每个数据集 16 条、最多生成 512 tokens；`--limit -1` 为全量。
`--datasets humaneval --limit 1 --max-new-tokens 64 --no-sample` 为单请求测试。
`--benchmark-dry-run --limit 1` 验证数据及子进程入口，不加载模型。
每个数据集独立子进程，输出结构与 [原有脚本](README_tpot.md) 一致。

资源沿用旧配置：HybriMoE GPU0/CPU0–31，Mixtral GPU1/CPU32–63，
MoE-Infinity GPU3/CPU96–127；CPU inference threads 均为 16。
性能对照建议串行执行，避免加载权重争用内存带宽。

## 适配内容

- HybriMoE：使用仓库内 DeepseekV2 模型、Triton MLA 和 CUDA Graph；
  新增 `DeepSeek-V2-Lite-BF16.yaml`，dense/shared GPU 计算、routed experts CPU 计算，
  与现有 Qwen CPU experts 配置一致。
  默认读取本地 `/data1/models/DeepSeek-V2-Lite-f16.gguf`，GGUF 权重为 F16，
  Torch 运算为 BF16。修复单文件 GGUF 加载时误扫整个父目录的问题，
  兼容分离的 MLA K/V 投影，并用固定形状 scatter 更新路由缓存，支持 graph capture。
  关闭 DeepSeek 的 training mode，移除 CPU SGEMM fallback 中高频 `printf("case:%d", typeA)`，
  避免 `python -u` / `PYTHONUNBUFFERED=1` 将调试打印放大为推理瓶颈；已重编译并更新本环境 cpuinfer_ext。
- Mixtral-Offloading：新增 `src/build_model_deepseek_v2.py`，使用当前环境内
  Transformers DeepseekV2 attention/router/shared experts，接入原有 `ExpertCache` LRU。
  第一层 dense MLP 常驻 GPU；26 个 MoE 层每层 8 个专家驻 GPU、56 个卸载，
  main/offload/buffer 为 208/1456/4。权重为原 checkpoint BF16。
  保留 `topk_method=greedy`、6 个激活专家、非归一化权重及共享专家输出。
  直接将 routed weights 装入缓存，避免先将整个模型装进显存。
- MoE-Infinity：复用已有 DeepseekV2 native engine 支持；专用入口指定模型、raw prompt
  和独立 offload 目录 `/tmp/moe-infinity-deepseek-v2-lite-offload`。

HybriMoE 的 GGUF 和另外两者的 BF16 safetensors 精度不同；结果用于各 baseline
内部 DeepSeek/Qwen 的单请求性能检查，不作为不同精度系统的严格速度排名。

## 可复现验收

```bash
python /home/linke/baseline_docs/verify_deepseek_baselines.py \
  --output-dir /home/linke/benchmark_outputs/deepseek_acceptance_new
```

串行运行三个系统的 DeepSeek 和 Qwen，共六次独立模型加载。使用相同 HumanEval/0
题目、greedy、64 最大新 tokens、4096 上下文和各系统固定资源。
DeepSeek base 使用 raw completion；Qwen 沿用原有 chat template（thinking 关闭），两者输入 token 数不同。
完整输出、逐 token 时间、原始日志和配置均保留；`acceptance.csv/json` 汇总对比。
脚本提取 DeepSeek 生成的目标函数执行 HumanEval/0 原始测试，并检查 DeepSeek TPOT < Qwen。
HybriMoE 的 Qwen 还必须低于 100 ms/token（文档参考为 50–70 ms），防止退化的对照导致假通过。
64-token 截断可能发生在函数之后的新顶层语句，因此函数测试不表示整个输出文件可执行。

TPOT 为首 token 之后的 decode 时间 / (N−1)，不是总耗时 / N。
HybriMoE 沿用原 benchmark 的 graph replay TPOT，同时保存含 capture 的 TPOT。
其他两个系统包含全部 decode intervals。首请求冷缓存计入各自原有统计口径。
单请求结果不代表三个数据集的总体性能或正确率。

缓存数值检查（覆盖实际 LRU miss、prefill/decode 和非归一化路由权重）：

```bash
CUDA_VISIBLE_DEVICES=2 /home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python \
  /home/linke/baseline_docs/test_deepseek_mixtral_cache.py
```

本次验收结果：`/home/linke/benchmark_outputs/deepseek_baselines_20260909/acceptance/`。
排错记录及九项 dry run 保存在其父目录。


## 独立资源下串行 / 并行对照

```bash
python /home/linke/baseline_docs/compare_deepseek_parallel.py \
  --output-dir /home/linke/benchmark_outputs/deepseek_parallel_new
```

保持 16 计算线程，分配 HybriMoE GPU2/CPU64–95/NUMA1、
Mixtral-Offloading GPU0/CPU0–31/NUMA0、MoE-Infinity GPU1/CPU32–63/NUMA0。
逐个完成串行参考，再等三个模型加载完成后同步放行并行请求。
脚本还修正 MoE-Infinity 内部辅助线程越过 taskset 的绑定，保存逐线程核验记录。

本次并行 TPOT 变化：HybriMoE −0.34%、Mixtral-Offloading −0.36%、MoE-Infinity +1.88%。
这是短请求一次对照，并非长期满载压力测试。
[完整结果与重叠范围](/home/linke/benchmark_outputs/deepseek_parallel_20260909/REPORT.md)。
