# DeepSeek-V2-Lite CPU Experts 三数据集 TPOT Benchmark 适配与运行指南

本文记录如何在 KTransformers 中，将原本用于 Qwen3-30B-A3B 的 CPU experts TPOT benchmark 适配到：

```text
/data1/models/DeepSeek-V2-Lite
```

文档面向第一次接触 KTransformers、MoE 和性能测试的读者，既说明“为什么这样改”，也给出可以直接复制执行的命令。

最后更新：2026-08-30（UTC）

## 目录

- [1. 最终实现和验收结论](#1-最终实现和验收结论)
- [2. 先理解几个基本概念](#2-先理解几个基本概念)
- [3. 整体执行流程](#3-整体执行流程)
- [4. 适配过程](#4-适配过程)
- [5. 实现代码走读](#5-实现代码走读)
- [6. 遇到的问题、定位过程和解决方案](#6-遇到的问题定位过程和解决方案)
- [7. 小白可直接照做的运行方法](#7-小白可直接照做的运行方法)
- [8. 如何查看和理解输出](#8-如何查看和理解输出)
- [9. 常用参数速查](#9-常用参数速查)
- [10. 常见故障排查](#10-常见故障排查)
- [11. 如何做公平的 Qwen 对比](#11-如何做公平的-qwen-对比)
- [12. 复现实验检查清单](#12-复现实验检查清单)
- [13. 本次验收环境](#13-本次验收环境)
- [14. 一句话运行命令](#14-一句话运行命令)

## 1. 最终实现和验收结论

新增了三个文件：

- [`run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py`](./run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py)：三数据集总入口。
- [`bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py`](./bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py)：单数据集 worker 和 DeepSeek 模型适配层。
- [`DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml`](./DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml)：BF16 权重的 GPU/CPU 算子放置规则。

同时对 Qwen 公共 benchmark 代码做了小范围泛化：

- [`bench_qwen3_cpu_experts_dataset_tpot.py`](./bench_qwen3_cpu_experts_dataset_tpot.py) 现在允许注入不同模型的 Runner、默认模型路径、输出前缀和 prompt 格式。
- [`run_qwen3_cpu_experts_dataset_tpot_suite.py`](./run_qwen3_cpu_experts_dataset_tpot_suite.py) 现在允许模型适配层替换 worker、模型路径、规则文件和 prompt 格式。
- Qwen 的默认行为没有改变：仍使用 Qwen 模型、Qwen 规则和 `chat` prompt。

默认 suite 覆盖三个数据集：

1. `mmlu_pro`
2. `mt_bench`
3. `humaneval`

最终用 `HumanEval/7` 做了端到端验收：

| 项目 | 结果 |
|---|---:|
| 进程状态 | 成功，exit code 0 |
| Prompt token 数 | 102 |
| 生成 token 数 | 64 |
| TTFT | 601.060 ms |
| 稳定态 TPOT | **33.412 ms/token** |
| 稳定态吞吐 | **29.930 token/s** |
| 包含 capture 的 TPOT | 40.424 ms/token |

模型生成的核心函数体是：

```python
return [s for s in strings if substring in s]
```

取首个函数 completion 后，代码能够编译，并通过 HumanEval 自带的 `check()` 测试。

已有 Qwen3-30B-A3B 在同一个 `HumanEval/7` 样本上的稳定态 TPOT 是 52.079 ms/token。DeepSeek-V2-Lite 的 33.412 ms/token 低 35.8%，符合“小模型 TPOT 更低”的预期。

详细结果可阅读[验收报告](../../benchmark_outputs/ktransformers_deepseek_v2_lite_cpu_experts_acceptance_final_20260830/acceptance_report.md)，全部验收产物位于：

```text
benchmark_outputs/ktransformers_deepseek_v2_lite_cpu_experts_acceptance_final_20260830/
```

## 2. 先理解几个基本概念

### 2.1 什么是 CPU experts

DeepSeek-V2-Lite 是 MoE（Mixture of Experts）模型。每层有很多 routed experts，但每个 token 只激活其中一小部分。

本机的 GPU 显存比系统内存小，因此采用异构放置：

- Attention、共享专家、路由器和普通线性层主要放在 GPU。
- 体积最大的 routed experts 放在 CPU，由 KTransformers 的 CPUInfer 执行。
- Embedding 放在 CPU。

这样可以在单张 24 GB GPU 上运行约 30 GB 的 BF16 模型目录，同时保留 GPU 对高计算强度算子的加速能力。

### 2.2 什么是 TTFT

TTFT（Time To First Token）是从开始处理请求，到得到第一个输出 token 的时间。

它通常包含：

- Prompt embedding。
- Prompt prefill。
- 第一次模型 forward。
- 第一个 token 的选择。

Prompt 越长，TTFT 通常越大。

### 2.3 什么是 TPOT

TPOT（Time Per Output Token）描述生成阶段每产生一个后续 token 平均需要多长时间，单位是 ms/token。

数值越小越快。例如：

```text
TPOT = 33.412 ms/token
吞吐 = 1000 / 33.412 = 29.93 token/s
```

本 benchmark 会在每个 decode step 前后同步 CUDA，然后用 wall-clock 时间记录真实的逐 token 延迟。

### 2.4 “成功运行”不等于“回答正确”

脚本中的 `ok=true` 或 `status=ok` 表示：

- 模型成功完成 forward。
- 成功生成至少两个 token。
- 成功算出 TPOT。

它不自动表示 MMLU 答案正确、MT-Bench 回答优秀或 HumanEval 代码通过测试。

性能验收和输出质量验收必须分开做。此次适配正是在性能链路已经显示 `ok` 的情况下，通过检查 `output_text` 发现了错误的重复输出。

## 3. 整体执行流程

```mermaid
flowchart TD
    A[运行 DeepSeek suite] --> B{依次选择数据集}
    B --> C1[mmlu_pro worker 进程]
    B --> C2[mt_bench worker 进程]
    B --> C3[humaneval worker 进程]
    C1 --> D[加载数据和选择样本]
    C2 --> D
    C3 --> D
    D --> E[加载 DeepSeek-V2-Lite 和注入算子]
    E --> F[Prefill 并测量 TTFT]
    F --> G[逐 token Decode]
    G --> H[CUDA Graph 稳定态 TPOT]
    H --> I[写 results.jsonl 和 summary.csv]
    I --> J[Suite 聚合 tpot_samples.csv 和 tpot_summary.csv]
```

为什么每个数据集使用独立进程：

- 一个数据集失败时，suite 可以继续运行下一个数据集。
- 每次数据集结束后，模型和 CUDA/CPUInfer 资源由进程退出统一释放。
- 每个数据集有独立日志，问题更容易定位。
- 不同数据集不会共享 CUDA Graph、KV cache 或 Python 全局状态。

代价是每个数据集都要重新加载一次模型。因此同时运行三个数据集时，会看到三次模型加载日志。

## 4. 适配过程

### 4.1 第一步：复用 Qwen 的 benchmark 主路径

目标是让 DeepSeek 和 Qwen 使用相同的：

- 数据加载代码。
- 样本选择方式。
- batch size（固定为 1）。
- prefill 和逐 token decode 逻辑。
- CUDA 同步方式。
- TTFT、TPOT 计算口径。
- JSONL、CSV 输出格式。

因此没有复制一份数百行 worker，而是把 Qwen worker 中模型相关的默认值参数化：

```python
BENCHMARK_MODEL_NAME = "Qwen3"
DEFAULT_MODEL_PATH = Path("/data1/models/Qwen3-30B-A3B")
DEFAULT_RULE_PATH = SCRIPT_DIR / "Qwen3Moe-serve-bf16-cpu-experts.yaml"
DEFAULT_OUTPUT_PREFIX = "ktransformers_qwen3_cpu_experts_tpot"
DEFAULT_PROMPT_FORMAT = "chat"
```

模型 Runner 的构造也改为可替换：

```python
runner_class = globals().get("RUNNER_CLASS", Qwen3CpuExpertsRunner)
runner = runner_class(args)
```

这样 Qwen 仍默认实例化 `Qwen3CpuExpertsRunner`，DeepSeek 适配器只需提供自己的 Runner。

### 4.2 第二步：新增 DeepSeek Runner

DeepSeek worker 动态加载公共 Qwen worker，然后继承其 Runner：

```python
class DeepSeekV2LiteCpuExpertsRunner(shared.Qwen3CpuExpertsRunner):
    def load(self) -> None:
        ...
```

继承后直接复用了以下方法：

- `build_input_ids()`：构造和截断输入。
- `pick_next_token()`：greedy 或 sampling。
- `eos_ids()`：EOS 判断。
- `generate()`：StaticCache、prefill、decode、CUDA Graph 和计时。
- `sync_cuda()`：确保计时覆盖真实 GPU 执行。

DeepSeek 只重写 `load()`，因为模型类和注入方式不同。

### 4.3 第三步：加载正确的 DeepSeek 模型类

模型配置中的架构必须是：

```text
DeepseekV2ForCausalLM
```

适配器会显式检查：

```python
arch = getattr(self.config, "architectures", [""])[0]
if arch != "DeepseekV2ForCausalLM":
    raise RuntimeError(...)
```

然后先在 `meta` device 上构造空模型：

```python
with torch.device("meta"):
    self.model = DeepseekV2ForCausalLM(self.config)
```

这样不会先在 CPU/GPU 上创建一份完整随机权重，避免不必要的内存峰值。

随后由 KTransformers 完成算子替换和 safetensors 权重加载：

```python
optimize_and_load_gguf(
    self.model,
    str(self.args.rule_path),
    str(self.args.model_path),
    self.config,
)
```

函数名中虽然包含 `gguf`，当前 loader 会自动识别模型目录中的 safetensors，因此可以直接使用 `/data1/models/DeepSeek-V2-Lite`。

### 4.4 第四步：编写 BF16 CPU experts 规则

规则文件的核心放置如下：

| 模块 | 执行位置 | 实现 |
|---|---|---|
| Rotary Embedding | GPU | `YarnRotaryEmbedding` |
| 普通 Linear | GPU | `KLinearTorch` |
| LM Head | GPU | `KLinearTorch` |
| Routed Experts | CPU | `KExpertsCPU` |
| DeepSeek MoE wrapper | GPU 协调、CPU experts | `KDeepseekV2MoE` |
| MLA Attention | GPU | `KDeepseekV2Attention` |
| Embedding | CPU | default operator |

这里使用 `KLinearTorch`，而不是面向量化权重的 Marlin 路径，因为指定模型目录保存的是 BF16 safetensors。

Routed experts 在 prefill 和 generate 阶段都放在 CPU：

```yaml
kwargs:
  prefill_device: "cpu"
  prefill_op: "KExpertsCPU"
  generate_device: "cpu"
  generate_op: "KExpertsCPU"
  out_device: "cuda"
```

`out_device: "cuda"` 表示 expert 结果计算完成后回到 GPU，继续执行当前 Transformer layer 的其他部分。

`kv_b_proj` 被普通 Linear 规则排除：

```yaml
name: "^model\\.layers\\.(?!.*self_attn\\.kv_b_proj).*$"
```

原因是 DeepSeek MLA 的注入实现需要直接使用该权重构造 absorbed projection。

### 4.5 第五步：为 Base 模型增加 raw prompt

指定目录是：

```text
DeepSeek-V2-Lite
```

它是预训练 Base 模型，不是经过 SFT 的：

```text
DeepSeek-V2-Lite-Chat
```

官方 Base 模型使用 text completion 输入，即直接 tokenize 原文。Chat 模型才使用：

```text
User: ...

Assistant:
```

因此公共 worker 新增：

```text
--prompt-format {chat,raw}
```

DeepSeek 适配器默认设置：

```python
shared.DEFAULT_PROMPT_FORMAT = "raw"
```

Qwen 默认仍为 `chat`。

### 4.6 第六步：让 suite 使用 DeepSeek 默认值

DeepSeek suite 复用公共 suite，只替换以下默认值：

```python
suite.DEFAULT_WORKER = SCRIPT_DIR / "bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py"
suite.DEFAULT_MODEL_PATH = Path("/data1/models/DeepSeek-V2-Lite")
suite.DEFAULT_RULE_PATH = SCRIPT_DIR / "DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml"
suite.DEFAULT_PROMPT_FORMAT = "raw"
```

因此 DeepSeek 与 Qwen 的运行目录和命令形态一致，只是入口文件名不同。

## 5. 实现代码走读

### 5.1 Suite：负责调度，不负责模型推理

入口是：

```text
run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py
```

它最终调用公共 suite 的 `main()`。公共 suite 的主要工作是：

1. 解析命令行参数。
2. 默认展开为 `mmlu_pro`、`mt_bench`、`humaneval`。
3. 创建总输出目录。
4. 设置 `PYTHONUNBUFFERED`、`PYTORCH_CUDA_ALLOC_CONF` 和 `CUDA_VISIBLE_DEVICES`。
5. 针对每个数据集构造一条 worker 命令。
6. 实时把 worker stdout 同时写到终端和 `benchmark.log`。
7. 即使一个 worker 失败，也继续下一个数据集。
8. 每结束一个数据集就刷新聚合 CSV，避免中途退出后完全没有结果。

Suite 会拒绝覆盖非空输出目录：

```python
if output_dir.exists() and any(output_dir.iterdir()):
    raise SystemExit("refusing to overwrite non-empty output directory")
```

这是为了防止误覆盖已有 benchmark。

### 5.2 数据集加载

公共 worker 将每条数据统一为：

```python
@dataclass(frozen=True)
class Sample:
    dataset: str
    sample_id: str
    source_index: int
    prompt: str
```

三个默认数据集的文件是：

| 数据集 | 默认文件 | 处理方式 |
|---|---|---|
| MMLU-Pro | `/data1/datasets/mmlu_pro/validation-00000-of-00001.parquet` | 问题和选项格式化为 A/B/C... |
| MT-Bench | `/data1/datasets/mt_bench/question.jsonl` | 使用每题的第一轮 prompt |
| HumanEval | `/data1/datasets/humaneval/HumanEval.jsonl.gz` | 使用函数签名和 docstring |

MMLU-Pro parquet 优先使用 `pyarrow`，失败后尝试 `pandas.read_parquet()`。

`--offset` 先跳过样本，`--limit` 再限制数量。例如：

```text
--offset 7 --limit 1
```

表示只选择排序后的第 8 条样本。

### 5.3 模型加载

`DeepSeekV2LiteCpuExpertsRunner.load()` 的顺序是：

1. 检查 CUDA。
2. 设置 PyTorch CPU 线程数。
3. 设置 `Config().cpu_infer`。
4. 固定 CPU 和 CUDA 随机种子。
5. 加载 tokenizer 和 config。
6. 检查模型架构。
7. 在 meta device 构造模型骨架。
8. 根据 YAML 注入 KTransformers 算子并加载权重。
9. 读取注入后的 device map。
10. 找到第 0 层 Attention 所在的输入设备。
11. 同步 CUDA，结束模型加载计时。

### 5.4 输入构造和截断

Base 模型默认执行：

```python
input_ids = tokenizer(prompt, return_tensors="pt").input_ids
```

最大 prompt token 数按下面公式计算：

```text
max_prompt_tokens = max_context_length - max_new_tokens - 8
```

预留的 8 个位置用于生成和 cache 安全余量。默认从左侧截断，即保留 prompt 尾部；可以用 `--truncate-side right` 改成保留开头。

### 5.5 Prefill 和 TTFT

每条请求都会新建一个 `StaticCache`：

```python
past_key_values = StaticCache(
    config=model.config,
    max_batch_size=1,
    max_cache_len=prompt_tokens + max_new_tokens + 8,
    device=device_map,
    dtype=dtype,
)
```

DeepSeek 的 StaticCache 使用压缩后的 MLA latent cache，而不是完整展开所有 K/V heads。

计时前后都调用 `torch.cuda.synchronize()`，避免只测到异步 kernel launch：

```python
sync_cuda()
start = time.perf_counter()
logits = model(...)
next_token = pick_next_token(logits)
sync_cuda()
ttft = time.perf_counter() - start
```

### 5.6 Decode 和 TPOT

第一个输出 token 来自 prefill。之后进入逐 token 循环：

1. 将当前 token 转换为 embedding。
2. 更新 `cache_position` 和 `position_ids`。
3. 执行模型 forward。
4. 更新 cache 的序列长度。
5. 同步 CUDA并记录该 step 时间。
6. 选择下一个 token。
7. 命中 EOS 时停止。

默认在 decode step 2 capture CUDA Graph：

```text
--cuda-graph-capture-step 2
```

脚本同时保存两种 TPOT：

- `decode_tpot_including_capture_ms`：包括普通 decode、Graph capture 和预热波动。
- `decode_tpot_graph_replay_only_ms`：只统计 capture 完成后的稳定 Graph replay。

只要有稳定 replay 数据，对外报告的 `decode_tpot_ms` 就选择 `graph_replay_only`。这是与 Qwen benchmark 相同的统计口径。

### 5.7 结果保存和聚合

Worker 每完成一条请求就重写当前 `results.jsonl`，避免长测试中途退出后丢失已完成样本。

每条记录包含：

- Prompt token 数和是否截断。
- 生成 token 数。
- TTFT。
- 两种 TPOT。
- token/s。
- 是否启用 CUDA Graph。
- 每个 decode step 的原始耗时。
- 完整 `output_text`。
- 错误信息。

Dataset summary 计算 mean、median、p90 等统计量。Suite 再把各数据集结果聚合到总目录。

## 6. 遇到的问题、定位过程和解决方案

### 6.1 问题一：直接套用 Qwen Chat 模板后输出重复

最初沿用 Qwen 的 `apply_chat_template()`，性能链路成功：

```text
TPOT ≈ 33.65 ms/token
status = ok
```

但 `output_text` 大量重复函数名和空白，例如不断生成 `has_close_...`，质量明显异常。

定位依据：

- 模型目录 README 明确区分 Base 和 Chat checkpoint。
- 指定路径名称是 `DeepSeek-V2-Lite`，不是 `DeepSeek-V2-Lite-Chat`。
- Base 模型官方示例直接对原文调用 tokenizer。

解决方案：

- 公共 worker 增加 `--prompt-format chat|raw`。
- 当前 DeepSeek 适配默认使用 `raw`。
- Qwen 保持 `chat`。

经验：模型能生成 token 不代表 prompt 协议正确。适配新模型时必须先确认 checkpoint 是 Base、Instruct 还是 Chat。

### 6.2 问题二：改成 raw 后仍在 decode 阶段退化

改成 raw 后，输出开头出现了合理代码，但很快又退化为错误符号和重复空白。

首先怀疑 CUDA Graph，因此用：

```text
--disable-cuda-graph
```

做对照。关闭 Graph 后输出逐 token 与异常版本相同，说明不是 Graph replay 状态更新导致。

随后做了两项对照：

1. 原生 Transformers 加载相同 BF16 权重，能够生成正常 HumanEval 代码，证明模型文件没有损坏。
2. 单独比较 CPUInfer experts 和 PyTorch expert 参考实现，输出余弦相似度为 0.999987，证明 CPU experts 权重方向和计算基本正确。

问题最终缩小到 DeepSeek MLA Attention backend。

### 6.3 问题三：通用 worker 缺少 FlashInfer MLA 的额外 planning

KTransformers 的 `local_chat` 在 DeepSeek FlashInfer MLA 路径外还有额外的 buffer 更新和 planning。Qwen 风格的通用 `CUDAGraphRunner` 没有执行这套 DeepSeek 专属流程。

如果直接启用 FlashInfer，虽然 kernel 能运行，但输出质量异常。

解决方案是在 DeepSeek Runner 中关闭该全局 FlashInfer 分支：

```python
import ktransformers.operators.attention as attention_ops
attention_ops.flashinfer_enabled = False
```

这样 `KDeepseekV2Attention` 使用自包含的 Triton MLA 路径，同时外层仍然保留 Qwen 同款 CUDA Graph。

切换后：

- 输出恢复为连贯代码。
- HumanEval 样本通过官方测试。
- 稳定 TPOT 仍约为 33.4 ms/token。

不要在没有补齐 FlashInfer planning 的情况下，简单删除这两行来“开启更快后端”。性能测试必须以输出正确为前提。

### 6.4 问题四：原生 Transformers 参考生成遇到 Cache API 兼容错误

诊断期间，用当前环境的较新 Transformers 加载模型目录中的旧版 remote modeling code，出现：

```text
AttributeError: 'DynamicCache' object has no attribute 'get_max_length'
```

这是诊断用原生生成路径的版本兼容问题，不是本 benchmark 的错误。参考对照中通过强制 legacy cache 行为完成生成：

```python
model._supports_cache_class = False
```

正式 benchmark 使用 KTransformers 的 `StaticCache`，不依赖这个临时兼容设置。

### 6.5 问题五：AMD CPU 显示 AMX 不支持

日志可能出现：

```text
AMX is not supported on this machine, please check your CPU.
```

本机 CPU 是 AMD EPYC 9554，AMX 是 Intel 平台能力。这条信息不代表 benchmark 失败；后续 `CPUInfer: Hello`、worker pool 和正常生成日志说明 CPUInfer 已使用可用后端。

判断是否真的失败应看：

- worker 是否产生 traceback。
- `summary.csv` 的 `status`。
- suite 的 `process_status` 和 `exit_code`。

### 6.6 问题六：固定 token 数会继续生成下一个函数

HumanEval 是 Base 模型的代码 completion。模型完成目标函数后，可能继续生成下一个顶层函数，而不立刻输出 EOS。

因此质量验证时，应使用标准 HumanEval completion 后处理：保留目标函数体，遇到下一个顶层 `def` 时截断，然后再执行该题的 `check()`。

这不影响 TPOT 测量，因为 benchmark 需要足够多的 decode token 才能得到稳定延迟。

## 7. 小白可直接照做的运行方法

以下命令都从仓库根目录执行：

```bash
cd /home/linke/ktransformers
```

推荐直接使用已经验证过的 Python 解释器，不必依赖当前 shell 是否激活 conda：

```bash
KTRANSFORMERS_PY=/home/linke/miniconda3/envs/ktransformers/bin/python
```

这个变量只在当前终端会话有效。如果打开了新终端，需要重新执行上面这一行。

### 7.1 第一步：检查文件是否齐全

```bash
test -f /data1/models/DeepSeek-V2-Lite/config.json
test -f /data1/models/DeepSeek-V2-Lite/model.safetensors.index.json
test -f /data1/datasets/mmlu_pro/validation-00000-of-00001.parquet
test -f /data1/datasets/mt_bench/question.jsonl
test -f /data1/datasets/humaneval/HumanEval.jsonl.gz
test -f sosp25-ae/ktransformers-utils/DeepSeek-V2-Lite-serve-bf16-cpu-experts.yaml
```

这些命令没有输出且返回码为 0，表示文件存在。

### 7.2 第二步：检查 Python 和 CUDA

```bash
"$KTRANSFORMERS_PY" -c '
import torch
import transformers
import pyarrow
import yaml
print("torch:", torch.__version__)
print("transformers:", transformers.__version__)
print("cuda available:", torch.cuda.is_available())
print("gpu count:", torch.cuda.device_count())
'
```

必须看到：

```text
cuda available: True
```

如果 `pyarrow` 导入失败，MMLU-Pro loader 还会尝试 pandas；但最好使用项目现有的 `ktransformers` conda 环境，不要临时混装另一套 PyTorch。

### 7.3 第三步：只检查参数和数据，不加载模型

这是最安全的第一条命令：

```bash
"$KTRANSFORMERS_PY" \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py \
  --dry-run \
  --limit 1
```

它会检查三个数据集，每个只选择一条 prompt，但不会加载 30 GB 模型。

应看到：

```text
Datasets: mmlu_pro, mt_bench, humaneval
...
mmlu_pro: dry_run, selected prompts=1
mt_bench: dry_run, selected prompts=1
humaneval: dry_run, selected prompts=1
```

### 7.4 第四步：运行一条已验证的端到端请求

```bash
PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$KTRANSFORMERS_PY" \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py \
  --dataset humaneval \
  --offset 7 \
  --limit 1 \
  --max-new-tokens 64 \
  --no-sample
```

这条命令会：

- 使用 `HumanEval/7`。
- 使用 greedy decoding，方便复现。
- 生成 64 个 token。
- 启用 CUDA Graph。
- 自动创建带时间戳的输出目录。

正常结束时会看到类似：

```text
tpot=33.xxx ms/token (graph_replay_only)
humaneval: 1/1 ok
TPOT summary: .../tpot_summary.csv
```

### 7.5 第五步：三个数据集各跑一条冒烟测试

```bash
PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$KTRANSFORMERS_PY" \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py \
  --limit 1 \
  --max-new-tokens 64 \
  --no-sample
```

这会启动三个独立 worker，所以模型会加载三次。它验证的是三种数据格式、三次模型加载和聚合逻辑都能工作。

### 7.6 运行单个数据集的多条请求

例如运行 10 条 MMLU-Pro validation：

```bash
PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$KTRANSFORMERS_PY" \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py \
  --dataset mmlu_pro \
  --mmlu-split validation \
  --limit 10 \
  --max-new-tokens 128 \
  --no-sample
```

### 7.7 运行完整三数据集 benchmark

确认冒烟测试成功后，再运行完整测试：

```bash
PYTHONUNBUFFERED=1 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
"$KTRANSFORMERS_PY" \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py
```

默认参数包括：

```text
datasets = mmlu_pro, mt_bench, humaneval
limit = -1
max_new_tokens = 512
batch_size = 1
cpu_infer_threads = 16
cpu_affinity = 0-31
cuda_visible_devices = 0
prompt_format = raw
sampling = enabled
```

完整测试会生成很多 token，耗时明显长于冒烟测试。不要在没有先做 `--limit 1` 验证的情况下直接运行。

### 7.8 指定输出目录

```bash
"$KTRANSFORMERS_PY" \
  sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py \
  --dataset humaneval \
  --limit 1 \
  --output-dir benchmark_outputs/my_deepseek_test
```

`benchmark_outputs/my_deepseek_test` 必须不存在或为空。重复执行时请换一个目录名，否则脚本会拒绝覆盖。

### 7.9 选择 GPU 和 CPU 核

使用物理 GPU 1：

```text
--cuda-visible-devices 1
```

注意：worker 内部看到的仍是逻辑 `cuda:0`，它映射到外部指定的物理 GPU 1。这是 `CUDA_VISIBLE_DEVICES` 的正常行为。

使用 CPU 0 到 31：

```text
--cpu-affinity 0-31 --cpu-infer-threads 16 --threads-env 16
```

不要把同一组 CPU 核同时分给多个并行 benchmark，否则 TPOT 会因 CPU experts 抢占而明显变差。

### 7.10 复现和采样

为了检查输出质量，推荐 greedy：

```text
--no-sample
```

为了保持默认 sampling：不要传 `--no-sample`。默认参数为：

```text
temperature = 0.6
top_k = 20
top_p = 0.95
seed = 123
```

Suite 会把不认识但 worker 支持的参数继续透传。例如可以使用：

```text
--vary-seed
```

## 8. 如何查看和理解输出

一个完整 suite 目录大致如下：

```text
benchmark_outputs/ktransformers_deepseek_v2_lite_cpu_experts_tpot_suite_YYYYMMDD-HHMMSS/
├── suite_config.json
├── tpot_summary.csv
├── tpot_samples.csv
├── mmlu_pro/
│   ├── benchmark.log
│   ├── run_config.json
│   ├── results.jsonl
│   └── summary.csv
├── mt_bench/
│   └── ...
└── humaneval/
    └── ...
```

### 8.1 优先看 `tpot_summary.csv`

```bash
sed -n '1,10p' benchmark_outputs/你的输出目录/tpot_summary.csv
```

关键列：

| 列名 | 含义 |
|---|---|
| `process_status` | worker 进程是否成功 |
| `exit_code` | 0 通常表示成功 |
| `n_total` | 选中的请求数 |
| `n_ok` | 成功得到 TPOT 的请求数 |
| `n_failed` | 推理失败的请求数 |
| `decode_tpot_ms_mean` | 数据集平均 TPOT |
| `decode_tpot_ms_median` | 中位数 TPOT |
| `decode_tpot_ms_p90` | 90 分位 TPOT |
| `decode_tokens_per_second_mean` | 平均 decode 吞吐 |
| `ttft_ms_mean` | 平均 TTFT |

### 8.2 查看单条请求和模型输出

```bash
"$KTRANSFORMERS_PY" - <<'PY'
import json

result_path = "benchmark_outputs/你的输出目录/humaneval/results.jsonl"
with open(result_path, encoding="utf-8") as f:
    record = json.loads(next(f))

for key in (
    "sample_id",
    "prompt_tokens",
    "generated_tokens",
    "ttft_ms",
    "decode_tpot_ms",
    "decode_tpot_source",
    "decode_tokens_per_second",
    "cuda_graph_used",
):
    print(f"{key}: {record.get(key)}")

print("\noutput_text:\n", record.get("output_text"))
PY
```

一定要检查 `output_text`。只看 TPOT 可能把乱码、重复输出或 prompt 格式错误误判成成功。

### 8.3 查看失败日志

```bash
tail -n 80 benchmark_outputs/你的输出目录/humaneval/benchmark.log
```

Suite 在 worker 失败时也会自动打印日志末尾，并继续下一个数据集。

### 8.4 复现 HumanEval/7 的质量检查

下面的命令读取最终验收输出，按 HumanEval 常用方式在下一个顶层 `def` 前截断 completion，然后运行数据集自带的测试：

```bash
"$KTRANSFORMERS_PY" - <<'PY'
import gzip
import json

result_path = (
    "benchmark_outputs/"
    "ktransformers_deepseek_v2_lite_cpu_experts_acceptance_final_20260830/"
    "humaneval/results.jsonl"
)

with open(result_path, encoding="utf-8") as f:
    record = json.loads(next(f))

with gzip.open(
    "/data1/datasets/humaneval/HumanEval.jsonl.gz",
    "rt",
    encoding="utf-8",
) as f:
    rows = [json.loads(line) for line in f]

row = rows[record["source_index"]]
completion = record["output_text"].split("\n\n\ndef ", 1)[0] + "\n"
program = row["prompt"] + completion

namespace = {}
compile(program, "generated_humaneval.py", "exec")
exec(program, namespace)
exec(row["test"], namespace)
namespace["check"](namespace[row["entry_point"]])

print("QUALITY_CHECK=PASS")
print("completion:", repr(completion))
PY
```

预期输出：

```text
QUALITY_CHECK=PASS
completion: '\n    return [s for s in strings if substring in s]\n'
```

这段命令会执行生成的 Python 代码，只应用于可信的本地模型输出和测试环境，不要用它执行来源不明的代码。

## 9. 常用参数速查

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--dataset` | 三个默认数据集 | 可重复传入或用逗号分隔 |
| `--dataset-root` | `/data1/datasets` | 数据集根目录 |
| `--model-path` | `/data1/models/DeepSeek-V2-Lite` | 模型 config/tokenizer/weights 目录 |
| `--rule-path` | DeepSeek BF16 CPU experts YAML | 注入规则 |
| `--mmlu-split` | `validation` | 可选 `validation` 或 `test` |
| `--limit` | `-1` | 每个数据集请求数；`-1` 为全部 |
| `--offset` | `0` | 先跳过多少条请求 |
| `--max-new-tokens` | `512` | 每条请求最多生成 token 数 |
| `--max-context-length` | `4096` | Prompt 加生成的上下文上限 |
| `--prompt-format` | `raw` | Base 模型默认 raw |
| `--seed` | `123` | 随机种子 |
| `--cpu-infer-threads` | `16` | CPUInfer worker 线程数 |
| `--threads-env` | `16` | OMP/MKL/OpenBLAS 等线程数 |
| `--cpu-affinity` | `0-31` | 进程允许使用的 CPU 核 |
| `--cuda-visible-devices` | `0` | 物理 GPU 编号 |
| `--cuda-graph-capture-step` | `2` | 第几个 decode step capture |
| `--disable-cuda-graph` | false | 禁用 CUDA Graph，用于诊断 |
| `--empty-cache-between-samples` | false | 每条请求后清空 CUDA allocator cache |
| `--no-sample` | false | 开启后使用 greedy decoding |
| `--dry-run` | false | 只加载数据，不加载模型 |

## 10. 常见故障排查

### 10.1 `CUDA is required for this benchmark`

检查：

```bash
"$KTRANSFORMERS_PY" -c 'import torch; print(torch.cuda.is_available())'
nvidia-smi
```

如果第一条是 `False`，通常是用了错误的 Python 环境、PyTorch 没有 CUDA，或 GPU 没有正确暴露给进程。

### 10.2 找不到数据集文件

检查 `--dataset-root`，以及第 7.1 节列出的文件。MMLU-Pro 默认读取 validation；如果传了 `--mmlu-split test`，则必须存在 test parquet。

### 10.3 读取 parquet 失败

错误中通常会同时显示 pyarrow 和 pandas 的异常。先确认使用的是项目环境：

```bash
"$KTRANSFORMERS_PY" -c 'import pyarrow; print(pyarrow.__version__)'
```

不要用系统 Python 替代 `/home/linke/miniconda3/envs/ktransformers/bin/python`。

### 10.4 输出目录非空

错误：

```text
refusing to overwrite non-empty output directory
```

换一个新的 `--output-dir`，或不传该参数让脚本自动生成时间戳目录。脚本故意不自动删除旧结果。

### 10.5 GPU OOM

先确认没有其他进程占用目标 GPU：

```bash
nvidia-smi
```

然后尝试：

- 换一张空闲 GPU：`--cuda-visible-devices 1`。
- 减小 `--max-context-length`。
- 减小 `--max-new-tokens`。
- 一次只运行一个 benchmark。
- 保留 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

不要随意把 YAML 中的 routed experts 改到 GPU；BF16 experts 是模型权重的大头。

### 10.6 TPOT 明显波动或变慢

检查：

- CPU 是否被其他任务占用。
- CPU affinity 是否落在正确 NUMA 节点。
- GPU 是否同时运行其他任务。
- 是否不小心传了 `--disable-cuda-graph`。
- 是否报告了 `including_capture` 而不是 `graph_replay_only`。
- 生成 token 是否太少，导致没有足够的稳定 replay 样本。

做正式对比时，模型、数据、prompt 格式、CPU 核、线程数、GPU、采样设置和 TPOT source 都要记录。

### 10.7 TPOT 很快，但输出是乱码或重复内容

依次检查：

1. `run_config.json` 中是否为正确模型路径。
2. 当前 Base 模型是否使用 `"prompt_format": "raw"`。
3. 是否误改了 DeepSeek worker 中的 `attention_ops.flashinfer_enabled = False`。
4. 是否使用了与模型权重格式不匹配的 YAML。
5. 用 `--no-sample` 重跑同一条请求，排除 sampling 随机性。
6. 查看完整 `output_text`，不要只看 `status=ok`。

### 10.8 一个数据集失败后为什么还在继续

这是 suite 的预期行为。三个数据集使用独立进程；失败会记录在 `tpot_summary.csv`，然后继续下一个数据集。Suite 最终只在所有进程都成功时返回 0。

## 11. 如何做公平的 Qwen 对比

至少保持以下条件一致：

- 同一台机器。
- 同一张 GPU。
- 相同 CPU affinity 和 CPUInfer 线程数。
- 相同数据集和 source index。
- 相同 `max_new_tokens`。
- 相同 CUDA Graph 设置。
- 都使用 `decode_tpot_source=graph_replay_only`。
- batch size 都为 1。

Prompt 协议不应强行一致：Qwen Instruct/Chat 模型应使用 `chat`，当前 DeepSeek Base 模型应使用 `raw`。错误的 prompt 协议会破坏输出质量，这种“完全相同”反而没有意义。

此次验收对比为：

| 模型 | 样本 | 稳定 TPOT | token/s |
|---|---|---:|---:|
| DeepSeek-V2-Lite | HumanEval/7 | 33.412 ms/token | 29.930 |
| Qwen3-30B-A3B 已有记录 | HumanEval/7 | 52.079 ms/token | 19.201 |

需要注意，这是一条请求的端到端验收，不等于三个完整数据集的最终统计结论。正式报告应运行足够多样本，并使用 `tpot_summary.csv` 的 mean、median 和 p90。

## 12. 复现实验检查清单

开始前：

- [ ] 使用 `/home/linke/miniconda3/envs/ktransformers/bin/python`。
- [ ] 模型、数据集和 YAML 文件存在。
- [ ] `torch.cuda.is_available()` 为 True。
- [ ] 目标 GPU 空闲。
- [ ] 先完成三数据集 `--dry-run --limit 1`。

运行时：

- [ ] 从 `/home/linke/ktransformers` 执行。
- [ ] 记录完整命令。
- [ ] 记录 GPU 编号、CPU affinity 和线程数。
- [ ] 质量验收使用 `--no-sample`。
- [ ] 正式 TPOT 生成足够多 token。

运行后：

- [ ] `process_status=ok` 且 `exit_code=0`。
- [ ] `n_failed=0`。
- [ ] 查看 `decode_tpot_source`。
- [ ] 检查至少一条完整 `output_text`。
- [ ] HumanEval completion 做语法和官方测试检查。
- [ ] 比较时使用相同统计口径。

## 13. 本次验收环境

本次实验机器检测到：

```text
GPU: 4 × NVIDIA GeForce RTX 4090, 每张 24564 MiB
CPU: AMD EPYC 9554 64-Core Processor
逻辑 CPU: 256
NUMA nodes: 2
模型: /data1/models/DeepSeek-V2-Lite，约 30 GB BF16 safetensors
```

实际 suite 默认只暴露物理 GPU 0，模型 routed experts 在 CPU，其余主要算子在这一张 GPU 上。

## 14. 一句话运行命令

确认环境和数据无误后，完整三数据集 benchmark 可以用：

```bash
cd /home/linke/ktransformers
PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
/home/linke/miniconda3/envs/ktransformers/bin/python \
sosp25-ae/ktransformers-utils/run_deepseek_v2_lite_cpu_experts_dataset_tpot_suite.py
```

第一次使用时不要直接跑完整命令；先按第 7.3、7.4 和 7.5 节完成 dry-run、单请求验收和三数据集冒烟测试。
