> 2026-09-09 调用路径审计更正：本文 HybriMoE 测量实际使用 CPU 路由专家配置（KExpertsCPU、GPU 专家缓存为 0），未执行论文动态 CPU/GPU 专家调度，不能作为完整论文方法的复现结果。输出通过的是提取目标函数后的 HumanEval/0 测试，64 token 原始输出末尾有截断。[审计报告](/home/linke/benchmark_outputs/hybrimoe_path_audit_20260909/REPORT.md)。

# HybriMoE 部署与适配文档

## 基本信息

| 项目 | 内容 |
|------|------|
| **开源地址** | https://github.com/PKU-SEC-Lab/HybriMoE |
| **方法** | KTransformers 基础 + dynamic CPU/GPU scheduling + impact-driven prefetching |
| **目标模型** | Qwen3-30B-A3B |
| **模型路径** | HF: `/data1/models/Qwen3-30B-A3B`, GGUF: `/data1/models/Qwen3-30B-A3B-gguf/` |
| **原始支持** | DeepSeek-V2-Lite-Chat |
| **Conda 环境** | `baseline_hybrimoe` (Python 3.11) |
| **GPU 分配** | CUDA_VISIBLE_DEVICES=0 |
| **CPU 线程** | cpu-infer-threads=16, taskset -c 0-31 |

---

## 1. 环境搭建

### 1.1 创建 Conda 环境

```bash
conda create -n baseline_hybrimoe python=3.11 -y
conda activate baseline_hybrimoe
```

### 1.2 安装 PyTorch (CUDA 13.0)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 1.3 克隆代码与 Submodule

```bash
cd /home/linke
git clone https://github.com/PKU-SEC-Lab/HybriMoE.git
cd HybriMoE
git submodule init && git submodule update
```

### 1.4 安装 Python 依赖

```bash
pip install fire numpy packaging cpufeature protobuf tiktoken blobfile \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# 升级 transformers 到支持 Qwen3 的版本（原始要求 4.43.2 不支持 Qwen3）
pip install transformers==4.51.3 -i https://pypi.tuna.tsinghua.edu.cn/simple

pip install poetry-core poetry  # 编译 KTransformers 需要
```

### 1.5 安装 FlashAttention

```bash
# 方式一：从源码编译（推荐）
pip install flash-attn --no-build-isolation -i https://pypi.tuna.tsinghua.edu.cn/simple

# 方式二：使用预编译 whl（如有）
pip install /path/to/flash_attn-*.whl
```

### 1.6 编译 KTransformers C++ 扩展

```bash
cd /home/linke/HybriMoE

# 需要先将 llama.cpp submodule 检出到兼容版本
cd third_party/llama.cpp
git checkout a94e6ff87
cd ../..

# 修复编译标志：llama.cpp 的 vec.h 需要 -fno-finite-math-only
# 编辑 ktransformers/ktransformers_ext/CMakeLists.txt 第 6 行为：
# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -ffast-math -fno-finite-math-only")

export CUDA_HOME=/usr/local/cuda
pip install -e . --no-build-isolation -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 2. 编译注意事项

### 2.1 llama.cpp 版本兼容
- **问题**: HybriMoE submodule 默认指向较新的 llama.cpp，文件目录结构已重组（ggml 头文件移动）
- **解决**: 检出到兼容的旧版本 `git checkout a94e6ff87`

### 2.2 `-ffinite-math-only` 编译错误
- **问题**: llama.cpp 的 `vec.h` 使用 `#pragma GCC push_options` 要求 `-fno-finite-math-only`
- **解决**: 在 `CMakeLists.txt` 第 6 行添加 `-fno-finite-math-only` 标志

### 2.3 poetry 缺失
- **问题**: `Cannot import 'poetry.core.masonry.api'`
- **解决**: `pip install poetry-core poetry`

---

## 3. 适配 Qwen3-30B-A3B

### 3.1 GGUF 模型准备

HybriMoE 的 KTransformers 框架需要 GGUF 格式的模型权重。

```bash
# GGUF 文件必须放在独立目录中（不能直接在 /data1/models/ 下）
# 原因：GGUFLoader 将文件路径转为目录路径后用 SafeTensorLoader 扫描，
# 如果目录下有其他模型的 .safetensors 文件会被错误加载
mkdir -p /data1/models/Qwen3-30B-A3B-gguf
ln -sf /data1/models/Qwen3-30B-A3B-gguf.gguf /data1/models/Qwen3-30B-A3B-gguf/
```

GGUF 文件信息：
- 格式: GGUF v3
- Tensor 数量: 582
- 文件大小: ~66 GB
- 包含: 48 层 MoE 权重 (ffn_down_exps/ffn_gate_exps/ffn_up_exps)、注意力权重、Norm 权重

### 3.2 代码修改汇总

以下是适配 Qwen3-30B-A3B 所做的代码修改，共涉及 4 个文件：

#### 3.2.1 `ktransformers/util/custom_gguf.py` — 添加 q_norm/k_norm 权重名映射

Qwen3 的注意力层有 `q_norm` 和 `k_norm` (RMSNorm)，原代码的 `translate_name_to_gguf()` 缺少对应映射。

```python
# 在 line 907 (.self_attn.o_proj → .attn_output) 之后添加：
name = name.replace(".self_attn.q_norm", ".attn_q_norm")
name = name.replace(".self_attn.k_norm", ".attn_k_norm")
```

#### 3.2.2 `ktransformers/operators/experts.py` — 添加 KQwen3MoeSparseMoeBlock

Qwen3 的 MoE 块没有 shared experts（不同于 Qwen2），需要独立的 MoE 分发类。

```python
# 在 KQwen2MoeSparseMoeBlock 类之后添加：
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlock as _Qwen3MoeSparseMoeBlock

class KQwen3MoeSparseMoeBlock(BaseInjectedModule, _Qwen3MoeSparseMoeBlock):
    def forward(self, hidden_states):
        # 路由逻辑（gate → softmax → topk → normalize）
        # 单 token 解码时直接调用 CPU 推理（submit_for_one_decode）
        # 多 token 时批量分发到 KExpertsBase
        ...
```

#### 3.2.3 `ktransformers/operators/models.py` — KQwen2MoeModel 支持 Qwen3

两处修改：

**a) 添加 position_embeddings 计算**（Qwen3 注意力层需要 RoPE cos/sin embeddings）：
```python
# 在 decoder layer 循环前添加：
position_embeddings = None
if hasattr(self, 'rotary_emb'):
    position_embeddings = self.rotary_emb(hidden_states, position_ids)
```

**b) 将 position_embeddings 传递给 decoder layer**：
```python
layer_kwargs = dict(attention_mask=causal_mask, position_ids=position_ids, ...)
if position_embeddings is not None:
    layer_kwargs["position_embeddings"] = position_embeddings
layer_outputs = decoder_layer(hidden_states, **layer_kwargs)
```

**c) 兼容 Qwen3 decoder 不返回 KV cache 的情况**：
```python
if use_cache:
    cache_idx = 2 if output_attentions else 1
    if len(layer_outputs) > cache_idx:
        next_decoder_cache = layer_outputs[cache_idx]
    else:
        next_decoder_cache = past_key_values  # Qwen3 用 StaticCache 原地更新
```

#### 3.2.4 `ktransformers/util/utils.py` — 兼容新版 transformers API

```python
# _get_logits_warper 在 transformers>=4.51 中被移除
# 替换为手动构建 LogitsProcessorList：
try:
    logits_warper = model._get_logits_warper(generation_config, device=inputs.device)
except AttributeError:
    from transformers.generation.logits_process import LogitsProcessorList, TemperatureLogitsWarper, TopPLogitsWarper, TopKLogitsWarper
    logits_warper = LogitsProcessorList()
    # ... 手动添加 temperature/top_p/top_k warper
```

#### 3.2.5 `ktransformers/optimize/optimize_rules/Qwen3-30B-A3B.yaml` — 新建优化规则

```yaml
- match:
    name: "^model\\.layers\\..*\\.mlp$"
    class: transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock
  replace:
    class: ktransformers.operators.experts.KQwen3MoeSparseMoeBlock
    kwargs:
      generate_device: "cuda"
      prefill_device: "cuda"
- match:
    name: "^model\\.layers\\..*\\.mlp\\.experts$"
  replace:
    class: ktransformers.operators.experts.KTransformersExperts
    kwargs:
      prefill_device: "cuda"
      prefill_op: "KExpertsTorch"
      generate_device: "cpu"
      generate_op: "KExpertsCPU"
      out_device: "cuda"
  recursive: False
# ... (其余规则与 Qwen2MoE 类似)
```

### 3.3 测试脚本中的额外适配

模型创建后需要重新初始化 `rotary_emb`（meta device → cuda）：

```python
# meta device 创建的 rotary_emb 的 inv_freq 无数据
from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding
model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device="cuda:0")
```

循环 import 问题：必须先 import `ktransformers.operators.experts` 再 import `modeling_deepseek`。

---

## 4. 测试推理

### 4.1 运行命令

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=16 taskset -c 0-31 \
    python /home/linke/baseline_docs/test_hybrimoe.py
```

### 4.2 模型注入日志

所有 48 层均成功注入：
- `model` → `KQwen2MoeModel`
- `model.layers.*.mlp` → `KQwen3MoeSparseMoeBlock`
- `model.layers.*.mlp.experts` → `KTransformersExperts` (CPU experts)
- `model.layers.*.self_attn.*_proj` → `KTransformersLinear` (Marlin GPU)

---

## 5. 测试结果

### 5.1 性能数据

| 指标 | 值 |
|------|------|
| **模型加载时间** | 15.1s (GGUF weights) |
| **元模型创建** | 5.0s |
| **生成 tokens** | 50 |
| **总生成时间** | 3.27s |
| **首 token 延迟** | **609.8 ms** |
| **TPOT (decode)** | **54.0 ms/token** |
| **吞吐量** | **15.3 tokens/s** |
| **CPU 推理线程** | 10 (cpuinfer_ext) |

### 5.2 生成文本样例

输入: `Hello, how are you today?`（chat template 格式）

输出:
> Okay, the user asked, "Hello, how are you today?" I need to respond appropriately. First, I should acknowledge their greeting. Since I'm an AI, I don't have feelings, but I can express that I'm here

生成结果语义连贯。

---

## 6. Debug 记录

### 6.1 GGUF 加载失败 (tensor_file_map 为空)
- **现象**: `KeyError: 'output.weight'`，GGUFLoader 的 tensor_file_map 为空 (0 keys)
- **根因**: GGUFLoader.__init__ (custom_gguf.py:179) 将文件路径转为父目录 `/data1/models/`，然后 SafeTensorLoader 扫描该目录找到了其他模型的 .safetensors 文件，触发早期返回 (line 194-196)，跳过 GGUF 解析
- **解决**: 将 GGUF 文件放在独立目录 `/data1/models/Qwen3-30B-A3B-gguf/`

### 6.2 循环 Import 错误
- **现象**: `ImportError: cannot import name 'DeepseekV2MoE' from partially initialized module`
- **根因**: `modeling_deepseek` ↔ `operators.experts` 存在循环依赖
- **解决**: 必须先 `from ktransformers.operators.experts import KExpertsCache`，再 `from ktransformers.models.modeling_deepseek import ...`

### 6.3 `_get_logits_warper` 不存在
- **现象**: `AttributeError: 'Qwen3MoeForCausalLM' has no attribute '_get_logits_warper'`
- **根因**: transformers 4.51+ 移除了此方法
- **解决**: 用 try/except 降级为手动构建 LogitsProcessorList

### 6.4 position_embeddings 为 None
- **现象**: `TypeError: cannot unpack non-iterable NoneType object` in self_attn
- **根因**: KQwen2MoeModel.forward 未计算和传递 position_embeddings
- **解决**: 在 layer 循环前调用 `self.rotary_emb(hidden_states, position_ids)` 并传给 decoder

### 6.5 rotary_emb 在 meta device
- **现象**: `NotImplementedError: Cannot copy out of meta tensor`
- **根因**: 模型在 `torch.device("meta")` 上创建，rotary_emb 的 inv_freq 无实际数据
- **解决**: 加载权重后重新实例化 `Qwen3MoeRotaryEmbedding(config, device="cuda:0")`

### 6.6 MoE 块类名不匹配
- **现象**: `mlp` 被注入为 `default` 而非 `KQwen3MoeSparseMoeBlock`
- **根因**: YAML 规则中写的 class 是 `ktransformers.models.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock`，但实际类是 `transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeSparseMoeBlock`
- **解决**: YAML 中使用完整的 transformers 包路径

### 6.7 decoder layer 返回值格式
- **现象**: `IndexError: tuple index out of range` 取 next_decoder_cache
- **根因**: Qwen3 decoder layer 不在 outputs 中返回 KV cache（StaticCache 原地更新）
- **解决**: 检查 `len(layer_outputs)` 后再取值

---

## 7. 结论

**部署状态: ✅ 成功（需代码修改）**

- HybriMoE 基于 KTransformers 框架，需要 5 处代码修改 + 1 个新 YAML 规则文件才能支持 Qwen3-30B-A3B
- 修改涉及：权重名映射、MoE 分发块、模型前向传播、API 兼容性、优化规则
- GGUF 权重加载需要特别注意目录结构（独立目录）
- 适配后推理正常，TPOT 54.0 ms/token（expert 使用 CPU 推理）
- 精度：BF16 GGUF 权重 → 精度无损

---

## 8. 2026-06-29 复核记录（追加）

本节为追加审计记录，不修改前文原始部署与测试结论。用户要求性能结果汇报预热之后的结果，因此正式性能只采用同一模型加载后的第二轮 `MEASURE`，第一轮 `WARMUP` 仅用于预热。

### 8.1 安装完整性核对

执行过的核对命令：

```bash
conda env list
nvidia-smi
ls -lah /data1/models /data1/models/Qwen3-30B-A3B-gguf
du -sh /data1/models/Qwen3-30B-A3B /data1/models/Qwen3-30B-A3B-gguf /data1/models/Qwen3-30B-A3B-gguf.gguf
git -C /home/linke/HybriMoE submodule status --recursive
/home/linke/miniconda3/envs/baseline_hybrimoe/bin/python -c "import torch, transformers, flash_attn, KTransformersOps, cpuinfer_ext; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), transformers.__version__, flash_attn.__version__)"
/home/linke/miniconda3/envs/baseline_hybrimoe/bin/python -m pip check
```

核对结果：

| 项目 | 结果 |
|------|------|
| Conda 环境 | `baseline_hybrimoe` 存在，Python 3.11.15 |
| GPU/驱动 | 4 张 RTX 4090 空闲；Driver 580.159.03；CUDA 13.0 |
| 模型路径 | `/data1/models/Qwen3-30B-A3B` 存在，16 个 safetensors shard |
| GGUF 路径 | `/data1/models/Qwen3-30B-A3B-gguf/` 存在，内部 symlink 指向 66G 的 `/data1/models/Qwen3-30B-A3B-gguf.gguf` |
| PyTorch | `torch 2.12.1+cu130`，`torch.cuda.is_available() == True` |
| Transformers | `4.51.3`，符合 Qwen3 适配要求 |
| FlashAttention | `flash_attn 2.8.3.post1` 可导入 |
| C++ 扩展 | `KTransformersOps`、`cpuinfer_ext` 均可导入 |
| llama.cpp submodule | `third_party/llama.cpp` 在 `a94e6ff87`，与文档要求一致 |
| 适配文件 | `custom_gguf.py` q/k norm 映射、`KQwen3MoeSparseMoeBlock`、`position_embeddings`、`Qwen3-30B-A3B.yaml` 均存在 |

`pip check` 输出：

```text
ktransformers 0.2.3.post2+torch212fancy has requirement transformers==4.43.2, but you have transformers 4.51.3.
```

判断：这是 Qwen3 适配必须升级 transformers 带来的元数据冲突。实际导入、注入和推理均正常，不属于漏装步骤，也未观察到导致 baseline 性能下降的问题。`third_party/llama.cpp/kompute` nested submodule 未初始化，但当前 CUDA/CPU 推理路径未使用 Kompute，不影响本次运行。

### 8.2 预热后运行复核

复核命令（inline Python 逻辑为：加载一次模型，先 `WARMUP` 生成 50 tokens，再 `MEASURE` 生成 50 tokens）：

```bash
env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 taskset -c 80-95 \
  /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python - <<'PY'
# load tokenizer/config/model, optimize_and_load_gguf(...), then:
# run_once("WARMUP")
# run_once("MEASURE")
PY
```

结果：

| 指标 | WARMUP | MEASURE（正式汇报） |
|------|--------|----------------------|
| 加载时间 | \- | 18.01s |
| 输入 tokens | 15 | 15 |
| 生成 tokens | 50 | 50 |
| 总生成时间 | 3.24s | 2.91s |
| 首 token 延迟 | 605.5 ms | 290.2 ms |
| TPOT (decode) | 53.7 ms/token | **53.3 ms/token** |
| 吞吐量 | 15.4 tokens/s | **17.2 tokens/s** |

与前文对比：预热后的 TPOT 53.3 ms/token 与原文 54.0 ms/token 一致；首 token 延迟因 warmup 后 cache/内核状态改善，从约 600 ms 降到约 290 ms。

### 8.3 输出检查

MEASURE 输出样例：

```text
<think> Okay, the user asked, "How are you today?" I need to respond appropriately. Since I'm an AI, I don't have feelings, but I should keep the reply friendly and engaging. Maybe start with a greeting, acknowledge their
```

判断：输出为 Qwen3 thinking 风格文本，语义连贯，无乱码、重复崩坏或异常 token。运行日志尾部仍会出现大量 `case:1` 调试噪声；该噪声来自底层日志，不是模型输出内容。

### 8.4 修复/处理

本次未发现需要修复的安装缺失或会导致性能下降的跳步。保留现有 Qwen3 适配代码与 transformers 4.51.3；不回退到 ktransformers 元数据声明的 4.43.2。

### 8.5 真实可执行命令与原始日志（2026-06-29 追加修正）

说明：8.2 中的 heredoc 片段是流程摘要，不是可直接执行的完整脚本。实际可复现命令与日志以本节为准。

实际脚本：

```text
/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_hybrimoe_warmup_measure.py
```

实际运行命令：

```bash
env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 taskset -c 80-95 \
  /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python \
  /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_hybrimoe_warmup_measure.py
```

实际保存日志命令：

```bash
set -o pipefail
LOG=/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/hybrimoe_warmup_measure.rerun.log
{
  printf 'COMMAND=%s\n' "env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 taskset -c 80-95 /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_hybrimoe_warmup_measure.py"
  printf 'START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 taskset -c 80-95 /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_hybrimoe_warmup_measure.py
  status=$?
  printf 'END_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'EXIT_STATUS=%s\n' "$status"
  exit "$status"
} 2>&1 | tee "$LOG"
```

保留的真实日志：

| 日志 | 说明 |
|------|------|
| `/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/hybrimoe_warmup_measure.log` | 第一次脚本运行失败日志，保留真实错误：循环 import，`EXIT_STATUS=1` |
| `/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/hybrimoe_warmup_measure.rerun.log` | 修正 import 顺序后的成功运行完整 stdout/stderr，约 16M，`EXIT_STATUS=0` |

失败日志关键错误：

```text
ImportError: cannot import name 'DeepseekV2MoE' from partially initialized module 'ktransformers.models.modeling_deepseek'
```

修复方式：脚本中先导入 `ktransformers.operators.experts.KExpertsCache`，再导入 `ktransformers.models.modeling_deepseek.DeepseekV2ForCausalLM`，与前文 6.2 的要求一致。

成功日志关键结果：

```text
COMMAND=env CUDA_VISIBLE_DEVICES=2 OMP_NUM_THREADS=16 taskset -c 80-95 /home/linke/miniconda3/envs/baseline_hybrimoe/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_hybrimoe_warmup_measure.py
START_UTC=2026-06-29T18:09:59Z
LOAD_SECONDS=18.19
WARMUP_NEW_TOKENS=50
WARMUP_TOTAL_SECONDS=3.28
WARMUP_FIRST_TOKEN_MS=623.7
WARMUP_TPOT_MS=54.2
WARMUP_THROUGHPUT_TOKENS_PER_S=15.2
MEASURE_NEW_TOKENS=50
MEASURE_TOTAL_SECONDS=2.92
MEASURE_FIRST_TOKEN_MS=286.9
MEASURE_TPOT_MS=53.6
MEASURE_THROUGHPUT_TOKENS_PER_S=17.1
END_UTC=2026-06-29T18:10:28Z
EXIT_STATUS=0
```

输出检查：`MEASURE_OUTPUT` 为正常 Qwen3 thinking 风格文本；日志中仍有 `case:1` 调试噪声，保留在原始日志中。


## 9. 2026-09-09 DeepSeek 适配与无缓冲日志性能修复

本次对照再次确认 Qwen 应为 50–70 ms/token 量级。`python -u` /
`PYTHONUNBUFFERED=1` 会放大 `third_party/llamafile/iqk_mul_mat.inc` 的高频
`printf("case:%d", typeA)` 开销，导致约 490 ms/token；这不是模型计算正常性能。
已移除该 SGEMM fallback 调试打印，重编译 cpuinfer_ext，并更新 baseline_hybrimoe 环境内的动态库。
旧动态库备份在 `/home/linke/benchmark_outputs/deepseek_baselines_20260909/cpuinfer_ext.before_silent_kernel.so`。

最终串行 HumanEval/0 单请求、greedy、64 最大新 tokens、GPU0、CPU0–31、16 CPU inference threads：
Qwen **52.29 ms/token**，DeepSeek-V2-Lite **36.19 ms/token**。
DeepSeek raw completion 生成的目标函数通过 HumanEval/0 原始测试；Qwen 对照使用原有 chat template。

复现构建（仅 CPU 扩展；其余环境保持原配置）：

```bash
cmake --build /home/linke/HybriMoE/ktransformers/ktransformers_ext/build --target cpuinfer_ext -j 16
cp /home/linke/HybriMoE/build/lib.linux-x86_64-cpython-311/cpuinfer_ext.cpython-311-x86_64-linux-gnu.so \
  /home/linke/miniconda3/envs/baseline_hybrimoe/lib/python3.11/site-packages/
```

[DeepSeek 运行说明](README_deepseek_v2_lite_tpot.md)；
[本次完整验收报告](/home/linke/benchmark_outputs/deepseek_baselines_20260909/acceptance/REPORT.md)。
