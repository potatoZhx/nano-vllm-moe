# ktransformers sosp25-ae 安装、修复与 Qwen3-30B-A3B CPU experts 测试指南

本文记录在 `/home/linke/ktransformers` 上安装 `ktransformers` 的 `sosp25-ae` 分支，并用 `/data1/models/Qwen3-30B-A3B` 进行 BF16 推理测试的完整过程。

目标运行形态：

- 模型：`/data1/models/Qwen3-30B-A3B`
- 分支：`sosp25-ae`
- Python 环境：`/home/linke/miniconda3/envs/ktransformers`
- 精度：BF16
- CUDA graph：启用
- MoE experts：prefill 和 generate 都在 CPU 上计算
- 其他 dense/attention/lm_head：仍在 CUDA 上计算

## 1. 系统依赖

需要 sudo 的命令由用户执行：

```bash
sudo apt-get update
sudo apt-get install -y libfmt-dev
```

`libfmt-dev` 用于编译 ktransformers C++/CUDA 扩展时满足 fmt 头文件和库依赖。

## 2. 获取代码和切换分支

```bash
cd /home/linke/ktransformers
git fetch origin
git checkout sosp25-ae
git status --short --branch
```

当前确认：

```text
branch: sosp25-ae
commit: e021c4e
```

## 3. 创建 conda 环境

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda create -y -n ktransformers python=3.12
conda activate ktransformers
python -V
```

## 4. 安装 PyTorch 和 Python 依赖

本机 CUDA 为 13.0，因此安装了 `torch==2.12.0+cu130`。

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers

pip install --upgrade pip setuptools wheel ninja packaging
pip install --index-url https://download.pytorch.org/whl/cu130 torch torchvision torchaudio
pip install -r requirements.txt
pip install flash-attn==2.8.3.post1 --no-build-isolation
pip install flashinfer-python==0.2.3
pip install SQLAlchemy==2.0.51
```

当前关键版本：

```text
ktransformers       0.3.2+cu130torch212fancy
torch               2.12.0+cu130
transformers        4.51.3
flash-attn          2.8.3.post1
flashinfer-python   0.2.3
SQLAlchemy          2.0.51
```

## 5. 编译安装 ktransformers

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers
cd /home/linke/ktransformers

pip install -v . --no-build-isolation
```

安装后验证：

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers

python - <<'PY'
import torch
import ktransformers
import cpuinfer_ext
import KTransformersOps
import vLLMMarlin
import flashinfer

print("torch", torch.__version__, "cuda", torch.version.cuda, "cuda_available", torch.cuda.is_available())
print("ktransformers", getattr(ktransformers, "__version__", "unknown"))
print("flashinfer", getattr(flashinfer, "__version__", "unknown"))
print("imports ok")
PY

ktransformers --help
pip check
```

## 6. 模型检查

```bash
ls -lh /data1/models/Qwen3-30B-A3B

python - <<'PY'
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained("/data1/models/Qwen3-30B-A3B", trust_remote_code=True)
print("architectures:", cfg.architectures)
print("model_type:", cfg.model_type)
print("torch_dtype:", cfg.torch_dtype)
print("layers:", cfg.num_hidden_layers)
print("experts:", cfg.num_experts)
print("experts_per_tok:", cfg.num_experts_per_tok)
PY
```

确认结果：

```text
architectures: ['Qwen3MoeForCausalLM']
model_type: qwen3_moe
torch_dtype: torch.bfloat16
layers: 48
experts: 128
experts_per_tok: 8
```

## 7. CPU experts 优化规则

本次测试使用：

```text
sosp25-ae/ktransformers-utils/Qwen3Moe-serve-bf16-cpu-experts.yaml
```

关键配置：

```yaml
- match:
    name: "^model\\.layers\\..*\\.mlp\\.experts$"
  replace:
    class: ktransformers.operators.experts.KTransformersExpertsV2
    kwargs:
      prefill_device: "cpu"
      prefill_op: "KExpertsCPU"
      generate_device: "cpu"
      generate_op: "KExpertsCPU"
      out_device: "cuda"
  recursive: False
```

注意：这只表示 MoE experts 在 CPU 上计算；attention、dense linear、router gate、RMSNorm、lm_head 等仍主要在 CUDA 上计算。

## 8. 运行脚本和修复点

本次测试脚本：

```text
sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_once.py
```

脚本做了以下事情：

1. 用 `Qwen3MoeForCausalLM(config)` 在 meta device 上构造模型。
2. 用 `optimize_and_load_gguf(model, rule_path, model_path, config)` 从 safetensors 加载权重。
3. 将 `mlp.experts` 注入为 `KTransformersExpertsV2`，并使用 `KExpertsCPU`。
4. 使用 `StaticCache` 进行单请求 decode。
5. 在 decode 第 3 个 token 处 capture CUDA graph，后续 token replay graph。
6. 统计 TTFT 和 TPOT。

### 8.1 Qwen3 attention forward 兼容修复

当前分支中的 `Qwen3MoeDecoderLayer.forward()` 会向 `self_attn` 传入 `position_ids/output_attentions/use_cache` 等参数，但 `Qwen3MoeAttention.forward()` 的签名不接收这些参数。脚本中用一个轻量 monkey patch 兼容这些参数，只把 attention 实际需要的参数传给原始 forward：

```python
def patch_qwen3_attention_compat(model):
    for layer in model.model.layers:
        attn = layer.self_attn
        raw_forward = attn.forward

        def make_compatible(raw_forward):
            def compatible_forward(
                self,
                hidden_states,
                attention_mask=None,
                position_ids=None,
                past_key_value=None,
                output_attentions=False,
                use_cache=False,
                cache_position=None,
                position_embeddings=None,
                **kwargs,
            ):
                return raw_forward(
                    hidden_states=hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    cache_position=cache_position,
                )
            return compatible_forward

        attn.forward = types.MethodType(make_compatible(raw_forward), attn)
```

### 8.2 RoPE meta buffer 修复

最初输出质量非常差，表现为重复、无逻辑：

```text
Okay, I
Okay, I'm trying to explain ...
```

定位过程：

- HF 原生 `AutoModelForCausalLM` 同一 prompt 输出正常。
- 关闭 CUDA graph 后仍然重复，排除 graph replay。
- DynamicCache 仍然重复，排除 StaticCache。
- 多层 `KExpertsCPU` 与 safetensors 手写 PyTorch expert 对比 cosine 约 `0.99998`，排除 CPU expert 权重布局错误。
- layer-by-layer 对比发现 embedding 完全一致，但第 0 层 attention 已经明显发散。
- 检查发现 `model.model.rotary_emb.inv_freq` 在 meta 构造后仍是 meta tensor，`optimize_and_load_gguf()` 不会恢复这个 non-persistent buffer。

修复方式是在加载后用真实 CUDA device 重建 Qwen3 全局 RoPE：

```python
from ktransformers.models.modeling_qwen3_moe import Qwen3MoeRotaryEmbedding

def materialize_qwen3_rope(model, config, device):
    rotary = model.model.rotary_emb
    inv_freq = getattr(rotary, "inv_freq", None)
    if inv_freq is not None and getattr(inv_freq, "is_meta", False):
        model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device=device)
        model.model.rotary_emb.to(device)
```

修复后同一 prompt 输出正常：

```text
Heterogeneous LLM inference involves running large language models on diverse hardware, such as CPUs, GPUs, and TPUs, to optimize performance and efficiency. It enables flexible model deployment by leveraging the strengths of different computing resources.
```

## 9. 运行一条请求

推荐使用模型自带 generation config：

```json
{
  "do_sample": true,
  "temperature": 0.6,
  "top_k": 20,
  "top_p": 0.95
}
```

运行命令：

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers
cd /home/linke/ktransformers

PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_once.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --max-new-tokens 64 \
  --sample \
  --temperature 0.6 \
  --top-k 20 \
  --top-p 0.95
```

## 10. 设置 CPUInfer 线程数为 32 并测试

脚本支持：

```text
--cpu-infer-threads 32
```

完整命令：

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers
cd /home/linke/ktransformers

rm -f /tmp/ktransformers_qwen3_cpu_experts_32threads.log

PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_once.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --max-new-tokens 64 \
  --sample \
  --temperature 0.6 \
  --top-k 20 \
  --top-p 0.95 \
  --cpu-infer-threads 32 \
  2>&1 | tee /tmp/ktransformers_qwen3_cpu_experts_16threads.log
```

日志中确认 32 线程生效：

```text
WorkerPool[...] 2 subpools, [numa:threads][0:16] [1:16]
```

本次 32 线程测试结果：

```json
{
  "cpu_infer_threads": 32,
  "cuda_graph_used": true,
  "dtype": "bfloat16",
  "experts_prefill_device": "cpu",
  "experts_generate_device": "cpu",
  "prompt_tokens": 23,
  "generated_tokens": 46,
  "ttft_s": 0.619313137140125,
  "decode_tpot_graph_replay_only_s": 0.033046750649593254,
  "decode_tpot_including_capture_s": 0.03573501131290363,
  "cuda_graph_capture_s": 0.05938196089118719
}
```

换算：

```text
TTFT: 619.31 ms
TPOT, graph replay only: 33.05 ms/token, about 30.26 tok/s
TPOT, including graph capture: 35.74 ms/token, about 27.98 tok/s
CUDA graph capture: 59.38 ms
```

输出：

```text
Heterogeneous LLM inference involves running large language models on diverse hardware, such as CPUs, GPUs, and TPUs, to optimize performance and efficiency. It enables flexible model deployment by leveraging the strengths of different computing resources.
```

## 11. 为什么 experts 在 CPU 上仍然不慢

这里不是全模型 CPU 推理。运行形态是异构推理：

- MoE experts 在 CPU，用 `KExpertsCPU` 和 CPUInfer worker pool。
- 每个 token 只激活 top-8 experts，不计算全部 128 experts。
- attention、dense linear、router gate、lm_head 等仍在 GPU。
- CUDA graph 降低 decode 阶段 Python 调度开销。
- 4090 负责大量 GEMV/GEMM 和 attention 相关 CUDA kernel。

因此，`experts_generate_device=cpu` 不能解读为“所有计算都在 CPU”。正确理解是“MoE experts 被卸载到 CPU，其余大量非-expert 计算仍在 GPU”。

## 12. 常用排查命令

查看 GPU：

```bash
nvidia-smi
```

查看 CPU 和内存：

```bash
lscpu
free -h
```

查看结果：

```bash
grep 'RESULT_JSON' /tmp/ktransformers_qwen3_cpu_experts_32threads.log
```

确认 experts 注入：

```bash
grep -E 'Injecting model\\.layers\\.[0-9]+\\.mlp\\.experts|CPUInfer|WorkerPool' \
  /tmp/ktransformers_qwen3_cpu_experts_32threads.log | head -n 80
```

确认 RoPE 不再是 meta tensor：

```bash
source /home/linke/miniconda3/etc/profile.d/conda.sh
conda activate ktransformers
cd /home/linke/ktransformers

python - <<'PY'
import torch
from transformers import AutoConfig
from ktransformers.models.modeling_qwen3_moe import Qwen3MoeForCausalLM, Qwen3MoeRotaryEmbedding

config = AutoConfig.from_pretrained("/data1/models/Qwen3-30B-A3B", trust_remote_code=True)
torch.set_default_dtype(config.torch_dtype)
with torch.device("meta"):
    model = Qwen3MoeForCausalLM(config)

model.model.rotary_emb = Qwen3MoeRotaryEmbedding(config, device="cuda:0")
print(model.model.rotary_emb.inv_freq.device, model.model.rotary_emb.inv_freq.is_meta)
PY
```
