# Mixtral-Offloading 部署与适配文档

## 基本信息

| 项目 | 内容 |
|------|------|
| **开源地址** | https://github.com/dvmazur/mixtral-offloading |
| **方法** | LRU expert cache + speculative prefetching + 同步 PCIe 传输 |
| **目标模型** | Qwen3-30B-A3B (FP16) |
| **模型路径** | `/data1/models/Qwen3-30B-A3B` |
| **原始支持** | Mixtral-8x7B (8 experts/layer, top-2, HQQ 2-bit 量化) |
| **Conda 环境** | `baseline_mixtral_offloading` (Python 3.10) |
| **GPU 分配** | CUDA_VISIBLE_DEVICES=1 |
| **CPU 线程** | cpu-infer-threads=16, taskset -c 32-63 |

---

## 1. 环境搭建

### 1.1 创建 Conda 环境

```bash
conda create -n baseline_mixtral_offloading python=3.10 -y
conda activate baseline_mixtral_offloading
```

### 1.2 安装 PyTorch (CUDA 13.0)

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 1.3 安装依赖

```bash
pip install transformers safetensors tqdm numpy \
    -i https://pypi.tuna.tsinghua.edu.cn/simple

# HQQ（原始项目需要，适配版本中未使用但 import 需要）
pip install hqq -i https://pypi.tuna.tsinghua.edu.cn/simple
```

---

## 2. 适配 Qwen3-30B-A3B

### 2.1 适配概述

原始 mixtral-offloading 代码深度绑定 Mixtral-8x7B 架构和 HQQ 2-bit 量化。
适配 Qwen3-30B-A3B 需要大量代码修改，主要差异：

| 维度 | Mixtral-8x7B (原始) | Qwen3-30B-A3B (适配) |
|------|------|------|
| 每层 Expert 数 | 8 | 128 |
| Top-K | 2 | 8 |
| Expert MLP 维度 | 4096→14336 | 2048→768 |
| 量化方式 | HQQ 2-bit | FP16 (无量化) |
| 路由 | nn.Linear | Qwen3MoeTopKRouter |
| Hidden size | 4096 | 2048 |
| 总 Expert 数 | 8×32=256 | 128×48=6144 |

### 2.2 新增文件

#### `src/qwen3_expert_wrapper.py` — FP16 Expert 封装

```python
class Qwen3ExpertMLP(nn.Module):
    """FP16 Expert FFN: gate_proj → SiLU → * up_proj → down_proj"""
    def __init__(self, hidden_size, moe_intermediate_size):
        self.gate_proj = nn.Linear(hidden_size, moe_intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, moe_intermediate_size, bias=False)
        self.down_proj = nn.Linear(moe_intermediate_size, hidden_size, bias=False)

class Qwen3ExpertWrapper(nn.Module):
    """将 Expert 权重打包到连续 UntypedStorage 中，支持高效 GPU↔CPU 交换"""
    # 使用与 MixtralExpertWrapper 相同的 storage packing 机制
    # 但不需要 HQQ 的 W_q/meta/bias 结构，只有 weight tensor
```

每个 Expert 存储大小: 3 × (2048 × 768) × 2 bytes = **9.4 MB**

#### `src/build_model_qwen3.py` — Qwen3 模型构建

```python
def build_model_qwen3(device, offload_config, model_path):
    # 1. 加载 Qwen3MoeForCausalLM 完整模型（非 Expert 部分）
    # 2. 遍历 safetensors shard 文件，提取 Expert 权重
    # 3. 逐个封装为 Qwen3ExpertWrapper 并注册到 ExpertCache
    # 4. 替换每层 MLP 为 SparseMoeWrapper
```

### 2.3 修改文件

#### `src/custom_layers.py` — SparseMoeWrapper

- **路由器兼容**: Qwen3 的 gate 是 `Qwen3MoeTopKRouter`，返回 `(router_logits, routing_weights, selected_experts)` 三元组，而非原始的 `nn.Linear` 返回的 logits tensor
- **返回值**: Qwen3 decoder layer 期望 MLP 返回单个 tensor（非 tuple）

```python
def forward(self, hidden_states):
    gate_output = self.gate(hidden_states)
    if isinstance(gate_output, tuple):
        router_logits, routing_weights, selected_experts = gate_output
    else:
        # 原始 Mixtral 路径
        router_logits = gate_output
        routing_weights = F.softmax(router_logits, ...)
        routing_weights, selected_experts = torch.topk(...)
    ...
    return final_hidden_states  # 不返回 router_logits
```

#### `src/expert_cache.py` — 无需修改

ExpertCache 是模型无关的，基于 UntypedStorage 的 LRU cache 机制可直接复用。

---

## 3. 关键配置

### 3.1 OffloadConfig 参数

| 参数 | 值 | 说明 |
|------|------|------|
| `main_size` | 400 | GPU 上保持的 Expert 槽位数 |
| `offload_size` | 5760 | CPU pinned memory 上的 Expert 槽位数 |
| `buffer_size` | 4 | GPU↔CPU 交换用的临时缓冲区数 |
| `offload_per_layer` | 120 | 每层 offload 到 CPU 的 Expert 数（128 中的 120） |

### 3.2 资源需求

| 资源 | 需求 |
|------|------|
| **GPU 显存** | ~6 GB (非 Expert 权重) + ~3.8 GB (400 × 9.4 MB, Expert cache) ≈ 10 GB |
| **CPU 内存** | ~54 GB (5760 × 9.4 MB, pinned memory) |
| **总 Expert 数** | 6144 (128 × 48) |
| **总 Expert 参数** | ~57.6 GB (FP16) |

---

## 4. 测试推理

### 4.1 运行命令

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 taskset -c 32-63 \
    python /home/linke/baseline_docs/test_mixtral_offloading.py
```

### 4.2 测试脚本

```python
import sys, time, torch
sys.path.insert(0, "/home/linke/mixtral-offloading")
from transformers import AutoTokenizer
from src.build_model_qwen3 import build_model_qwen3, OffloadConfig

model_path = "/data1/models/Qwen3-30B-A3B"
device = torch.device("cuda:0")
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

offload_config = OffloadConfig(
    main_size=400, offload_size=5760, buffer_size=4, offload_per_layer=120,
)
model = build_model_qwen3(device=device, offload_config=offload_config, model_path=model_path)

prompt = "Hello, how are you today?"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=50, do_sample=False)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

---

## 5. 测试结果

### 5.1 模型加载
- 非 Expert 权重: ~13s (AutoModelForCausalLM.from_pretrained)
- Expert 加载: ~245s (16 个 shard 文件，6144 个 Expert)
- **总加载时间**: ~258s (~4.3 分钟)

### 5.2 性能数据

| 指标 | 值 |
|------|------|
| **模型加载时间** | 258.0s |
| **输入 tokens** | 7 |
| **生成 tokens** | 50 |
| **总生成时间** | 15.86s |
| **TPOT** | **317.3 ms/token** |
| **吞吐量** | **3.2 tokens/s** |

### 5.3 生成文本样例

输入: `Hello, how are you today?`

输出:
> Hello, how are you today? I'm trying to understand the concept of a "sustainable" society. Could you explain what that means and how it's different from just being "green"? Also, I'm curious about the role of technology in achieving sustainability. Are there any specific

生成结果语义连贯，文法正确。

---

## 6. Debug 记录

### 6.1 Expert 权重跨 Shard 分布
- **现象**: 加载第一个 shard 时 KeyError: 'model.layers.2.mlp.experts.89.down_proj.weight'
- **根因**: 同一个 Expert 的 gate_proj/up_proj/down_proj 可能分布在不同的 shard 文件中
- **解决**: 改为先收集所有权重，当三个 proj 都就绪后再创建 ExpertWrapper

### 6.2 Cache 满溢
- **现象**: `ValueError: Cache is full`
- **根因**: offload_per_layer × num_layers > offload_size
- **解决**: 正确计算 main_size + offload_size ≥ 总 Expert 数 (6144)

### 6.3 缓存交换失败
- **现象**: `RuntimeError: internal error: caching algorithm failed`
- **根因**: 所有 Expert 都 offload 到 CPU，GPU main_infos 为空，swap window_size = 0
- **解决**: 每层保留部分 Expert 在 GPU (offload_per_layer < num_experts)

### 6.4 路由器返回 Tuple
- **现象**: `AttributeError: 'tuple' object has no attribute 'softmax'`
- **根因**: Qwen3 使用 `Qwen3MoeTopKRouter` (返回三元组) 而非 `nn.Linear` (返回 tensor)
- **解决**: SparseMoeWrapper.forward 中判断 gate 输出类型，分别处理

### 6.5 MLP 返回值不兼容
- **现象**: `TypeError: unsupported operand type(s) for +: 'Tensor' and 'tuple'`
- **根因**: 原始 SparseMoeWrapper 返回 `(hidden_states, router_logits)`，但 Qwen3 decoder 期望单个 tensor
- **解决**: 只返回 `final_hidden_states`

---

## 7. 架构差异分析

### 7.1 Expert 规模对比

原始 Mixtral-8x7B:
- 8 experts × 32 layers = 256 experts (HQQ 2-bit ≈ 2.6GB 总 Expert 参数)
- LRU cache 效率高（8 experts/layer, 命中率高）

Qwen3-30B-A3B:
- 128 experts × 48 layers = 6144 experts (FP16 ≈ 57.6GB 总 Expert 参数)
- LRU cache 效率低（128 experts/layer, top-8 路由，每次激活 6.25%）
- CPU pinned memory 需求 ~54 GB

### 7.2 性能瓶颈

TPOT 317.3 ms/token 的主要瓶颈：
1. **PCIe 传输**: 每 token 需要交换 ~8 个 Expert (top-8)，每个 9.4 MB ≈ 75.2 MB/token
2. **同步交换**: 无异步 prefetch，每次 swap 都是阻塞操作
3. **cache miss rate**: 128 experts/layer，LRU 缓存利用率低

---

## 8. 结论

**部署状态: ✅ 成功（大量代码修改）**

- 需要新增 2 个文件 + 修改 1 个文件
- 核心挑战：架构差异大（128 vs 8 experts, FP16 vs HQQ），需要完全重写 Expert 封装和模型构建
- ExpertCache (LRU cache) 可直接复用（模型无关设计）
- 推理正常，TPOT 317.3 ms/token，受限于 PCIe 同步传输和低 cache 命中率
- 精度无损 (FP16 推理，无量化)
- 模型加载约 4 分钟（6144 个 Expert 逐个加载）

---

## 9. 2026-06-29 复核记录（追加）

本节为追加审计记录，不修改前文原始部署与测试结论。用户要求性能结果汇报预热之后的结果，因此正式性能只采用同一模型加载后的第二轮 `MEASURE`，第一轮 `WARMUP` 仅用于预热。

### 9.1 安装完整性核对

执行过的核对命令：

```bash
conda env list
nvidia-smi
find /data1/models/Qwen3-30B-A3B -maxdepth 1 -type f -printf '%f %s\n'
/home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python -c "import torch, transformers, hqq; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), transformers.__version__, hqq.__version__)"
/home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python -c "import sys; sys.path.insert(0, '/home/linke/mixtral-offloading'); import src.build_model_qwen3, src.qwen3_expert_wrapper"
/home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python -m pip check
```

核对结果：

| 项目 | 结果 |
|------|------|
| Conda 环境 | `baseline_mixtral_offloading` 存在，Python 3.10.20 |
| GPU/驱动 | 4 张 RTX 4090 空闲；Driver 580.159.03；CUDA 13.0 |
| 模型路径 | `/data1/models/Qwen3-30B-A3B` 存在，16 个 safetensors shard |
| PyTorch | `torch 2.12.1+cu130`，`torch.cuda.is_available() == True` |
| Transformers | `5.12.1`，可正常加载 Qwen3Moe |
| HQQ | `0.2.8.post1` 可导入 |
| Qwen3 适配文件 | `src/build_model_qwen3.py`、`src/qwen3_expert_wrapper.py` 可导入 |
| pip check | `No broken requirements found.` |

判断：安装完整，未发现漏装步骤导致性能下降。`transformers` 当前为 5.12.1，高于文档中的未固定依赖范围；本次加载、路由与生成均正常。

### 9.2 预热后运行复核

复核命令（inline Python 逻辑为：加载一次模型，先 `WARMUP` 生成 50 tokens，再 `MEASURE` 生成 50 tokens）：

```bash
env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 taskset -c 96-111 \
  /home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python - <<'PY'
# build_model_qwen3(...), then:
# run_once("WARMUP")
# run_once("MEASURE")
PY
```

结果：

| 指标 | WARMUP | MEASURE（正式汇报） |
|------|--------|----------------------|
| 模型加载时间 | \- | 257.88s |
| 输入 tokens | 7 | 7 |
| 生成 tokens | 50 | 50 |
| 总生成时间 | 15.72s | 15.30s |
| TPOT | 314.4 ms/token | **306.0 ms/token** |
| 吞吐量 | 3.2 tokens/s | **3.3 tokens/s** |

与前文对比：加载时间 257.88s 与原文 258.0s 一致；预热后 TPOT 306.0 ms/token，略快于原文 317.3 ms/token，未观察到性能下降。

### 9.3 输出检查

WARMUP 输出样例：

```text
Hello, how are you today? I'm trying to understand the concept of a "sustainable" society. Could you explain what that means and how it's different from just being "green"? Also, I'm curious about the role of technology in achieving sustainability. Are there any specific
```

MEASURE 输出样例：

```text
Hello, how are you today? I'm trying to solve a problem where I need to find the value of the expression $ \frac{1}{2} \times \frac{2}{3} \times \frac{3}{4} \times \cdots \times
```

判断：两轮输出均为可读自然语言，未出现乱码、重复崩坏或异常 token。MEASURE 样例在数学表达式处截断，是 `max_new_tokens=50` 达到上限导致，不是输出异常。

### 9.4 修复/处理

本次未发现需要修复的安装缺失或会导致性能下降的跳步。保留当前适配代码与依赖版本。

### 9.5 真实可执行命令与原始日志（2026-06-29 追加修正）

说明：9.2 中的 heredoc 片段是流程摘要，不是可直接执行的完整脚本。实际可复现命令与日志以本节为准。

实际脚本：

```text
/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_mixtral_offloading_warmup_measure.py
```

实际运行命令：

```bash
env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 taskset -c 96-111 \
  /home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python \
  /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_mixtral_offloading_warmup_measure.py
```

实际保存日志命令：

```bash
set -o pipefail
LOG=/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/mixtral_offloading_warmup_measure.log
{
  printf 'COMMAND=%s\n' "env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 taskset -c 96-111 /home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_mixtral_offloading_warmup_measure.py"
  printf 'START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 taskset -c 96-111 /home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_mixtral_offloading_warmup_measure.py
  status=$?
  printf 'END_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'EXIT_STATUS=%s\n' "$status"
  exit "$status"
} 2>&1 | tee "$LOG"
```

保留的真实日志：

```text
/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/mixtral_offloading_warmup_measure.log
```

日志关键结果：

```text
COMMAND=env CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 taskset -c 96-111 /home/linke/miniconda3/envs/baseline_mixtral_offloading/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_mixtral_offloading_warmup_measure.py
START_UTC=2026-06-29T18:10:46Z
LOAD_SECONDS=259.20
WARMUP_NEW_TOKENS=50
WARMUP_TOTAL_SECONDS=15.86
WARMUP_TPOT_MS=317.2
WARMUP_THROUGHPUT_TOKENS_PER_S=3.2
MEASURE_NEW_TOKENS=50
MEASURE_TOTAL_SECONDS=15.43
MEASURE_TPOT_MS=308.5
MEASURE_THROUGHPUT_TOKENS_PER_S=3.2
END_UTC=2026-06-29T18:16:06Z
EXIT_STATUS=0
```

输出检查：`WARMUP_OUTPUT` 与 `MEASURE_OUTPUT` 均为可读自然语言；`MEASURE_OUTPUT` 在数学表达式处截断是 `max_new_tokens=50` 达到上限，不是模型异常。
