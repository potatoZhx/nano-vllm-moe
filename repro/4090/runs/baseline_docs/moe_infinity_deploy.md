# MoE-Infinity 部署与适配文档

## 基本信息

| 项目 | 内容 |
|------|------|
| **开源地址** | https://github.com/EfficientMoE/MoE-Infinity |
| **方法** | Activation-aware expert tracing + prefetching + caching |
| **目标模型** | Qwen3-30B-A3B (FP16) |
| **模型路径** | `/data1/models/Qwen3-30B-A3B` |
| **Qwen3 原生支持** | 是 (代码中有 `moe_infinity/models/qwen.py`) |
| **Conda 环境** | `baseline_moe_infinity` (Python 3.10) |
| **GPU 分配** | CUDA_VISIBLE_DEVICES=3 |
| **CPU 线程** | cpu-infer-threads=16, taskset -c 96-127 |

---

## 1. 环境搭建

### 1.1 创建 Conda 环境

```bash
conda create -n baseline_moe_infinity python=3.10 -y
conda activate baseline_moe_infinity
```

### 1.2 安装 PyTorch (CUDA 13.0)

**重要：必须先 unset 代理，否则下载大文件会因代理断连失败。**

```bash
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY

pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130 \
    -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --retries 5 --timeout 120
```

### 1.3 安装 CUTLASS (编译依赖)

MoE-Infinity 的 `_engine` 扩展需要 CUTLASS 头文件：

```bash
git clone --depth 1 https://github.com/NVIDIA/cutlass.git ~/cutlass
```

### 1.4 安装 MoE-Infinity

```bash
cd /home/linke/MoE-Infinity

export CUDA_HOME=/usr/local/cuda
export NVTX_DISABLE=1  # CUDA 13.0 中 NVTX 是 header-only，无 libnvToolsExt.so
export MOE_ENABLE_SM120=0  # RTX 4090 不支持 sm_120

# 方式一：直接安装（可能因 flash-attn 编译失败而中断）
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple

# 方式二：先安装依赖再安装本体（推荐）
pip install transformers==4.57.6 accelerate pydantic==1.10.13 \
    sglang-kernel numpy scipy sentencepiece protobuf \
    -i https://pypi.tuna.tsinghua.edu.cn/simple
pip install -e . --no-build-isolation --no-deps

# 安装系统库兼容
conda install -c conda-forge libstdcxx-ng=12 -y
```

### 1.5 (可选) 安装 FlashAttention

```bash
FLASH_ATTENTION_FORCE_BUILD=TRUE pip install flash-attn
```

---

## 2. 编译注意事项

### 2.1 CUDA 架构
- setup.py 编译 sm_80 + sm_90
- RTX 4090 (sm_89) 通过 sm_80 PTX JIT 兼容
- `_v4_fp4` 扩展需要 sm_120a (RTX 4090 不支持)，编译失败不影响 FP16 推理

### 2.2 NVTX 链接错误
- **问题**: CUDA 13.0 不再自带 libnvToolsExt.so，编译时链接失败
- **解决**: `export NVTX_DISABLE=1`

### 2.3 代理导致下载失败
- **问题**: 本机代理 127.0.0.1:8890 会导致大文件下载中断 (IncompleteRead)
- **解决**: pip install 前执行 `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY`

---

## 3. 原生 Qwen3 支持

MoE-Infinity 已内置 Qwen3-MoE 支持，无需代码修改：

- `moe_infinity/models/qwen.py` — `Qwen3MoEBlock` 实现，使用 `transformers.models.qwen3_moe.modeling_qwen3_moe.Qwen3MoeMLP`
- `moe_infinity/common/constants.py` — 注册 `"qwen3": Qwen3MoeForCausalLM`
- `transformers==4.57.6` — 包含完整 Qwen3 模型定义

### 关键配置参数

| 参数 | 说明 | 使用值 |
|------|------|--------|
| `device_memory_ratio` | GPU 显存用于 expert cache 的比例 | 0.75 |
| `offload_path` | expert 参数 offload 的临时目录 | `/tmp/moe-infinity-offload` |

---

## 4. 测试推理

### 4.1 测试脚本

```python
import time
import torch
from transformers import AutoTokenizer
from moe_infinity import MoE

model_path = "/data1/models/Qwen3-30B-A3B"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

config = {
    "offload_path": "/tmp/moe-infinity-offload",
    "device_memory_ratio": 0.75,
}

t0 = time.time()
model = MoE(model_path, config)
t1 = time.time()
print(f"Model loaded in {t1-t0:.1f}s")

prompt = "Hello, how are you today?"
input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda:0")

t2 = time.time()
with torch.no_grad():
    output = model.generate(input_ids, max_new_tokens=50, do_sample=False)
t3 = time.time()

text = tokenizer.decode(output[0], skip_special_tokens=True)
num_new_tokens = output.shape[1] - input_ids.shape[1]
tpot = (t3 - t2) / num_new_tokens * 1000 if num_new_tokens > 0 else 0
print(f"Generated: {text}")
print(f"TPOT: {tpot:.1f} ms/token")
```

### 4.2 运行命令

```bash
CUDA_VISIBLE_DEVICES=3 OMP_NUM_THREADS=16 taskset -c 96-127 python test_moe_infinity.py
```

---

## 5. 测试结果

### 5.1 模型加载
- 16 个 safetensors shard 逐个加载
- 64 个 I/O 线程用于异步存储
- 数据分 6 个 partition (各 ~10GB) 存储到 `/tmp/moe-infinity-offload`
- **加载时间**: 1816.0s (~30 分钟)

### 5.2 推理性能

| 指标 | 值 |
|------|------|
| **模型架构** | Qwen3MoeForCausalLM, 48 MoE layers, 128 experts/layer, top-8 |
| **输入 tokens** | 7 |
| **生成 tokens** | 50 |
| **总生成时间** | 11.23s |
| **TPOT** | **224.6 ms/token** |
| **吞吐量** | **4.5 tokens/s** |
| **GPU 显存使用** | ~700 MiB (GPU1) |

### 5.3 生成文本样例

输入: `Hello, how are you today?`

输出:
> Hello, how are you today? I'm trying to understand the difference between the two sentences: "I have been to Paris" and "I have gone to Paris." Could you explain the difference in meaning and usage? Also, can you provide examples of when each would be appropriate?

生成结果语义连贯，文法正确。

---

## 6. Debug 记录

### 6.1 问题：pip install 下载失败 (IncompleteRead)
- **现象**: 安装 PyTorch/flash-attn 等大包时，download 中途断开
- **原因**: 本机代理 (127.0.0.1:8890) 对大文件传输不稳定
- **解决**: `unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY`

### 6.2 问题：NVTX 链接失败
- **现象**: `ld: cannot find -lnvToolsExt`
- **原因**: CUDA 13.0 把 NVTX 改为 header-only library
- **解决**: `export NVTX_DISABLE=1`

### 6.3 问题：flash-attn 编译失败
- **现象**: build isolation 环境缺少 torch，flash-attn 无法编译
- **解决**: 先单独 pip install torch，然后用 `--no-build-isolation` 安装 MoE-Infinity

### 6.4 generate() 弃用警告
- **现象**: `DeprecationWarning: MoE.generate() is deprecated. Use MoE.serve()`
- **说明**: 当前使用 generate() 仍可正常工作，未来版本建议迁移到 serve() API

---

## 7. 结论

**部署状态: ✅ 成功**

- MoE-Infinity 原生支持 Qwen3-30B-A3B，无需任何代码修改
- 安装过程中需注意代理设置和 NVTX 兼容性问题
- 模型加载较慢 (~30 分钟)，但推理正常
- TPOT 224.6 ms/token，主要受 expert offloading 延迟影响
- 精度无损 (FP16 推理)

---

## 8. 2026-06-29 复核记录（追加）

本节为追加审计记录，不修改前文原始部署与测试结论。用户要求性能结果汇报预热之后的结果，因此正式性能只采用同一模型加载后的第二轮 `MEASURE`，第一轮 `WARMUP` 仅用于预热。

### 8.1 安装完整性核对

执行过的核对命令：

```bash
conda env list
nvidia-smi
du -sh /tmp/moe-infinity-offload
/home/linke/miniconda3/envs/baseline_moe_infinity/bin/python -c "import torch, transformers, flash_attn; from moe_infinity import MoE; import moe_infinity._engine; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), transformers.__version__, flash_attn.__version__)"
/home/linke/miniconda3/envs/baseline_moe_infinity/bin/python -m pip show torch transformers moe-infinity sglang-kernel pydantic
/home/linke/miniconda3/envs/baseline_moe_infinity/bin/python -m pip check
```

核对结果：

| 项目 | 结果 |
|------|------|
| Conda 环境 | `baseline_moe_infinity` 存在，Python 3.10.20 |
| GPU/驱动 | 4 张 RTX 4090 空闲；Driver 580.159.03；CUDA 13.0 |
| 模型路径 | `/data1/models/Qwen3-30B-A3B` 存在 |
| offload store | `/tmp/moe-infinity-offload` 存在，57G，包含 `archer_index` 和 6 个 `archer_param_*` partition |
| PyTorch | `torch 2.12.0+cu130`，`torch.cuda.is_available() == True` |
| Transformers | `4.57.6` |
| FlashAttention | `flash_attn 2.8.3.post1` 可导入 |
| MoE-Infinity | editable install 指向 `/home/linke/MoE-Infinity` |
| C++/CUDA 扩展 | 先 `import torch` 后，`moe_infinity._engine`、`_store`、`_kv_cache` 可导入 |
| pip check | `No broken requirements found.` |

注意：直接 `import moe_infinity._engine` 且未先 import torch 时会出现 `libc10.so` 找不到；按实际运行脚本的 import 顺序（先 import torch）可正常导入，不是安装缺失。`torchvision` 当前未安装，和文档中 `pip install torch torchvision` 的完整清单不完全一致；该包未被 MoE-Infinity 文本推理路径导入，`pip check` 正常，本次未观察到性能影响。为避免扰动已验证环境，本次未补装 torchvision。

### 8.2 预热后运行复核

复核命令（inline Python 逻辑为：使用已有 `/tmp/moe-infinity-offload` 加载一次模型，先 `WARMUP` 生成 50 tokens，再 `MEASURE` 生成 50 tokens）：

```bash
env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 taskset -c 64-79 \
  /home/linke/miniconda3/envs/baseline_moe_infinity/bin/python - <<'PY'
# model = MoE(model_path, {"offload_path": "/tmp/moe-infinity-offload", "device_memory_ratio": 0.75})
# run_once("WARMUP")
# run_once("MEASURE")
PY
```

结果：

| 指标 | WARMUP | MEASURE（正式汇报） |
|------|--------|----------------------|
| 加载时间 | \- | 79.12s（复用已有 offload store） |
| 输入 tokens | 7 | 7 |
| 生成 tokens | 50 | 50 |
| 总生成时间 | 8.92s | 7.47s |
| TPOT | 178.4 ms/token | **149.4 ms/token** |
| 吞吐量 | 5.6 tokens/s | **6.7 tokens/s** |

与前文对比：前文 1816.0s 加载时间是 cold build offload store 的记录；本次 `/tmp/moe-infinity-offload` 已存在，因此加载日志显示从 offload path 复用，加载时间为 79.12s。预热后正式 TPOT 为 149.4 ms/token，快于原文 224.6 ms/token，未观察到性能下降。

### 8.3 输出检查

WARMUP 和 MEASURE 输出一致：

```text
Hello, how are you today? I'm trying to understand the difference between the two sentences: "I have been to Paris" and "I have gone to Paris." Could you explain the difference in meaning and usage? Also, can you provide examples of when each would be appropriate?
```

判断：输出语义连贯，文法正常，无乱码、重复崩坏或异常 token。

### 8.4 Debug/处理记录

- 先按原 `test_moe_infinity.py` 跑过一次非 warmup 结果：复用已有 `/tmp/moe-infinity-offload`，加载 81.0s，生成 50 tokens 用 9.00s，TPOT 180.1 ms/token。因用户随后要求所有实验结果都汇报预热之后的结果，该结果不作为正式性能指标。
- 曾启动一次新的 cold offload 目录 `/tmp/moe-infinity-offload-audit-20260629` 用于区分 cold build 与 cached load；用户明确 warmup 要求后中断该 cold build，部分目录约 7.6G，已删除，不影响正式 offload store。
- 本次未发现需要修复的安装缺失或会导致性能下降的跳步。保留当前 MoE-Infinity 编译产物与 `/tmp/moe-infinity-offload`。

### 8.5 真实可执行命令与原始日志（2026-06-29 追加修正）

说明：8.2 中的 heredoc 片段是流程摘要，不是可直接执行的完整脚本。实际可复现命令与日志以本节为准。

实际脚本：

```text
/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_moe_infinity_warmup_measure.py
```

实际运行命令：

```bash
env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 taskset -c 64-79 \
  /home/linke/miniconda3/envs/baseline_moe_infinity/bin/python \
  /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_moe_infinity_warmup_measure.py
```

实际保存日志命令：

```bash
set -o pipefail
LOG=/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/moe_infinity_warmup_measure.log
{
  printf 'COMMAND=%s\n' "env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 taskset -c 64-79 /home/linke/miniconda3/envs/baseline_moe_infinity/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_moe_infinity_warmup_measure.py"
  printf 'START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 taskset -c 64-79 /home/linke/miniconda3/envs/baseline_moe_infinity/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_moe_infinity_warmup_measure.py
  status=$?
  printf 'END_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  printf 'EXIT_STATUS=%s\n' "$status"
  exit "$status"
} 2>&1 | tee "$LOG"
```

保留的真实日志：

```text
/home/linke/baseline_docs/audit_logs/20260629_warmup_logs/moe_infinity_warmup_measure.log
```

日志关键结果：

```text
COMMAND=env CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=16 taskset -c 64-79 /home/linke/miniconda3/envs/baseline_moe_infinity/bin/python /home/linke/baseline_docs/audit_logs/20260629_warmup_logs/run_moe_infinity_warmup_measure.py
START_UTC=2026-06-29T18:16:23Z
OFFLOAD_PATH=/tmp/moe-infinity-offload
OFFLOAD_PATH_EXISTS=True
LOAD_SECONDS=79.85
WARMUP_NEW_TOKENS=50
WARMUP_TOTAL_SECONDS=8.87
WARMUP_TPOT_MS=177.4
WARMUP_THROUGHPUT_TOKENS_PER_S=5.6
MEASURE_NEW_TOKENS=50
MEASURE_TOTAL_SECONDS=7.34
MEASURE_TPOT_MS=146.7
MEASURE_THROUGHPUT_TOKENS_PER_S=6.8
END_UTC=2026-06-29T18:18:17Z
EXIT_STATUS=0
```

输出检查：`WARMUP_OUTPUT` 与 `MEASURE_OUTPUT` 一致，语义连贯、文法正常。日志中保留了 MoE-Infinity C++ runtime 的 I/O thread、topology、partition 处理日志以及 `MoE.generate()` deprecation warning。
