# DeepSeek-V2-Lite 完整适配记录

> 2026-09-15 更新：DeepSeek 默认配置已升级为训练无关的 Dynamic K=3..6 和
> segment-safe direct-active cache update。本文后续关于 fixed K=4 和“动态草稿
> 长度尚未适配”的内容是初始适配历史；当前配置与 benchmark 结果见
> `docs/optimize_ops/deepseek_direct_active_adaptation_20260915.md`。

更新日期：2026-08-30

来源：`feat/deepseek-v2-lite` 分支的 `5b13ac3` 与 `d16cece`。统一主线把模型主体和 predictive-prefetch 修正合并为一个完整功能提交，不保留独立 fix 提交。

本文记录 DeepSeek-V2-Lite 接入 nano-vllm-moe 的完整过程。当前结论是：除“由验收率预测模型驱动的动态草稿长度”外，目标范围内的模型执行、单卡专家卸载、自推测解码、CUDA Graph 和动态专家预取均已接通并完成单卡验收。

这里有两个名称很容易混淆：

- 动态草稿长度：每轮根据学习到的 acceptance predictor 决定草稿写几个 token。它依赖模型专用预测器，当前明确不在适配范围内。
- 动态专家预取：根据运行时路由历史，在 draft/verify 分段执行前把可能用到的专家从 CPU 异步搬到 GPU。它不依赖上述预测器，是本次必须保留并已经验收的功能。

## 1. 最终结论

单卡框架验收使用一张 RTX 4090，固定草稿长度 K=4、42/64 个 GPU 专家槽、标准采样验收、动态专家预取开启。64-token 单请求结果如下：

| 验收项 | 结果 | 判定 |
|---|---:|---|
| 可见 GPU | 仅 `CUDA_VISIBLE_DEVICES=0` | 通过 |
| 生成长度 | 64 token | 通过 |
| 输出校验 | `valid=true`，无重复 token 异常 | 通过 |
| 输出质量 | 连贯、可读的英文技术回答 | 通过 |
| TPOT | 22.119 ms | 通过，低于 30 ms |
| decode 吞吐 | 45.210 token/s | 通过 |
| CUDA Graph 命中率 | 1.0（56/56） | 通过 |
| 动态预取提交 | 467 | 通过，明确大于 0 |
| 动态预取完成/发布 | 467 / 467 | 通过 |
| late 预取 | 0 | 通过 |
| phase-1 / draft 分段 / verify 分段 | 56 / 231 / 180 | 三条预取路径均工作 |

上表是来源分支的有效验收结果，原始目录为
`/home/linke/nano-vllm-moe-deepseek/results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830/`。
统一主线在相同模型和 fixed-K=4 方案上重新实测：64/64 token、输出校验通过、
CUDA Graph hit `1.0`、prefetch submit/complete/late=`507/507/0`，TPOT 为
`23.576991 ms/token`，来源拆分为 phase-1/draft/verify=`64/251/192`。结果在
`results/deepseek_v2_lite_unified_20260830/`。该值比来源分支的 `22.119`
慢 `6.59%`，所以本提交确认功能和输出正确，但不把这次结果写成最终 2% 性能门已通过；
统一主线最终默认仍须按计划中的生产候选 A/B 规则选择。

统一主线第一次正式启动在请求前被 schema 拒绝：benchmark 显式传入
`acceptance_predictor_enabled=false`，旧适用性判断把“显式关闭”也当成启用 Qwen-only
功能。解析器改为只拒绝非适用模型上的活跃非默认值；修正后定向测试通过。该失败只生成了
failure log 和空输出目录，已在有效复验前删除，文档仅保留这段过程记录。

验收输出示例：

> Verifying weights can be expensive so the best-effort transfers can line up the weights in memory for faster verification. Encourage large-scale parallelism while avoiding synchronization problems, and share weights across different parts of the same model...

质量验收按“回答正常”判断，不要求和 Hugging Face 逐 token 相同。采样、草稿替代专家和随机数消费顺序都会让合法输出不同；逐 token 对比只用于早期 greedy 定位模型实现问题。

## 2. 适配边界

### 2.1 已适配

- DeepSeek-V2-Lite 原生权重加载和模型注册。
- MLA 注意力、YaRN RoPE、DeepSeek 的 Q/K 旋转布局。
- 第一层 dense MLP，后续 26 个 MoE 层。
- 64 个 routed experts、每 token top-6、shared experts、路由缩放。
- 标准 GPU、CPU/GPU 异构、固定长度自推测三种执行形态。
- eager、draft CUDA Graph、verify KT-hybrid CUDA Graph。
- KTransformers `kt_direct` CPU 专家执行。
- paged KV cache 和 192 维 MLA K/V 缓存。
- 固定 K 的 greedy / `standard_sampling` 验收。
- phase-1、draft segment、verify segment 三类动态专家预取。
- uniform/profile-weighted 槽位基础设施、离线路由统计输入格式。
- DeepSeek 物理层号到连续 MoE 行号的映射。
- 单卡 TPOT benchmark 预设和三数据集 suite 入口。

### 2.2 唯一明确排除项

动态草稿长度没有启用。具体表现为：

- `max_draft_tokens=4` 固定；
- `draft_stop_policy=none`；
- `acceptance_predictor_enabled=false`；
- 不加载 Qwen 的 acceptance predictor 和 verify-cost artifact。

原因不是执行器不支持动态停止，而是现有预测器的特征维度和分布来自 Qwen：Qwen 有 48 个 MoE 行，而 DeepSeek-V2-Lite 是物理层 1..26 对应 26 个连续 MoE 行，top-k、路由分布也不同。直接复用会产生语义错误。等 DeepSeek 专用预测器训练、校准和单卡回归完成后，才应开启该功能。

## 3. 实现过程记录

### 3.1 建立官方参考

先用 Hugging Face `AutoModelForCausalLM` 和模型仓库自带实现运行 DeepSeek-V2-Lite，确认 checkpoint 本身能够正常输出。完整 BF16 权重无法放进一张 24 GiB 4090，因此官方参考诊断用两张卡的 `device_map="auto"`；这一步只排除模型文件问题，不属于框架验收。

同一 prompt、BOS、greedy 条件下，官方参考和框架最初 16 个输出 token 一致：

```text
185, 1679, 207, 16, 13, 30153, 185, 185,
66159, 16490, 10161, 12, 994, 12, 20954, 1269
```

随后 `heter` CUDA Graph 和 `spec` eager 也都复现了相同前缀。这说明模型结构、权重映射和基础数值路径成立。框架的正式验收仍严格限制为单卡。

### 3.2 建立模型无关的配置契约

原执行器直接读取 Qwen 字段，例如 `num_experts`、`head_dim`。DeepSeek 使用 `n_routed_experts`，MLA 的缓存宽度也不能使用单独的 rope 维度。

新增 `normalize_hf_config()`，统一导出：

- `num_experts = n_routed_experts = 64`；
- `num_key_value_heads = num_attention_heads = 16`；
- `nanovllm_kv_head_dim = qk_nope_head_dim + qk_rope_head_dim = 192`；
- `nanovllm_num_moe_layers = 26`。

这样 scheduler、KV allocator、predictor/cost 接口不必到处加入 DeepSeek 分支。

### 3.3 实现 DeepSeek 模型

新增 `nanovllm/models/deepseek_v2.py`，复用已经验证过的 Qwen MoE 执行基础设施，但保留 DeepSeek 特有语义：

1. MLA 将压缩 KV 展开成运行时 paged-attention 所需的逐头 K/V。
2. Q 被拆成 nope 和 rope 两部分，只对 rope 部分应用 DeepSeek 的旋转布局。
3. V 从 128 维补到 Q/K 的 192 维进入统一 attention，输出后再裁回 128 维。
4. router 强制用 FP32 激活和权重计算。
5. 第一层使用 dense MLP；物理层 1..26 使用 routed MoE。
6. routed 输出应用 `routed_scaling_factor`，再与 shared expert 输出相加。
7. 保留 `gate_proj/up_proj -> gate_up_proj` 的 checkpoint packing；MLA 投影不能错误套用 Qwen 的 QKV packing。

### 3.4 接通 KV cache 和 CUDA Graph

DeepSeek 每 token 的扁平 K/V 宽度为 `16 heads × 192 = 3072`。旧 Triton KV-store kernel 默认把维度当作适合直接 `tl.arange(0, D)` 的编译期块，3072 不是 2 的幂。

修复方式是用 `BLOCK_D=next_power_of_2(D)`，对 `offset < D` 加载和写入掩码。KV allocator 同时改用标准化后的 192 维，而不是错误的 rope `head_dim`。

完成后分别验证：

- heterogeneous eager；
- speculative eager；
- heterogeneous decode graph；
- speculative draft graph；
- verify KT-hybrid segment graph。

### 3.5 接通 CPU 专家和性能配置

DeepSeek 的 routed expert 形状是：

- gate/up：`2048 -> 2816`（两个 1408 分支合并）；
- down：`1408 -> 2048`。

为 RTX 4090 decode 小 M 场景增加固定 grouped-GEMM 配置，避免首次 autotune 和不稳定的通用 tile。CPU 侧使用 16 线程 `avx2_bf16` 的 `kt_direct`，每个 MoE 层在 GPU 缓存 42/64 个专家，其余专家在 CPU 执行。

### 3.6 修复 tokenizer BOS 语义

Transformers 5 的 generic tokenizer backend 在这个本地 checkpoint 上没有自动应用 `tokenizer_config.json` 中的 `add_bos_token=true`。缺少 BOS 时，模型可以运行，但 greedy 输出会和官方参考从第一个 token 起偏离。

在框架文本入口为 DeepSeek 显式补 BOS，同时避免重复插入。补齐后官方参考和框架前 16 token 对齐。

### 3.7 接通 profile、预测接口的层号语义

DeepSeek 的物理层 0 是 dense，执行 cache 的键为 1..26；已有 predictor/cost/profile artifact 使用从 0 开始的连续 MoE 行。

新增逻辑 MoE 视图，将物理 1..26 映射为逻辑 0..25，用于：

- acceptance 特征记录；
- verify-cost runtime snapshot；
- cache host matrix 绑定；
- profile 输出。

这一步是未来训练 DeepSeek 动态草稿预测器的接口准备，不代表当前已经启用动态草稿长度。

### 3.8 接通离线路由统计

Qwen gate hook 返回 router logits，DeepSeek gate 返回 `(selected_ids, selected_weights, ...)`。离线 profiler 现在识别整数 ID tensor：实际 top-k 决策直接取返回值，相关性统计所需 logits 则用 gate 输入和权重重建。

### 3.9 重新开启动态专家预取

第一次实现时把“动态草稿长度暂不适配”误解成了“所有动态机制暂不适配”，DeepSeek preset 被写成：

```text
spec_enable_prefetch=false
verify_prefetch_max_per_boundary=0
```

因此当时 `prefetch_submit_count=0` 是配置的直接结果：runtime 没有启动预取提交链路，并非预测候选为空，也不是模型路由没有 miss。

纠正范围后，预设改为：

```text
spec_enable_prefetch=true
prefetch_runtime_kind=predictive
prefetch_runtime_mode=draft_segment_indexed
verify_prefetch_max_per_boundary=4
```

这时暴露出一处已有 top-c=0 fallback 和异步 direct-active reservation 的竞态兼容问题，详见下一节。

## 4. “动态预取提交为什么是 0”及后续问题定位

### 4.1 提交为 0 的直接原因

旧 DeepSeek preset 主动关闭了 `spec_enable_prefetch`，verify budget 也被设为 0。profile 中 graph 和异构执行正常，但所有 prefetch submit/complete/publish 计数自然都是 0。

最终修复不是伪造计数或降低验收标准，而是重新启用真实 predictive runtime，并验证三个来源都有提交。

### 4.2 开启后出现的 CUDA 索引越界

预取开启后的第一次试跑在首个 draft CUDA Graph replay 中出现：

```text
ScatterGatherKernel: index out of bounds
```

用 `CUDA_LAUNCH_BLOCKING=1` 将异步错误定位到：

```text
ModelRunner.run_draft
  -> _replay_draft_segment_graph
     -> graph.replay()
```

调用链分析如下：

```text
begin_draft_iteration
  -> maybe_submit_phase1
     -> reserve_active_slot_for_prefetch
        -> 立即把 victim 的 slot_to_expert / expert_to_slot 置为 -1
     -> 异步 H2D 覆写该 GPU 槽

draft graph replay
  -> build top-c=0 substitution LUT
     -> round-robin 恰好选中临时 -1 槽
     -> 旧逻辑“保留原 expert id”
     -> 原 expert 仍不在 cache，expert_to_slot 得到 -1
     -> grouped layout scatter_add(index=-1) 越界
```

phase-1 立即 unmap 本身是必要的：它防止正在异步覆写的 GPU buffer 被 draft graph 当作旧专家读取。真正错误在 fallback：临时空槽不能回退到一个同样未缓存的 identity expert。

### 4.3 隔离实验

只把 `predictive_phase1_budget` 临时设为 0，同时保留 draft/verify 分段动态预取：

- CUDA Graph 不再崩溃；
- `prefetch_submit_count=143`；
- complete=143、late=0；
- 输出正常。

这个实验排除了 runtime metadata scatter 和模型路由 ID 越界，确认问题只在 phase-1 临时槽洞与 top-c=0 substitution 的组合。

### 4.4 最终修复

`_build_topc0_substitution_lut()` 现在执行固定形状、CUDA Graph 安全的处理：

1. 找出 `slot_to_expert_lut >= 0` 的已填充槽；
2. round-robin 若命中临时 `-1`，改用第一个仍有效的缓存专家；
3. 只有整个 cache 都为空时才保留旧 identity 防御行为。

新增单元测试先创建 `[0, -1, 2]` 的临时槽状态，再让多个 uncached expert 的 round-robin 命中空槽，验证最终 effective slot 全部非负，且 grouped layout route 数完整。

修复后恢复默认 `predictive_phase1_budget=4`，正式单卡验收得到 467 次提交，三条来源均非零。

## 5. 实现代码走读

### 5.1 配置和模型注册

| 文件 | 作用 |
|---|---|
| `nanovllm/config/hf_config.py` | 把 DeepSeek 字段归一化为 engine 契约 |
| `nanovllm/config/validation.py` | 配置加载时统一调用归一化；允许 DeepSeek 动态预取 |
| `nanovllm/models/__init__.py` | 导出 DeepSeek 模型类 |
| `nanovllm/engine/model_runner.py` | 将 `model_type=deepseek_v2` 注册到执行器 |

模型路径进入 `Config` 后，先加载 HF config，再补齐专家数、KV 宽度和 MoE 层数。ModelRunner 据 `model_type` 实例化 `DeepseekV2ForCausalLM`，随后走框架原有的权重加载、CPU expert pool、GPU slot cache 和 graph capture 流程。

### 5.2 注意力路径

`DeepseekV2Attention` 的数据流是：

```text
hidden
  -> q_a/norm/q_b（Lite checkpoint 有 q_lora_rank）
  -> q_nope + q_rope
  -> kv_a_with_mqa
     -> compressed_kv + k_rope
     -> kv_b -> k_nope + value
  -> YaRN(q_rope, k_rope)
  -> concat(q_nope, q_rope), concat(k_nope, k_rope)
  -> value pad 128 -> 192
  -> paged flash attention
  -> output slice 192 -> 128
  -> o_proj
```

`nanovllm/layers/attention.py` 负责把 3072 宽的扁平 K/V 安全写入 paged KV cache。

### 5.3 MoE 路径

`DeepseekV2DecoderLayer` 根据 `first_k_dense_replace` 和 `moe_layer_freq` 选择 dense 或 MoE MLP。MoE block 复用现有 placement 和 grouped GEMM：

```text
router FP32
  -> selected expert ids / weights
  -> phase-specific MoEExecutionPlan
  -> cached routes: GPU grouped GEMM
  -> misses: kt_direct CPUInfer
  -> deterministic merge
  -> routed scaling
  -> add shared experts
```

verify graph 的 suffix 路径单独恢复 routed scaling 和 shared expert，避免只复用 Qwen routed 输出时遗漏 DeepSeek 语义。

### 5.4 动态专家预取路径

运行时链路如下：

```text
router metadata
  -> ModelRuntimeMetaRecorder 异步下放 CPU
  -> long-term / draft / verify segment candidate index
  -> PredictivePrefetchRuntime 排序与预算控制
  -> phase-1、draft_segment_indexed、verify_segment 提交
  -> CPU pinned expert weights 异步 H2D
  -> boundary drain / publish
  -> 新 expert 对后续 segment 可见
```

phase-1 使用 non-deferred reservation：先从 LUT 移除 victim，再异步覆写 buffer；draft/verify segment 路径按各自边界和候选索引提交。`placement.py` 的临时空槽修复保证 graph 在传输期间只选择仍有效的专家。

### 5.5 benchmark 和 suite

`deepseek_v2_lite_fixed_k4` 预设提供：

- uniform 42/64 slots；
- fixed K=4；
- predictive prefetch 开启，verify budget=4；
- `round_robin` draft reroute；
- `standard_sampling`；
- 16-thread `avx2_bf16`；
- verify graph bucket=5；
- predictor 关闭。

suite 层强制 DeepSeek 只能配置一个 `CUDA_VISIBLE_DEVICES` 项，并关闭逐操作 CUDA synchronize，避免 profiling 人为抬高 TPOT。

## 6. 过程中遇到的问题、定位和解决方法

| 问题 | 现象 | 定位方法 | 根因 | 解决方法 |
|---|---|---|---|---|
| HF 字段不一致 | 专家数/KV 配置缺失 | 对照 config 和 engine 字段读取 | DeepSeek 命名不同 | 增加 config normalization |
| MLA KV 宽度错误 | attention/cache shape 不匹配 | 打印 Q/K/V 和 block bytes | `head_dim` 不是完整 KV 宽度 | 使用 128+64=192 |
| Triton 3072 写入 | KV-store 编译/运行异常 | 计算扁平 D 并检查 kernel | D 非 2 的幂 | power-of-two block + mask |
| RoPE 输出不一致 | greedy 很早偏离 | 和官方 forward/token 比较 | DeepSeek 使用交错到 split-half 布局和 YaRN | 实现专用 rotary |
| BOS 缺失 | 第一个生成 token 就不同 | 比较 tokenizer IDs | generic backend 未应用 add_bos | 文本入口补 BOS |
| 第一层误当 MoE | 权重名/层数错位 | 检查 checkpoint keys | layer 0 是 dense | 按 first_k_dense_replace 建层 |
| shared expert 遗漏 | 数值输出偏离 | 对照官方 MoE forward | 只计算 routed expert | routed scaling 后相加 shared expert |
| artifact 层号错位 | predictor/cost shape 27 vs 26 | 检查 cache key 和 feature row | 物理层与 MoE 序号不同 | 1..26 映射到 0..25 |
| 离线 profile hook 不兼容 | 把 ID 当 logits | 检查 gate 返回 dtype/shape | DeepSeek gate 返回 top-k tuple | 复用实际 top-k，重建 logits |
| 单卡显存不足 | 全 GPU official loader OOM | `nvidia-smi` 和权重大小 | 16B BF16 加运行时状态超过 24 GiB | 框架 CPU expert offload；官方参考只用于双卡诊断 |
| 预取提交为 0 | profile 全部为 0 | 检查 resolved config | preset 误关闭 prefetch | 开启 predictive runtime 和 budget |
| phase-1 graph 越界 | scatter/gather index -1 | CUDA_LAUNCH_BLOCKING + phase1=0 消融 | substitution 命中临时空槽 | 空槽回退到有效缓存专家 |
| profiling TPOT 偏高 | 同配置超过 30 ms | 对照有/无同步运行 | CUDA_LAUNCH_BLOCKING 或逐操作 sync | 正式验收关闭 CUDA sync |

## 7. 验收实验和结果

### 7.1 环境

| 项目 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090, 24564 MiB |
| 框架验收 GPU 数 | 1 |
| Driver | 580.159.03 |
| PyTorch | 2.9.1+cu128 |
| CUDA runtime | 12.8 |
| Transformers | 5.10.2（框架）；4.51.3（官方 remote-code 参考环境） |
| Triton | 3.5.1 |
| 模型 | `/data1/models/DeepSeek-V2-Lite` |

机器上有多张卡不等于多卡验收。命令只暴露 device 0，框架看到的 world size/tensor parallel size 均为 1。

### 7.2 官方 HF 诊断

目的：确认 checkpoint、tokenizer 和官方模型实现没有问题，并给 native 实现提供 greedy 对照。

参考命令如下。它会显式补齐 checkpoint 要求的 BOS；两张卡只用于容纳官方 BF16 全模型：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
/home/linke/miniconda3/envs/baseline_hybrimoe/bin/python - <<'PY'
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = "/data1/models/DeepSeek-V2-Lite"
prompt = (
    "Sparse mixture-of-experts inference keeps only part of each layer's expert weights "
    "in GPU memory. Explain how speculative decoding can overlap expert prefetch with "
    "draft and verify segment computation while preserving exact verification semantics. "
    "Discuss routing-score metadata, bounded transfer budgets, cache eviction protection, "
    "and why late best-effort transfers should be discarded instead of blocking compute.\n"
)

tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    device_map="auto",
).eval()
input_ids = tokenizer.encode(prompt)
if not input_ids or input_ids[0] != tokenizer.bos_token_id:
    input_ids.insert(0, tokenizer.bos_token_id)
input_ids = torch.tensor([input_ids], device=next(model.parameters()).device)
attention_mask = torch.ones_like(input_ids)
with torch.inference_mode():
    output = model.generate(
        input_ids,
        attention_mask=attention_mask,
        do_sample=False,
        max_new_tokens=16,
        # The checkpoint's old remote code is incompatible with the newer
        # DynamicCache API. Disabling cache is sufficient for this short
        # correctness reference and does not affect generated tokens.
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )
print(output[0, input_ids.shape[1]:].tolist())
print(tokenizer.decode(output[0, input_ids.shape[1]:]))
PY
```

当前框架环境的 Transformers 5.10.2 已移除旧 remote code 导入的 `is_torch_fx_available`，因此官方参考使用隔离的 Transformers 4.51.3 环境，并对该 checkpoint 已过时的 DynamicCache 接口设置 `use_cache=false`。框架原生实现不导入这份 remote code，不受此兼容问题影响。

结果：官方实现回答正常；补齐 BOS 后，框架 `heter` graph 和 `spec` eager 的前 16 token 与官方一致。因为官方 BF16 模型本身无法装入单张 24 GiB 卡，这个诊断使用两卡自动切分，不能代替下节单卡验收。

### 7.3 eager 和 graph 阶段验收

| 实验 | 输出 | 关键结果 |
|---|---|---|
| spec eager greedy | 8 token | 官方前缀一致，graph hit=0（预期） |
| heter graph greedy | 8 token | 官方前缀一致，graph hit=1.0 |
| spec graph fixed K=4，无预取旧基线 | 64 token | 输出正常，TPOT 25.337 ms，graph hit=1.0 |
| prefetch phase1=0 隔离 | 16 token | submit=143，完成=143，late=0；同步调试 TPOT 不作性能判据 |
| spec graph fixed K=4，完整预取 | 64 token | TPOT 22.119 ms，submit=467，late=0 |
| 统一主线 spec eager greedy | 8 token | 官方 8-token 前缀逐项一致，graph hit=0（预期） |
| 统一主线 spec graph fixed K=4，完整预取 | 64 token | TPOT 23.576991 ms，graph hit=1.0，submit/complete/late=507/507/0 |

### 7.4 正式单卡复现命令

```bash
cd /home/linke/nano-vllm-moe-deepseek

CUDA_VISIBLE_DEVICES=0 \
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/DeepSeek-V2-Lite \
  --output-dir results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830 \
  --optimized-config deepseek_v2_lite_fixed_k4 \
  --request-mode per_layer_slots \
  --num-samples 1 \
  --output-lens 64 \
  --max-num-batched-tokens 512 \
  --max-model-len 512 \
  --collect-profile true \
  --engine-profile true \
  --save-profile-json true \
  --save-token-ids true \
  --save-text true \
  --skip-existing false \
  --fail-fast true
```

主要产物：

- `results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830/summary.json`
- `results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830/summary.md`
- `results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830/*_profiles/sample0000.json`

raw profile 的来源拆分为：

```json
{
  "predictive_phase1": 56,
  "draft_segment_indexed": 231,
  "verify_segment": 180
}
```

三者合计 467，完成和发布的来源计数完全相同，late 字典为空。

### 7.5 完整数据集 suite

```bash
cd /home/linke/nano-vllm-moe-deepseek

/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_eval_workload_tpot_suite.py \
  --suite-config deepseek_v2_lite_fixed_k4 \
  --cuda-visible-devices 0
```

suite 会运行 MMLU-Pro、MT-Bench 和 HumanEval。DeepSeek 配置若传入 `0,1` 之类的多 GPU 列表会直接报错，以防误把多卡结果当成验收结果。

## 8. 适配功能完整表

状态含义：`单卡实测` 表示有真实模型运行证据；`单测` 表示接口/数值形状由自动测试覆盖；`继承` 表示沿用原框架能力且本次未把它列为独立性能门槛；`排除` 是需求明确不做。

| 分类 | 功能 | 状态 | 证据/备注 |
|---|---|---|---|
| 模型 | checkpoint 加载 | 单卡实测 | DeepSeek native module 正常加载 |
| 模型 | MLA | 单卡实测 | eager/graph 输出正常 |
| 模型 | YaRN RoPE | 单测+实测 | greedy 官方前缀一致 |
| 模型 | dense 首层 | 单测+实测 | 27 physical / 26 MoE |
| 模型 | routed experts | 单卡实测 | 64 experts, top-6 |
| 模型 | shared experts | 单测+实测 | routed scaling 后相加 |
| 模型 | FP32 router | 单卡实测 | DeepSeek 专用 router linear |
| 权重 | gate/up packing | 单测+实测 | MLA 投影保持独立 |
| Tokenizer | BOS 语义 | 单测+实测 | 官方 greedy 前缀一致 |
| KV | paged KV cache | 单卡实测 | 31 blocks，容量 7936 token |
| KV | 3072 宽 Triton store | 单卡实测 | graph 正常回放 |
| 执行 | standard GPU 路径 | 实现+诊断 | 官方对照阶段使用 |
| 执行 | heterogeneous eager | 单卡实测 | CPU expert offload |
| 执行 | heterogeneous CUDA Graph | 单卡实测 | graph hit=1.0 |
| 执行 | speculative eager | 单卡实测 | fixed K |
| 执行 | speculative CUDA Graph | 单卡实测 | draft/verify graph hit=1.0 |
| CPU | kt_direct AVX2 BF16 | 单卡实测 | 16 threads |
| Cache | uniform GPU slots | 单卡实测 | 42/64 per MoE layer |
| Cache | profile-weighted 基础设施 | 单测 | profiler 已支持 DeepSeek gate；正式 preset 不依赖模型专用 artifact |
| Draft | round-robin reroute | 单卡实测 | top-c=0 GPU fallback |
| Draft | 固定草稿 K=4 | 单卡实测 | 正式验收配置 |
| Draft | greedy acceptance | 单卡实测 | 官方诊断 |
| Draft | standard sampling acceptance | 单卡实测 | 正式质量/性能验收 |
| Draft | predictor 动态草稿长度 | 排除 | 尚无 DeepSeek acceptance predictor |
| Prefetch | runtime metadata 采集 | 单卡实测 | draft offload count 非零 |
| Prefetch | phase-1 cold start | 单卡实测 | submit=56 |
| Prefetch | draft segment 动态预取 | 单卡实测 | submit=231 |
| Prefetch | verify segment 动态预取 | 单卡实测 | submit=180 |
| Prefetch | 完成/发布/late | 单卡实测 | 467/467/0 |
| Profile | DeepSeek gate 离线统计 | 单测 | tuple top-k + logits 重建 |
| Predictor 接口 | 连续 MoE 行号 | 单测 | physical 1..26 -> logical 0..25 |
| Benchmark | 单请求 TPOT | 单卡实测 | 22.119 ms |
| Benchmark | 三数据集 suite 入口 | 单测 | 强制单 GPU 参数 |
| Serving | continuous batching/prefix cache | 继承 | 未改调度器公共语义 |
| Tensor parallel | 多卡 TP | 非验收项 | 用户要求框架验收必须单卡 |

## 9. 小白也能看懂的运行指南

### 9.1 先理解它在做什么

DeepSeek-V2-Lite 有很多“专家”小网络。把所有专家都放显卡会超出 24 GiB，因此本框架把完整专家权重留在 CPU，只把每层最常用的一部分放到 GPU 槽位里：

- 命中 GPU 槽：显卡快速计算；
- 没命中：CPUInfer 在 CPU 上计算；
- 系统看到最近的路由后，会提前把可能马上需要的专家搬到 GPU，这就是动态专家预取；
- 自推测解码先用近似专家路径草拟 4 个 token，再用完整路径验证，最终输出仍由 verify 保证。

“固定 K=4”只表示每轮最多草拟 4 个 token，不表示预取是静态的。

### 9.2 检查前置条件

```bash
nvidia-smi
test -d /data1/models/DeepSeek-V2-Lite
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -c \
  "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

还需要当前环境能够导入 KTransformers 的 CPUInfer/`kt_kernel` 扩展。若模型加载后在 CPU backend 初始化处报 import error，应先按仓库 `patches/` 和 README 配好该扩展。

### 9.3 跑最小验收

复制第 7.4 节命令。第一次运行会加载 CPU expert、分配 KV cache 并捕获 CUDA Graph，约几十秒没有 token 输出是正常的。

看到类似下面一行即表示请求成功：

```text
valid=True tpot=22.xxxms decode_tok/s=45.xxx
```

### 9.4 检查预取真的开了

```bash
rg -n "profile_model_prefetch_(submit|completed|late)_count|generated_text" \
  results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830/summary.json

rg -n "model_prefetch_submit_count_by_source" \
  results/deepseek_v2_lite_fixed_k4_prefetch_acceptance_20260830/*_profiles/sample0000.json
```

至少应满足：

- `prefetch_submit_count > 0`；
- `completed_count > 0`；
- `generated_text` 是正常语言；
- `tpot_ms < 30`；
- `graph_hit_rate` 接近 1。

不要只看 `spec_enable_prefetch=true`；开关为真但 budget、候选或提交链路有问题时，实际 submit 仍可能为 0。

### 9.5 常见问题

#### submit 仍为 0

先看 `summary.json` metadata：

- `spec_enable_prefetch` 必须为 true；
- `prefetch_runtime_kind` 应为 predictive；
- `prefetch_runtime_mode` 应为 draft_segment_indexed；
- `verify_prefetch_max_per_boundary` 应大于 0；
- `draft_stop_policy=none` 只关闭动态草稿，不会关闭预取。

#### TPOT 超过 30 ms

确认没有设置：

```text
CUDA_LAUNCH_BLOCKING=1
engine_profile_cuda_sync=true
```

它们适合定位异步 CUDA 错误，不适合性能验收。还应确认只跑一个请求、GPU 没有其他任务、CPUInfer 使用 16 线程。

#### 显存不足

不要提高 cache ratio。可先减小 `max_model_len` 或 `warmup_model_tokens` 做 smoke；正式配置需要为 CUDA Graph 和 KV cache 留空间。降低 cache ratio 会减少 GPU 专家数、增加 CPU 路由，通常会牺牲 TPOT。

#### 输出和官方逐 token 不同

正式配置使用 temperature=0.8 的标准采样，逐 token 不同是正常的。先确认输出可读、没有异常重复、长度正确。如果需要模型实现对照，改用 greedy、相同 BOS 和相同 prompt。

#### 想开启动态草稿长度

当前不要把 Qwen predictor 路径直接传给 DeepSeek。正确流程是收集 DeepSeek 的 26 行 MoE 特征，训练 acceptance predictor，再拟合/验证 verify cost artifact，最后跑单卡质量和 TPOT 回归。

## 10. 自动测试

来源分支定向回归为 `59 passed`。统一主线合并配置接口后运行以下更宽集合，
实际结果为 `93 passed in 4.63s`：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_deepseek_v2_support.py \
  tests/test_offline_profile_deepseek.py \
  tests/test_placement_spec.py \
  tests/test_grouped_gemm_fixed_config.py \
  tests/test_eval_tpot_config.py \
  tests/test_run_eval_workload_tpot_suite.py \
  tests/test_file_config.py \
  tests/test_predictive_prefetch.py
```

它覆盖 DeepSeek 模型适配、动态预取核心、placement 回归、配置预设、统一配置 schema 和单卡 suite 约束。

核心覆盖包括：

- DeepSeek config normalization；
- MLA packing 和 YaRN shape；
- BOS 插入且不重复；
- dense/MoE 逻辑层映射；
- acceptance/cost 的连续 MoE 行；
- DeepSeek gate 离线 profile；
- DeepSeek grouped-GEMM 固定配置；
- predictive phase-1；
- 临时空槽 substitution 回归；
- DeepSeek benchmark preset；
- suite 单 GPU 约束和命令生成。

推荐回归命令：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_deepseek_v2_support.py \
  tests/test_offline_profile_deepseek.py \
  tests/test_grouped_gemm_fixed_config.py \
  tests/test_placement_spec.py \
  tests/test_predictive_prefetch.py \
  tests/test_eval_tpot_config.py::test_deepseek_fixed_k4_preset_enables_prefetch_without_predictor \
  tests/test_run_eval_workload_tpot_suite.py::test_deepseek_fixed_k4_command_is_single_gpu_with_prefetch \
  tests/test_run_eval_workload_tpot_suite.py::test_deepseek_suite_rejects_multiple_visible_gpus
```

另外执行了更宽的历史 prefetch 测试集合，结果为 105 passed、5 failed、3 errors。未通过项不是本次改动造成的：3 项引用已经迁走的 `examples/`/`benchmarks/scripts/` 文件，3 项 integration setup 仍用已失效的无参数 `Config()`，1 项沿用旧 `kt_capture_bs` 预期，1 项 verify mock 仍期待当前关闭的 metadata enqueue。这里如实记录，但不把这些既有测试债务算作 DeepSeek 单卡验收通过项。

## 11. 后续工作

唯一需求内未完成项是 DeepSeek 专用动态草稿长度。后续应依次完成：

1. 用 26 个逻辑 MoE 行采集 DeepSeek acceptance 特征和真值。
2. 训练并校准 DeepSeek acceptance predictor。
3. 采集固定 K sweep，拟合 verify-cost artifact。
4. 先 shadow 验证误差，再开启 active stop。
5. 在单卡、动态预取开启的条件下重新执行质量与 TPOT 验收。

在这些步骤完成前，固定 K=4 是有意的安全边界，不应被描述成动态草稿已经适配。
