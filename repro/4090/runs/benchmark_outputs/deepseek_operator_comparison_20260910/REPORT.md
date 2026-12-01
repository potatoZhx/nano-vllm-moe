# DeepSeek-V2-Lite：unified 与 HybriMoE 的 CPU/GPU 性能对比

日期：2026-09-10。结论：**CPU expert 后端存在实测性能差异；unified 的 GPU expert 矩阵计算明显快于两种 CPU 实现。Draft 的整模型耗时不能当作 expert GPU 算子耗时，verify 则有明显的 CPU 等待尾部。**

未修改推理仓库代码或默认配置。所有新增脚本、原始结果及诊断 profile 均在本目录。

## 1. 比较对象和限制

- 历史 unified 最快结果：E143 repeat_00/fixed_k8，TPOT 17.828552 ms；73-token `per_layer_slots` prompt，输出64 tokens，temperature=0.8，standard_sampling；cache=42/64=0.65625，8轮、64次draft、每轮9个verify输入token。
- 用户提供的 HybriMoE 快照：MT-Bench/HumanEval/MMLU-Pro 均值24.45–24.48 ms；batch=1、greedy、raw prompt、自然停止、最多512 tokens、上下文预算4096。只统计 graph replay 阶段的 token 间隔。
- HybriMoE 的“全部 expert 在CPU”准确含义是全部 **routed experts** 在CPU；shared experts、attention、dense projections、lm_head 等仍在GPU。其CPU权重为F16，GPU为BF16。两个16-bit格式的存储字节数相同，差异不是4-bit量化带来的。
- unified CPU 使用 `KtDirectCpuMoeBackend` / `AVX2_BF16_MOE`，HybriMoE 使用 legacy llamafile `MOE`。不能因为都叫 CPUInfer 就认为算子相同。当前 kt_kernel 自动加载的二进制 variant 是 `avx512_bf16`，所以仅凭类名 `avx2_bf16` 也不能断言整个扩展只执行AVX2指令。
- 历史两次端到端结果的负载、采样、上下文、NUMA布局、计时边界不同，不能作为严格的算子A/B。

来源：

- [用户提供的快照](../deepseek_full_parallel_20260909T105959Z/summaries/20260910T080601Z/REPORT.md)
- 历史profile：`/home/linke/nano-vllm-moe-unified/results/model_free_dynamic_k_optimization_20260908/e143_deepseek_per_layer_capacity065625_k9_candidate/deepseek/slots_042_ratio_0p656250/repeat_00/fixed_k8/`

## 2. 新增单层算子微基准

同一服务器 AMD EPYC 9554 + RTX 4090。形状：64 experts、hidden=2048、intermediate=1408、top-k=6。CPU均16计算线程，权重内存绑定NUMA0；unified保留CPUInfer内部NUMA工作线程绑定，HybriMoE进程绑定CPU0–31。随机BF16权重，HybriMoE将其转为F16，均以BF16输入/输出。40次CPU预热+120次测量；GPU预热后120次CUDA-event graph replay。有限值检查通过；未执行模型级数值等价或质量验收。

单位：ms/单层调用，以下为算术均值。

| 工作量 | unified CPU BF16 | HybriMoE CPU F16 | unified GPU projections |
|---|---:|---:|---:|
| 1 token × 6 routes | 1.2457 | 0.6831 | 0.1305 |
| 9 tokens × 6 routes | 8.0417 | 6.0551 | 0.7758 |

**CPU之间：unified单token慢82.4%，9-token慢32.8%。** 这证明当前后端组合存在性能差异，但未分离权重格式、矩阵布局、线程任务划分和内核实现各自的贡献。

测量边界：CPU包含expert三次投影、activation、加权归并及一次submit/sync，不包含GPU传输、router、attention。GPU仅包含grouped gate_up + SiLU/multiply + down，不包含router、gather/scatter、权重乘和CPU/GPU传输。GPU预先按expert排好routes，在42个slot上分布；CPU每token随机选择64个expert中的6个。这不是完全同route的CPU/GPU替换试验，只用于识别矩阵计算的量级，不能把比值作为整模型加速比。

单token GPU测试读取6个不同expert，三组权重约103.8 MB，除以0.1305 ms约为0.80 TB/s的名义权重读取率。GPU投影不是“在CPU上更快”。将单层单token数值粗略乘26层：unified CPU约32.39 ms、HybriMoE CPU约17.76 ms、GPU projections约3.39 ms；这是形状估算，不是实测全模型拆账。

HybriMoE的q<10路径逐token调用`forward_one`，所以9-token成本近似线性增加。该9-token数据仅为补充算子测试，不是HybriMoE当前AR benchmark的实际执行方式。

原始文件：[CPU unified](unified_cpu_numa0.json)、[CPU HybriMoE](hybrimoe_cpu.json)、[GPU](gpu.json)、[脚本](bench_ops.py)、[环境说明](environment.json)。`unified_cpu.json`是不显式绑定内存的初步结果，主表使用`unified_cpu_numa0.json`。

## 3. 历史最快实验的耗时应如何解释

历史8轮总decode=1123.199 ms，63个输出token间隔。每轮draft阶段92.384 ms，verify调用到验收完成47.900 ms。

单次draft调用11.458 ms，是整模型调用，不是单层GPU MoE。其部分主机计时项如下：

| 字段/阶段 | 每次draft ms | 注意事项 |
|---|---:|---|
| `model_sample_decode_ms / 64` | 7.531 | sampler后`.tolist()`会等待此前GPU工作，不能解释成纯采样算子耗时 |
| `model_run_model_decode_ms / 64` | 1.888 | 未强制CUDA同步，主要是此阶段主机侧耗时 |
| `model_run_draft_prefetch_before_ms / 64` | 1.210 | 预取、buffer复用等待等 |
| `model_prepare_decode_ms / 64` | 0.377 | 输入准备 |
| `model_run_draft_mode_set_ms / 64` | 0.259 | 执行模式切换 |

这些字段可能有嵌套或异步重叠，不能任意加总。尤其后台metadata worker的累计时间不能直接加到主线程TPOT上。

历史verify的5.715 ms是`run_verify`返回前主机计时，后续acceptance阶段42.178 ms还可能等待GPU和CPU任务，正确的可用结果边界为47.900 ms。**5.715 ms不是完成9-token verify的实际设备时间，也不是单token CPU expert时间。**

历史verify CPU routes=1529/11232=13.61%，平均每MoE层每轮7.351条CPU route、4.312个实际CPU expert；虽只有13.61%的route落CPU，但这些工作贯穿26层，每层仍有提交、同步及传输成本。route比例不能直接乘全CPU TPOT预测异构耗时。

## 4. 新增整模型CUDA-event诊断

使用当前checkout `8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27`、同一历史prompt和K8 preset，分别测draft/verify事件。相关expert/DeepSeek实现的最近提交早于历史E143，但当前执行框架有后续变更。

事件计时插入同步并改变预取重叠；standard_sampling输出、接受数和实际轮数也改变。因此以下是**诊断运行中所有层合计/调用次数**，不能作为历史最快请求的精确拆分。GPU0开始时空闲；后续观察到另一个GPU2/NUMA1上的HybriMoE-paper任务，未干预。绝对端到端性能未做严格隔离对照。

### Draft诊断：81次draft、12轮

| GPU事件范围 | 全层合计 ms/单次draft |
|---|---:|
| routed expert gate_up | 2.178 |
| routed expert activation + down | 1.179 |
| **上述两项合计** | **3.357** |
| attention（含其投影） | 2.413 |
| route/cache plan | 1.056 |
| router projection + softmax/top-k | 0.642 |
| runtime metadata record | 0.383 |
| gather + weight multiply + accumulate | 0.579 |

`layer.moe`总计7.957 ms，包含routed专家、路由/元数据、shared experts等；`layer.total`为11.770 ms，不能再与其子项加总。诊断draft调用均值17.008 ms、TPOT34.468 ms，这些受插桩及不同接受率影响，不作性能回退判据。

GPU expert投影3.357 ms与独立单层微基准×26≈3.39 ms量级一致。剩余draft时间来自attention/shared/dense算子、调度/路由/元数据、主机准备和同步等，不是单一expert GEMM造成。

### Verify诊断：67次draft、9轮verify

| GPU事件范围 | 全层合计 ms/次verify |
|---|---:|
| routed GPU gate_up | 8.505 |
| routed GPU activation + down | 4.342 |
| **GPU expert两项合计** | **12.847** |
| `kt.cpuinfer_sync` | **31.329** |
| `kt.output_cpu_to_gpu_copy` | 6.367 |
| attention | 2.828 |
| route/cache plan | 1.656 |

`cpu_sync_copy`父范围37.818 ms，覆盖上述同步及复制等子范围；不要重复加总。它们是CUDA graph依赖路径上的事件间隔，**不是独立CPU内核时长，也不能把6.367 ms当作小tensor本身的PCIe纯传输时长**。同步范围呈现GPU专家工作之后仍然可见的CPU尾部。

该诊断CPU routes=2481/11856=20.93%，高于历史13.61%；`layer.total`=63.222 ms/verify，`run_verify`≈68.804 ms，TPOT23.169 ms。负载差异及插桩使其不能与历史47.900 ms直接相减归因，但CPU同步尾部是明确的优化线索。

第一轮draft诊断中benchmark会清除verify事件环境变量，故其verify记录为空；第二轮通过`--preserve-optimized-env true`保留verify事件开关，已获得完整verify事件。没有修改benchmark代码。

原始资料：[汇总](op_summary.json)、[draft诊断](full_model_op_profile/summary.json)、[verify诊断](full_model_verify_profile/summary.json)、[draft命令](profile_command.json)、[verify命令](verify_profile_command.json)。

## 5. 实现差异与优化顺序

1. **优先对齐/优化CPU expert后端。** 同形状CPU基准已证实差异；verify又暴露较大的CPU同步尾部。候选是把HybriMoE/llamafile的F16算子与现有BF16后端做同路由、同NUMA、同输入的层级A/B，并检查BF16/F16数值与模型质量。不能直接宣称换后端能减少整模型45%的时间。
2. **检查shared expert与CPU专家的重叠。** HybriMoE graph路径在CPU submit后计算GPU shared experts，再sync；unified DeepSeek mixin在routed路径返回（已完成CPU sync/merge）后才计算shared experts。后者失去这段shared计算与CPU尾部重叠的机会，值得单独验证。
3. **优化draft的route/cache plan、metadata和主机同步。** 分段graph每次draft产生3段metadata工作；原始profile预取准备约1.21 ms/次，诊断plan约1.06 ms/次。保留必要的预取能力，同时减少规划、发布、buffer复用等待，可能比盲目重写GEMM更有价值。
4. **GPU attention实现也不同，尚不能定量归因。** unified当前DeepSeek展开KV，用通用FlashAttention；HybriMoE使用吸收投影的MLA和Triton decode attention。unified按16 heads×192维存K及补齐后的V，HybriMoE保留512+64维压缩KV，缓存体积和计算路径不同。长上下文尤其值得同长度测试；现有数据不能断言MLA在此73-token短prompt下必然更快。
5. **GPU expert仍可调优，但不是CPU胜过GPU。** 当前独立GPU投影已经显著快于CPU，draft全层GPU投影约3.36 ms。后续应围绕小token数的grouped GEMM、route gather/scatter和融合减少开销，而不是把11.46 ms整模型draft误认为GPU MoE kernel耗时。

关键源码：

- `/home/linke/nano-vllm-moe-unified/nanovllm/layers/fuse_moe/kt_direct_backend.py`：CPU后端、graph submit/sync。
- `/home/linke/HybriMoE/ktransformers/operators/experts.py`：F16 CPU MOE配置、shared experts重叠。
- `/home/linke/nano-vllm-moe-unified/nanovllm/models/qwen3_moe.py`：GPU grouped GEMM、route plan、异构verify。
- `/home/linke/nano-vllm-moe-unified/nanovllm/models/deepseek_v2.py`：展开KV attention、shared experts执行顺序。
- `/home/linke/HybriMoE/ktransformers/operators/attention.py`：MLA Triton decode。
- `/home/linke/nano-vllm-moe-unified/nanovllm/engine/model_runner.py`：采样后`.tolist()`同步。
