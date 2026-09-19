# DeepSeek-V2-Lite TPOT 优化（2026-09-19）

## 比较协议

本次对齐 `results/qwen_ablation_mt40_20260918/summary.csv` 中
Qwen A5 的 21.714413 ms 协议：MT-Bench 文件顺序前 40 条、原有第一轮
prompt formatter、batch=1、greedy、固定输出 512 tokens、ignore EOS、
每请求 seed=42+i。TPOT 为 `1000 * decode_seconds / (output_tokens - 1)`，
不包含初始化、graph capture、成本校准、单独 32-token warmup 和 prefill。

两个模型均在同一张物理 GPU 1（RTX 4090）上串行测量，CPU affinity 为
0–63，NUMA 0，CPUInfer **16 线程**。保留 BF16 权重及 CPU 后端，不增加
GPU 数、CPU 线程或专家缓存容量。context limit 为 4096，KV 均固定为
25×256 tokens；初始化可用容量不足时直接失败，不偷偷增加显存预算。
DeepSeek 保持 26×42=1092 个 active slots，Qwen 保持自己的 auto 容量。

历史 DeepSeek 三数据集 19.224 ms 使用 temperature=0.8，和上述 greedy
协议不同，不用于本次严格加速比。另在 GPU 1 重新测量 Qwen 40 条，避免
把历史 GPU 2 的结果当作同次硬件对照。

## 正式结果

| 同卡、相同 40×512 协议 | 成功请求 | 平均 TPOT | P50 | P90 |
|---|---:|---:|---:|---:|
| Qwen3-30B-A3B，当前 auto | 40/40 | 21.501 ms | 21.405 ms | 23.555 ms |
| DeepSeek-V2-Lite，三项 kernel 开启 | 40/40 | **14.092 ms** | **13.944 ms** | **16.059 ms** |

DeepSeek 比同次 Qwen 少 **7.409 ms/token（34.46%）**，decode token rate
为 Qwen 的 **1.526 倍**。两个模型各生成 20,480 个 tokens，resident 权重
抽检全部一致，pending transfer/feedback 均为 0，正式运行期间源码哈希一致。

这 34.46% 包含模型架构与其原有配置的差异，不能全部算作本次代码优化。
共同前 16 条的首次 DeepSeek A/B 为 **15.3676 → 14.7235 ms（-4.19%）**。
其逐请求配对 bootstrap 95% 区间为 -1.185 至 -0.139 ms。

四个独立进程的共同前 16 条按 A/B/B/A 排列：

| 顺序 | 实现 | 前 16 条 TPOT |
|---|---|---:|
| A0 | 三项 kernel 关闭 | 15.3676 ms |
| B0 | 三项 kernel 开启，取 40 条运行的前 16 条 | 14.7235 ms |
| B1 | 三项 kernel 开启，独立复测 | 14.4893 ms |
| A1 | 三项 kernel 关闭，独立复测 | 15.2312 ms |

两轮基线均值 **15.2994 ms**，两轮优化均值 **14.6064 ms**，减少
**0.6930 ms（4.53%）**。先对每条请求的两轮结果取均值，再做配对
bootstrap，95% 区间为 -0.994 至 -0.379 ms。区间只描述请求间差异，
不作为进程波动的置信区间。两轮优化都优于两轮基线。

原始对照：`aligned_qwen40/`、`aligned_baseline16_a0/`、
`aligned_optimized40_b0/`；汇总为
`experiments/deepseek_tpot_20260919/formal_comparison.json` 和同名 CSV。
全部五个正式运行（Qwen + DeepSeek A/B/B/A）均完成，源码哈希在各自
计时期间保持一致。ABBA 的基线和候选共用单位 scaling 的恒等乘法消除，
4.53% 只归因于三个内核开关的组合。

完成对照后，三个 kernel 均默认开启，`LLM(model, config="auto")` 无需
额外环境变量。均匀 42 slots、round-robin、K=3..6 和 direct-active 参数
保持原值。显式设相应环境变量为 `0` 可分别恢复参考实现。

## 实现

1. `nanovllm/layers/deepseek_mla.py` 融合 DeepSeek interleaved RoPE、Q/K
   拼接、K 广播与 V 补零。每次乘法仍先舍入到原 activation dtype，再相加，
   禁止改用 FMA。支持实际 projection 的 token stride 和非连续 positions。
   `NANOVLLM_DEEPSEEK_FUSED_QKV=0` 恢复原路径。单位 routed scaling 跳过
   无用乘法，非单位 scaling 保持原计算。
2. `nanovllm/expert/route_layout.py` 用一个 Triton kernel 完成 6 条 draft
   路由的稳定排序和每个 slot 的计数。重复专家仍按原 route index 排序。
   开关为 `NANOVLLM_DEEPSEEK_ROUTE_PLAN`，其他形状和 CPU 保留通用路径。
3. `nanovllm/layers/fuse_moe/grouped_gemm.py` 为 DeepSeek 两种 expert
   projection 的最多 6 条路由直接调度 group，避免每个 SM 扫描整个 slot
   列表。重复路由共用权重读取，保持原 Tensor Core dot 顺序；无效尾部不
   越界读取权重。开关为 `NANOVLLM_DEEPSEEK_ROUTE_GEMM`。
4. 修复可选 `DraftReroutePolicy` 的 DeepSeek 语义：`norm_topk_prob=False`
   时保留原 FP32 top-k 概率质量，再转为 BF16。此前始终归一化到 1，会改变
   routed/shared experts 的比例。Qwen 保持原归一化行为，DeepSeek 默认
   round-robin 不经过这个可选路径。

## 算子证据

GPU 3 上的 CUDA Graph 微基准，单位 μs/层。微基准用于定位收益，不能直接
把各项加总当成 TPOT，因为 CPU、GPU、预取和 Dynamic K 会相互影响。

| 操作 | 原路径 | 优化路径 |
|---|---:|---:|
| QKV preparation，1 token | 21.00 | 1.04 |
| QKV preparation，7 tokens | 25.66 | 1.20 |
| QKV preparation，128 tokens | 28.44 | 2.45 |
| 6-route stable layout | 13.155 | 0.935 |
| 完整 expert MLP，6 个不同专家、4 组独立权重 | 118.892 | 116.556 |
| 完整 expert MLP，3 个不同专家各重复 2 次 | 67.640 | 60.178 |

当前 DeepSeek attention 使用展开的 paged KV，总存储量为
331,776 bytes/token，Qwen 为 98,304 bytes/token。DeepSeek 单个专家为
16.5 MiB，Qwen 为 9 MiB；参数总量较小不意味着每一步的存储访问和同步
开销同比减少。本次不改变 KV 表示或数值精度。

## 筛选结果

以下仅为前 8 条、输出 128 tokens 的筛选，不能与 40×512 的正式结果混用。

| 候选 | TPOT ms | draft 接受率 | 平均 K |
|---|---:|---:|---:|
| round-robin，QKV + route GEMM | 15.530 | 88.41% | 3.865 |
| corrected entropy，三项 kernel | 15.755 | 84.26% | 4.474 |
| corrected drop-miss，三项 kernel | 15.212 | 84.02% | 4.257 |
| 前三 MoE 层 64 slots，其余借出相同容量 | 15.973 | 84.05% | 3.514 |
| 前层 50/46 slots、后层 38 slots，总量不变 | 15.924 | 83.32% | 4.419 |

没有足够证据推广新的 reroute 或容量分配，正式候选继续用原 round-robin、
均匀 42 slots、Dynamic K=3..6。drop-miss 的小差值同时包含新增 route layout
kernel 的影响，不能单独归因于 reroute。初始 stochastic 8×512 QKV-only
筛选为 17.619 ms，对照为 17.355 ms，同样不作为正向收益证据。

## 正确性与回归

相关 14 个文件的默认 pytest：**197 passed，20 subtests passed**。
日志：`experiments/deepseek_tpot_20260919/regression_combined_default_isolated.log`。
新增多 policy/dtype 测试单独清理 Dynamo 编译缓存，不修改生产编译限制。
默认推广后以同一 14-file 命令再次通过 **197 tests + 20 subtests**，日志为
`regression_promoted_defaults.log`；`git diff --check` 通过。
另外移除三个 feature 环境变量，仅使用 auto 完成 **2×128-token** 启动
检查，输出及 resident 权重检查全部通过，pending transfer/feedback 均为 0。
该记录在 `promoted_auto_smoke/`，仅用于默认路径验证，不参与 40×512 TPOT
比较。其初始化后配置仍为 16 threads、42 slots、round-robin、K=3..6、
direct-active all。

覆盖 FP16/BF16/FP32 QKV、完整 attention 的 prefill 与 decode graph replay、
动态位置/hidden/KV slot/context length、完整 KV cache、空输入、稳定排序、
重复专家、inactive route、dtype override、非单位 shared scaling 和 reroute
概率质量。新内核对固定输入的原路径比较均逐位一致。

每个模型 benchmark 保存逐请求 output IDs、文本、实际 K、接受数、完整
speculative traces、实际配置、环境、源码哈希及 prefetch 计数。计时结束后
抽检所有 resident experts 的 gate/up/down 权重，并检查 pending transfer
和 feedback 已清空。输出长度/结构通过不等于另做了模型回答质量评测。

## 复现与原始证据

入口：`experiments/deepseek_tpot_20260919/aligned.py`。默认 40×512 协议；
`--samples`、`--output-tokens` 只用于明确标注的筛选或重复子集。

```bash
NANOVLLM_DEEPSEEK_FUSED_QKV=1 \
NANOVLLM_DEEPSEEK_ROUTE_GEMM=1 \
NANOVLLM_DEEPSEEK_ROUTE_PLAN=1 \
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -u \
  experiments/deepseek_tpot_20260919/aligned.py \
  --model deepseek --samples 40 --output-tokens 512 \
  --tag reproduce_deepseek --gpu 1 --cpus 0-63
```

对照恢复上述三个开关为 0。Qwen 使用同一脚本的 `--model qwen`。
运行目录必须不存在，避免覆盖原始结果。所有性能比较均应使用单张空闲 GPU
和独占的同 NUMA CPU 专家资源，并在同一资源上串行执行。

`measured_source.tar.gz` 保存正式测量时的推理源码和配置；默认推广仅把两个
原先需显式设为 1 的 route 开关改为默认 1。`environment.json` 保存硬件及
依赖版本，`regression_command.txt` 保存完整回归命令。报告生成方式：

```bash
python experiments/deepseek_tpot_20260919/report.py \
  --runs aligned_qwen40 aligned_baseline16_a0 aligned_optimized40_b0 \
         aligned_optimized16_b1 aligned_baseline16_a1 \
  --candidate aligned_optimized40_b0 \
  --references aligned_qwen40 aligned_baseline16_a0 aligned_baseline16_a1 \
  --allow-prefix \
  --abba aligned_baseline16_a0 aligned_optimized40_b0 \
         aligned_optimized16_b1 aligned_baseline16_a1 \
  --output formal_comparison
```
