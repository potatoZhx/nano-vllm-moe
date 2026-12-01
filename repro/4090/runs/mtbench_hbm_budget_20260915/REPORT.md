# MT-Bench 显存预算实验

已记录 720/720 个正式请求结果。

四档预算为 12、15、18、21 GiB；KTransformers 原生 CPU-experts 基线仅测一次。
沿用旧 MT-Bench 80 条首轮 User:/Assistant: 文本及顺序；greedy、原生 EOS、输出预算 512、上下文 1024、CPU 16 线程。
主指标是逐请求原生 TPOT 算术平均。CACHED/KT 分母为 N−1，MoE-SpAc 为 N，原生计时边界不同。
CACHED/KT 每档复用引擎，MoE-SpAc 按原生独立进程运行请求；记录各自原生 warmup 和 cache 状态策略。
CACHED 保留最新默认算法配置、direct-active=all、staging=0；上下文固定 1024；通过 GPU memory utilization 将自动 KV 分配限制在 4–8 blocks，逐档记录实际块数。分配器预留在独立启动间会波动，无法仅靠现有参数精确锁定 4 blocks。
MoE-SpAc 独立构建仅改变 Qwen3 缓存容量读取和容量上限；GGUF 仅重排偏移并改变 cache tensors，所有其他 tensor 写入后完整比较相等。
显存为独占 GPU 1 的 NVML device-used，0.5 秒采样，包含加载、warmup 和请求阶段；采样峰值不保证捕捉所有瞬时尖峰。
原生提前停止、EOS 后续写和超预算均保留；BF16 与 MoE-SpAc F16/F32 target、Q8_0 drafter 的精度差异保留。

| 系统 | 预算 GiB | 完成 | 实际缓存 ratio | cache GiB | 显存峰值 GiB | 请求平均 TPOT ms |
|---|---:|---:|---:|---:|---:|---:|
| CACHED | 12 | 80/80 | 13.2812% | 7.172 | 11.854 | 37.087 |
| CACHED | 15 | 80/80 | 18.7500% | 10.125 | 14.821 | 30.196 |
| CACHED | 18 | 80/80 | 24.2188% | 13.078 | 17.762 | 25.878 |
| CACHED | 21 | 80/80 | 29.6875% | 16.031 | 20.752 | 22.815 |
| KTransformers | 原生 | 80/80 | 0.0000% | 0.000 | 3.645 | 49.462 |
| MoE-SpAc | 12 | 80/80 | 5.6966% | 3.076 | 11.768 | 49.473 |
| MoE-SpAc | 15 | 80/80 | 11.1816% | 6.038 | 14.729 | 46.798 |
| MoE-SpAc | 18 | 80/80 | 16.6178% | 8.974 | 17.664 | 44.773 |
| MoE-SpAc | 21 | 80/80 | 22.1191% | 11.944 | 20.635 | 36.251 |

## 最终检查与显存对齐

720 条正式结果均成功，每个请求/配置仅一次；审计无完整性问题。四个正式 CACHED 点实际均为 4 个 KV blocks。
ratio 定义为实际 GPU expert cache 总槽位数 / 6144；CACHED 为逐层容量之和，MoE-SpAc 为全局缓存容量。
同档两系统正式采样峰值差依次为 88、94、100、120 MiB，均低于各自预算；这是近似显存对齐，不表示每一时刻的占用完全相等。
MoE-SpAc 的独立 drafter 权重和 KV 也计入总预算，因此同档允许的 expert cache ratio 更低。
CACHED、KTransformers 原始源码未改变；MoE-SpAc 独立副本审计确认仅两处容量相关文件发生变化，原仓库和原模型保持完整。
逐档配对结果见 paired_summary.csv；容量计算见 calibration/；完整性检查见 audit.json 和 memory_alignment_audit.json。

## 2026-09-17 配置核对更正

本系列统一的 User:/Assistant: 提示词和 greedy 采样并非原 MoE-SpAc 三数据集的原生配置：旧版直接使用问题文本、默认 temperature=0.8、seed=8、context=4096。本系列内部配置一致，但不能将跨系列性能差异全部归因于缓存容量。详见 /home/linke/mtbench_unrestricted_20260917/CONFIG_COMPARISON.md。
