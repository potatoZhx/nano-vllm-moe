# MT-Bench 不设人为显存预算的补充实验

已记录 160/160 条新正式结果。

仅补跑 CACHED 和 MoE-SpAc，每套系统 80 条请求、每个请求一次。KTransformers 按用户要求不补跑，沿用 2026-09-15 原生基线。
保持同一张 GPU 1（RTX 4090，NVML 总显存 24564 MiB），取消 12/15/18/21 GiB 档位及配对显存目标；按物理显存和实测开销计算可容纳的 expert cache，并保留 256 MiB 运行余量。不是多卡实验，也不表示 54 GiB 的全部专家权重能放入单卡。
沿用上一轮全部 80 条首轮 MT-Bench 原始 User:/Assistant: 提示、顺序、greedy、seed=20260719、原生 EOS、512-token 输出预算、1024-token 上下文及 CPU affinity 32–63 / 16 expert threads。
主指标为逐请求原生 TPOT 的算术平均。CACHED 计时为 native step wall decode/(N−1)；MoE-SpAc 为 native decode interval/N，计时与停止语义不完全一致。
CACHED 保留 direct-active=all、staging=0；限制 KV 的无用扩张以将剩余显存用于 expert cache，实际块数记录在结果中。MoE-SpAc 复用上一轮容量可配置的独立构建，不再修改引擎源码，仅改变独立 GGUF 的缓存容量。
ratio = 实际缓存总槽位数 / 6144。显存峰值为 NVML 每 0.5 秒采样，包含加载和 warmup；采样不能保证捕捉所有瞬时尖峰。
保留各自的引擎生命周期、EOS、超预算尾部及目标精度差异；CACHED 为 BF16，MoE-SpAc 为 F16/F32 target + Q8_0 drafter。

| 系统 | 新完成请求 | 平均 TPOT ms/token | 实际 cache ratio | cache 槽位 | 峰值 GiB |
|---|---:|---:|---:|---:|---:|
| CACHED | 80/80 | 20.849 | 35.15625% | 2160 | 23.725 |
| MoE-SpAc | 80/80 | 36.618 | 27.84831% | 1711 | 23.729 |

KTransformers **复用旧基线，未补跑**：49.462 ms/token，峰值 3.645 GiB，GPU expert cache ratio=0。

与原四档对比见 comparison.csv；每次容量计算及验证保存在 calibration/；逐请求日志和输出位于 main/。

## 与原显存预算实验对比

均为逐请求 TPOT 的算术平均，单位 ms/token。旧四档及 KTransformers 来自 2026-09-15；本轮仅新增不限人为预算的两个结果。

| 显存预算 | CACHED | MoE-SpAc |
|---|---:|---:|
| 12 GiB | 37.09 | 49.47 |
| 15 GiB | 30.20 | 46.80 |
| 18 GiB | 25.88 | 44.77 |
| 21 GiB | 22.81 | 36.25 |
| 无人为上限（单卡） | 20.85 | 36.62 |

CACHED 相比 21 GiB 档 TPOT 变化 -8.62%。

MoE-SpAc 相比 21 GiB 档 TPOT 变化 +1.01%。

单次实验没有估计统计波动，不能将 MoE-SpAc 的约 1% 差异判断为确定退化。两系统本轮显存峰值仅差 4 MiB，但内部缓存结构和固定开销不同，实际 expert cache ratio 不同。

## 完整性检查

160/160 条正式结果，检查发现 0 个完整性问题；没有新增 KTransformers 正式运行。CACHED 的 direct-active=all、staging=0 和原生停止行为均保留。MoE-SpAc 有 77 条输出超过 512 tokens，最大 521；CACHED 有 2 条记录到原生 EOS 后继续生成，未修改停止源码。

MoE-SpAc 容量根据两次校准的最大实测固定开销计算，选定 1711 个槽位，避免 1 MiB 测量差异造成容量取整振荡。校准请求不计入正式均值。

## 2026-09-17 配置核对更正

本系列统一的 User:/Assistant: 提示词和 greedy 采样并非原 MoE-SpAc 三数据集的原生配置：旧版直接使用问题文本、默认 temperature=0.8、seed=8、context=4096。本系列内部配置一致，但不能将跨系列性能差异全部归因于缓存容量。详见 /home/linke/mtbench_unrestricted_20260917/CONFIG_COMPARISON.md。
