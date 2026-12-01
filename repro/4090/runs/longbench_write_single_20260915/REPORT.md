# LongBench-Write 单次实验结果

已记录 48/48 条；成功 48 条。

CACHED 使用本次冻结的最新默认配置：direct-active=all、staging=0。单次运行，无独立 pilot；8192 正式点兼作检查。

## 配置与显存调整

保留最新 auto 默认算法配置、direct-active=all 和每层 staging 槽位 0。冒烟阶段默认平均 42 个 expert 槽位仅余 28 个 KV blocks，8704-token 上下文需 34 个。缺口 6×24 MiB 加一个 block 余量，共需释放 168 MiB；每层平均减少一个槽位可释放 48×9=432 MiB，因此选最大可行值 41，expert ratio=41/128=0.3203125。实际得到 45 个 KV blocks。48 个正式组合均使用冻结后的配置，每个组合仅运行一次。

正式实验 48/48 成功，无执行失败；完整性审计通过，三套系统源码及受检二进制未改变。实验进程已结束并释放 GPU。

## 指标口径与限制

- CACHED：现有 step wall-clock decode / (N−1)。
- KTransformers：原生 including-capture step 耗时 / (N−1)，不含 sampling 与循环开销。
- MoE-SpAc：原生 decode 区间 / N，可能超出请求预算；结束原因及完整提交 token IDs 无原生接口。
- 各系统 EOS 集合、KV 分配方式不完全一致；CACHED/KT 目标 BF16，MoE-SpAc 目标 FP16/F32、drafter Q8_0。
- 所有跨系统比值均为原生指标比值，不是严格统一计时口径的加速比。
- 不做文本重新分词计数，不裁剪超出预算的输出，不报告重复标准差/P90/P99。

CACHED 短回答冒烟在第 2 个提交 token 遇到原生 EOS 后仍继续生成至预算；此行为按用户要求保留。正式请求的 post_eos_committed_tokens 记录可观察到的续写量。

## 汇总

| 系统 | 输出预算 | 成功 | 原生加权 TPOT(ms) | 实际长度 min–max | 超限 |
|---|---:|---:|---:|---:|---:|
| CACHED | 1024 | 4/4 | 21.065 | 1024–1024 | 0 |
| CACHED | 2048 | 4/4 | 20.751 | 2048–2048 | 0 |
| CACHED | 4096 | 4/4 | 21.149 | 3112–4096 | 0 |
| CACHED | 8192 | 4/4 | 21.768 | 7011–8192 | 0 |
| KTransformers | 1024 | 4/4 | 50.132 | 87–1024 | 0 |
| KTransformers | 2048 | 4/4 | 50.704 | 388–2048 | 0 |
| KTransformers | 4096 | 4/4 | 54.342 | 388–4096 | 0 |
| KTransformers | 8192 | 4/4 | 64.903 | 538–5105 | 0 |
| MoE-SpAc | 1024 | 4/4 | 44.874 | 1025–1032 | 4 |
| MoE-SpAc | 2048 | 4/4 | 43.968 | 2049–2055 | 4 |
| MoE-SpAc | 4096 | 4/4 | 39.135 | 4098–4103 | 4 |
| MoE-SpAc | 8192 | 4/4 | 41.496 | 3100–8194 | 1 |

## 原始证据

配置及显存理论预算见 metadata/；逐请求日志和可取得的输出见 main/；失败尝试保留在 attempt_*。
详细逐请求结果与重复片段证据见 results.json，重复诊断不自动等同于文本退化。

## 已检查的文本异常

- CACHED/8192/lbw_en_0059: First native EOS at token 5184; 3008 subsequent tokens continue/restart Kintu material. The 8192-token output is not a wholly pre-EOS narrative.
- CACHED/8192/lbw_en_0060: First native EOS at token 7741, followed by 451 tokens. Ending loops the instruction: The article should be written in a way that is suitable for a general audience, and should not be too technical or jargon-heavy.