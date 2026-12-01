# MoE-SpAc 三数据集与显存预算实验配置核对

核对日期：2026-09-17。没有新增性能实验。

## 结果

| 实验 | MT-Bench 请求平均 TPOT（ms/token） | 缓存槽位 | ratio |
|---|---:|---:|---:|
| 2026-07-19 三数据集 | 60.573 | 1024 | 16.667% |
| 2026-09-16 三数据集复跑 | 57.046 | 1024 | 16.667% |
| 2026-09-15 显存预算 18 GiB | 44.773 | 1021 | 16.618% |
| 2026-09-17 单卡不限人为预算 | 36.618 | 1711 | 27.848% |

## 确认的配置差异

- 三数据集原 MoE-SpAc loader 直接使用第一轮问题文本；显存预算系列使用统一的 User:/Assistant: 包装提示词。题目相同，完整输入不同。
- 三数据集没有覆盖采样参数，原源码默认 temperature=0.8，seed=8；显存预算系列显式使用 temperature=0、top-k=0、top-p=1、seed=20260719。
- 三数据集 target/draft context 为 4096；显存预算系列为 1024。请求 81 日志中两模型合计 KV 为 960 MiB 与 240 MiB。这是容量上限差异，不代表旧输入长度是新输入的四倍。
- 三数据集使用原 1024-slot GGUF 和原构建；显存预算系列使用容量可配置的独立构建及重新封装的 GGUF。独立源码审计只发现两处容量修改，非缓存权重完整字节比较相等。
- 三数据集使用 CPU affinity=32–63 和线程环境变量16；新系列另外显式指定 target/draft 的计算和 batch 线程各16。未把旧环境变量等同于所有原生运行时线程参数。
- 相同项：80 个首轮题目、输出预算512、draft长度8、GPU1、目标/草稿权重来源，以及每请求原生 decode_seconds/decoded_tokens 再算术平均的 TPOT 口径。

## 运行证据（2026-09-16 三数据集 → 2026-09-17）

- 平均输出长度：508.075 → 508.9125 tokens。
- 请求平均 draft acceptance：53.4223% → 48.0743%。
- 平均 drafter eval 时间：6.6171 → 6.5921 ms/token。
- 原生 target prompt-eval 字段的每请求均值：26.0263 → 13.1968 ms/token。此字段包含 speculative 验证批次，不应当解释为仅首轮 prefill 时间。

缓存增加是合理的提速来源，但旧数据到近乎相同缓存容量的 18 GiB 点已经有明显差异，因此不能把全部改善归因于缓存。接受率没有升高，输出没有明显变短，也不是换了加权平均口径。采样、完整输入、上下文和构建等因素未做逐项控制实验，无法从已有数据确定各因素的独立贡献。

## 对此前描述的更正

“沿用旧三数据集的配置/提示词”对原 MoE-SpAc 并不准确。显存预算系列在三个系统之间统一了输入与 greedy 设置，因而不能作为只改变 MoE-SpAc cache ratio 的旧实验延续。显存预算系列内部四档与不限人为预算点保持这一统一设置，可以在该系列内比较。

## 证据路径

- /home/linke/MoE-SpAc/bench-results/tpot-suite-rerun-20260916-155202/mt_bench/run_config.json
- /home/linke/MoE-SpAc/bench-results/tpot-suite-rerun-20260916-155202/mt_bench/results.jsonl
- /home/linke/MoE-SpAc/scripts/bench_speculative_tpot.py （load_mt_bench）
- /home/linke/MoE-SpAc/common/common.h （common_params_sampling）
- /home/linke/mtbench_unrestricted_20260917/scripts/worker.py （spac）
- /home/linke/mtbench_unrestricted_20260917/main/MoE-SpAc/*/native.json
- /home/linke/mtbench_hbm_budget_20260915/metadata/spac_build_source_audit.json
