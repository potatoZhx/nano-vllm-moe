# single-weight 优化迁移：RTX 4090 过程记录

日期：2026-08-26

分支：`opt/single-weight-port-4090`

来源分支：`single-weight`

当前基线分支：`refactor/structure`，分叉点 `3a6caba`

## 1. 目标与不变量

本轮把 `single-weight` 在 RTX 3080 上保留的优化逐项适配到当前结构化代码和本机
RTX 4090 / EPYC 9554 环境。每项候选必须独立实现、测试和测量：

1. 正收益候选保留代码，新增独立实现文档，并以单独 commit 提交；
2. 负收益或证据不足的候选撤销运行时代码，只在本文记录结果并提交 docs-only 结论；
3. 不把多个未验证候选打包成一次 TPOT 归因；
4. 不改变 standard sampling、single-weight、动态 draft length、predictive prefetch、
   CPU/GPU expert 数值语义；
5. performance gate 使用 instrumentation-off 路径。分析 profile 只用于解释机制，
   不参与 TPOT 排名。

## 2. 固定本机口径

- GPU：`CUDA_VISIBLE_DEVICES=2`，RTX 4090 24 GiB，SM89；
- CPU：`taskset --cpu-list 64-96`，GPU2 所在 NUMA node1 的 33 个物理核；
- Python：`/home/linke/miniconda3/envs/nano_moe_refactor/bin/python`；
- 模型：`/data1/models/Qwen3-30B-A3B`；
- 数据：MMLU-Pro validation 固定前 24 条；
- seed：`20260719`，temperature `0.8`，固定输出 512 tokens；
- 主策略：`k12_transfer_step`，segment12，cache ratio 0.3125，vpb4；
- CPUInfer：`avx2_bf16`，16 threads，单 pool；
- verify buckets：`5,7,8,9,10,11,12,13`；
- `skip_existing=false`，输出 validation 必须通过。

基准命令：

```bash
REFACTOR_BASELINE_OUT_ROOT=results/opt/<实验名> \
  bash scripts/refactor_baseline.sh k12
```

当前结构重构终验参考为 24/24、`30.093864 ms/token`，但只作历史锚点；本分支在任何
候选前必须先重跑新鲜基线。

## 3. 判定规则

- 必须 `ok_count=24/24`、无 output validation error；
- 首轮相对本轮直接基线改善超过 2% 才直接保留；
- 处于 ±2% 噪声带的候选必须重复 A/B，至少两轮同方向且累计证据明确才保留；
- 同时记录 TPOT mean/p50/p90、decode steps、mean step wall、acceptance、CPU routes、
  metadata/prefetch/publication 计数；
- 数值或 kernel 路径改动额外运行对应正确性测试；
- 每个候选的 output 目录不得复用。

## 4. 迁移顺序与状态

| 顺序 | 来源 commit | 候选 | 本机适配 | 状态 | 结论 / TPOT |
|---:|:---|:---|:---|:---|:---|
| B0 | — | 新鲜 k12 baseline | 修复归档后失效的 slot-profile 路径 | complete | 29.648355 ms/token，24/24 |
| B1 | `9eea588` | production-off 跳过 draft-M3 | `prefetcher/base.py` profile gate | fallback | 31.468345 ms/token，+6.14% |
| B2 | `ac254df` | production-off 跳过 consumption diagnostics | base + 两条 verify enqueue gate | retained | 29.368890 / 29.486508 ms，-0.94% / -0.55% |
| B3 | `461165c` | NumPy draft histogram collect | `expert/runtime_meta.py` | fallback | 29.501160 / 29.559460 ms，+0.45% / +0.25% vs 配对 B2 |
| B4 | `fc0c406` | fused cache LUT updates | Config package + cache/loader + prewarm | retained | 27.804549 / 26.912951 ms，-5.33% / -8.73% vs 配对 B2 |
| B5 | `e59824e` | source-aware verify prefetch | vpb4 的 history3 + draft1 | fallback | 26.956308 / 26.664251 ms；夹心 pooled -0.36%，方向不一致 |
| B6 | `1bb2588` | ghost8 | lifecycle profile + window/protect 8 | fallback | 27.000834 / 27.441602 ms，+0.37% / +2.01% |
| B7 | `41008d4` | recent-verify phase1 | last-segment recent selector | fallback | 27.455956 ms，+2.07% |
| B7a | `1602a85` | recent phase1 budget2 | recent selector + 每轮上限 2 | retained | 26.892673 / 27.026729 ms，-1.53% / -1.04% vs 最近 B4 control |
| B7b | `7c5e139` | recent phase1 budget1 | budget2 → 1 | fallback | 26.916151 / 26.791930 ms；相对配对 budget2 +0.09% / -0.87%，方向不一致 |
| B7c | `1bb2588` | ghost8 on B7a | budget2 依赖复测 | fallback | 27.277941 / 27.480887 ms；相对配对 B7a +1.43% / +1.68% |
| B8 | `296cf59` + `cd2cb06` | legacy mask fast paths | 仅 llamafile；AVX2 路径无行为变化 | skipped / fallback | single-weight 扩展前置不成立 |
| S1 | — | 去掉外层 taskset | 仍显式固定 CPUInfer NUMA node1 | fallback | pooled 28.008684 ms，+1.89% |
| S2 | — | 收敛本机推荐 preset | k12 + B2 + B4 + B7a + taskset 64-96 | retained | B7a 两轮 pooled 26.959701 ms |

明确不迁移的旧候选：verify NumPy collect、async verify prefetch、ghost16、0.95
threshold、CPUInfer static schedule、LRU frequency tie-break、F16 hugepage、draft-first 和
selective K3。旧 t32/双 NUMA、active14、K1/K2 preset 只保留为历史证据，不直接复制。

### 4.1 `single-weight` 完整提交覆盖审计

终验以 `git log --reverse --no-merges refactor/structure..single-weight` 为权威清单，共 43 个
提交。表中逐个覆盖生产优化、benchmark setting、source 自行回退项和配套文档；docs-only
负候选不在 source tip 中留下运行时代码，因此不为“逐项迁移”而重新制造已被来源否决的
实现。硬件相关 setting 则按本机拓扑重新测量，不直接复制 3080 / 双路 Xeon 数值。

| 来源 commit | 性质 / 候选 | 本机归宿 |
|:---|:---|:---|
| `296cf59`, `104e7eb`, `cd2cb06` | legacy mask copy / route-mask 复用及 crossover 记录 | B8；仅 legacy llamafile 生效，本机 Python 3.12 扩展缺 single-weight `get_weight_ptrs()`，AVX2 主路径无收益面，skipped/fallback |
| `9eea588` | production-off draft-M3 gate | B1；24-request 回退 6.14%，代码完整撤销 |
| `461165c`, `4175186` | NumPy draft histogram 与 metadata/cache audit closeout | B3；配对两轮 +0.45%/+0.25%，代码完整撤销 |
| `0a40f64` | source-residency lifecycle telemetry | 只作为 B6/B7 实验前置证据；instrumentation 不进入 production-off 保留组合 |
| `41008d4`, `dc2c2d4`, `2bf1efc` | recent phase1 selector 及来源复验记录 | B7 budget4 回退；selector 后由依赖 B7a budget2 重新打开并保留 |
| `28ca880` | CPUInfer precision/NUMA benchmark 工具 | 分析型脚本，不是 serving 优化；其硬件问题由 B8 backend 检查与 S1 本机 affinity A/B 取代 |
| `2654eb4`, `f844475`, `1699642` | verify NumPy histogram、source revert 与回退验证 | 来源已自行恢复原实现，source tip 无候选行为；不迁移 |
| `ac254df`, `74cb7f2` | production-off consumption diagnostics gate 及记录 | B2；两轮同方向 -0.94%/-0.55%，保留为 `e7248f8`，有独立实现文档 |
| `da55218` | 删除 verify metadata profile aggregation | 来源单请求回退 15.48% 后 docs-only 撤销；source tip 无代码，不迁移其隐含 pacing 改动 |
| `b8be0aa`, `425a612`, `d14f133`, `597f1e6`, `9dcca1a` | t32/t28/group-min 扫描与最终统一 t16 公平性修正 | 来源最终否决 t32 公平性；本机所有 optimized preset 和脚本从 B0 起已为 16 threads。S1 另证实保留 node1 `taskset 64-96`；不复制双 NUMA preset，也不增加阻止手工资源扫描的全局校验 |
| `1602a85` | recent phase1 budget2 | B7a；两轮相对最近 B4 control -1.53%/-1.04%，保留为 `24d7436`，有独立实现文档 |
| `7c5e139`, `e8f549e` | budget1 保留提交与 budget0 来源否决 | B7b；本机 budget1 相对配对 budget2 +0.09%/-0.87%，方向不一致，回退到 budget2；budget0 在来源已负且不在 tip 中，不复造 |
| `7acb865`, `1290bee` | lifecycle 分析，verify vpb1/2-2-1 与 async boundary 否决 | 来源仅留下负结果文档；本机固定 vpb4/sync，不迁移已撤销的低预算和 async 路径 |
| `f0c9c8a` | 第一阶段 closeout 文档 | 无运行时代码；其候选分别由本表实际实验项覆盖 |
| `1bb2588` | ghost8 | B6 在 B4 上两轮回退；B7c 在最终 budget2 依赖上再测仍 +1.43%/+1.68%，完整撤销 |
| `fc0c406` | fused cache LUT commits | B4；配对两轮 -5.33%/-8.73%，保留为 `c9a52a2`，preset 收口为 `7697a66`，有独立实现文档 |
| `da1a017` | LUT fusion 后 publication batching shadow | 来源只读上界低于 0.1% TPOT、无 runtime candidate；不增加会改变 expert 可见时刻的 batching |
| `d22f4f6` | ghost16 | 来源回退；本机 ghost8 已在 B4 和 B7a 两个前序均失败，不扫描更长保护窗口 |
| `e8e752d` | dynamic threshold 0.95 | 来源回退且无 tip 代码；当前 transfer-aware K≤12 controller 不复制 K1/K2 的静态阈值 |
| `0d40bac` | CPUInfer static schedule | 来源回退且针对 legacy llamafile；本机 AVX2 native backend 不适用 |
| `3018697` | LRU frequency tie-break | 来源回退且无 tip 代码；不为负证据候选增加 cache-policy 复杂度 |
| `f849645` | 禁止压缩权重约束 | 已满足：全轮保持原始 single-weight BF16/F16 语义，没有量化、压缩或额外权重副本 |
| `ca49270` | F16 hugepage collapse | 来源 +0.21% 回退且只针对 legacy F16 buffer；本机主路径为 AVX2 BF16，B8 前置同样不成立 |
| `4e30516`, `a835071` | per-layer CPU-route attribution 与 draft economics 分析 | analysis-only；本轮记录 CPU routes/steps/step wall 用于解释，不把 instrumentation 放入 TPOT gate |
| `e59824e`, `408336a` | source-aware verify prefetch 及来源 optimum 记录 | B5；本机两轮方向不一致、夹心 pooled 仅 -0.36%，完整撤销 |
| `59637ac` | draft-first verify prefetch | 来源回退 9.88%，且依赖本机已回退的 B5 source-aware parent；不迁移 |
| `ca58448` | selective dynamic K3 | 来源回退 1.82% 且只留下 docs；本机使用不同的 transfer-aware K≤12 controller，不复制旧 K1/K2 preset |

覆盖结论：43/43 个来源提交均有明确归宿；不存在尚未分析的 source production commit。
本机实际保留代码只有 B2、B4、B7a，settings 只收口这三项及经 S1 复验的 CPU affinity。

## 5. 基准与实验流水

### B0：新鲜基线

状态：complete。

结果目录：`results/opt/swport_b0_baseline_20260826/`

实际结果：

| 指标 | 数值 |
|:---|---:|
| ok / samples | 24 / 24 |
| TPOT mean | **29.648355 ms/token** |
| TPOT p50 / p90 / p99 | 29.414935 / 32.164909 / 34.773001 ms |
| decode tok/s mean | 33.871927 |
| prompt tokens mean / max | 126.917 / 248 |
| output tokens | 512 x 24 |
| KV capacity | 6912 tokens |

24 个 profile 的每请求均值：draft-M3 group 557.58、metadata offload 2314.75、
metadata collect 2841.01 ms、consumption count 24696.17、prefetch submit 7749.96、
direct-active publication 7749.83。它们是累计/后台计时，不能直接加到 TPOT，但证明
B1--B4 命中本机仍然活跃的控制面路径。

CPUInfer 启动日志确认实际为 NUMA node1、16 threads、单 pool。它同时警告外层
`taskset 64-96` 阻止内部 hwloc 绑定若干 worker core；为了保持和历史基线一致，本轮代码
迁移 A/B 继续固定该口径。去掉 taskset 将作为独立 settings 候选测量，不混入 B1--B5
归因。

与结构重构终验 30.093864 ms/token 相比本次低 1.48%，位于既知运行漂移范围附近；后续
只使用本次 29.648355 及相邻累计保留点作直接对照。

### B1：production-off 跳过 draft-M3

来源：`9eea588 perf(prefetch): skip unprofiled draft M3 diagnostics`

候选实现把 `_mark_draft_m3_step_start()` 和 `_record_draft_m3_cache_hits()` 放在
`engine_profile || spec_profile || transfer_aware_profile` gate 后。相关 predictive、runtime
meta、model-runner、spec-engine 测试共 48 项通过；新增测试确认 production-off 不调用
`torch.unique`，profile-on 保留全部 M3 字段。

结果目录：`results/opt/swport_b1_skip_m3_20260826/`

| 指标 | B0 baseline | B1 skip M3 | 变化 |
|:---|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 持平 |
| TPOT mean | 29.648355 | 31.468345 ms | **+6.14%** |
| TPOT p50 | 29.414935 | 31.529695 ms | +7.19% |
| TPOT p90 | 32.164909 | 34.023021 ms | +5.78% |
| decode steps mean | 83.4167 | 83.4583 | +0.05% |
| mean step wall | 182.2896 | 192.9912 ms | +5.87% |
| acceptance | 0.770564 | 0.770627 | 基本持平 |
| M3 groups/request | 557.58 | 0 | gate 生效 |
| draft EMA | 17.1329 | 17.6377 ms | +2.95% |
| verify EMA | 65.6311 | 71.3771 ms | +8.75% |

逐请求配对中 18/24 个候选更慢，平均 delta +1.819990 ms/token，中位 delta
+1.513203 ms/token；24 个 stochastic output digest 全部分叉。虽然 M3 诊断被完全删除，
decode steps 与 acceptance 没有显著变化，单 step 和 verify cost 明显回退。说明在当前
metadata worker/cache 异步时序下，“CPU 工作更少”没有转化为更短关键路径。

决定：**fallback**。撤销全部 runtime 和测试修改，不新增实现文档，不保留开关；只提交
本过程记录。下一项 B2 仍从 B0 原始运行时开始。

### B2：production-off 跳过 consumption diagnostics

来源：`ac254df perf(prefetch): skip production consumption diagnostics`

当前分支没有保留 B1 的通用 diagnostic gate，因此 B2 独立新增
`_consumption_diagnostics_enabled`，只控制 recent-publication residency 和 verify
consumption 归因。staging/direct-active publication、segmented verify enqueue 和普通 verify
enqueue 都覆盖；显式 engine/spec/transfer-aware profile 时保留原行为。

针对性测试结果为 `40 passed, 3 subtests passed`。完整
`tests/test_verify_segment_graph.py` 的既有 stale test 与来源提交文档记录一致：测试把
`runtime_meta_recorder=None` 却期待 metadata enqueue，未修改。仓库 `tests/` 广覆盖另得到
470 passed / 7 skipped，同时有 10 个既有失败和 31 个既有错误，来源为已搬走脚本、旧模型
路径和过期 CUDA mock，不属于 B2。

候选位于 ±2% 噪声带，按规则完成两轮：

| 指标 | B0 | B2 首轮 | B2 复验 |
|:---|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 29.648355 | **29.368890 (-0.94%)** | **29.486508 (-0.55%)** |
| TPOT p50 | 29.414935 | 29.072492 | 29.873863 |
| TPOT p90 | 32.164909 | 31.889041 | 31.658154 |
| TPOT p99 | 34.773001 | 33.084684 | 32.531609 |
| decode tok/s mean | 33.871927 | 34.180123 | 34.049656 |
| decode steps mean | 83.4167 | 83.2083 | 84.1667 |
| mean step wall | 182.2896 ms | 180.5416 ms | 179.0732 ms |
| acceptance | 0.770564 | 0.776100 | 0.768517 |
| consumption count/request | 24696.17 | **0** | **0** |

结果目录：

- `results/opt/swport_b2_skip_consumption_20260826/`
- `results/opt/swport_b2_skip_consumption_repeat_20260826/`

逐请求相对 B0 的候选更快数为 11/24 和 13/24，配对中位 delta 分别 +0.520640 与
-0.047717 ms/token；temperature sampling 下各轮 digest 匹配均为 0/24，但 48 个请求全部
固定生成 512 tokens 且 validation 通过。两轮候选均值 29.427699 ms/token，相对 B0
改善 0.74%。合成 48 层 x 12 expert 扫描微基准从 0.328166 降至 0.000071 ms/call，确认
控制面工作确实被跳过。

决定：**retained**。它没有达到“单轮 >2%”强收益，但两轮同方向无回归，mean step wall
也连续改善，且 production 每请求不再进行约 2.47 万次只供统计的消费归因。独立实现与
验收文档：`docs/optimize_ops/20260826_b2_skip_production_verify_consumption.md`。下一项 B3
以本保留点为直接前序。

### B3：NumPy draft histogram collect

来源：`461165c perf(prefetch): speed up draft histogram collection`

候选只把标准 draft `metadata_format="histogram"` 的 128-wide CPU row 解析从
`torch.nonzero + index_select + to` 改为 NumPy 零拷贝 view、`np.flatnonzero` 和
`torch.from_numpy`。GPU histogram record、D2H、verify `histogram_kt_hybrid`、transfer-aware
raw metadata 和 candidate index 均不改变。

相关测试 `101 passed, 3 subtests passed`；新增断言确认标准 draft collect 不再调用
`torch.nonzero`，并核对 ids/counts/scores。segment12 合成微基准逐层 `torch.equal`，单个
12-layer item 从 0.151464 降到 0.067580 ms，CPU 解析减少 55.4%。

候选仍在 ±2% 噪声带，按两轮 B2/B3 顺序结果配对：

| 指标 | B2 首轮 | B3 首轮 | B2 复验 | B3 复验 |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 29.368890 | 29.501160 (**+0.45%**) | 29.486508 | 29.559460 (**+0.25%**) |
| TPOT p50 | 29.072492 | 29.722524 | 29.873863 | 29.504082 |
| TPOT p90 | 31.889041 | 31.061815 | 31.658154 | 31.923047 |
| TPOT p99 | 33.084684 | 33.853037 | 32.531609 | 32.774744 |
| decode tok/s mean | 34.180123 | 34.012245 | 34.049656 | 33.966213 |
| decode steps mean | 83.2083 | 83.2917 | 84.1667 | 83.7917 |
| mean step wall | 180.5416 ms | 181.2175 ms | 179.0732 ms | 180.4365 ms |
| acceptance | 0.776100 | 0.782028 | 0.768517 | 0.773425 |
| metadata collect/item | 1.20249 ms | **0.57124 ms** | 1.22547 ms | **0.55982 ms** |
| transfer wait/request | 387.79 ms | 1485.07 ms | 360.05 ms | 1522.62 ms |

结果目录：

- `results/opt/swport_b3_numpy_hist_20260826/`
- `results/opt/swport_b3_numpy_hist_repeat_20260826/`

B2 两轮均值 29.427699，B3 两轮均值 29.530310 ms/token，候选累计 +0.35%。逐请求
候选更快数为 12/24 和 10/24，配对中位 delta 为 +0.008793 和 +0.326963 ms/token；
digest 匹配均为 0/24，但 48 个请求全部固定生成 512 tokens 且 validation 通过。

机制解释：collect/item 的约 53% 降幅在两轮真实 workload 中稳定重现，但 worker 更早到达
D2H 等待点，transfer wait 增加约 1.1 秒/request，重叠后没有转化为 TPOT 正收益。两轮
mean step wall 也分别回退 0.37% 和 0.76%。

决定：**fallback**。按“正收益才保留”的门禁撤销全部 runtime 和测试修改，不创建独立
实现文档；只保留本过程证据。B4 仍以 B2 retained commit 为直接前序。

### B4：融合 cache LUT updates

来源：`fc0c406 perf(cache): fuse prefetch LUT commits`

候选新增 opt-in `fused_cache_lut_updates`。CUDA cache 在 eager eviction、普通 active
publication 和 deferred active publication 时，不再从 Python 分别发出 3--5 个标量
PyTorch 写 kernel，而是各用一个 Triton kernel 原子地更新 `expert_to_slot_lut`、
`slot_to_expert_lut` 和 `cached_expert_mask`。host dict/list/mask 的更新顺序和 fallback 路径
不变；CPU tensor 或开关关闭时继续走原标量实现。

这是一个动态索引 kernel，`previous_expert`、`expert_idx` 和 `slot_idx` 必须使用
`do_not_specialize`，否则真实请求会为不同整数值持续 JIT。loader 在初始 placement 后、
既有全局 synchronize 前，用 scratch LUT 预热 eager unmap、无 eviction commit 和带
eviction commit 三种 runtime specialization。迁移实验通过
`REFACTOR_FUSED_CACHE_LUT_UPDATES=true` 显式开启，以保留独立 fallback；全部候选完成后，
S2 才把它固化进本机推荐 preset。通用 `Config` 默认仍为 false。

正确性与接线测试覆盖 raw dynamic-index mapping、真实 `LayerExpertCache` 的 CUDA eager /
deferred lifecycle、CPU fallback、benchmark CLI 到 `Config` 的传递和 loader 传播；结果为
`57 passed, 3 subtests passed`。

RTX 4090、5000 次动态操作、7 轮微基准：

| 操作 | 标量 PyTorch | fused Triton | 加速 |
|:---|---:|---:|---:|
| deferred commit（5 writes） | 0.036948 ms | 0.009524 ms | 3.88x |
| eager unmap（3 writes） | 0.020403 ms | 0.008948 ms | 2.28x |

两轮 B4 都以对应的 B2 retained run 为直接对照：

| 指标 | B2 首轮 | B4 首轮 | B2 复验 | B4 clean 复验 |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 29.368890 | **27.804549 (-5.33%)** | 29.486508 | **26.912951 (-8.73%)** |
| TPOT p50 | 29.072492 | 27.805153 | 29.873863 | 26.946770 |
| TPOT p90 | 31.889041 | 30.484272 | 31.658154 | 28.563773 |
| TPOT p99 | 33.084684 | 31.102122 | 32.531609 | 30.551676 |
| decode tok/s mean | 34.180123 | 36.153565 | 34.049656 | 37.264462 |
| decode steps mean | 83.2083 | 83.3333 | 84.1667 | 82.0833 |
| mean step wall | 180.5416 ms | 170.9451 ms | 179.0732 ms | 167.6756 ms |
| acceptance | 0.776100 | 0.778171 | 0.768517 | 0.782456 |
| publication count/request | 7725.2 | 7663.3 | 7723.7 | 7637.8 |
| publication time/request | 4674.0 ms | **408.3 ms** | 4681.0 ms | **389.8 ms** |
| verify forward mean | 63.1893 ms | **11.1034 ms** | 62.1167 ms | **10.6604 ms** |

结果目录：

- `results/opt/swport_b4_fused_lut_retry_20260826/`
- `results/opt/swport_b4_fused_lut_repeat_clean_20260826/`

首轮和 clean 复验逐请求分别有 16/24、23/24 个候选更快。B2 两轮合并均值
29.427699，B4 两轮合并均值 27.358750 ms/token，累计改善 **7.03%**。publication 数只
降低约 0.8%--1.1%，CPU routes、decode steps 和 acceptance 也接近，因此收益不是通过
少做请求工作获得；相反，同量级 publication 的累计 launch/update 时间稳定下降约 91%，
并直接缩短 verify forward 和 step wall。

实验期间还有两项不进入性能统计的环境事件：首次输出目录
`swport_b4_fused_lut_20260826` 在模型加载前因外部进程占用默认端口 37970 失败；随后一次
repeat 在前 10 条正常后，另一仓库 benchmark 启动并占用约 2934% CPU，样本阶跃到
38--47 ms，因此在 16/24 时主动中止，目录
`swport_b4_fused_lut_repeat_20260826` 仅作污染审计。脚本新增
`REFACTOR_DIST_PORT_BASE` 覆盖，正式两轮分别使用 38040 和 38042；clean repeat 启动前已
确认无其他 benchmark 进程。

决定：**retained**。双轮改善都超过 2% 强收益门禁，correctness、工作量与机制证据一致。
独立实现与验收文档：
`docs/optimize_ops/20260826_b4_fused_cache_lut_updates.md`。后续候选以 B2+B4 为累计前序，
迁移阶段 benchmark 显式设置 `REFACTOR_FUSED_CACHE_LUT_UPDATES=true`。

### B5：source-aware verify prefetch

来源：`e59824e perf(prefetch): balance verify history and draft sources`

3080 来源配置的 vpb2 把 global-priority 的两个 history 改为 history1 + draft1。当前 k12
固定 vpb4，适配候选保持总预算 4 不变：当同一 boundary 同时存在 `verify_history` 和
`draft_live` 时，把最高优先级的一个 marginal draft 放入 dispatch prefix，同时保留三个
history；cached/pending/reservation 失败时仍按原全局顺序继续扫描 tail。

候选以默认 0 的 `verify_prefetch_draft_reserve` opt-in，纯 selector 放入重构后的
`prefetcher/indexes.py`，runtime 在既有 sort 后调用。Config package、validation、benchmark
CLI/runtime/metadata 和本机脚本均完成接线。单 source、reserve=0、vpb4 的 3+1 prefix 和
真实四次 submit source 均有测试；连同 B4 cache 回归，候选状态为 `89 passed`。来源 commit
同时修正了一个 stale replay test 的 fixture；fallback 时它与全部 B5 测试一并撤销，避免
把无关测试维护混入 docs-only 结论。

迁移前 B4 clean profile 已显示 reserve 的机制空间：31,514 次 verify-boundary submit 中，
只有 1,630 次来自 draft-live（5.17%），其余 29,884 次来自 verify-history。候选两轮都把
draft 占比稳定提升到约 23.7%--23.8%，而 submit 总数仍等于 dispatch budget，证明它只
改变 vpb4 source 构成，没有增加传输预算。

首轮落在 ±2% 噪声带且轻微回退，因此补做第二轮候选和后置 reserve=0 control，构成
B4--B5--B5--B4 夹心：

| 指标 | B4 before | B5 首轮 | B5 复验 | B4 after |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 26.912951 | 26.956308 (**+0.16%**) | 26.664251 (**-0.88% vs after**) | 26.900145 |
| TPOT p50 | 26.946770 | 26.834443 | 26.794187 | 27.223501 |
| TPOT p90 | 28.563773 | 28.380830 | 28.000140 | 28.922476 |
| TPOT p99 | 30.551676 | 29.595282 | 31.056055 | 29.188317 |
| decode tok/s | 37.264462 | 37.194922 | 37.628434 | 37.386942 |
| decode steps | 82.0833 | 82.7500 | 81.9167 | 82.7917 |
| mean step wall | 167.6756 ms | 166.5854 ms | 166.5683 ms | 166.2936 ms |
| acceptance | 0.782456 | 0.781742 | 0.790059 | 0.779864 |
| verify draft submit/request | 67.92 | **315.13** | **310.42** | 18.25 |
| verify history submit/request | 1245.17 | **1008.88** | **1000.17** | 1299.75 |
| verify rank time/request | 23.49 ms | 28.91 ms | 27.76 ms | 24.48 ms |

结果目录：

- `results/opt/swport_b5_source31_20260826/`
- `results/opt/swport_b5_source31_repeat_20260826/`
- `results/opt/swport_b5_control_repeat_20260826/`

两次 control 均值为 26.906548，两次候选均值为 26.810280 ms/token，pooled 改善只有
0.358%。按时间相邻的两组方向相反：before→候选首轮回退 0.16%，候选复验相对 after
改善 0.88%。mean step wall 虽在候选中接近，但后置 control 还略低；decode steps 和
acceptance 的 stochastic 差异足以解释最终 TPOT 摆动。source-aware selector 还使 rank
累计时间增加约 3--5 ms/request，没有产生稳定端到端回报。

决定：**fallback**。机制生效但没有“两轮同方向”的正收益证据，不创建独立实现文档。
Config、runtime、selector、脚本和测试修改已全部撤销；B2+B4 retained 仍是下一项的直接
前序。

### B6：短期 ghost8 cache 保护

来源：`1bb2588 perf(cache): protect short-term expert reloads`

来源优化只在“expert 换出后短期内又被 publication”形成明显 churn 时才有意义。现有 B4
正式 profile 未开启 lifecycle event，因此先在 B2+B4 保留点上用同一 sample 0、512 token
运行 `transfer_aware_profile=true` 的 analysis-only 请求；该轮 instrumentation 不进入 TPOT
排名。

结果目录：`results/opt/swport_b6_ghost_lifecycle_profile_20260826/`。

它记录 7,135 次 publication、7,135 次 eviction，以及 5,278 次可观察 reload。reload gap
中位数 25 steps，8 steps 内有 1,270 次（24.06%）：draft-segment 855、phase1 249、verify
166。按历史 event 回放不同 window/TTL：

| window / protect | ghost hit | 实际 victim 为 hot 的机会 | 占 publication |
|:---:|---:|---:|---:|
| 4 / 4 | 569 | 51 | 0.72% |
| **8 / 8** | **1270** | **253** | **3.55%** |
| 16 / 16 | 2075 | 464 | 6.50% |

8/8 比来源 3080 的 2.3% victim 机会还高，满足实现前置条件。候选在拆分后的 predictive
runtime 中维护 `(layer, expert) -> evicted_step/hot_until`；同轮保护、rankguard 和 ghost
保护合并，所有 slot 均受保护时仍用原 LRU/LFU safety valve。ghost publication override
在 B2 production consumption diagnostics 关闭时仍更新调度状态。Config、validation、CLI、
runtime metadata 和本机脚本都用默认 0 的 opt-in 接线；目标测试为
`59 passed, 3 subtests passed`。

正式两轮均在 B4 fusion=true、ghost window/protect=8 下运行，以紧邻的 B4 after control 为
直接对照：

| 指标 | B4 control | B6 首轮 | B6 复验 |
|:---|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 26.900145 | 27.000834 (**+0.37%**) | 27.441602 (**+2.01%**) |
| TPOT p50 | 27.223501 | 26.975366 | 27.302243 |
| TPOT p90 | 28.922476 | 29.035207 | 29.078732 |
| TPOT p99 | 29.188317 | 30.245776 | 30.979774 |
| decode tok/s | 37.386942 | 37.157923 | 36.558842 |
| decode steps | 82.7917 | 82.4583 | 83.7083 |
| mean step wall | 166.2936 ms | 167.9198 ms | 167.8917 ms |
| acceptance | 0.779864 | 0.783919 | 0.770203 |
| ghost hits/request | 0 | 1520.63 | 1502.04 |
| victim avoided/request | 0 | 1594.92 | 1624.00 |
| safety valve/request | 0 | 0 | 0 |
| publication/request | 7500.83 | 7652.04 | 7732.38 |
| prefetch wait/request | 49.90 ms | 54.22 ms | 55.92 ms |
| CPU routes/request | 24921.42 | 24031.50 | 24985.25 |
| verify forward | 10.6301 ms | 11.4798 ms | 11.5968 ms |

结果目录：

- `results/opt/swport_b6_ghost8_20260826/`
- `results/opt/swport_b6_ghost8_repeat_20260826/`

ghost hit 和 victim avoided 在两轮都稳定出现，且未触发 safety valve；所以不是开关未生效。
但首轮 CPU routes 虽减少 3.57%，第二轮没有复现；两轮 publication 都增加约 2%--3%，
prefetch wait、verify forward 和 step wall 均回退。两轮候选均值 27.221218，相对 control
回退 1.19%。

决定：**fallback**。当前大 cache/vpb4 路径确有短期重载 churn，但 8-step victim 干预把
工作转移为更多 publication，未产生端到端收益。全部 Config/runtime/script/test 修改已撤销，
不创建独立实现文档；不继续扫描风险更高的 ghost16。

### B7：recent-verify phase1 selector

来源：`41008d4 perf(prefetch): prefer recent verify experts in phase1`

来源优化用上一轮 verify 的近期 expert 代替 lifetime frequency，前提是 phase1 存在足够的
重复发布和 slot 驻留窗口。B6 的 analysis-only lifecycle 样本中共有 308 次 phase1
publication、39 个唯一 `(layer, expert)`，重复率 87.34%；77 个 phase1 round 均为每轮
4 个 publication。269 个重复项的 gap 中位数为 15 steps、46 个不超过 8 steps；282 个
可以追踪到下一次同 slot publication 的驻留窗口中位数为 8 steps，149 个不超过 8、254
个不超过 16。因此本机路径满足“近期集合可用”的实现前置条件，不是静态跳过项。

候选用默认关闭的 `predictive_phase1_recent_verify` 接线 Config、CLI、runtime metadata 和
本机脚本。仅在最后一个 segment 的 phase1 budget 上，优先调用现有
`verify_segment_index.candidates_for_layer_range`；近期集合为空时回退原 lifetime-frequency
排序。新增测试覆盖近期项压过 lifetime 高频项和空集合 fallback，连同 B4 回归共
`59 passed, 3 subtests passed`。

正式候选在 B2+B4、fusion=true 上运行，以紧邻的 B4 control 为直接对照：

| 指标 | B4 control | B7 recent phase1 | 变化 |
|:---|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 持平 |
| TPOT mean | 26.900145 | 27.455956 ms | **+2.07%** |
| TPOT p50 | 27.223501 | 26.984694 ms | -0.88% |
| TPOT p90 | 28.922476 | 30.263844 ms | +4.64% |
| TPOT p99 | 29.188317 | 32.146813 ms | +10.14% |
| decode tok/s | 37.386942 | 36.610734 | -2.08% |
| decode steps | 82.7917 | 83.7500 | +1.16% |
| mean step wall | 166.2936 ms | 167.8012 ms | +0.91% |
| acceptance | 0.779864 | 0.770654 | -1.18% |
| phase1 recent candidates/request | 0 | 335.00 | selector 生效 |
| phase1 recent rounds/request | 0 | 83.75 | 每轮命中 |
| frequency fallback/request | — | 0 | 未走 fallback |
| publication/request | 7500.83 | 7795.63 | +3.93% |
| prefetch wait/request | 49.90 ms | 55.31 ms | +10.84% |
| verify forward | 10.6301 ms | 11.4143 ms | +7.38% |

结果目录：`results/opt/swport_b7_phase1_recent_20260826/`。

recent selector 在所有 phase1 round 都拿到候选，说明机制完全激活；但它增加 publication、
prefetch wait 和 verify critical path，高分位回退尤其明显。TPOT 回退已超过 2% 负向强门禁，
无需用第二轮为明显负收益候选扩大实验成本。

决定：**fallback（budget4）**。budget4 这个原始移植点不保留；来源分支后续针对该机制还有
budget2、budget1 两个依赖提交，因此不能把本项结论外推成“recent selector 永久回退”。
B7a 从相同 B2+B4 前序重新实现 recent selector，并独立验证更低 publication budget。

### B7a：recent-verify phase1，budget2

来源：`1602a85 perf(prefetch): retain recent phase1 budget two`，依赖 B7 的 recent selector。

本项重新接入 B7 的 opt-in recent selector，但把本机 preset 的
`predictive_phase1_budget` 从 4 收紧为 2。通用 `Config` 仍为 budget4、recent=false；只有
明确标注为 Local 4090 evaluation default 的 `k12_transfer_step` 和本机基准脚本使用
budget2、recent=true。recent index 在首轮为空时继续回退 lifetime frequency。

以最近 taskset B4 control 27.311064 ms/token 为直接对照，两轮完整结果如下：

| 指标 | B4 control | B7 budget2 | B7 budget2 复验 |
|:---|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 27.311064 | **26.892673（-1.53%）** | **27.026729（-1.04%）** |
| TPOT p50 | 27.045790 | 26.820262 | 26.818988 |
| TPOT p90 | 28.864197 | 28.745765 | 29.311641 |
| TPOT p99 | 31.284412 | 29.261423 | 30.376467 |
| decode tok/s | 36.719388 | 37.270475 | 37.131072 |
| decode steps | 84.1667 | 82.3333 | 82.6250 |
| mean step wall | 166.0018 ms | 167.0295 ms | 167.4374 ms |
| acceptance | 0.769123 | 0.783078 | 0.776673 |
| phase1 submit/request | 336.17 | **164.33** | **164.92** |
| publication/request | 7727.50 | **7467.42** | **7548.50** |
| prefetch wait/request | 55.39 ms | **52.86 ms** | **53.23 ms** |
| verify forward | 11.1413 ms | **10.9126 ms** | 11.1599 ms |

两轮都在 ±2% 噪声带内，因此按门禁完成复验；两轮相对同一最近 control 同方向改善，逐请求
候选更快均为 14/24。两轮候选合并为 26.959701 ms/token，相对同日两次 taskset control
合并值 27.489272 改善 1.93%。相对 B7 budget4，两轮分别改善 2.05%、1.56%。机制上 phase1
submit 稳定减半，publication 和 prefetch wait 两轮都降到 control 以下，与 TPOT 方向一致。
Config、preset/CLI/runtime 接线、recent/frequency 两条 selector 路径及 B4 cache lifecycle
定向回归为 `61 passed, 3 subtests passed`，脚本语法检查通过。

结果目录：

- `results/opt/swport_b7_budget2_20260827/`；
- `results/opt/swport_b7_budget2_repeat_20260827/`。

决定：**retained**。实现、边界、测试和 fallback 命令见
[`20260827_b7_recent_phase1_budget2.md`](20260827_b7_recent_phase1_budget2.md)。

### B7b：recent-verify phase1，budget1

来源：`7c5e139 perf(prefetch): retain recent phase1 budget one`，依赖 B7a。

本项无需新 runtime 实现，只在两次实验中用
`REFACTOR_PREDICTIVE_PHASE1_BUDGET=1` 覆盖 B7a 的本机 budget2；recent selector、B2、B4、
taskset 和其余固定口径完全不变。两轮都确认 summary 中
`predictive_phase1_budget=1`、`predictive_phase1_recent_verify=true`，并通过 24/24 output
validation。

| 指标 | budget2 首轮 | budget1 首轮 | budget2 复验 | budget1 复验 |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 26.892673 | 26.916151（+0.09%） | 27.026729 | 26.791930（-0.87%） |
| TPOT p50 | 26.820262 | 26.575499 | 26.818988 | 26.810368 |
| TPOT p90 | 28.745765 | 29.130240 | 29.311641 | 28.814086 |
| TPOT p99 | 29.261423 | 31.049073 | 30.376467 | 29.844053 |
| decode tok/s | 37.270475 | 37.314212 | 37.131072 | 37.432947 |
| decode steps | 82.3333 | 83.0000 | 82.6250 | 82.3750 |
| mean step wall | 167.0295 ms | 165.9193 ms | 167.4374 ms | 166.5704 ms |
| acceptance | 0.783078 | 0.779425 | 0.776673 | 0.782079 |
| phase1 submit/request | 164.33 | **82.75** | 164.92 | **82.33** |
| publication/request | 7467.42 | 7440.71 | 7548.50 | 7435.96 |
| prefetch wait/request | 52.86 ms | 53.17 ms | 53.23 ms | 50.47 ms |
| verify forward | 10.9126 ms | 11.0301 ms | 11.1599 ms | 10.5618 ms |
| CPU routes/request | 24853.67 | 24500.17 | 24479.92 | 24740.38 |

逐请求配对的 budget1 mean delta 为 +0.023478、-0.234799 ms/token，中位 delta 为
-0.1019、-0.3811 ms/token，候选更快数为 14/24、13/24。虽然 budget1 确实把 phase1
submit 再减半，但两个完整 TPOT 对照方向相反，首轮高分位也明显变差；按 ±2% 门禁不能用
其中较好的一轮覆盖稳定复现的 budget2。

结果目录：

- `results/opt/swport_b7_budget1_20260827/`；
- `results/opt/swport_b7_budget1_repeat_20260827/`。

决定：**fallback**。本机 preset 和脚本保持 budget2；没有 budget1 专属 runtime 代码、测试
或开关需要保留，实验环境覆盖已移除。`predictive_phase1_budget` 字段属于 B7a 的显式 fallback
能力，不能误记为 B7b 残留。

### B7c：在 B7a 上复测 ghost8

来源：`1bb2588 perf(cache): protect short-term expert reloads`。B6 已在 B2+B4 上回退该项；
B7a 把 phase1 submit 减半，可能改变 ghost8 曾引入的 publication/cache 竞争，所以将其作为
依赖项重新实现并跑两次配对实验，而不是直接沿用 B6 结论。

临时实现与 B6 相同：记录 expert eviction step，在 8-step 窗口内优先保护刚被驱逐又加载的
expert，并暴露 hit、victim avoided、safety-valve profile；其余保持最终 B7a setting。

| 指标 | B7a 首轮 | ghost8 首轮 | B7a 复验 | ghost8 复验 |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 26.892673 | **27.277941（+1.43%）** | 27.026729 | **27.480887（+1.68%）** |
| TPOT p50 | 26.820262 | 27.696576 | 26.818988 | 27.670541 |
| TPOT p90 | 28.745765 | 29.231569 | 29.311641 | 30.196435 |
| TPOT p99 | 29.261423 | 30.038858 | 30.376467 | 30.721353 |
| decode tok/s | 37.270475 | 36.8172 | 37.131072 | 36.5553 |
| decode steps | 82.3333 | 83.2500 | 82.6250 | 83.5417 |
| mean step wall | 167.0295 ms | 167.6360 ms | 167.4374 ms | 168.4071 ms |
| acceptance | 0.783078 | 0.777120 | 0.776673 | 0.773840 |
| phase1 submit/request | 164.33 | 166.17 | 164.92 | 167.00 |
| ghost hit/request | 0 | 1192.79 | 0 | 1288.21 |
| victim avoided/request | 0 | 958.13 | 0 | 1029.75 |
| safety valve/request | 0 | 0 | 0 | 0 |
| publication/request | 7467.42 | 7587.67 | 7548.50 | 7586.13 |
| prefetch wait/request | 52.86 ms | 56.21 ms | 53.23 ms | 56.38 ms |
| verify forward | 10.9126 ms | 11.5497 ms | 11.1599 ms | 11.8179 ms |
| CPU routes/request | 24853.67 | 24849.33 | 24479.92 | 24500.79 |

ghost 机制在两轮都稳定命中且没有 safety-valve 干扰，但逐请求候选更快数只有 10/24、8/24，
paired median delta 为 +0.08594、+0.73722 ms/token。两轮 B7a 合并为 26.959701，ghost8
合并为 27.379414 ms/token，整体回退 1.56%；prefetch wait、verify forward、step wall 也都
同方向恶化。B7a 减少 phase1 churn 后，短期驻留保护仍没有转化为端到端收益。

结果目录：

- `results/opt/swport_b7_budget2_ghost8_20260827/`；
- `results/opt/swport_b7_budget2_ghost8_repeat_20260827/`。

决定：**fallback**。临时 Config、runtime、CLI/script、profile 和测试修改已全部撤销；仓库
生产与测试路径没有 ghost/short-term protection 符号。撤销后的保留组合定向回归为
`61 passed, 3 subtests passed`，脚本语法检查通过。

### B8：legacy llamafile mask fast paths

来源：

- `296cf59 perf(moe): skip unused legacy mask copies`；
- `cd2cb06 perf(moe): reuse verify CPU route masks`。

这两项不能按“通用 MoE 优化”迁移。第一项只在 `_legacy_llamafile=true` 时跳过 legacy
`MOEConfig` 从未消费的 128-bool host-mask refresh；native `avx2_bf16` 把该 host mask
指针交给 CPU kernel，删除 copy 会破坏 cache route 语义。第二项同样只让 legacy
`_cpu_topk_ids()` 复用 verify plan 的 `cpu_route_mask`；native backend 仍必须由自己的
config 消费完整 GPU expert mask。故当前固定主路径 `avx2_bf16` 应用来源 diff 后不会获得
任何性能行为变化。

按预先约定，只有本机 llamafile 能作为 single-weight 后端运行且胜过 AVX2，才进入代码
迁移。检查两份与当前 Python 3.12 ABI 兼容的扩展：

- `/home/linke/ktransformers/build/lib.linux-x86_64-cpython-312/`；
- `/home/linke/miniconda3/envs/ktransformers/lib/python3.12/site-packages/`。

它们都能加载 `cpuinfer_ext.moe.MOE`，但都只有 `load_weights`，没有 single-weight 必需的
`MOE.get_weight_ptrs()`。当前 runtime 在 `kt_single_weight=true` 时会因此 fail fast；显式
关闭该选项会恢复 CPUInfer native buffer 与 raw CPU expert pool 两份权重，已偏离本轮
single-weight 不变量，不能用其 benchmark 为 B8 背书。本机另有 Python 3.11 扩展，与当前
Python 3.12 环境 ABI 不兼容。

决定：**skipped / fallback**。前置条件不成立，且主路径无收益面；没有临时 runtime 修改
需要保留或回退，不运行无意义的 24-request TPOT，不创建独立实现文档。若未来给
cpuinfer_ext 应用仓库内 `patches/ktransformers-single-weight.patch` 并重编译，应先单独做
llamafile BF16/F16 对 avx2_bf16 的同权重、同 NUMA、同 qlen bucket kernel 对照；只有胜出
后才重新打开这两项，而不能直接照搬 3080 / Cascade Lake 的 F16 结论。

### S1：本机 CPU affinity setting

B0 启动时的通用 warning 建议解除外层 `taskset`，因此在全部来源候选完成后把它作为独立
settings 候选测量。实验临时让 `scripts/refactor_baseline.sh` 接受空 `REFACTOR_CPU_LIST`，
同时两组都显式传 `--kt-numa-nodes 1`；这样唯一变量是进程 affinity，不会让无 taskset
候选因为默认排序而换到 NUMA node0。其余保持 B2+B4、fusion=true 和固定 24-request 口径。

按 ±2% 门禁完成 control--candidate--candidate--control 夹心：

| 指标 | taskset control 1 | no-taskset 1 | no-taskset 2 | taskset control 2 |
|:---|---:|---:|---:|---:|
| ok / samples | 24 / 24 | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 27.667480 | 28.022961 (**+1.29%**) | 27.994408 (**+2.50% vs control 2**) | 27.311064 |
| TPOT p50 | 27.704980 | 27.900166 | 28.153608 | 27.045790 |
| TPOT p90 | 30.276583 | 30.120086 | 30.233129 | 28.864197 |
| TPOT p99 | 31.053680 | 32.268532 | 31.665482 | 31.284412 |
| decode tok/s | 36.285440 | 35.812970 | 35.879544 | 36.719388 |
| decode steps | 83.8333 | 84.8333 | 83.4167 | 84.1667 |
| mean step wall | 168.8968 ms | 168.8827 ms | 171.7705 ms | 166.0018 ms |
| acceptance | 0.770207 | 0.758981 | 0.774811 | 0.769123 |
| verify forward | 11.1782 ms | 11.0766 ms | 11.4819 ms | 11.1413 ms |

两次 taskset control 均值为 27.489272，两次无 taskset 候选均值为 28.008684 ms/token，
候选 pooled 回退 **1.89%**。逐请求配对候选更快数分别为 11/24、5/24，mean delta 为
+0.355480、+0.683344 ms/token，中位 delta 为 +0.072104、+0.630006 ms/token；两组均为
同方向回退。

启动机制也没有支持 warning 的泛化结论。两种 affinity 下 CPUInfer 都报告部分 node1 core
lookup 失败并发生 `alloc from other numa`；第二次无 taskset 运行最后 8 层还报告创建在
NUMA 0，而后置 taskset control 的 48 层都报告 NUMA 1。完整 TPOT 更没有复现 warning 所称
的 7--10x taskset 回退。

结果目录：

- `results/opt/swport_s1_affinity_control_20260827/`；
- `results/opt/swport_s2_no_taskset_20260827/`；
- `results/opt/swport_s2_no_taskset_repeat_20260827/`；
- `results/opt/swport_s1_affinity_control_repeat_20260827/`。

决定：**fallback**。本机推荐继续使用原 `taskset 64-96`；临时的空 affinity 和显式 NUMA
脚本接线已完整撤销。warning 只能视为要求实测的诊断提示，不能覆盖本机两轮完整 TPOT
证据。

### S2：最终本机推荐 settings

来源候选与 affinity A/B 全部结束后，只把有正收益证据的 B2、B4、B7a 合入本机 scoring
configuration：

- `k12_transfer_step`：dynamic K≤12、segment12、cache ratio 0.3125、vpb4；
- RTX 4090 GPU2，`taskset 64-96`；
- CPUInfer `avx2_bf16`、16 threads、单 pool；
- B2 production-off consumption diagnostics 自动跳过；
- B4 `fused_cache_lut_updates=true`；
- B7a `predictive_phase1_recent_verify=true`、`predictive_phase1_budget=2`；
- B1/B3/B5/B6、B7 budget4、B7b budget1 和 B7c ghost8 均未进入最终 preset，B8 不适用；
- standard sampling、single-weight、active v3 verify model 和 verify buckets
  `5,7,8,9,10,11,12,13` 不变。

实现上不修改通用 `Config.fused_cache_lut_updates=False`、
`Config.predictive_phase1_recent_verify=False` 和 budget4，避免未经测量的 GPU/调用方静默
改变路径；只给明确命名为 Local 4090 evaluation default 的 `k12_transfer_step` preset
设置 fusion=true、recent=true、budget2，脚本本机默认保持相同。最终推荐命令因此不再需要
隐藏的环境变量：

```bash
REFACTOR_BASELINE_OUT_ROOT=results/opt/<run> \
  bash scripts/refactor_baseline.sh k12
```

需要诊断或回退时使用：

```bash
REFACTOR_FUSED_CACHE_LUT_UPDATES=false \
REFACTOR_PREDICTIVE_PHASE1_RECENT_VERIFY=false \
REFACTOR_PREDICTIVE_PHASE1_BUDGET=4 \
  REFACTOR_BASELINE_OUT_ROOT=results/opt/<run> \
  bash scripts/refactor_baseline.sh k12
```

决定：**retained**。preset 的性能依据为 B4 两轮强收益、B7a 两轮同方向收益，以及 S1 对
affinity 的两轮反证；新增 parser 测试同时锁定两个保留开关的默认开启和显式 fallback。

## 6. 终验与交付状态

最终净保留项只有三项：

| 项目 | 实现提交 | 独立实现文档 |
|:---|:---|:---|
| B2 production-off consumption gate | `e7248f8` | [`20260826_b2_skip_production_verify_consumption.md`](20260826_b2_skip_production_verify_consumption.md) |
| B4 fused cache LUT update | `c9a52a2`；本机 preset 收口 `7697a66` | [`20260826_b4_fused_cache_lut_updates.md`](20260826_b4_fused_cache_lut_updates.md) |
| B7a recent phase1 budget2 | `24d7436` | [`20260827_b7_recent_phase1_budget2.md`](20260827_b7_recent_phase1_budget2.md) |

所有 fallback/skip 都只有过程文档提交，且对应候选运行时代码已撤销：B1 `a366f54`、B3
`91f3c0b`、B5 `3b3e038`、B6 `ca31eb0`、B7 budget4 `e34dc09`、B8 `1528873`、S1
`000a4d2`、B7b `c1160ea`、B7c `73865a4`。完整来源覆盖审计为 `5fd4e73`。

从 campaign 起点 `3a6caba` 到最终 HEAD 的 production 净 diff 已逐文件复核，只包含上述
B2/B4/B7a、它们的 Config/CLI/runtime 接线、本机 preset/runner 默认和对应测试；不存在
B1/B3/B5/B6/B7b/B7c/B8/S1 的 runtime 或 setting 残留。通用 Config 仍为 fusion=false、
recent=false、budget4，只有 Local 4090 `k12_transfer_step` 与本机脚本采用
fusion=true、recent=true、budget2。

最终定向测试命令覆盖 segmented/non-segmented consumption enqueue、profile-on fallback、
recent/frequency selector、preset/manual fallback、CUDA/CPU cache lifecycle、Triton 动态索引
和 loader 接线：

```bash
bash -n scripts/refactor_baseline.sh
CUDA_VISIBLE_DEVICES=2 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_prefetch_runtime.py \
  tests/test_verify_feedback.py \
  tests/test_verify_segment_graph.py::TestEnqueueVerifySegmentMetadata \
  tests/test_model_runner_prefetch.py \
  tests/test_predictive_prefetch.py \
  tests/test_config_predictive_prefetch.py \
  tests/test_eval_tpot_config.py \
  tests/test_cache_lut.py \
  tests/test_expert_cache_staging.py \
  tests/test_draft_reroute_profile.py
```

结果：`82 passed, 3 subtests passed`，脚本语法检查通过。43/43 source commit hash 覆盖
检查为 0 missing，所有正式 TPOT 候选均为 24/24、固定 512 output tokens 且 validation
通过。分支 `opt/single-weight-port-4090` 至此完成迁移与本机 settings 收敛。
