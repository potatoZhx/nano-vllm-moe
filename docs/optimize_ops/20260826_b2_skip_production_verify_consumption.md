# Production-off 跳过 verify consumption 诊断（RTX 4090 迁移）

日期：2026-08-26

来源：`single-weight` commit `ac254df`

状态：**retained**

## 问题与适用性

每次 expert publication 都会维护 `_recent_published` 和
`_recent_published_source`。verify 最后一个 metadata item 随后调用
`record_verify_consumed()`，逐层遍历 active expert、查询 cache、按 source 累加消费计数，
最后扫描 TTL 并清理两张 map。

这些状态只出现在 profile 输出中。全仓调用链确认它们不参与 predictive candidate index、
admission/ranking、cache victim、transfer budget、sampling 或动态 draft length。因此
`single-weight` 的 production-off 优化仍适用于当前结构化分支；需要适配的是代码已拆到
`prefetcher/base.py`、segmented verify mixin 和非 segmented `model_runner.py` 三处。

## 本机适配设计

- `PrefetchRuntime` 新增 `_consumption_diagnostics_enabled`，仅在
  `engine_profile || spec_profile || transfer_aware_profile` 时开启；
- staging 和 direct-active 两条 publication 路径统一通过
  `_record_prefetch_residency_published()`，production-off 不再写两张 residency map；
- `record_verify_consumed()` 在 production-off 直接返回；
- segmented 与非 segmented verify enqueue 都只在该 gate 开启时设置
  `record_verify_consumed=True`，避免 metadata worker 进入无效扫描；
- 不复用已回退 B1 的 M3 gate，也不改变 metadata collect/observe 和 prefetch 行为。

benchmark 的 `--collect-profile true` 只在请求后读取已有 counters，不会打开 Config 的
`engine_profile` / `spec_profile` / `transfer_aware_profile`，因此固定 TPOT 口径仍走本优化的
production-off 路径。显式打开任一诊断 profile 时，原有 map、per-source counter、segment
counter 和 TTL 清理全部保留。

## 分析微基准

合成 48 层 verify metadata、每层 12 个 aggregated active experts；11 轮、每轮 200 次，
报告 ms/call 中位数：

| 路径 | median | min / max |
|:---|---:|---:|
| diagnostic-on 完整扫描 | 0.328166 ms | 0.327568 / 0.329663 ms |
| production-off 快速返回 | **0.000071 ms** | 0.000071 / 0.000099 ms |

该微基准只证明被移除的 Python 控制面工作，不替代真实请求验收。

## RTX 4090 端到端验收

固定设置：GPU2 RTX 4090、`taskset 64-96`、AVX2 BF16 t16、MMLU-Pro validation 前
24 条、seed 20260719、temperature 0.8、512 output tokens、K12 transfer-aware、segment12、
cache ratio 0.3125、vpb4。B1 已回退，所以直接前序仍为 B0。

| 指标 | B0 | B2 首轮 | B2 复验 |
|:---|---:|---:|---:|
| valid | 24 / 24 | 24 / 24 | 24 / 24 |
| TPOT mean | 29.648355 | **29.368890** (-0.94%) | **29.486508** (-0.55%) |
| TPOT p50 | 29.414935 | 29.072492 | 29.873863 |
| TPOT p90 | 32.164909 | 31.889041 | 31.658154 |
| TPOT p99 | 34.773001 | 33.084684 | 32.531609 |
| decode tok/s mean | 33.871927 | 34.180123 | 34.049656 |
| decode steps mean | 83.4167 | 83.2083 | 84.1667 |
| mean step wall | 182.2896 ms | 180.5416 ms | 179.0732 ms |
| acceptance | 0.770564 | 0.776100 | 0.768517 |
| consumption count/request | 24696.17 | **0** | **0** |

两轮改善都位于预设 ±2% 噪声带，故没有把单轮结果当成直接正收益。复验仍保持同方向，
两轮候选均值为 29.427699 ms/token，相对 B0 改善 0.74%；mean step wall 两轮分别改善
0.96% 和 1.76%。逐请求相对 B0 的候选更快数为 11/24 与 13/24，配对中位 delta 为
+0.520640 和 -0.047717 ms/token。temperature sampling 下两轮各 0/24 digest 匹配，属于
信息项；所有请求均固定生成 512 tokens 且 validation 通过。

结果目录：

- `results/opt/swport_b2_skip_consumption_20260826/`
- `results/opt/swport_b2_skip_consumption_repeat_20260826/`

## 测试

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_prefetch_runtime.py \
  tests/test_verify_feedback.py \
  tests/test_verify_segment_graph.py::TestEnqueueVerifySegmentMetadata \
  tests/test_model_runner_prefetch.py \
  tests/test_predictive_prefetch.py
```

结果：`40 passed, 3 subtests passed`。测试覆盖 production-off map 为空、三种显式 profile
均启用诊断、profile-on consumption/segment counter 保留，以及 segmented verify enqueue
的 production/profile 分流。

完整 `tests/test_verify_segment_graph.py` 仍有来源分支已经记录的 stale test：
`TestVerifySegmentReplay` 把 `runtime_meta_recorder=None`，却期待 metadata enqueue 两次。
仓库级测试另受归档测试导入期退出、已搬走脚本和硬编码旧模型路径影响；均未纳入本提交。

## 决定

**保留。** 两轮真实 workload 没有性能或正确性回归，方向一致小幅改善；同时机制计数证明
production 每请求不再执行约 2.47 万次 consumption 命中归因，合成扫描开销也被消除。
收益小于 2%，应解释为低风险控制面减负，而不是宣称稳定的 0.74% 端到端加速。
