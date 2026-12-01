# 逐轮接受数量、差距样本与 H2D 归属核查

这是对既有 `../results_with_wait/` 的离线分析，没有重新运行模型或改变原始测量文件。
所有 round 从 0 编号，例图均为完整 K=4、verify bucket=5。

## H2D 为什么集中在部分 segment

[新增提交/执行对照图](results/h2d_submission_vs_execution.png) 把主机图提交、GPU segment
实际执行包络、主机预取 API 提交、主线程权重 DMA、worker 权重 DMA 分开。
原图的 H2D 按**实际执行时间**放置，不能读成“仅向时间轴上这一段的专家做预取”。

round 2 的 verify 中，四次主线程 segment 边界预取都有实际权重拷贝。
每批 4 experts，即 8 次 DMA（每个 expert 为 6 MiB gate_up + 3 MiB down），共 36 MiB。
下表时间都相对 `run_verify` 开始：

| 主机提交位置 | 代码中的预取目标 | CPU 提交 API 包络 | 实际 DMA 包络 |
|---|---|---:|---:|
| S0 replay 后 | S1 | 4.183–4.811 ms | 4.525–5.958 ms |
| S1 replay 后 | S2 | 8.223–8.754 ms | 8.601–10.033 ms |
| S2 replay 后 | S3 | 12.430–12.935 ms | 12.801–14.233 ms |
| S3 replay 后 | S0 | 16.677–17.232 ms | 17.058–18.499 ms |

GPU S0 的执行包络为 **1.524–31.252 ms**，GPU S1 从 **31.261 ms** 才开始。
因此四批 DMA 全部发生在 GPU S0 窗口内，S1–S3 不需要各再出现一次对应的权重传输。
实现中 `graph.replay()` 负责异步提交，默认没有在每段后等待 GPU 执行完毕；
主机遍历 segment 边界会领先于 GPU 执行边界。

证据来自 Nsight `cudaMemcpyAsync` 与 DMA 的 correlation ID，并按主线程 ID 和
graph replay / 下一段 prefetch hook 的主机边界定位。目标 S1/S2/S3/S0 是依据
`nanovllm/engine/execution/cudagraph/verify.py` 中 `next_seg=(seg_idx+1)%num_segments`
及同步边界提交路径推导的，旧 trace 没有直接记录 target segment/expert ID。
主线程每个区间恰好包含 8 次上述尺寸的拷贝，和默认每边界最多 4 experts 一致。

大块 H2D 以外，S1–S3 各有约 **0.028 ms** 的 H2D（CPU expert 输出回传）。
它们分散为很短的拷贝，在 100 ms 以上的图幅中可能小于像素宽度，不能凭肉眼判断为零。
本次图的 H2D 合并了所有 H2D 来源，并未只显示 prefetch 权重。

draft 的路径也不是 GPU segment 开始后立即传一批：每段 replay 后先异步 offload
路由元数据，worker 等待 D2H 完成、收集数据、选候选后才提交权重 H2D。
`submit_draft_segment_indexed_prefetch()` 还会过滤 cached/pending/inflight，受预算、
可用 slot 和过期元数据限制，可以返回 0。round 2 的四次 draft 共记录了 **16 次**
segment metadata hook；D1 的四个 GPU segment 窗口内确实没有 H2D，但 D1 进入图前
约 0.57–1.28 ms 有 phase-1 权重 H2D。不能把图中空白解释为没有执行 segment hook。

旧 profile 没有逐批候选、skip reason 和 batch ID，因而**不能精确还原每一个 draft
空白段究竟因哪条过滤规则没有产生拷贝**。这里区分了可直接验证的时序和实现允许的原因。
全窗口 2030 条大块权重 H2D 各有唯一的运行时 `cudaMemcpyAsync` 对应（1015 对 6/3 MiB）。
这证明了记录之间的对应关系，不构成对一切 CUPTI 丢失可能性的绝对排除；原始报告中的
Nsight 采集边界诊断仍需保留，见上一份报告。

- [逐批提交与 DMA 时间 CSV](results/round2_verify_prefetch_batches.csv)
- [按实际 GPU segment 时间窗口统计的 H2D](results/round2_verify_h2d_by_execution_segment.csv)
- [逐条大块权重 H2D 与主机 API 对照](results/weight_h2d_events.csv)
- [draft 每段 H2D 时间](results/round2_draft_h2d_by_execution_segment.csv)
- [核查汇总](results/h2d_audit.json)

## 更大差距的例图

例子在看完数据后选择，用于观察机制；排除了首轮初始化影响和输出预算尾部。
全部候选组合在 [all_full_k4_pairs.csv](results/all_full_k4_pairs.csv)，避免只保留选中的样本。

| 样本 | OFF verify | ON verify | OFF CPU expert | ON CPU expert | 接受 draft 数 OFF/ON |
|---|---:|---:|---:|---:|---:|
| 同轮 round 13 | 112.253 ms | 56.598 ms | 93.822 ms | 26.008 ms | 4 / 0 |
| OFF round 13 / ON round 15，均全部接受 | 112.253 ms | 67.817 ms | 93.822 ms | 37.387 ms | 4 / 4 |
| OFF round 16 / ON round 12，相同已提交上下文 | 101.027 ms | 75.456 ms | 82.612 ms | 47.545 ms | 1 / 4 |

- [同轮 round 13 的完整轮次](results/largest_same_round_full.png)及[verify 放大](results/largest_same_round_verify_gap.png)。
  整轮 175.263 / 129.975 ms，但实际新增 token 为 5 / 1，不能仅凭该轮墙钟时间宣称吞吐更好。
- [两侧均接受 4 个 draft token 的跨轮图](results/largest_all_accepted_verify_gap.png)：
  verify 减少 39.59%，CPU expert 减少 60.15%；上下文和 cache 状态不同。
- [相同已提交上下文的跨轮图](results/largest_identical_context_verify_gap.png)：
  上下文长度 88，token 内容逐项一致；verify 减少 25.31%，CPU expert 减少 42.45%。
  两侧生成的 draft 不同，接受数也不同，未冻结整条路由轨迹。
- [所有轮次的 verify/CPU 时间及接受数图](results/round_acceptance.png)。

## 是否记录每轮接受数量

引擎内部 `SpecEngine._step_traces` 会记录 `accepted_draft_tokens`，但原始实验 runner
没有把这份 engine trace 导出到磁盘，`off.json/on.json` 中没有独立接受数列。
已利用其保存的每轮 verify 前 `context_token_ids`、`draft_count` 和最终输出恢复全部轮次。

计算方法：当前 verify 上下文去掉本轮 draft 得到 `base`；下一轮同样去掉 draft 得到
本轮提交后的 `after`；末轮使用最终输出。引擎提交规则为
`after = base + accepted_draft + [next_token]`，因此接受数量为 `len(after)-len(base)-1`。
同时逐 token 验证了上下文前缀、接受的 draft 前缀与最终输出；确认 ignore_eos=True，
每轮 K 已按剩余预算减 1 裁剪，提交阶段没有再次截掉接受 token。

| 全部轮次（含尾部） | OFF | ON |
|---|---:|---:|
| verify 轮数 | 21 | 17 |
| 提议 draft token | 79 | 65 |
| 接受 draft token | 42 | 46 |
| 接受比例 | 53.16% | 70.77% |
| 每轮平均接受 draft token | 2.000 | 2.706 |

每轮另有 1 个 verify 产生的 next token；该 token 未计入 accepted draft 数。
总输出分别满足 `1 个 prefill token + 42 + 21 = 64` 和 `1 + 46 + 17 = 64`。
这两份保存的 profile 的最终 64-token 输出逐项相同；同 round index 的起始上下文
仍可能不同，因为每轮提交的 token 数不同。

- [OFF 逐轮接受数量](results/off_round_acceptance.csv) / [ON 逐轮接受数量](results/on_round_acceptance.csv)
- [完整接受数与 token 校验结果](results/acceptance.json)
- [样本筛选结果](results/selected_pairs.json)

## 复现离线分析

```bash
cd /home/linke/nano-vllm-moe-unified
experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python \
  experiments/prefetch_pipeline/profile_k4_20260911_0332/round_analysis_20260911_0929/analyze_rounds.py
experiments/prefetch_pipeline/runs/20260911_0218/.venv/bin/python \
  experiments/prefetch_pipeline/profile_k4_20260911_0332/round_analysis_20260911_0929/h2d_audit.py
```

SQLite 以只读模式打开，原始 profile 脚本、报告及其 SHA256 清单没有修改。
新增文件完全位于本子目录，删除或移走本目录即可回退。
