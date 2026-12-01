# Qwen auto Prefetch OFF / ON pipeline 实测

实验日期：2026-09-11（UTC）。仓库基线：`81c4590`，分支
`research/model-free-dynamic-k`。GPU：RTX 4090 #0；模型：
`/data1/models/Qwen3-30B-A3B`。本目录集中保存本次新增文件、独立绘图依赖、
失败记录、采集数据和复现入口。

实验已完成：OFF / ON 均生成 64 tokens，采集、配置校验、事件边界检查与绘图通过。
两侧图片已检查，无文字遮挡或裁切。

| 第 3 轮指标 | Prefetch OFF | Prefetch ON |
|---|---:|---:|
| 轮次时长（ms） | 77.152 | 82.450 |
| 实际 draft / verify 次数 | 1 / 1 | 1 / 1 |
| Draft 执行包络（ms） | 13.780 | 15.417 |
| Verify 执行包络（ms） | 62.938 | 66.141 |
| H2D 事件数 | 0 | 27 |
| H2D 区间并集（ms） | 0 | 10.191 |
| H2D 与 GPU 执行包络重叠（ms） | 0 | 10.191 |
| 整次请求采集的 speculative rounds | 33 | 24 |
| 实际分配的 KV blocks | 93 | 52 |

所选轮次 ON 比 OFF 长 6.87%，未展示单轮加速；实测观察到 27 次 H2D 的区间
全部落在 GPU 执行包络内，其中约 0.833 ms 与 draft、9.358 ms 与 verify 重叠。
这说明所采集轮次存在传输与执行包络的重叠，不证明同一时刻 GPU kernel 一直忙碌。
两侧生成 token 序列不同，不能把时长差异直接作为同路由的因果性能结论。

正式图：[OFF PNG](output_auto_cpu/figure_off.png) / [ON PNG](output_auto_cpu/figure_on.png)，
[OFF PDF](output_auto_cpu/figure_off.pdf) / [ON PDF](output_auto_cpu/figure_on.pdf)，
[OFF SVG](output_auto_cpu/figure_off.svg) / [ON SVG](output_auto_cpu/figure_on.svg)。
画图输入为 [pipeline.json](output_auto_cpu/pipeline.json)，`synthetic=false`。
原始事件、输出 token 与完整运行配置保存在
[off.json](output_auto_cpu/off.json) / [on.json](output_auto_cpu/on.json)，
指标与校验结果保存在 [analysis.json](output_auto_cpu/analysis.json)。

## 模型配置与入口修正

使用 `configs/models/qwen3-30b-a3b.toml` 的当前 `auto` 配置，保留全部 57 个
profile 参数；OFF 唯一不同的 profile 参数是 `spec_enable_prefetch=False`。
保留动态 K≤9、`model_free_boundary`、acceptance predictor、40 slots 的
profile-weighted 专家缓存、predictive 预取、CUDA Graph 和 0.99 显存预算。
本次采用默认动态 K，实际 draft 次数由模型决定。

实验入口与仓库已有单请求 benchmark 对齐：`max_num_seqs=1`，并显式设置
`cpu_expert_execution_enabled=True`。后者是当前 `auto` 配置遗漏的执行标志，
不是新选择的专家策略。Qwen profile 虽然选择了 `kt_direct`，当前配置解析仍让
这个标为 derived 的字段保持 False；成功 benchmark 的
`benchmarks/eval_tpot/runtime.py` 则显式传 True。完整差异保存于
[benchmark_comparison.json](benchmark_comparison.json)。

`nanovllm/engine/model_runner.py` 根据该字段选择 fallback 缓冲：False 分配
128 个专家，True 使用单专家暂存。按 Qwen BF16 权重形状，二者分别为
1152 MiB / 9 MiB，权重缓冲相差 1143 MiB。此前默认 ON 在 KV cache 分配阶段
报告 `available_bytes=-142991523`，不是采集 hook 或预取传输运行中的 OOM。
可扩展分配器重试得到相同错误。补齐执行标志后，ON 成功分配 52 个 KV blocks
并完成完整请求，验证了该入口差异。修正仅位于本目录
[run_auto.py](run_auto.py)，可查看 [CPU 标志修正补丁](cpu_execution_fix.patch)。

不更改仓库配置文件或引擎源码。最终入口没有额外容量、显存比例或分配器覆盖。
原始运行脚本和文档备份于 `source_snapshot/`，交付包原文件及其 SHA256SUMS 保持一致。
两侧最终 `resolved_config` 仅 `spec_enable_prefetch` 和运行时派生的 KV block 数不同。

## 采集口径

OFF / ON 通过两个独立子进程顺序运行。两侧使用同一个 38-token prompt、
seed=42、temperature=0、ignore_eos=True，生成 64 tokens。选择编号为 2 的
第 3 个 speculative round；初始化、prefill 和前两轮不进入图的时间窗口。
所选轮次事先确定，不按结果挑选。

CUDA Event 记录 draft / verify 执行包络和专家 H2D 调用区间；CPU 行记录
metadata worker、预取发布和 eager CPU forward 的主机调用区间。CPU Graph 内的
C++ callback 不经过 Python hook，因此 CPU 行不代表全部 CPU 专家工作。
GPU / H2D 包络包含依赖等待和发射间隙，不是 kernel / DMA busy time。
动态 K、缓存状态和路由可能不同，单轮时长不能直接解释为无采集开销的 TPOT 加速。

## 复现与回退

在仓库根目录执行；默认创建新的输出目录：

```bash
bash experiments/prefetch_pipeline/runs/20260911_0218/reproduce.sh
```

`reproduce.sh` 使用本目录 `.venv`，继承已有 `nano_moe_refactor` 的模型环境，
绘图库单独安装在 `.venv` 中，没有修改已有 Conda 环境。包版本保存于
[environment.txt](environment.txt)，安装记录为 `dependency_install.log`。

重新分析或绘图：

```bash
RUN=experiments/prefetch_pipeline/runs/20260911_0218
"$RUN/.venv/bin/python" "$RUN/analyze.py" "$RUN/output_auto_cpu/pipeline.json"
"$RUN/.venv/bin/python" "$RUN/source_snapshot/files/scripts/prefetch_pipeline/plot.py" \
  --input "$RUN/output_auto_cpu/pipeline.json" --output "$RUN/output_auto_cpu/figure"
```

回退本次工作只需删除 `experiments/prefetch_pipeline/runs/20260911_0218/`。
该操作会一并删除本次结果、失败日志与独立依赖；原始实验包和仓库代码保持原状。

## 留档的未采用尝试

| 目录 | 结果 |
|---|---|
| `output/` | 原交付入口固定 K=4；默认 512 并发容量在预热阶段 OOM |
| `output_capacity512/` | 容量设为 512；OFF 在 CUDA Graph capture 阶段 OOM |
| `output_capacity512_mem094/` | 0.94 显存预算；OFF 完成，切回默认配置时中止，未作为结果 |
| `output_auto/` | 默认动态 K，单请求；OFF 完成，ON 的 KV cache 预算为负 |
| `output_auto_allocator/` | 增加 expandable_segments；ON 重现相同 KV cache 错误 |
| `output_auto_cpu/` | 对齐 benchmark 的 CPU 执行标志；OFF / ON 均成功，最终实测结果 |

这些失败/中止尝试与最终对照分开保留，没有混合成 `pipeline.json`。
完整运行沿革、参数和初始文件哈希见 [provenance.json](provenance.json)。
