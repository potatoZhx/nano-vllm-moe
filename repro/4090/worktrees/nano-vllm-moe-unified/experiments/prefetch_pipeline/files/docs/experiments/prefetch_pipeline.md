# 5.3.3：单轮 Prefetch ON/OFF pipeline

目标是展示实际执行顺序和大致重叠，不做 kernel 级精确归因，也不修改预取机制。
此补丁只新增实验脚本、绘图脚本及文档；不修改 `nanovllm/`。实验进程在模型初始化和
CUDA Graph capture 完成后临时包装几个方法，退出后不影响正常运行。

## 应用补丁

补丁基于 4090 仓库 `8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27` 核对。
将 `prefetch_pipeline.patch` 复制到服务器后：

```bash
cd /home/linke/nano-vllm-moe-unified
git apply --check /path/to/prefetch_pipeline.patch
git apply /path/to/prefetch_pipeline.patch
```

仅添加 `scripts/prefetch_pipeline/` 和本说明。无需安装 Nsight。
脚本运行依赖仓库现有模型环境；绘图另需 matplotlib。

## 运行与收集

在仓库根目录执行，下例使用一张空闲 GPU（按实际情况选择编号）：

```bash
CUDA_VISIBLE_DEVICES=0 \
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/prefetch_pipeline/run.py \
  --model /data1/models/Qwen3-30B-A3B \
  --config auto \
  --prompt-file scripts/prefetch_pipeline/prompt.txt \
  --k 4 --round-index 2 --output-tokens 64 \
  --output results/prefetch_pipeline_run01
```

父脚本顺序启动 OFF、ON 两个独立子进程，每个进程从同样的模型配置和 seed 开始。
默认选第 3 个 speculative round（编号从 0 开始），不会把模型初始化或 prefill 画进图。
前面的 decode rounds 自然运行，允许缓存正常演进；没有额外重置缓存或重放路由。
输出 token 数不足时脚本明确报错，不偷偷改选其他 round。

为了让图容易比较，两边均使用已有的固定 K 配置：`draft_stop_policy=none`，关闭
acceptance predictor，并将动态停止相关的 route cost mode / stop rule 设为
`shadow` / `first_increase`，以满足当前 auto profile 的配置校验。推理温度为 0，
ignore_eos 为 true。不会保证两侧的路由、接受 token 数完全一致，这是代表性 pipeline
对照而非严格的同路由因果性能实验。图里的 K 是配置上限，实际 draft 条数以采集为准。

除上述统一控制项和 `spec_enable_prefetch` 外，保留所选配置的缓存、预取策略、CPU
backend、CUDA Graph 等设置。当前 Qwen auto profile 是 predictive，而不是历史
论文的 dual_queue；脚本不擅自切换。若要复现论文设置，请通过 `--config` 和
`--overrides` 提供实际实验配置。例如为既有 dual_queue 设置准备 JSON：

```json
{
  "prefetch_runtime_kind": "dual_queue",
  "dual_queue_segment_size": 12,
  "spec_verify_miss_policy": "cpu"
}
```

保存为 `pipeline_overrides.json` 后添加 `--overrides pipeline_overrides.json`。
JSON 是 LLM keyword overrides。固定 K、单卡、prefetch 开关、无同步 profiling 等
控制项由脚本最终覆盖；实际值完整保存到每个结果的 `resolved_config`。
模型路径、专家缓存容量和 reroute artifact 应与自己的实验一致。

输出目录必须不存在，避免覆盖之前的结果。失败时检查 `off.log` / `on.log`；
新一轮尝试请使用新的目录。产物：

- `off.json` / `on.json`：所选 round、整次请求的原始事件、resolved config、生成结果。
- `pipeline.json`：画图唯一输入，包含两个 case。
- `commands.json`、`off.log`、`on.log`：复现命令及日志。

## 画图与填充数据

```bash
python scripts/prefetch_pipeline/plot.py \
  --input results/prefetch_pipeline_run01/pipeline.json \
  --output results/prefetch_pipeline_run01/figure

# 不需要 GPU、模型、torch 或 nanovllm，只需要 matplotlib
python scripts/prefetch_pipeline/plot.py \
  --demo --output results/prefetch_pipeline_demo/figure

# demo JSON 可以原封不动交给正式画图入口
python scripts/prefetch_pipeline/plot.py \
  --input results/prefetch_pipeline_demo/figure.json \
  --output results/prefetch_pipeline_demo/replot
```

每次独立输出 `figure_off.png/.pdf/.svg` 和 `figure_on.png/.pdf/.svg`，
尺寸均为 3.5 × 1.42 inch、共用时间尺度。GPU / PCIe / CPU 三轨保留完整方框；
Time (ms) 在横轴右端，不含标题、(a)/(b)、round/K、时长或脚注。
demo 额外输出相同 schema 的 JSON，在 JSON 中标注 synthetic，图内不印提示字。示例中 194 ms / 166 ms 只是填充值，不构成测量结果或预取加速结论。
蓝色 draft、青色 verify、橙色专家传输，沿用论文已有 muted palette。
两张图统一毫秒坐标；多个传输 stream 或 CPU 线程在对应行内分子轨。

## 时间口径与输出格式

使用 `torch.cuda.Event(enable_timing=True)`，在相应 stream 上记录开始/结束事件。
请求开始前建立共同 GPU 时钟原点；请求结束后统一同步并读取事件。
不在每层、每次拷贝、每轮之间新增同步。采集覆盖整个短请求，按所选 round 的
GPU 时间区间裁剪，因此来自前一轮、跨入当前轮的 H2D 也会保留。

- GPU：`run_draft`、`run_verify` 的主计算 stream 执行包络，包含内部依赖、
  CPU fallback 等造成的空隙，不等于纯 kernel busy time。
- Expert H2D：`begin_async_put_to_active/staging` 在实际传输 stream 上的区间；
  包括 gate_up/down 拷贝及中间的发射空隙，不声称是精确 DMA 占用率。
- CPU：主机 metadata worker、verify 前预取发布调用，以及 eager kt_direct forward
  的实际主机调用区间。host perf_counter 在请求前一次 GPU 同步后近似对齐；包括
  方法内部等待，不是纯 CPU busy time。CUDA Graph 内部的 C++ CPU expert callback
  不经过 Python forward，因此本版 CPU 行不包含那部分任务，不能据此统计所有 CPU
  expert 开销。图内不增加解释文字，此口径应在论文图注中说明。填充 CPU 条只用于排版。
- 未填充区域不做等待原因归因；GPU 包络本身仍可能包含 CPU fallback 等内部间隙。
- 不画 D2H，也不细分 attention/gate 或 accept。CPU 新增事件沿用 schema v1。
- 小事件有测量开销；这张图用于 pipeline 展示，不能据此直接报告无 profiler 的 TPOT。

输入结构（demo 和实测相同）：

```json
{
  "schema_version": 1,
  "synthetic": false,
  "cases": [{
    "mode": "off",
    "round_index": 2,
    "k": 4,
    "duration_ms": 190.0,
    "events": [{
      "lane": "compute",
      "kind": "draft",
      "round_id": 2,
      "stream_id": 123,
      "start_ms": 0.1,
      "end_ms": 20.0,
      "clipped": false
    }]
  }]
}
```

上面仅展示一个字段片段；完整输入必须同时有 off/on 两个 case 且各有 verify。
`lane` 为 compute / h2d / cpu，`kind` 为 draft / verify / expert_transfer / cpu_work；
CPU 额外包含 operation 和 timing_kind，stream_id 在 CPU 行表示线程 ID；H2D 额外含
layer_idx / expert_idx。`events` 时间相对于所选 round，单位 ms；`raw_events`
则相对于整次请求 GPU 原点，另包含 kind=round 的边界。跨边界事件 clipped=true。
staging reservation 可能没有有效 layer_idx（-1），不影响时间线。

采集范围是 rank 0、单卡，包装器只在此实验入口中安装。
发生异常时不会输出伪造的 pipeline；默认原始错误写入子进程日志。

## 论文建议

图注：Execution spans of one selected speculative round with prefetch disabled
and enabled. Both panels use the same time scale. GPU and PCIe bars represent
CUDA-event spans; CPU bars show instrumented host-call intervals.

示例图不能直接当实验图；实际运行后用 pipeline.json 替换即可。无需改画图脚本。
