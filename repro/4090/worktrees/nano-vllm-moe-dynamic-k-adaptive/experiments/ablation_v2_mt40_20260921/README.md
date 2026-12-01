# V2: zero-cache Offload → Graph → uniform cache/draft → reroute → updater/profile → Dynamic K

运行入口（GPU1，CPU0–63，NUMA0，串行，30分钟低频监控）：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python experiments/ablation_v2_mt40_20260921/run.py \
  --output results/ablation_v2_mt40_20260921 --detach
```

`--prepare-only` 不运行 GPU：校准前检查12档配置；校准后冻结完整计划。
完整流程：独立 ShareGPT64×128 profile → 冻结配置/输入/哈希 → 12档短烟测 → 12档各40×512正式测量 → 审计、CSV、Markdown、PNG/PDF/SVG。
异常会保留现场并停止，不静默降级。成功档位可跳过；重试前必须确认旧进程已退出，归档失败目录与 launch.json。源码变化不能混入冻结后的正式实验。

| 档位 | Routed GPU cache | 增量 |
| --- | --- | --- |
| A0 | 0，全部 routed top-k CPU | eager；shared/dense/attention/router等非 routed 参数 GPU |
| A1 | 0 | 标准 decode CUDA Graph |
| A2 | 每 MoE 层42 | cache-only draft，drop_miss，K4，draft/verify Graph |
| A3 | 每 MoE 层42 | Qwen entropy_cache_bias / DeepSeek round_robin |
| A4 | profile非均匀，同预算 | 完整 updater + cost calibration + 分层容量 |
| A5 | 同A4 | 当前 Dynamic K：Qwen1–9、DeepSeek3–6 |

A1→A2 和 A3→A4 均为联合增量，不分别归因。仅 A4 引入按 profile 分层设置容量；Qwen 的初始频率排序在 A2–A5 保留，DeepSeek 初始ID排序不变。
原模型默认配置不改，`heterogeneous_slots_per_layer=0` 仍表示满缓存；真正零缓存使用新开关 `heterogeneous_gpu_cache_enabled=False`。
Zero-cache 支持 eager/graph，长 prefill 经 KT CPU 分块，不分配 routed GPU fallback/staging 权重。

ShareGPT 选择首64条非空、归一化去重的 first-human 提示（含BOS最多1024token），排除全部MT-Bench原文/格式化提示精确重合。
每条greedy128输出；只记录原始top-k的127个decode步，滑窗2/4/6/8/10/12/14/16，窗口不跨请求。
CSV逻辑0–25映射DeepSeek物理1–26，不含dense0；不生成reroute artifact。复用现有分配器，4个目标桶、ratio2，整数预算修正可能增加最终不同容量数，实际容量必须非均匀且总计1092。

质量不要求与Offload逐token一致。长度、数值、trace、权重检查仅验证运行完整性；自动重复告警不等于judge质量分。原始文本完整保存，报告不声称单次结果统计显著。
