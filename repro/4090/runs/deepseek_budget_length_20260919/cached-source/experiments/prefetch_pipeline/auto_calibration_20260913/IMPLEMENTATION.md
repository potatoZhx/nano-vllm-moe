**成本校准与边界调度的实现**

本次针对 `PredictivePrefetchRuntime + predictive_next_segment`。旧的 dual-queue 有 warmup/EMA 预算实现，但该实现不参与当前 cyclic 路径；旧 `prefetch_verify_layer` 与 TPOT draft-stop 控制器也不是这个路径的逐段预取 DDL 控制器。

启用 `cost_auto_calibrate` 后，LLM 初始化在模型加载和 CUDA graphs 捕获完成后，自动执行独立于用户请求计时的校准。调用方不需要手填本机传输带宽或 draft/verify 毫秒值。

- 传输：从首部、中部、尾部层选择实际 CPU expert weights，经配置的 packed/unpacked 路径复制；各丢弃首次样本，保留 7 次 CUDA Event 样本，取中位带宽。临时目标不会修改活动 cache。另测 D2D 权重发布复制和主机 enqueue 成本。
- 段时间：在真实 draft/verify graph replay 外记录 CUDA Event，按 `(phase, bucket, source segment)` 分组，warmup 丢弃首个观测后取中位数。verify 的 CPU experts 等待属于实际 graph 执行成本，会自然计入。
- TPOT 成本：以三个通用 warmup 提示词，对本次最大 K 能使用的 verify shapes 执行完整 speculative rounds。每 shape 至少 3 次，verify 系统先验排除首次观测；draft 完整调用成本保存中位数。完整 draft 调用与单 segment 时间是不同指标。
- Route cost model：启用 model-free route 信号时，warmup 期间训练现有 bucket route cost ensemble；保存其硬件成本先验。每个用户请求从该先验开始继续在线学习，接受率和语义历史仍独立重置。关闭 predictor 的固定 K=4 性能实验不会伪造 route cost model 样本；另以真实 Dynamic K 配置验证它得到非零 warmup 观测。

成本及样本数量保存在 `llm.cost_calibration`；实验 `result.json` 同时保存它和完整 resolved config。`cost_auto_calibrate` 只对当前使用的成本模型建立运行时先验，不重训外部提供的接受率预测器，也不替换未启用的历史 v2/v3 外部模型文件。

**在线预算**

`predictive_dynamic_budget` 通过 EMA 更新实际 source segment 时间，alpha 默认为 0.2，保持每个 verify bucket 独立。预算按 source 的可重叠计算时间计算，而非按目标段时长或主机提前排队的时刻计算。

```text
T = source segment 的 warmup 中位时间 / 后续在线 EMA
r = draft 或 verify 的安全比例
t_h2d = 实测每专家 H2D 成本
t_publish = 实测每专家 D2D 发布复制成本

H2D 时间预算 = r × T × t_h2d / (t_h2d + t_publish)
可接纳量约为 floor(r × T / (t_h2d + t_publish))
```

主机 enqueue 样本被记录用于诊断；它与设备执行有重叠，不将其总和再当作独立设备串行成本加到公式里。发布成本是每专家收费，不是整个 batch 只扣一次。候选仍必须通过实际 resident/pending/slot 检查，并受数量、inflight 与每层 staging 容量约束。动态预算下保持 iterator 懒消费，但不再先截断 top-N；预约失败后可以继续寻找候选补足成功提交数。

这是一段 ahead 的预测准入预算，并非可抢占的硬实时 deadline；已提交的 CUDA DMA 不会因随后发现窗口变短而被取消。实验通过 TPOT 来接受或回退参数，不以传输占用率最大为目标。

**实际设备边界**

`predictive_segment_fence` 在 compute stream 上完成上一段及当前目标权重的安全 publication 排队后记录边界 event。transfer streams 等待此 event，因此未来主机边界即使已经 enqueue，也不能在较早 GPU segment 内开始其 H2D。

同时启用目标段 publication wait：主机可能还看不到 H2D 已完成，但可以为目标段排入 `wait(H2D ready) → D2D → LUT → graph`。不能只加 transfer fence 而继续依赖 host `ready_event.query()`，否则主机领先时容易跳过目标段所需的 publication。staging 仍保留到最后的 D2D 用户完成，不提前复用。

最终候选的 `predictive_verify_submit_after_replay` 使用以下顺序：

```text
主机：publish 当前目标权重 → 记录 source 边界 event
     → enqueue 当前 graph → 提交下一段权重 H2D → 下一个主机边界

设备 compute：前一 graph → wait/发布当前权重 → 边界 event → 当前 graph
设备 transfer：                            wait(event) → 下一段 H2D
```

CPU 可以异步准备后续命令；受约束的是实际设备传输释放时刻。这样既消除了 S1–S3 的任务在 S0 内完成的情况，也使较大的 verify batch 主机提交工作能够与当前 graph 执行重叠。draft 仍采用 graph enqueue 前提交，其数量和时间比例保持保守。

**验证边界**

性能结果来自 GPU2、CPU64–96、KT 16 threads、相同 38-token 提示词、每请求 64-token 输出、固定 K=4 的独立进程。首次请求和同进程重复请求分开统计；warming 会改变缓存状态，因此另设相同 warmup 的原调度控制组。

Nsight 单独采集；逐条通过 CUDA correlation 关联权重 H2D/D2D。对每个 source S1–S3 的 H2D 检查其开始时间不得早于同 phase 前一个 GPU segment 的结束。CPU batch 的 host enqueue 顺序根据配置分别检查 graph 前/后，不能沿用旧的“一律在 replay 前”的断言。

单元测试覆盖按 source/bucket 自适应、排除冷样本、失败候选补足、逐专家发布成本、成本先验与接受率历史分离、host enqueue 顺序。CUDA 测试验证旧读者仍读旧权重、publication 后的新读者读新权重。生成后的权重检查覆盖每个 resident slot 的固定采样位置；它是采样检查，不宣称逐元素扫描所有权重。
