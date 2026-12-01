# DeepSeek CPU 后端候选端到端变慢的复核

2026-09-10。比较 s03_cpu_control_n0 与 s05_cpu_llamafile_f16_compat。
固定 8 条 MMLU-Pro 请求、每条输出 64 token（共 504 个 decode interval）、greedy、K=8、graph bucket=9、cache ratio=0.65625、GPU 2、CPUInfer 16 threads、NUMA 0。

## 耗时分解

| 指标 | BF16 control | llamafile F16 candidate |
|---|---:|---:|
| TPOT ms/token |22.5653|24.7505|
| draft 总耗时 ms（trace draft_total_ms）|6800.459|7726.996|
| verify 至 acceptance ready 总耗时 ms|4568.360|4742.531|
| draft 每次 ms（含轮内其他开销的摊销）|11.6446|11.6370|
| verify 每轮 ms|58.5687|53.2869|
| draft 调用数|584|664|
| verify 轮数|78|89|
| 接受 draft token 数|426|415|
| 接受率 accepted/drafted|72.95%|62.50%|

单轮 verify 观测均值快约 9.02%，但轮数增加 14.10%。draft 单次基本相同，调用数增加 13.70%。总计额外 draft 926.537 ms、verify 174.171 ms，前者占两项增量的 84.18%。两项增量 / 504 = 2.1839 ms/token，接近观测 TPOT 增量 2.1852 ms/token。

按候选每轮均值进行算术分解（非匹配输入的因果实验）：78 轮本可节省约 412 ms；额外 11 轮耗费约 586 ms，抵消收益。verify 时间是整轮到接受可用的 wall time，包含 GPU、CPU、同步等，并非 CPU kernel 独占时长。

## CPU expert 与 route 计数

| 有效 token 的 metadata 计数 | BF16 | F16 |
|---|---:|---:|
| CPU expert 总和（逐层逐轮的不同 expert 数累加）|12479|14191|
| 每层每轮 CPU expert 平均|6.1534|6.1327|
| CPU token-expert route 总和|18295|20527|
| 每层每轮 CPU routes|9.0212|8.8708|
| 全部 token-expert routes|103272|117468|
| CPU route 比例|17.715%|17.475%|

模型有 26 个 MoE 层，每层 64 个 routed experts，top-k=6；这里的总 expert 数不是模型唯一 expert 数，也不是每层把 64 个都计算。每层每轮 expert 数和 CPU route 比例没有增加，总工作增加主要来自更多轮次。cache ratio 是容量比例，不等于实际 GPU 路由命中率。

上述字段名虽叫 realized_cpu_expert_count，但在这批 profile 中对应有效 token 的 metadata；execution_profile_layer_count=0，不能拿它证明 padding 执行量。后续补测见下文。

## 必须修正的归因

重复相同 BF16 基线 s08_cpu_control_repeat：TPOT=23.3481 ms，79 轮，588 次 draft，接受率 72.28%。与 s03 相同种子、temperature=0，却仅 1/8 请求输出完全相同。s03 对 s05 为 0/8 相同。因此“F16 数值误差导致全部接受率下降”和“9.68% 是后端固有退化”均未被证实。

代码核查：temperature=0 时 StandardSamplingAcceptance 委托 GreedyAcceptance，不能用采样随机性解释这些输出差异。predictive 预取以事件 ready 状态发布缓存；CPU/GPU 分配改变可能改变 draft 的近似模型以及 verify 的数值路径。当前 verify 中 GPU routes 先按 token 求和，再与 CPU 聚合输出相加；两条路径的舍入与归约不同可能影响边界 logits。异步状态/潜在错误也不能在未对齐输入及缓存轨迹前排除。这些是待验证机制，尚未定位输出首次分歧的根因。

之前微基准使用 HybriMoE legacy extension，集成候选使用 KTransformers extension 的 llamafile 路径，并设置 group_min_len=1；不是完全相同的实现。微基准 q=9 计算 54 条 CPU routes，实际混合执行平均只有约 9 条逻辑 CPU routes/层/轮，稀疏度、expert 复用与同步占比不同。不能按微基准降幅直接外推 TPOT。

F16 集成候选为兼容现有 extension，设置 kt_single_weight=false；BF16 为 true。这也是配置差异；加载/packing 不在 decode 计时内，但权重持有/内存行为不完全一致。

## 验证记录

汇总脚本 analyze_verify_counts.py 直接读取 summary 与逐请求 profile，输出 verify_counts_analysis.json（包括逐层平均计数）。run_case.py 保存 invocation、代码 diff 和日志。

s09、s10 尝试经环境变量开启 execution profile，但 benchmark 配置会清除该变量，未成功采集执行计数；应作为额外重复实验，不能作为 padding 证据。修正为 CLI --verify-cost-model-profile true 后继续采集。

## F16 重复实验推翻“固有回退”的判断

s10_llamafile_execution_counts（实际未开启 execution profile，命名保留以免混淆原始路径）：
TPOT **20.3653 ms/token**，verify 每轮 **53.5042 ms**，71 轮，539 次 draft，接受率 **80.33%**。
F16 两次 verify 每轮 53.29 / 53.50 ms 很接近，而 TPOT 24.75 / 20.37 ms 差异很大；主要变化为生成轨迹、接受率和轮数。这个结果说明原先单次候选“+9.68% 因而回退 CPU 后端”的归因证据不足。

保持现有默认 BF16，不据此直接推广 F16。收益评估需要固定输入/route/cache/mask 的重放与多个交错端到端重复，并先定位 greedy 输出不稳定。shared overlap 候选 s07 也仅 1/8 输出与控制一致，不能从单次 +8.59% 就确认重叠本身退化；补丁保存为 shared_overlap_candidate.patch，工作树已回退该试验。

原始两次的预取等待总时间分别约 16.07 / 18.02 ms，publish 235.37 / 266.14 ms（profile 涵盖请求各阶段，不当作纯 decode 加项）。这不足以单独解释约 1101 ms 的 decode 增量，且更多轮次本来也会增加预取次数。

## 含 CUDA Graph padding 的实际执行补测

两组均显式 --verify-cost-model-profile true；全部 8/8 请求通过长度验证。长度验证不等同于 token 正确性对齐。

| 指标 | s11 BF16 | s12 F16 |
|---|---:|---:|
| TPOT ms/token |23.5248|26.1308|
| verify 每轮至 acceptance ready ms |60.1189|53.9659|
| verify 轮数 |79|93|
| draft 调用数 |605|686|
| 接受率 |70.25%|59.91%|
| 执行 metadata 层数 |2054 = 79×26|2418 = 93×26|
| CPU expert 执行数总和（逐层逐轮去重）|14369|16702|
| **每层每轮实际 CPU expert 平均** |**6.9956**|**6.9074**|
| 每层每轮 CPU expert 范围 |0–16|0–17|
| CPU routes 实际执行总和 |21381|25084|
| **每层每轮实际 CPU routes** |**10.4094**|**10.3739**|
| 所有实际 routes |110916 = 79×26×9×6|130572 = 93×26×9×6|
| 有效 token CPU routes |20042|22179|
| padding 引起额外 CPU routes |1339 (+6.68%)|2905 (+13.10%)|
| 总 padding token 行数（逐 verify 累加）|27|58|

结论：实际执行口径同样没有发现 F16 每轮多算 CPU experts；两边平均每层约 7 个，而非 64 个或全部 22 个未缓存 experts。CPU 执行总量变多来自轮数增加。F16 补测 padding 较多，但其单轮 verify 仍快约 10.23%，不足以解释为算子变慢。

固定 graph bucket=9 会计算未使用的 padding 行；两组 CPU 原生调用都处理 bucket 行数。BF16 按 GPU expert mask 跳过缓存 routes；llamafile 将缓存 expert id 标为 -1，原生 forward_many 跳过这些项。执行计数来自 runtime recorder 的 execution_activation_count 按 CPU 状态过滤，可与每轮 bucket×26×topk=1404 的全部 routes 相互校验；不是原生逐 GEMM 插桩计时。

最终判断：**已定位观测到的端到端增量主要来自接受率/轮数变化；尚未定位同配置 greedy 轨迹不稳定的首次分歧根因。** 在固定输入与缓存轨迹验证前，既不应把更慢的某次 TPOT 当作 F16 固有回退，也不应把更快的某次 TPOT 当作可推广收益。默认配置未修改、未提交性能优化 commit。
