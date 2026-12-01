# Verify 关键路径与 shared expert 合并复核

2026-09-10，nano-vllm-moe-unified HEAD 8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27。
新增测试均在GPU0 / NUMA0 / CPU0–31、CPUInfer16线程串行运行。仓库代码和默认config未改动。之前“GPU约12ms”是工作耗时，不能直接当作端到端可节省12ms；本轮通过固定输入的消融明确其关键路径贡献。

## 1. 同一路由的CPU/GPU流水消融

使用前一轮保存的第一轮26层真实9-token route/status，固定每层输入、权重和mask，在随机交错顺序下比较不同CUDA Graph。每种每层5次预热、20次计时；原生CPU单独预热5次、测量20次。权重/hidden为合成数据，route/status是真实推理采集。所有包含CPU的变体，CPU输出均与同输入原生执行结果逐位相同。

| 单层均值 ms | 实测 |
|---|---:|
| 原生CPU submit+sync，无GPU传输 |1.17629|
| CPU graph：输入复制→submit→sync→输出复制 |1.21254|
| 仅GPU routed投影 |0.48534|
| CPU与GPU routed串行 |1.69508|
| CPU与GPU routed重叠 |1.23298|
| routed重叠，shared在CPU同步之后 |1.28839|
| routed与shared均放进CPU等待窗口 |1.23512|
| 上一项再删除零权重GPU routes |1.23097|

直接判断：

- routed GPU工作大部分已经被隐藏：它单独需0.485ms，但重叠后只比CPU graph多0.0204ms。在本组测量上约95.8%的GPU时间被隐藏。这是本组固定输入消融，非全请求的通用百分比。
- 当前shared执行顺序会增加暴露在关键路径上的工作；提前shared直接省0.0533ms/层，26层形状换算约1.385ms/verify。未测其真实生成TPOT收益，不推广default。
- compact GPU routes虽能降低GPU-only时间，但加入重叠后额外只省0.00416ms/层，26层换算0.108ms。不能按GPU-only下降16%推断verify也下降16%。
- 该隔离环境中CPU graph相对原生CPU的额外开销为0.0363ms/层，不能把历史所有GPU空隙都归为CUDA回调开销。
- 单层固定路由反复执行会产生缓存复用，与整模型各层权重轮换及预取不同；用于比较因果差异，不用绝对值代替整模型延迟。

原始结果 `local.json`，脚本 `bench_pipeline.py`。

## 2. 完整真实模型：冻结CPU结果后还剩多少时间

为了直接量化CPU任务对整轮关键路径的贡献，使用实际DeepSeek模型权重、实际输入、KV/cache状态和已经捕获的3段verify CUDA Graph：

1. 等待既有预取/metadata处理结束，持有prefetch锁，固定模型状态；回放期间不发布cache更新、不调用主机metadata/预取调度。
2. 保留所有attention、router、GPU专家、shared、CPU输入输出复制及CPU sync回调。
3. 通过独立C trampoline控制是否向原生CPU任务队列提交计算。冻结时复用上一轮该层同输入的CPU结果。为避免原2槽ring覆盖各层结果，诊断将CPU buffer depth设32，为26层保留独立结果。
4. 各模式随机交错，3轮预热、12轮计时；每次均检查最终hidden states与CPU正常执行逐位相同。

第一次完整模型消融结果：

| 固定模型/输入的graph回放 | ms |
|---|---:|
| CPU任务全部正常执行 |52.1074|
| 全部CPU结果冻结 |24.4297|
| 仅第1–13层CPU结果冻结 |32.3560|
| 仅第14–26层CPU结果冻结 |44.1981|

所有模式最终hidden states均逐位一致。

- CPU任务暴露在关键路径上的贡献为 **27.6778ms**，占正常52.1074ms的53.1%。这里包含CPU任务提交到队列及计算；不是对CPU GEMM独占时间的测量。
- 第1–13层对应 **19.7514ms**，第14–26层对应 **7.9094ms**；前半MoE层承担约71%的CPU关键路径增量。应优先定位这些层的CPU miss/routes与后端耗时，而不是全层平均调优。
- 即使CPU计算成本假设为零，固定图还需24.43ms。该结果是诊断性性能上限，不是可用推理模式；不能将冻结CPU结果用于新输入。
- 本实验不包含每轮主机prepare/logits/acceptance和prefetch scheduling；它说明即使去掉这些图外工作，真实模型分段图内部仍有52ms，不能把全部问题归因于Python或metadata。

原始 `frozen_verify_results.json`。独立bootstrap `frozen_verify.py` 和 `task_gate.c`，生产代码未修改。诊断插入的多次回放会增加请求TPOT，full_model_frozen目录的整体TPOT不作为性能候选结果。

## 3. shared experts 能否和 routed GPU experts 一起计算

数学上可以。DeepSeek-V2-Lite的routed expert中间维度1408，两个shared experts在当前实现中合并成中间维度2816的普通MLP。可将其拆成两个1408的常驻组，每个token都分配给这两个组，shared权重为1，参与同一对grouped gate_up/down调用。routed scaling只能作用于routed分支，shared不能跟随错误缩放。

本轮实现了这种GPU分组重放：42个cached组加2个shared组，共44组。正确重排原shared gate/up的行，以及down的两段列，增加18条shared routes。对同一批26层路由进行了测试：

| 单层 ms，同轮消融 | 分开计算shared | 合并shared进grouped GEMM |
|---|---:|---:|
| 仅GPU，包含routed+shared |0.53461|0.52269|
| 与CPU重叠后 |1.23203|1.23788|

GPU-only快约2.23%，但完整CPU/GPU重叠没有收益，均值反而多0.00585ms。差值很小，不宣称显著回退；至少本组测试没有证明可推广的端到端收益。

### 数值边界

原shared down投影沿2816维累加，再输出BF16；拆成两个组后分别沿1408维累加并各自输出BF16，再相加。数学等价，BF16舍入边界不同。

合成输入测试中shared分支相对L2误差最大0.2912%，最大绝对误差1.526e-5；26个case均非逐位一致。绝对误差受合成权重/input尺度影响，不能当作模型质量保证。因此不直接推广拆分融合。

如果后续做生产融合，更合理的候选是支持不同组的N/K维度，保留shared的2816维完整down归约，或输出FP32 partial再合并以减少额外BF16舍入；这仍需数值验证，不能先承诺逐位一致。当前固定形状grouped接口对所有组共享N/K，无法不作改造就把单个2816共享组与1408 routed组直接混排。

原始 `shared_fusion.json`，脚本 `bench_fused_shared.py`。上述融合只测试GPU投影及CPU overlap，未包含完整路由准备/输出merge成本，不是生产融合实现。

## 4. 下一步优化顺序

1. **先针对CPU关键路径最重的层做BF16后端与CPU工作量优化。** 用每层冻结消融和实际CPU routes/native时间挑层；比较线程分配、同expert多token归组、权重布局，再评估F16替换。后端替换先通过固定hidden/routes输出误差门槛，再做真实生成接受率/TPOT验证。
2. **提前shared执行，先保留现有MLP的数值路径。** 已有同输入因果证据，形状换算上限约1.4ms/verify，实施风险与数值改动小于拆分融合；仍需完整图固定输入、真实生成重复验证。
3. **按CPU延迟调整cache容量/预取优先级。** 前半层的CPU关键路径贡献更大；优化目标应是减少关键层CPU完成时间，不只追求总命中率。固定快照先测关键层多驻留expert的收益，再考虑在线策略，防止接受率变化混淆结果。
4. **再优化图外发布/metadata和预取时机。** 单独测固定图与完整调度差值，避免将重叠DMA总时长直接算成阻塞时间。
5. **CPU尾部下降后再优先考虑GPU compact/融合与GEMM调优。** 当前GPU多数时间被隐藏，单独加速GPU很可能不动关键路径；随着CPU加速，GPU的收益会重新显现。

资源布局仍需先保持GPU/CPU/内存同NUMA节点。所有候选最终均以多个交错重复、固定输入图回放和真实生成接受率共同验收；当前没有修改默认配置或提交性能优化commit。

## 5. 第二个真实输入快照：逐层消融与真实权重CPU计时

`frozen_verify_v2_results.json` 在另一个实际生成快照上重复完整模型消融，并增加26个单层冻结变体。它和第一次快照的生成轨迹不同，不能把两次的绝对耗时当作性能A/B。

| 同一快照的完整graph回放 | ms |
|---|---:|
| 全部CPU正常执行 |59.2074|
| 全部CPU结果冻结 |23.1430|
| 第1–13层CPU结果冻结 |37.8551|
| 第14–26层CPU结果冻结 |44.4379|

全部模式及26个单层冻结模式的最终hidden states均逐位一致。CPU任务关键路径贡献为 **36.0644ms（60.9%）**；前13层21.3524ms、后13层14.7696ms。不同快照的比例会变，不应把第一次的71%当作固定规律。

这次还读取每层实际CPU pinned input、expert ids、routing weights和GPU expert mask，使用实际模型CPU权重直接执行原生任务；逐层6次计时，输出与该层完整模型原CPU结果逐位一致。原生CPU调用耗时总和39.1372ms。这个口径已不再使用合成权重或hidden，但单层重复存在缓存复用，仍不能精确替代原图内原生任务时长。

实际CPU总工作为224个逐层不同experts、379条routes，平均8.615个experts、14.577条routes/层。

| 层 | CPU experts | CPU routes | 原生CPU ms | 只冻结本层时整图减少 ms |
|---|---:|---:|---:|---:|
|3|12|24|2.290|2.326|
|9|12|23|2.316|2.324|
|5|12|23|2.266|2.218|
|11|11|18|2.012|2.059|
|1|11|19|2.091|2.031|
|20|11|19|2.083|2.011|
|19|3|3|0.393|0.232|

这直接显示层间CPU关键路径高度不均匀，后半的20–22层也值得优先关注。完整数据 `layer_critical_path.csv`。

### 对“重叠很好”的必要限定

孤立层基准中GPU投影大部分被CPU隐藏，但完整模型CPU冻结消融显示CPU任务仍暴露出27.68–36.06ms。完整图包含每层依赖、CUDA host callback、真实权重工作集及其他GPU算子，不能将微基准95.8%的隐藏比例套到完整模型。冻结CPU同时减少原生任务排队/执行以及由此产生的同步等待；尚未把真实图内的原生GEMM时长与队列/调度时长完全分开。下一步若进一步优化CPU/GPU桥接，应增加原生任务入队、开始、完成及sync退出时间戳，而非仅给copy范围计时。
