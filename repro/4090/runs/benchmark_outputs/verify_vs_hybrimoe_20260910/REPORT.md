# unified verify 与 HybriMoE decode：直接证据复核

日期：2026-09-10。仓库 HEAD 8cc20c28711fb9bdbc0d3f5ef0d1cd939c5d6c27；未修改仓库代码和默认配置。独立脚本与 JSON 在本目录。

## 已证实的原因

### 1. 不同 expert 数接近，但 CPU 的 token-expert 工作量并不接近

对 unified 的两条 MMLU-Pro 请求、18 次 verify 保存执行的完整 9×6 expert id 和 CPU/GPU status（包含 graph padding）。468 个逐层执行记录，排除 warmup；不是用随机生成的路由推测实际负载。

| 每层每次 | HybriMoE decode 形状 | unified verify 实际路由平均 |
|---|---:|---:|
| 不同 CPU experts |6|7.0876|
| CPU token-expert routes |6|11.2607|
| 不同 GPU routed experts（原始命中项）|0|20.7821|

verify 的不同 CPU expert 数只多 18.1%，但 CPU routes 多 87.7%。同一个 expert 被不同 token 选中，仍需为每个 token 计算激活及投影；不能只比较不同 expert 数。

### 2. 同路由的 2×2 CPU 原生重放直接测得 2.25 倍

从上述真实路由构造 CPU 调用，保持隐藏维度2048、中间维度1408、64 experts、top-k=6、16线程、NUMA0。两种后端用同一随机种子生成的 BF16 权重与输入；HybriMoE 权重转 F16，输入输出均 BF16。只重放原生 CPU expert 计算及 submit/sync，不含 GPU、PCIe 复制、attention、router。权重和 hidden 为合成数据，路由/CPU mask 为整模型实测；不声称是实际模型 hidden/权重逐字节重放。

| ms/层调用 | 1 token、全部6 routes在CPU | verify 真实稀疏CPU路由 |
|---|---:|---:|
| HybriMoE legacy F16 |0.66820|1.24557|
| unified AVX2_BF16_MOE |1.23553|1.50516|

- 相同 decode 工作量，BF16 后端慢84.9%。
- 相同 verify 路由，BF16 后端慢20.8%。
- 实际要比较的两端为 **1.50516 / 0.66820 = 2.2526 倍**。
- 按26层换算为39.13 vs17.37 ms的独立CPU调用预算；这是形状/路由重放预算，不是从整模型时间线精确扣出的独占CPU时间，也不能再直接与GPU时间相加。

HybriMoE legacy q<10 路径逐 token 执行 forward_one，不会因为多个 token 选了相同 expert 就自动变成一次单token GEMV。legacy 对空CPU行不支持，本次CPU重放先删除没有CPU routes的行，其余每行使用真实 size_per_token；因此该列是有效CPU工作重放，并非声称已有可直接部署的完整 sparse-verify 接口。初次未删除空行的运行触发 FPE，失败记录不纳入统计。

原始 `routes.json` 共676条含warmup；`actual_trace_indices.json`保留实际468条。每个后端每条路由1遍预热、4遍测量，报告仅聚合这468条对应的1872次计时。decode列使用同一条路由的首行6个expert，但全部分配CPU。CPU计时检查了输出有限值，未执行模型精度验收。

### 3. GPU 不必达到峰值算力，也会产生毫秒级额外工作

HybriMoE decode 没有 GPU routed-expert GEMM。unified verify 不仅执行命中的GPU experts，默认 `compact_gpu_routes=False` 还会将CPU routes映射到替代GPU experts，先执行投影，再把权重乘为0。直接源码证据：`nanovllm/expert/placement.py:688` 的 build_verify_graph_safe_plan_gpu；`nanovllm/models/qwen3_moe.py` 中 gate_up/down 在 gpu_weights 乘法之前执行。

重放第一轮26层的实际 route/status，使用真实 plan函数及实际 grouped GEMM，固定相同输入、权重及 GPU 路由分配，仅切换 compact：

| GPU 投影单层均值 | 默认全部routes | compact只计算GPU routes |
|---|---:|---:|
| 实际参与GEMM的routes |54|42.8077|
| 实际参与GEMM的不同slot |25.7692|21.5385|
| gate_up + SiLU + down ms |0.48040|0.40332|

这项消融直接测得16.0%的投影时间可由删除零权重routes消除；26层投影预算约12.49→10.49 ms。它不包含路由压缩自身开销，不是端到端收益或默认配置推广结论。cached slot与expert权重使用合成数据；路由、counts、调用实现真实，固定输入做同图重放。

新整模型 CUDA-event 诊断中，GPU gate_up+activation/down 为 **11.7848 ms/verify**，与独立重放的量级一致。每轮GPU routed expert种类更多、默认还算零权重routes，已足以产生额外延迟；不能从“没打满算力”推导“额外工作几乎免费”。

试图使用 Nsight Compute 获取SM和DRAM利用率，但收到 ERR_NVGPUCTRPERM。没有修改机器权限配置。因此本报告**不宣称已证明 GPU 算力饱和、带宽饱和或某个利用率百分比**。实际kernel时间与固定工作消融是已获得的证据。

### 4. NUMA布局本身产生约12 ms的直接差异，不能混入算子比较

对HybriMoE做不加CUDA事件的两条请求对照，GPU均为2，线程均16，greedy，各输出64tokens：

| CPU亲和性 / 权重内存节点 | TPOT ms/token |
|---|---:|
| CPU0–31 / NUMA0（GPU远端）|36.1797|
| CPU64–95 / NUMA1（GPU本地）|24.1394|

**两条完整生成文本均完全相同**。这是一组比不同输出的unified生成实验更强的资源布局因果证据。`nvidia-smi topo -m`确认GPU2属于NUMA1，GPU0属于NUMA0。改动同时包含CPU亲和性与内存节点，本实验没有把它们各自的贡献单独分离，也没有证明12 ms全部是PCIe传输。

历史24.45ms的HybriMoE是GPU2/CPU64–95/NUMA1；此前unified调优基线是GPU2/NUMA0，不能把两者全部时间差解释为GPU GEMM。

另外将unified置于GPU0/CPU0–31/NUMA0，2条请求18轮、实际执行平均7.4081个CPU experts、11.3440条CPU routes/层/轮，verify至接受可用均值 **62.3887 ms**。这说明仅对齐GPU与CPU的NUMA位置，并没有在该实际生成样本中消除两倍以上差距。但它与旧run输出/路由不同，不能从62.39与旧58.57之差判断NUMA对unified的因果收益。

## 时间线证据及边界

`unified_trace_v4`插入现有external CUDA events并额外保存完整route/status。整模型每次verify的事件均值：

| 范围 | ms |
|---|---:|
| attention |2.5322|
| router gate + softmax/top-k |0.7544|
| cache/route plan |1.3883|
| CPU prepare + submit父范围 |2.1645|
| GPU routed expert投影 |11.7848|
| GPU工作之后的CPU sync事件范围 |29.3333|
| output CPU→GPU copy事件范围 |7.2781|
| 所有layer.total父范围 |59.6971|

父子范围不可重复加总。CPU sync是剩余等待，并非原生CPU总计算时间；copy事件范围也可能覆盖回调后调度空隙，不能声称实际小tensor复制消耗7.28ms。保存路由的诊断额外做了Python/文件工作，整轮至接受可用达到78.28ms，不能把该诊断的TPOT作为无插桩基线。前述原生CPU与固定GPU重放用于避免这一混淆。

HybriMoE CPU submit后执行shared experts再sync，unified则CPU/GPU routed合并后执行shared；这是源码确认的重叠机会差异，但本轮未用同输入的完整模型消融证明其端到端贡献，故不把它列为已量化的主要原因。

## 结论的强度

已经用直接计数和重放证明：**约7个不同CPU experts不等于6个单token专家的计算量；真实verify的CPU后端调用成本已达HybriMoE decode形状的2.25倍。同时verify确实多执行约12ms量级GPU routed投影，且其中一部分是零权重routes。NUMA不对齐又会影响对照基线。**

这些数据支持两倍多差距的具体来源，而不是以“GPU打满”解释。尚不能给历史那一轮47.90ms和历史24.45ms做精确逐毫秒、无重叠的因果拆账；历史没有同一次运行的完整CPU原生计时/路由及时间线。对于未直接测得的细分比例，本报告不作归因。

## 文件

- `evidence_summary.json`、`summarize_evidence.py`：汇总与计算。
- `routes.json`、`actual_trace_indices.json`：真实路由和warmup排除索引。
- `cpu_replay_unified.json`、`cpu_replay_hyb.json`、`replay_cpu.py`：CPU对照。
- `gpu_replay.json`、`replay_gpu.py`：GPU固定路由消融。
- `unified_trace_v4/`、`unified_events_summary.json`：逐层事件。
- `hyb_plain/`、`hyb_plain_n1/`：无事件的NUMA对照，包含原始输出与计时。
- `unified_local/`：本地NUMA统一模型复测。
- `gpu_ncu.log`、`gpu_ncu.csv`：硬件计数器权限失败记录。

失败的unified_trace/v2/v3为诊断CLI受模型schema约束，未运行有效请求；v4只在独立bootstrap中启用原始metadata收集，不修改生产schema或推理模型。

## Nsight Systems：不依赖CUDA事件范围名称的设备活动证据

额外捕获一次真实verify（第12次调用），关闭前述op事件与完整route文件输出。只在目标run_verify前后用CUDA profiler API和结束同步界定采集。源文件 `capture_nsys.py` / `run_nsys.py`，原始 `unified_nsys/trace.nsys-rep`，SQLite及查询脚本 `analyze_nsys.py`。

Nsight初始化扰动了该请求的端到端计时，因此**不采用该run的TPOT均值作为基线**；以下仅描述被捕获的设备时间线。

| 实测活动 | 结果 |
|---|---:|
| 首个至最后一个kernel/memcpy的跨度 |72.6125 ms|
| GPU kernel时间并集（3314个kernel）|20.0306 ms|
| 其中52个grouped expert GEMM耗时之和|12.2848 ms|
| 所有kernel与memcpy活动的时间并集|31.1976 ms|
| 没有kernel或memcpy活动的空隙|41.4149 ms|
| 大块expert权重H2D复制|299,892,736 bytes，11.2755 ms|
| 大块权重复制与kernels重叠|0.5215 ms|
| 26次CPU expert输出H2D复制（每次36,864 bytes）|总计0.08285 ms|

大块复制尺寸为11,534,336 bytes（gate_up=2816×2048×2）与5,767,168 bytes（down=2048×1408×2），与expert权重buffer精确匹配；不是把约1MB的CPU输出误算成300MB。HybriMoE全routed-CPU decode不做这条GPU expert权重预取路径。

直接可得：

1. 被捕获verify的墙钟时间大部分并非GPU kernel执行；不能用GPU峰值算力解释两倍差距。
2. GPU GEMM确实占约12ms，独立route重放再次验证了量级。
3. 前述7.28ms的copy事件范围不代表纯复制，实际输出DMA只有0.083ms；回调/依赖/调度空隙必须分开。
4. 权重预取确有约300MB、11.28ms的DMA活动，且与kernels重叠较少。但它可能与CPU执行重叠，**不能直接把11.28ms全部算作端到端新增耗时**。
5. 41.41ms的空隙包含CPU计算等待、CUDA host callbacks、主机调度或依赖等待；本次Nsight无CPU原生函数采样，不能把它全部标成CPU GEMM。

## NUMA差异进一步定位到CPU同步路径

HybriMoE在两种布局均加入相同external CUDA event范围，125次decode graph replay平均：

| ms/整模型decode | GPU2/NUMA0 | GPU2/NUMA1 |
|---|---:|---:|
| attention |2.6727|2.6693|
| shared experts |1.3544|1.3501|
| CPU submit范围 |1.2604|1.3856|
| CPU sync + output copy范围 |28.1113|16.7059|
| layer.total |35.4331|24.1108|

注意这些为同插桩诊断，不与无插桩TPOT直接相减。差异约11.4ms集中于CPU同步/复制范围，而attention与shared几乎不变；进一步支持资源布局影响CPU↔GPU协同路径，不能归因于GPU attention或shared算子本身变慢。范围仍包含CPU计算剩余等待与回调/调度，尚未分离其内部比例。无插桩36.18→24.14ms的输出一致对照独立支持该差异不是事件插桩制造出来的。
