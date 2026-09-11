# 目标 segment 的异步发布候选

本候选在 `research/cache-update-target-wait-20260911` 隔离开发，已合入
`research/cache-update-20260911`，默认关闭。此前 cyclic、metadata、admission 和
drain 消融运行于旧实现，不作为本候选的性能验证。

## 动机与行为

CPU 连续 enqueue segment graph 时，检查 H2D event 的时刻可能早于 GPU 实际开始
目标 segment 的时刻。CPU 此刻看到 `query()==false`，不代表 H2D 在目标段开始前
一定无法完成。仅发布 CPU 已观测 ready 的 ticket 可能因此推迟可用的预取。
这是一项待测假设，不把它直接归因于此前所有 H2D 等待。

`predictive_target_wait=true` 时，在 draft/verify 当前 segment 的入口：

1. 非目标层仍只发布 ready ticket。
2. 当前 segment 层的 deferred ticket 若 H2D 尚未完成，在当前 compute stream
   排入 `wait_event(H2D)` → staging→active 的两次 D2D → LUT/mask 更新。
3. 此后才 enqueue 当前 segment graph。CPU 不调用 event.synchronize。

```mermaid
flowchart LR
  P[此前 segment 的 graph] --> W[compute stream wait H2D event]
  H[已提交的 H2D 写 staging] --> W
  W --> D[gate/up 和 down D2D]
  D --> L[更新两张 LUT 与 cached mask]
  L --> N[目标 segment graph]
  D --> R[consumed event 完成后释放 staging]
```

H2D 若在 GPU 到达 wait 时已完成，GPU 不再等待；否则仅剩余传输时间落到 GPU 关键
路径。此策略保证选中的预取赶上目标层，但可能等待低价值候选、降低 TPOT，不能仅凭
“CPU 无 synchronize”宣称无阻塞。

## 正确性与生命周期边界

- 只接受已经实际提交、持有 ready event 的 deferred reservation。没有 begin 的
  reservation、过期 generation 和 supersede 仍拒绝发布。
- H2D 写 staging/私有存储；此前 compute reader 在 D2D 前完成，后续 reader 在
  D2D 与 LUT 更新后运行。CPU 映射可以提前反映已排入 compute stream 的状态；
  GPU 路由始终遵循同一 compute stream 的映射更新。
- H2D event 在 enqueue compute wait 前已 record。零 staging 的临时分配只等待
  分配 stream 的此前前缀，不能引入对未来 compute wait 的反向依赖。
- staging 的 consumed event 排在 D2D 后；它在 wait 阻塞期间仍不可复用。
  私有 staging 张量延续 record_stream 的 allocator 生命周期保护。
- GPU 发布已排队但 H2D 尚未 ready 的 ticket 继续占用 inflight 预算，防止提前移除
  导致带宽窗口无限扩张。标记 `publication_queued` 后不允许第二次 commit；之后
  观察到 event ready 才移出 inflight、统计 H2D 完成。
- 原 direct/unmap→DMA 模式保持 ready-only，不通过此选项提前提交。
- `publish` 计数/生命周期事件表示 CPU 已排入 GPU 发布，与原接口含义一致；它可
  先于 CPU 观察到 `ready`。`*_target_wait_enqueued_count` 单独统计未 ready 的排队
  发布；不能把该计数当作实际发生 GPU stall 的次数。

## 配置与验证

`qwen_cache_update_target_wait` 保留循环与因果 reroute 置信度，使用 Torch metadata、
原 LRU，并关闭 draft 入口全量 drain。与 `qwen_cache_update_overlap` 比较时只改变
target wait。该开关要求 cyclic 模式，默认 false。

该配置要求逐 ticket 发布 LUT，与 `batch_deferred_publish` 互斥：现有 batch 路径
从 CPU 列表构造 GPU 索引张量，可能在已排入的 stream wait 后引入隐式主机等待。
缓存层的 host-only API 仍支持有序 weights enqueue，但不将整个 batch API 宣称为
无主机等待；生产调度也拒绝通过 batch 模式提前提交未 ready 的 ticket。

CPU 回归：46 passed、12 GPU cases skipped。命令在 CUDA 不可见、CPU200/OMP1/MKL1
下运行，未使用 GPU0。新增测试覆盖目标层范围、保留 inflight、只统计一次完成/发布、
旧 direct ticket 不提前发布以及配置约束。

补齐了旧 batch-publication 测试的 transfer begin 步骤，并把权重加入对比状态。此前
两项 CPU 测试在 e2526df 独立 checkout 同样失败，因为仅 reserve 就期待 commit，
违反正确性修复后的发布契约；没有为通过旧测试而放松生产检查。

新增 GPU 回归已经通过：延迟 H2D 时 CPU enqueue 返回后 event 仍未 ready；旧 graph
读者保持旧权重、新读者获取新权重；覆盖 staging=0/1、逐 ticket/批量 LUT 发布、
consumed 前拒绝复用、queued publication 后显式 put 的 supersede。
最新 GPU0 相关回归合计 180 passed、3 subtests passed；排除 3 个基线已有的旧
integration setup 错误。8 个双向 LUT/mask 故障注入用例也通过，包括越界映射和
CUDA Graph replay 后修改 mask。命令及日志保存在
`experiments/cache_update_optimization_20260911/gpu0_final_validation_r1/`。
真实 Qwen 权重/LUT 诊断与同期 ABBA 另行记录，不用单元测试耗时证明模型性能。

完整 Qwen 的 GPU0 补测 `gpu0_full_lut_target_r2`（ratio0.3125、2×32、KV blocks=8）
在两条请求中实际排队 **503** 个尚未 ready 的目标段 ticket，入口 drain 为 0。
每次 grouped GEMM 前后的检查累计 51,174,144 个 BF16 抽样值与 12,515,328 个完整
LUT/mask 检查项，两类错误均为 0；检查总量包含 verify bucket warmup。
这验证实际模型路径中的提前排队发布，但 503 不是实测 GPU stall 次数，插桩耗时
也不用于 TPOT。原始结果和逐文件 hash 已压缩归档。

首轮完整模型 probe 的内部 target-wait 计数遗漏于 `get_profile()` 导出。`6221e49`
补齐公共字段，测试验证 export/reset 后按请求计数；原始缺字段结果保留，未改写为 0。

## 同期性能对照

`gpu0_target_wait_abba_r1` 的 A 为 `qwen_cache_update_overlap`，B 为本候选，
两者只差 target wait。GPU0/CPU0–32、KV blocks=9、MMLU 8×128；ABBA 四次为
28.5241 / 27.6928 / 27.0281 / 27.7365 ms/token。A/B 均值为 28.1303 / 27.3604，
改善 2.74%，对照漂移 2.80%。按 prompt bootstrap 的 95% 改善区间为
[-2.13%, 6.72%]，包含零，不能宣称稳定 TPOT 收益。保留此开关用于后续复测，
最终基础配置暂不启用。原始结果与 hash 已归档，未只保留较快的一遍。
A 的目标等待计数为 0，B 每遍均值为 7,713.5；两边入口 drain 都为 0。
发布量 A/B 为 129.313 / 127.586 GiB，发布 host timer 为 1,797.79 / 1,764.17 ms。
这些统计不能分离出 GPU 实际剩余传输等待，因而不将改善归因于某个确定的 stall 降幅。

```bash
PY=/home/linke/miniconda3/envs/nano_moe_refactor/bin/python
$PY experiments/cache_update_optimization_20260911/run_comparison.py \
  --gpu 0 --cpu-list 0-32 --lease-socket /tmp/nano-moe-gpu0-lease-$(id -u).sock \
  --control qwen_cache_update_overlap --profiles qwen_cache_update_target_wait --repeats 2
```
