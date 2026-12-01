# Qwen 权重更新与 LUT 发布正确性审计

审计 worktree：`/home/linke/nano-vllm-moe-cache-update`，分支
`research/cache-update-20260911`，基准 commit
`31e8c0c36b5c37dc14b31cc5c3d56979d527ea46`。
范围为已保存的 Qwen 最优配置：predictive / draft_segment_indexed、LRU、
cache ratio 0.3125、dynamic K=1..9、fused LUT、mapped output、pinned readback；
`batch_deferred_publish=false`、`prefetch_verify_wait_ms=0`、
`predictive_verify_history_early_publish=false`，verify boundary worker 关闭。

**结论：active 权重覆写的读写排他条件没有闭合。** 当前 deferred API 保留旧 LUT，
同时直接写旧 expert 的 active slot。verify 向下一 segment 的预取、draft S0→S3，
以及迟到 metadata 跨 token/进入 verify 的提交，均有到达该不一致状态的调用路径。
在生产 CUDA Graph route planner 和两个 grouped GEMM 上已构造稳定反例：
旧 expert 被判为 GPU hit，但输出来自新 expert；这不依赖拷贝过程中读取到半块权重。

本次只新增审计脚本、结果和报告，没有修改推理代码或最优配置。
这是受控 CUDA 反例与调用链审计，**没有测量完整 Qwen 请求中该错误的发生率**，
也没有证明此前某条 benchmark 输出已损坏。旧 24.257 ms/token 可保留为性能记录，
其输出不宜直接充当修复后的正确性参考。

## 1. 必须满足的边界

对一个 active slot，从 expert A 替换为 B，需要同时保证：

1. 所有已经取得该 slot 的旧 route plan，其 gate/up 和 down GEMM 都完成后，才能开始覆写。
   只保证路由/LUT 查询完成不够；plan 中保存的 slot 分组会继续驱动后面的 GEMM。
2. 从覆写开始到 B 发布之间，任何新 plan 都不能继续以 A 命中该 slot。
   如果采取 unmap，必须在读者所在 compute stream 中，先于新 plan 可见。
3. B 的 gate/up 和 down 都完成后，才能发布 B；发布必须先于消费 B 的 graph/plan。
4. 同一 plan 的 cached mask、expert→slot、slot→expert 必须来自一致的映射状态。
   slot 的再次复用也须遵守第 1 条，而不是只看 CPU `pending == -1`。
5. metadata 的观测权限与 active 权重的写入权限分开。旧 metadata 可以补历史，
   但不能凭一个已过去的 frontier 在任意后续 token/phase 中覆写 active slot。

PyTorch 2.9 明确规定不同 stream 的操作可以按任意相对顺序执行，跨流依赖需要显式同步；
`record_stream` 管理的是 allocator 生命周期。CUDA Graph 只保留已建立的依赖，
不会为外部写入自动推导权重所有权。
参见 [PyTorch CUDA streams](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-streams)
及 [CUDA Graph 多 stream 语义](https://docs.pytorch.org/docs/2.9/notes/cuda.html#usage-with-multiple-streams)。

## 2. 当前实现保证了什么

| 机制 | 实际保证 | 没有保证 |
|---|---|---|
| `active_slot_pending_expert` | 常规 reservation 不重用同一个 pending slot | GPU 当前没有读者；发布后没有尚未执行的读者 |
| `slot_generation` | 拒绝过期 reservation/commit | 已发出的 DMA 会被撤销，或写入不会破坏旧权重 |
| H2D `ready_event` | 两块权重在同一 transfer stream 上写完 | 旧读者在写入前完成；旧 LUT 在写入期间不可命中 |
| fused LUT kernel | 用一个 kernel 更新映射和 mask，减少提交开销 | 跨 stream 的多地址事务原子性，或权重与 LUT 原子切换 |
| `_prefetch_runtime_lock` | CPU reservation/发布/候选操作互斥 | 异步 GPU graph 已执行完成；worker 写入不会跨 token |
| `_round_loaded` | victim 选择中的软保护 | reader lease；全受保护时策略还会放宽保护 |
| metadata offload event | source segment 已完成，D2H 数据可以被 CPU 消费 | target segment 已完成；未来 token 尚未读取该层 |

`begin_async_put_to_active` 在 `cache.py:521` 直接对 active buffer 连续发出两次 copy，
`cache.py:539` 的 transfer stream 没有等待旧 reader/unmap event。
`publish_direct_active_ready` 在 `base.py:1508` 查询 ready，false 就跳过，
true 才进入 generation/pending 检查与 LUT 发布。

在最优默认调用链上，LUT 发布由主线程在 compute stream 边界入队，graph 内 GPU plan
和 KT mask 刷新与之有 graph/stream 顺序。这里没有发现需要单独归因于 fused LUT
多次 store 的问题；核心缺口是独立 transfer stream 对同一 active 权重的覆写。
`cache.py` 的 commit API 本身不检查 ready，依赖 runtime 调用者维护此前提。

## 3. 必须修复的调用路径

### 3.1 Verify 预取下一 segment

实际顺序在 `engine/execution/cudagraph/verify.py:1000` 起：

```text
CPU: publish_ready → enqueue graph S0 → submit H2D(target S1)
CPU: publish_ready → enqueue graph S1 → ...
```

如果第二次 ready query 为 false，S1 graph 仍会入队。其旧 LUT 没被撤销，
`spec_verify_miss_policy=cpu` 无法兜底：旧 expert 仍被当作 GPU hit。
以下 GPU 顺序没有被代码中的任何依赖禁止：

```mermaid
sequenceDiagram
    participant C as 主线程 / compute stream
    participant T as weight transfer stream
    C->>T: reserve deferred：A→slot0 仍有效，写入 B
    C->>C: boundary ready query = false，跳过发布
    C->>C: enqueue target graph
    T->>T: B 的两块权重写完
    C->>C: graph 查询 A→slot0，GPU hit
    C->>C: GEMM 实际读取 B 权重
    C->>C: 后续边界才发布 B→slot0
```

即使后续 query 返回 true，LUT kernel 排在此前已入队的 graph 后面，
也不能追溯修正那个 graph 读旧映射/新权重的问题。
S3→S0 的 wraparound 不表示 GPU 已完成 S0；主线程提交边界不是 GPU 完成边界，
也缺少显式 last-use 证明。

依据：`verify.py:1031,1063,1142`；`prefetcher/base.py:1077,1087,1508`。

### 3.2 Draft S0→S3 破坏“只更新已完成 segment”的前提

普通同 segment metadata 的 event 可以证明源 token 的该 segment 已完成：
`runtime_meta.py:577` 等待 compute stream，worker 在 `prefetch_wiring.py:1133`
等待 D2H event 后才提交。然而 `predictive.py:173` 把 S0 的 target 改成 S3。
S0 的 metadata ready 无法证明同一个 draft token 的 S3 已经完成。

第一 draft token 的 S3 候选一般为空；第二个及以后 token 可消费本轮前面的 S3 候选。
这条 submit 在 `base.py:857` 仍采用 deferred reservation。默认 predictive draft
segment loop 也没有在 S3 前做 ready publication。因此，即使 H2D 很快完成，
同 token 的 S3 仍可能按旧 LUT 使用新权重。

同 segment 的 S1→S1、S2→S2、S3→S3，仅在“源 token 已完成此 segment，且下一次
读取前已关闭提交窗口并完成 transfer/publication”时成立。当前后一条件同样没有闭合。

### 3.3 Drain 后的迟到 metadata 可以继续覆写

`model_runner.py:1067` 在 draft 入口 drain 的只是当前已经存在的 tickets。
它没有关闭 metadata worker 的提交权限，也没有 drain 所有尚未完成 collect 的 worker items。
`_wait_for_prefetch_device_reuse` 只等待 metadata D2H event，不等待对应 CPU collect/submit 完成。

同轮执行 `begin_draft_iteration(100)` 和 `(101)` 后，active/valid step 集合仍包含 100。
当 token 101 的入口 drain 返回，token 100 的 metadata 可以通过真实 worker handler，
再次 reserve 并覆写 token 101 将读取的 slot。

进入 verify 后还有一个明确的判断漏洞：

```python
# prefetch_wiring.py:1266
bool(_active_draft_iteration_steps) and item.step_id not in _active_draft_iteration_steps
```

`end_draft_iteration` 清空 active set，但保留 valid set。因此该 stale 条件变成 false，
`observe_draft` 也继续接受刚结束一轮的 metadata。实际 worker handler 仍可在 verify
期间发起 draft-origin active overwrite。下一轮 `begin_draft_iteration` 重置 valid set
以后，旧 metadata 才被拒绝；负向对照已验证这个区别。

依据：`predictive.py:115,132,157`；`prefetch_wiring.py:549,1112,1257`；
`model_runner.py:1383` 的 verify 入口保持非阻塞 metadata flush。

## 4. Phase1、取消和 staging 的边界

**phase1 是有条件成立的路径。** 它在 draft 入口 drain 后、graph 前，以 non-deferred
方式撤销 victim 映射。最优 batch=1 路径此前 draft token 的 pinned token readback、
或 verify 后的 standard-sampling acceptance 回读，已经等待相关 forward 结果；
随后同一 compute stream 的 unmap 先于新 graph 的 route plan。
在这些前提下，权重写入期间旧 expert 会 miss，完成后发布的新 expert 正确命中。
CUDA 对照通过；这不能扩展为任意时刻调用 non-deferred API 都安全。

额外 API 反例说明：旧 plan 和 gate/up 已执行后，即使撤销 LUT，尚未执行的 down GEMM
仍会按旧 plan 访问同一 slot。若此时覆写，结果会混用 A 的 gate/up 与 B 的 down。
因此“把所有 deferred 改成 non-deferred”仍需要旧 reader 完成依赖和统一发布线程。

`cancel_deferred_active_prefetch`（`cache.py:725`）只清 pending，不恢复已写入的权重，
也不撤销旧 LUT。copy 已完成后 cancel，会永久留下旧映射/新权重。
generation 不会撤销已入队 copy，取消不能被当作 rollback。
此项已做 API 反例；没有证据说明默认正常执行经常走取消分支。

最优配置虽分配 staging，但此前实测 staging submit=0。已有 staging→active 路径
在 `cache.py:415` 的 publish stream 中覆写，`base.py:1640` 只让 compute 等 D2D
完成；它也没有反向等待旧 reader。未来若启用 staging，不能直接把现有 publish API
视为已正确。正确做法可先 H2D 到独立 staging，再在 compute 安全边界排入
`wait(staging_ready) → D2D(active) → LUT publish → next reader`。

上述风险在本次 mapped/pinned 提交前已存在。`81c4590..31e8c0c` 对 cache、cache_lut、
prefetch base、draft graph、placement 文件没有改动；S0→S3 与 stale 判断的 blame
分别追溯至 `6880c7c2` 和 `1c7dc82c`。不能把传输提速本身归因成引入这些漏洞。

## 5. 实证与复现

脚本：[audit_cuda.py](../../experiments/cache_update_correctness_20260911/audit_cuda.py)。
GPU 2 RTX 4090，PyTorch 2.9.1+cu128，BF16，2 个 active slots、4 个逻辑 experts、
hidden/intermediate=32。配置来自 best profile；仅模型几何缩小。
实际调用 production cache、predictive runtime、CUDA Graph verify plan、两次 grouped GEMM。
迟到 metadata 用实际 `ModelRunner._process_prefetch_metadata_item`，仅替换已完成的 metadata
输入和无关诊断。没有加载完整模型、attention 或 KT CPU expert backend。

| 场景 | 每场景 3 次结果 |
|---|---|
| Verify ready=false 后 target graph | 旧 expert 命中，却输出新权重结果 |
| Draft S0→S3 | 同上 |
| 同轮旧 token 在 drain 后到达 | 实际 worker handler 接受并提交；同上 |
| Draft metadata 在 verify 期间到达 | 实际 worker handler 接受并提交；同上 |
| H2D 后 cancel | pending 清空，旧 LUT 仍指向新权重 |
| unmap 前已有 plan/gate-up | down 使用新权重，出现混合版本输出 |
| phase1，此前读者完成、同流 unmap | 旧 expert miss，发布后新 expert 正确命中 |
| 新一轮开始后旧 metadata 到达 | 拒绝提交 |

共 **24 次场景执行均符合预期**；前六项是确认缺陷的反例，不是修复通过。
旧权重正确输出首元素为 **0.73046875**，新权重为 **7.03125**。
错误旧路由实际得到 **7.03125**、`cpu_miss=false`、`expert_to_slot=[0,-1,1,-1]`。
混合 gate/up + down 输出为 **1.4609375**，既非 A 也非 B。

脚本用有界 transfer-stream delay 确保实际 ready query 为 false，并显式让 reader
等待 copy 完成，固定一个原协议允许的执行顺序。它证明即使没有 DMA 撕裂，
映射/权重身份错配仍会产生错误结果；不用于估计自然发生频率或 TPOT。

```bash
cd /home/linke/nano-vllm-moe-cache-update
CUDA_VISIBLE_DEVICES=2 taskset --cpu-list 64-96 \
  /home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  experiments/cache_update_correctness_20260911/audit_cuda.py \
  --output results/cache_ordering_recheck.json --repeat 3
```

原始结果：`experiments/cache_update_correctness_20260911/cuda_results.json` 和 `cuda_run.log`。
既有 cache/LUT/prefetch 相关测试 **48 passed、3 subtests passed**，见 `existing_tests.log`。
这也说明此前 mapping/generation 的单独测试没有覆盖这些 reader/overwrite 顺序。

## 6. 后续修复顺序

1. **先建立正确性基线。** worker 只产出候选/metadata；active reservation、unmap 和
   publication 由 compute 调度方控制。用 token/phase/segment epoch 关闭旧提交窗口，
   分别维护“可更新历史”和“允许修改 active 权重”的条件；空 active set 应表示关闭。
2. **统一 active overwrite 协议。** 在 compute stream 中将旧 reader 完成和 unmap
   排在前面，record event；transfer stream 等待这个 event 后才覆写。两块 H2D 完成后，
   compute stream 才能发布新映射。每个新 reader 必须排在正确的 unmap/publish 边界之后。
   这允许 pending expert miss/CPU fallback，同时保证旧 plan 不会读到新权重。
3. 若保留 deferred，则须证明写入期间该 slot 没有任何读者，且下一 reader 前必定完成
   transfer 与 publish。否则改用独立 staging，在 compute 安全边界复制到 active 后发布；
   单独加 `ready_event.wait` 或增加 publish 频率不满足完整条件。
4. 补上并发读者、copy 未完成、迟到 worker、取消/slot 再复用和 gate/up→down 跨版本
   回归，再验证实际 Qwen verify logits/输出。确认后才比较 admission、eviction、预算与 TPOT。

目前建议优先采用第 1、2 项建立可验证实现，再评估 staging 的拷贝成本与重叠收益。
本次审计没有实施该修复，也没有重新运行三数据集性能测试。
