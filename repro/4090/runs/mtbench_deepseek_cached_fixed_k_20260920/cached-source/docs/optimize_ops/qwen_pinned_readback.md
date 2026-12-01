# Qwen 回读阻塞与 verify history 发布

Qwen RTX 4090 的 `auto` profile 默认使用 `cuda_readback_mode="pinned"`。
它对 engine 中的小 token/acceptance 结果使用可复用 pinned CPU 缓冲、异步 D2H copy
和同步 event 等待，避免 pageable D2H 在 legacy default stream 上等待 CPU expert
callback 时，连带拖延 metadata worker 的权重 H2D 提交。结果仍在 CPU 使用前同步就绪。
通用配置及 DeepSeek 保留 `pageable`；Qwen 可用同名参数切回原路径。

该设置覆盖 model runner 的 sampled/verify token 和 speculative acceptance 的
标量、布尔回读，不全局替换 Tensor 方法，也不改变采样概率或 RNG 调用顺序。
pool 按线程、CUDA device、shape 和 dtype 隔离，每线程最多 16 个不超过 64 KiB
的缓冲项；返回值是拥有自身数据的 Python list/scalar。CPU、大张量及非 strided
布局使用原路径。host buffer 复用前，前一次 copy 的 event 必须已经完成。

## 对齐后的默认性能协议

此前 64-token、greedy、GPU 0 的自定义短请求测试不能作为原 dynamic K
约 27 ms/token 的默认配置基线。按原 E189 的 MMLU-Pro offset 16、8×128、
temperature=0.8、cache ratio=0.3125、GPU 2、CPUs 64–96、CPUInfer 16 threads
和真实 verify buckets 2..10 warmup 重放，原仓库得到 28.34 ms/token，
历史为 27.70 ms/token。

在包含此前 mapped CPU-output 改动的 worktree，同协议正反向两次独立进程测试，
mapped+pageable 平均 **24.99 ms/token**，mapped+pinned 平均 **24.26 ms/token**
（降低 2.92%）。draft-origin 权重的平均主机提交时间从 **0.565 降至 0.062 ms/专家**；
这是每个专家 transfer 的主机 enqueue 计时，不能当作实际 DMA 时长。
8 个 prompt 的小样本 bootstrap 区间跨过零，不把该 TPOT 幅度视为普遍性能保证。

## 可选 metadata pipeline

`config="qwen_prefetch_pipeline"` 或
`--config configs/experiments/qwen_prefetch_pipeline.toml` 在 Qwen `auto` 上选择：

```toml
cuda_readback_mode = "pinned"
prefetch_metadata_cpu_backend = "numpy"
predictive_verify_history_early_publish = true
verify_defer_segment_metadata = false
```

对于官方 TPOT benchmark，配置入口名为
`--engine-config configs/experiments/qwen_prefetch_pipeline.toml`。

metadata 的 D2H 目标本来就是 pinned memory；这组改动缩短的是 CPU collect 和
history 发布等待。NumPy 从 histogram 整理出独立存储的 CPU tensor；raw、score_sum
和需要保留完整 route rows 的诊断仍走原路径。verify 按 segment offload，collect
完成后先在 runtime lock 下发布候选索引，再进行 profile/frequency/rank-guard 统计。
每层按 step 去重，较旧 generation 不覆盖新 history，频率统计仍保留在原 observe 路径。

`verify_defer_segment_metadata=false` 显式要求分段，优先于旧环境变量
`NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA=1`；配置为 true 时仍兼容环境变量的开关。

phase1 保持原有 S3 目标和预算 2，在每轮首个 draft graph 前消费 history。
传输前先通过 non-deferred reservation 撤销 victim LUT，沿用 ready event 和 slot
generation 提交。普通 draft boundary 的 deferred/in-place 路径没有加入 verify history。

两轮正式实验该配置为 **24.39 ms/token**，未显示超出 pinned 单项的 TPOT 收益，
因此 metadata 改动保留为可选 profile。它改善了 history 时序：556/556 次 phase1
已有最新 verify 的 S3 metadata；第二轮 514 次 history prefetch 中 392 次候选来自
最新 verify，而 pinned 单项第二轮仅 6/520。仍有效的较早 history 可以按原 score/TTL
排序被选中，发布覆盖与实际候选 generation 是两个不同指标。

“最新 verify”指 model runner 最近执行的 verify step；每个请求首轮可以引用
上一请求/warmup 的历史。新增 `predictive_phase1_history_*` profile 指标记录层覆盖、
轮次和实际提交来源。所有原始结果、完整配置、warmup prior、逐请求输出、消融实验和
复现脚本见 `experiments/baseline_recovery_20260911/README.md`。

整轮 offload + NumPy/提前发布的消融两轮平均为 25.86 ms/token，虽然也改善了
history 新鲜度，但端到端回退，因此没有将这个组合设为默认。
