# 3080 可运行配置与本轮预算实验的差异

2026-09-20 通过 `ssh 3080` 核查：服务器 `linke-edge-node3` 有两张 RTX 3080，每张10240 MiB（10 GiB）。历史配置显式 `CUDA_VISIBLE_DEVICES=0`，不是合并两张卡的显存。

历史 MT-Bench 测量确实成功80/80条。独立的长提示词显存测试成功退出，峰值9647/10240 MiB，余量593 MiB；该峰值属于64输出预算的MMLU-Pro单请求测试，不是80条MT-Bench组的峰值。本次没有重新运行这些历史请求。

| 项目 | 3080 历史成功配置 | 本轮4090的12 GiB容量下限测试 |
|---|---|---|
| target | DeepSeek-V2-Lite F16 | DeepSeek-V2-Lite F16 |
| target专家缓存 | 128槽，2112 MiB | 0槽 |
| drafter | Q4_0 | Q4_K_M |
| drafter GPU放置 | `-ngld 11`，日志11/28层；其余CPU | 日志28/28层，全GPU |
| target / drafter上下文 | `-c 4096 -cd 4096` | `-c 8192 -cd 8192` |
| target GPU模型缓冲区 | 4220.48 MiB，含缓存 | 2108.48 MiB，无缓存 |
| drafter GPU模型缓冲区 | 3456.00 MiB | 9771.36 MiB |
| target GPU KV | 229.50 MiB | 459.00 MiB |
| drafter GPU KV | 93.50 MiB（另有CPU KV 136 MiB） | 459.00 MiB |
| 显存峰值 | 独立长提示词测试9647 MiB | 零缓存测试14.291 GiB |

核心原因是 drafter 的精度和GPU放置不同：本轮 drafter 单独的GPU模型缓冲区就比3080配置多6315.36 MiB（约6.17 GiB）。上下文增大还增加KV开销。缓存、计算缓冲区、构建及运行配置也不同，因此不能把两次峰值之差单独归因于某一个因素。

准确结论是：**在本轮固定Q4_K_M drafter全部放GPU、target/drafter上下文均8192，且只允许降低target专家缓存的约束下，12 GiB预算不可行。MoE-SpAc本身并非不能在10–12 GiB显存上运行。** 3080已有成功实证。

若采用3080的部分CPU drafter配置，属于另一套放置/精度/上下文协议；需要重新校准和测量，不能直接替换当前曲线的OOM点，也不能把3080的4096上下文成功记录当成8192上下文的验证。GPU层数`-ngld`是放置参数，与上一轮移除的`-t/-tb/-td/-tbd`线程参数不同。

证据：

- [当前GPU清单](gpu_inventory.txt)
- [3080完整运行配置](remote/bench-results/deepseek-full-test-ngld11/deepseek_profile.json)
- [3080全量运行完成状态，MT-Bench 80/80](remote/bench-results/deepseek-full-test-ngld11/suite_status.json)
- [3080显存测试摘要](remote/bench-results/deepseek-memory-20260911/draft11/memory-summary.json)
- [3080显存测试原始日志](remote/bench-results/deepseek-memory-20260911/draft11/mmlu_pro/logs/mmlu_pro_00000_12015.log)
- [4090零缓存测试原始日志](4090_zero_cache_engine.log)
- [远端证据路径与SHA256](evidence_manifest.json)
