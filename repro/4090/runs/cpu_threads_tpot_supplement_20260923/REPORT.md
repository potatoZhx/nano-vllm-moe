# CPU 线程补充实验

补测正式结果：24/24 组、1920/1920 条请求；烟测：24/24 组、48/48 条。审计问题：0。

原实验 30 组 / 2400 条已完成，本报告复用原始统计并保留其来源。补测包括原生24线程6组、DeepSeek三数据集配置6组、MoE-SpAc外部taskset12组。所有补测在GPU1 RTX4090串行执行，MT-Bench首轮80条、输出预算512、每组一次。

线程档位：4、8、16、24、32、64。native横轴表示专家/原生计算线程数；taskset横轴表示允许使用的不同物理核心数，CPU0至N−1，不能解释为实际创建线程数。

## 配置与历史结果

nano auto沿用原实验采样(.8/40/.95)、原生EOS、context8192；DeepSeek为均匀42 slots/层及round_robin。三数据集配置恢复此前14.140 ms对应的严格drop_miss、profile-weighted分层1092 slots（38–48/层）、greedy、seed42+i、ignore_eos=True固定512、context4096、25 KV blocks、32-token预热、NUMA0内存及CPU0–63；仅KT专家线程数随横轴改变，BLAS/OpenMP保持1。167个相关推理/配置源码与历史冻结哈希一致。

MoE-SpAc taskset使用与原实验相同的二进制、模型、Qwen B24 1106 slots / DeepSeek256 slots、输入和采样；移除-t/-tb/-td/-tbd以及OMP/MKL等线程限制。实际默认线程池与逐请求CPU亲和性另存。烟测使用只观察的OpenMP拦截器，正式测量移除。

此前14.140 ms与原实验16线程16.799 ms的协议不同，包括采样、rerouting、分层容量、上下文、库线程和NUMA设置；该差异不能归因于单一因素。此次恢复历史协议形成独立曲线，不覆盖auto结果。

主表为逐请求原生TPOT算术平均：nano decode/(N−1)，KT graph replay，MoE-SpAc decode/N；CSV同时保存补测的pooled TPOT。历史协议固定长度，所以两种汇总完全相同。各框架原生口径仍有差异；一次测量不估计重复误差。

## Qwen3-30B-A3B 正式 TPOT（ms/token）

|N|nano auto|KT native|MoE-SpAc native|MoE-SpAc taskset|
|---:|---:|---:|---:|---:|
|4|27.823|90.371|49.880|90.037|
|8|25.865|58.600|41.170|73.432|
|16|23.061|49.718|37.575|55.978|
|24|23.949|36.778|31.100|52.174|
|32|21.779|33.646|37.738|51.963|
|64|21.429|25.219|38.987|48.395|
## DeepSeek-V2-Lite 正式 TPOT（ms/token）

|N|nano auto|KT native|MoE-SpAc native|MoE-SpAc taskset|nano 三数据集配置|
|---:|---:|---:|---:|---:|---:|
|4|19.816|59.733|33.019|51.404|16.860|
|8|19.350|37.808|26.269|46.107|16.212|
|16|16.799|33.544|24.562|32.341|14.182|
|24|15.973|22.956|24.935|27.413|13.346|
|32|15.313|21.157|18.079|24.966|12.950|
|64|14.630|14.747|18.013|23.869|42.097|

历史三数据集16线程参考：14.140 ms；本轮对应值以最右列为准。

## 补测烟测（仅预览，未计入正式统计）

|配置|模型|N|请求数|TPOT ms/token|
|---|---|---:|---:|---:|
|native/kt|deepseek|24|2|22.782|
|native/nano|deepseek|24|2|16.116|
|native/spac|deepseek|24|2|21.112|
|native/kt|qwen|24|2|36.572|
|native/nano|qwen|24|2|25.510|
|native/spac|qwen|24|2|37.773|
|taskset/spac|deepseek|4|2|61.498|
|taskset/spac|deepseek|8|2|56.308|
|taskset/spac|deepseek|16|2|38.042|
|taskset/spac|deepseek|24|2|31.975|
|taskset/spac|deepseek|32|2|28.832|
|taskset/spac|deepseek|64|2|27.496|
|taskset/spac|qwen|4|2|120.562|
|taskset/spac|qwen|8|2|97.766|
|taskset/spac|qwen|16|2|72.313|
|taskset/spac|qwen|24|2|63.958|
|taskset/spac|qwen|32|2|62.642|
|taskset/spac|qwen|64|2|60.525|
|three_dataset/nano|deepseek|4|2|21.235|
|three_dataset/nano|deepseek|8|2|21.252|
|three_dataset/nano|deepseek|16|2|18.295|
|three_dataset/nano|deepseek|24|2|15.879|
|three_dataset/nano|deepseek|32|2|16.238|
|three_dataset/nano|deepseek|64|2|52.611|

每组烟测只有请求81、133各一次，输出64，不能替代完整80条结果。

![qwen](qwen_tpot_threads.png)

![deepseek](deepseek_tpot_threads.png)

[合并汇总CSV](combined_summary.csv) · [补测逐请求CSV](per_request.csv) · [审计](audit.json)

[原实验报告](/home/linke/cpu_threads_tpot_20260922/REPORT.md) · [14.140 ms历史报告](/home/linke/nano-vllm-moe-dynamic-k-adaptive/results/deepseek_no_reroute_rebench_20260921/FINAL_SUMMARY.md)
