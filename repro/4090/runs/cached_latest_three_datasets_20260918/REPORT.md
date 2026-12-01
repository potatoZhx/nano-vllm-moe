# CACHED 最新默认配置：三数据集，无额外显存预算

已完成 314/314；每个数据集一次正式运行。

使用 config=auto，模型Qwen3-30B-A3B。direct-active=all，staging=0，默认2016缓存槽位（32.8125%），最大K=9，CPU expert 16线程。保留默认gpu_memory_utilization=0.99及自动KV分配，没有分档HBM上限、缓存容量或KV容量覆盖。
采样temperature=0.8、top-k=40、top-p=0.95；原生EOS停止，最多512 tokens。种子20260719+source_index；GPU1、CPU32–63。复用原benchmark数据加载/提示词和TPOT测量函数，MMLU-Pro validation 70、MT-Bench首轮80、HumanEval164。与20260914固定512、ignore_eos=true、top-k=0、top-p=1的旧三数据集结果口径不同。
TPOT为逐请求 decode_sec/(生成tokens−1) 的算术平均。每数据集一个独立引擎，warmup不计入正式统计。显存按NVML 0.5秒采样，含加载和warmup。

| 数据集 | 完成 | 平均TPOT ms/token | 中位TPOT | 实际缓存比例 | 峰值GiB | 平均输出tokens |
|---|---:|---:|---:|---:|---:|---:|
| mmlu_pro | 70/70 | 24.682 | 24.576 | 32.8125% | 23.922 | 509.21 |
| mt_bench | 80/80 | 23.439 | 23.123 | 32.8125% | 23.922 | 512.00 |
| humaneval | 164/164 | 25.505 | 25.655 | 32.8125% | 23.422 | 512.00 |
