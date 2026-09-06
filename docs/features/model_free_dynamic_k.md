# Qwen Training-Free Dynamic-K

状态：opt-in 实现已完成并通过 TPOT gate；生产 `auto` 保持 fixed K=6。

分支：`research/model-free-dynamic-k`

日期：2026-09-06

## 结论

Qwen dynamic K 已不依赖离线数据收集、acceptance checkpoint 或 trained verify-cost model。
最终策略在 K6/K9 两个精确 verify CUDA Graph 边界之间选择：

```text
sampler full-vocabulary entropy
  × low-route-overlap anomaly guard
  + online draft/verify latency EWMA
  → expected TPOT(K6) vs expected TPOT(K9)
```

24×512 MMLU-Pro gate 为 26.295574 ms/token，低于当前主线 26.602455 和历史 2% hard gate
27.498895；同 workload branch fixed K6 为 26.090690，因此保持 opt-in。

## 为什么替换 trained predictor

已有 Qwen MLP 的 MTBench test 在 true alpha < 0.5 区间 true/predicted mean 为
0.1838/0.4074，bias +0.2236，threshold=0.85 false-safe rate 25.66%。这类乐观误差会把
draft length 推得过长；而重新收集特定 workload/cache/reroute 数据是原方案最昂贵的部分。

[AdaServe](https://arxiv.org/abs/2501.12162) 表明 speculation 可以作为硬件感知、随 workload
调整的在线 policy；[AdaEDL](https://arxiv.org/abs/2410.18351) 以 draft entropy 构造
training/parameter-free early stopping。本实现结合后者与 self-speculative MoE 独有的实际
reroute 信息。

## Signal

对 sampler 实际 distribution `q`：

```text
H(q) = -sum_v q(v) log q(v)
B(q) = clamp(1 - sqrt(gamma * H(q)), 0, 1)
```

`gamma=0.2`。standard sampling 的 distribution 包含 temperature/top-k/top-p；greedy 使用
temperature=1 raw distribution。Sampler 在同一次 softmax 中返回 token 与 entropy，CUDA
Graph tail 在 sampling launch 后、既有 token D2H sync 前消费 entropy。

逐层 original/executed route overlap 为：

```text
R_l = sum_e min(w_original_l(e), w_executed_l(e))
R   = mean_l R_l
alpha = B(q) * clamp(R / 0.5, 0, 1)
```

expert 按 id 匹配而非 top-k slot。常规 overlap 不受罚，只有低于 0.5 的异常 reroute 才降权。

## Boundary controller

在 K6 使用最近三个 alpha 的逐序列最小值预测 K7--9，结合实际 latency EWMA 比较 K6/K9
expected TPOT。只有 K9 预计至少改善 0.5 ms/token 才继续。K7--9 不再计算 acceptance tail；
batch size 必须为 1，trained alpha calibration/verify-cost model 必须关闭。

## 使用

```python
from nanovllm import LLM

llm = LLM("/data1/models/Qwen3-30B-A3B", config="model_free_dynamic_k")
```

```bash
python scripts/bench_eval_workload_tpot.py \
  --model-path /data1/models/Qwen3-30B-A3B \
  --engine-config auto --optimized-config k9_model_free_boundary ...
```

详细实现、消融、命令、结果路径与清理记录见
[`../optimize_ops/model_free_dynamic_k_qwen_20260906.md`](../optimize_ops/model_free_dynamic_k_qwen_20260906.md)；
持续进度见
[`../optimize_ops/model_free_dynamic_k_optimization_20260906.md`](../optimize_ops/model_free_dynamic_k_optimization_20260906.md)。
