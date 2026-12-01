# Active route-cost dynamic-K：低容量泛化复验（2026-09-07）

## 1. 本节点要回答的问题

上一节点把 accuracy-gated route-conditioned verify cost 启用到 Qwen 和 DeepSeek 共用的
training-free dynamic-K profile。本节点不修改算法和参数，只把同一实现从已通过的较高 expert
cache 容量直接迁移到约 10% 容量，验证它能否自动接近这一系统设置下的最优 fixed K，而不做
cache-ratio/model 专属调参。

本节点运行于干净的 `3e9e6f0e31124c9635871594ee0ad8c538f39323`，两个 environment
manifest 均记录 `tracked_worktree_dirty=false`。Qwen 和 DeepSeek 都使用普通 `model_free`
case，因而也验证了 active route cost 已成为两个 opt-in profile 的共同默认行为。

## 2. 不变量与公平性

- Qwen 仍使用 `k9_model_free_boundary`，候选 draft length 是连续整数 K1..9；DeepSeek 仍使用
  `deepseek_v2_lite_model_free_k6`，候选是连续整数 K1..6。最大 graph 覆盖由模型可执行范围决定，
  controller、logits/route 信号、在线 posterior、成本风险和 MPC 参数完全相同。
- 没有按模型、cache ratio、GPU 或服务器写入阈值；仅通过运行时观测自动调整。
- 每个模型都执行两轮交错 paired repeats，顺序为 fixed→dynamic、dynamic→fixed，以减少热状态和
  时间漂移偏差；fixed/dynamic 使用相同请求、cache ratio、profiling 和 verify-bucket warmup。
- ratio 0.10 的既有连续 fixed sweep 中，两模型最优点都是 K1，因此本节点用 matched fixed-K1
  作为 oracle 对照，而不是选择宽松的固定基线。
- 验收采用用户允许的 aggregate paired geometric-mean `<=5%` fallback；同时保留每轮结果，
  不隐去抖动。

## 3. 性能结果

| 模型 | 实际 cache ratio | fixed-K1 TPOT | dynamic TPOT | paired delta | 单轮 delta | 有效请求 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-30B-A3B | 0.1015625 | 45.929996 ms | 46.996805 ms | **+2.3227%** | +2.2406%, +2.4049% | 16/16 + 16/16 |
| DeepSeek-V2-Lite | 0.09375 | 48.773702 ms | 49.680202 ms | **+1.8586%** | -2.5290%, +6.4436% | 32/32 + 32/32 |

两模型 aggregate 都在最优 fixed-K1 的 5% 内。Qwen 两轮都达标；DeepSeek aggregate 达标，
但第二轮超过 5%，因此当前结论是“低容量自动接近 oracle 的总体性能已通过”，不是“每次单轮都
低于 5%”。后续容量矩阵应增加 repeat/seed 并同时报告 worst repeat。

低容量下 controller 按成本自动收缩，而不是继续沿用高容量的长 K：

| 模型 | 两轮实际 draft-K histogram | 两轮 MPC target histogram |
|---|---|---|
| Qwen | `{0:13, 1:1121, 2:12, 3:14, 4:8}` | `{2:875, 3:197, 4:135, 5:8}` |
| DeepSeek | `{0:21, 1:1215, 2:22, 3:1, 4:10}` | `{2:1174, 3:27, 4:68, 5:10}` |

K0 是请求末端没有新增 draft token 的记录；有效运行仍可从连续整数候选中选择，低容量工作点
自然集中于 K1。少量 K2/K3/K4 决策以及更宽的 lookahead target 也证明 controller 并未被配置
硬编码为 fixed-K1。

## 4. 组件准确性与安全回退

两轮 profile 合并后的组件指标：

| 模型 | acceptance bias / MAE / ECE | warm verify bias / MAE | route base MAE | route-conditioned MAE | active gate / signal / decisions |
|---|---:|---:|---:|---:|---:|
| Qwen | -0.213830 / 0.491844 / 0.229670 | +1.374449 / 5.364157 ms | 21.473570 ms | 21.092509 ms | 10 / 42 / 1215 |
| DeepSeek | -0.282739 / 0.513932 / 0.289494 | -0.353364 / 4.389515 ms | 22.050351 ms | 21.650973 ms | 12 / 43 / 1279 |

低 cache ratio 下 acceptance 估计明显偏保守，符合避免旧 predictor 乐观放大 length 的目标。
bucket-history verify cost 在大量 warm 样本上已较准；严格 causal route 对齐样本很稀疏，且 route
residual 的绝对误差仍较大。accuracy gate 因此只让 correction 影响 Qwen 10/1215、DeepSeek
12/1279 个决策，其他决策自动回退 bucket-history base cost。route-conditioned MAE 仍分别改善
1.77% 和 1.81%，但本节点的主要价值是证明弱信号不会被强制放大。

## 5. 复现实验

Qwen E120：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen \
  --cases fixed_k1,model_free --paired-repeats 2 \
  --qwen-dataset-samples 8 --cache-ratio 0.10 \
  --warmup-verify-buckets --gpu 2 --cpus 64-96 \
  --dist-port-base 43800 \
  --output-root results/model_free_dynamic_k_optimization_20260907/e120_qwen_capacity010_active_default_paired
```

DeepSeek E121：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase screen \
  --cases fixed_k1,model_free --paired-repeats 2 \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --cache-ratio 0.10 --warmup-verify-buckets \
  --gpu 1 --cpus 0-63,128-191 --dist-port-base 43900 \
  --output-root results/model_free_dynamic_k_optimization_20260907/deepseek_e121_gpu1_capacity010_active_default_paired
```

完整 command argv、environment/provenance、逐请求 rows、profiles、组件分析和 paired comparison
分别保存在上述两个结果目录；headline 数字取自各目录的 `comparison.json`，组件数字取自两轮
`model_free/model_free_analysis.json` 的 count-weighted 合并。

## 6. 决策与下一步

接受 `3e9e6f0` 的同一 active continuous-MPC 实现在约 10% cache 容量上的泛化证据。结合上一
节点较高容量结果，目前 Qwen/DeepSeek 均未做独立算法调优，也没有为低容量切换 profile。
生产 `auto` 暂不晋级；下一步用自动化 capacity-matrix/oracle runner 覆盖中间容量和更多 repeat，
优先降低 DeepSeek 单轮方差，并将“连续整数 K、matched fixed oracle、组件准确性、worst repeat”
固化为统一报告，而不是手工为每个 ratio 搜参数。
