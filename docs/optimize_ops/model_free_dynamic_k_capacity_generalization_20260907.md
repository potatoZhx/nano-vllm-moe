# Training-Free Dynamic-K 容量泛化验证节点（2026-09-07）

分支：`research/model-free-dynamic-k`

基线 commit：`22b9a94 perf(spec): make dynamic-k risk and cost adaptive`

对应 commit：`test(spec): qualify dynamic-k under cache pressure`

## 1. 节点边界

本节点不修改 Qwen/DeepSeek 共用的 adaptive-risk 算法，而是补齐跨 expert-cache 容量的可复现
门禁：统一 driver 新增 `--cache-ratio`，同一次 paired run 的 fixed/dynamic case 必须使用同一
覆盖值；comparison 把 `cache_ratio` 加入 baseline 可比字段，并且只有 workload、输出长度、
batch 和默认 cache ratio 都匹配时才允许比较历史绝对 gate。

这避免了两个错误结论：低容量运行不能因为绝对 TPOT 高于默认容量历史值而被当成算法退化；
外部 baseline 的 cache ratio 不同时也不能计算伪造的 delta。

## 2. DeepSeek 低容量 paired 实验

使用 E33 相同的 MMLU-Pro offset 0、8 requests×64 output、seed 20260719 和 512 context，将
DeepSeek expert cache ratio 从默认 `0.65625` 降到 `0.50`。CPUInfer 继续自管 NUMA affinity。

| ID | 执行顺序 | fixed K4 | dynamic K4/6 | delta | 结果 |
|---|---|---:|---:|---:|---|
| E38 | fixed→dynamic | 27.306295 | 27.836501 | `+1.942%` | 单轮 strict baseline gate 未过 |
| E39 | dynamic→fixed | 30.041199 | **27.472794** | `-8.550%` | 8/8 valid，通过 |
| 合并 | 顺序平衡的 16 个测量 | 28.673747 | **27.654648** | `-3.554%` | 不差于 fixed K4 |

E38/E39 中 dynamic 分别在 5/120、3/121 个决策边界扩展到 K6，绝大多数选择 K4。route
resident overlap 从默认容量 E33 的 `0.810885` 降到 `0.718357 / 0.717835`，route factor 为
`0.994438 / 0.991814`；它仍被保留并在低 resident-mass tail 提供绝对安全 guard。prediction
bias 为 `-0.036143 / -0.020836`，保持保守方向；平均 lookahead risk penalty 从默认容量 E33
的 2.169814 ms 增至 `3.201215 / 3.112901` ms，说明在线成本误差会随容量压力自然收紧 K。

所有输出均通过长度和标准采样 validation。有效保留路径：

```text
results/model_free_dynamic_k_optimization_20260906/
  deepseek_e39_capacity050_mmlu8_reverse/
```

E38 的 headline、顺序与诊断已写入本文和总进度文档；按结果卫生规则，单轮 strict gate 失败的
raw 在 E39 有效复验后移入可恢复回收站。

## 3. 复现

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases model_free,fixed_k4 \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 8 \
  --deepseek-dataset-offset 0 --cache-ratio 0.5 \
  --gpu 0 --dist-port-base 44670 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e39_capacity050_mmlu8_reverse
```

`--cache-ratio 0`（默认）保留 profile 自身容量；显式值必须位于 `(0, 1]`。driver 写入的 summary
会记录实际 `cache_ratio`，comparison 只比较一致容量。

## 4. 相关负面探索

本节点前先测试相对历史 route-residency guard（E37）。它令 route factor 均值从 1.0 变为
0.973823，但闭环早期一次决策改变后出现 13 次 K9，Qwen screen 为 28.644207 ms，比 fixed K6
慢 2.288%。该算法代码已完全回退、raw 已清理。结论是异步 route 波动不应直接作为高增益
acceptance 修正；当前 route 信号继续作为绝对低 resident-mass veto，并由实际 verify cost
吸收一般容量变化。

另比较精确 Shannon entropy 的 logsumexp 恒等式 kernel：数值误差为 0，但当前 GPU/Qwen
151936 vocabulary 的 median 为 98.3 us，慢于现实现 85.0 us，因此不修改 sampler。

## 5. 验证与决策

runner 定向测试：`9 passed`；完整 dynamic-K 定向 suite 为 `152 passed, 4 subtests passed`，
覆盖 cache-ratio CLI 展开、默认值、baseline mismatch 和历史 gate 容量合同。维护 suite 为
`667 passed, 7 skipped, 8 deselected, 7 subtests passed`；相对 `22b9a94` 增加一个普通 pass，
无新增失败。compileall 和 `git diff --check` 通过。

容量 0.50 的顺序平衡 paired 结果比 fixed K4 快 3.554%，接受该实验/门禁增强。它提供的是
当前服务器上不同 cache 容量的实证，不等价于已经证明所有 GPU/服务器泛化；下一步仍需在
不同物理 GPU 或服务器复验，不添加 GPU 名字或容量专属算法常量。
