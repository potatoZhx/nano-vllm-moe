# Training-Free Dynamic-K 设备泛化与环境溯源节点（2026-09-07）

分支：`research/model-free-dynamic-k`

基线 commit：`c5e2595 test(spec): qualify dynamic-k under cache pressure`

对应 commit：`test(spec): qualify dynamic-k across physical devices`

## 1. 节点边界

本节点不修改 Qwen/DeepSeek 共用的 adaptive-risk 算法，也不根据 GPU 编号、主机名或单次
TPOT 增加特例。它完成两件事：

1. 在同一服务器的另一张物理 GPU 上复验两个模型；
2. 让实验 runner 自动写入机器可读 `environment.json`，记录跨 GPU/服务器审计所需的环境
   provenance。

当前服务器的四张卡均为 24564 MiB RTX 4090。既有正式结果使用 Qwen GPU2、DeepSeek GPU0；
本节点分别改用 GPU3（PCI `00000000:E1:00.0`）和 GPU1（PCI
`00000000:61:00.0`）。因此本节点验证的是同型号、同容量、同服务器内的物理卡复现，不等价
于不同 GPU 架构或不同服务器的外推证明。

## 2. 实验环境 manifest

`scripts/run_model_free_dynamic_k_optimization.py` 现在在 resource guard/benchmark 之前原子写入：

```text
<output-root>/environment.json
```

字段包括：

- model family、phase、cache-ratio override、GPU selector 与请求的 CPU list；
- hostname、platform、逻辑 CPU 数、runner 启动时允许的 CPU set 与在线 NUMA node；
- 被 selector 选中的 GPU index、UUID、型号、PCI bus、显存和驱动版本；
- Git revision 与 tracked-worktree dirty 状态。

最终 `comparison.json` 的 `environment_path` 和任何状态下的 `runner.status.json.environment`
都会链接该文件。GPU 查询采用 best-effort：没有 `nvidia-smi`、查询超时或 selector 无匹配时，
manifest 记录 `query_error`，但不会把一个本来有效的 benchmark 变成失败。这使异构服务器上的
结果可审计，同时不把某一种硬件发现工具变成运行前提。

真实 dry-run 证据：

```text
results/model_free_dynamic_k_optimization_20260906/
  provenance_manifest_smoke/environment.json
```

该文件正确解析 GPU3 为 RTX 4090、24564 MiB、PCI `E1:00.0`，并记录 256 logical CPUs、
NUMA `0-1` 和请求的 `64-96` CPU 合约。

## 3. DeepSeek：GPU1 顺序平衡 paired gate

从 benchmark 已缓存的 MMLU-Pro validation JSONL 取 offset 0 的同一组 8 个请求；每个请求
64 output tokens、512 context、seed 20260719、默认 cache ratio 0.65625。固定与 dynamic 在
每一轮使用同一物理卡和资源合同，第二轮反转 case 次序。

| ID | 顺序 | fixed K4 | dynamic K4/6 | delta | validation |
|---|---|---:|---:|---:|---|
| E40 | dynamic→fixed | 23.014888 | **22.094309** | `-4.000%` | 8/8 + 8/8 valid |
| E41 | fixed→dynamic | 23.449959 | **22.450295** | `-4.263%` | 8/8 + 8/8 valid |
| 合并 | 16 个 paired 测量 | 23.232423 | **22.272302** | `-4.133%` | 通过 |

E40/E41 共 241 个 dynamic verify rounds，仅 6 次从 K4 扩展到 K6；boundary continue/decision
为 `6/225`。route resident overlap 分别为 `0.795042/0.802326`、route factor 均为 1.0；平均
risk penalty 为 `2.331988/2.085033 ms`。prediction-minus-outcome 为
`-0.053770/-0.037351`，保持保守方向。相同控制器没有因换 GPU 编号改变策略尺度。

保留结果：

```text
results/model_free_dynamic_k_optimization_20260906/
  deepseek_e40_gpu1_mmlu8_reverse/
  deepseek_e41_gpu1_mmlu8_forward/
```

## 4. Qwen：GPU3 screen 方差与正式 gate

### 4.1 顺序平衡 screen 是负面样本

先使用 4 requests × 128 output 的 screen：

| ID | 顺序 | fixed K6 | dynamic K6/9 | delta |
|---|---|---:|---:|---:|
| E42 | fixed→dynamic | **26.899574** | 30.360234 | `+12.865%` |
| E43 | dynamic→fixed | 27.659190 | **27.459278** | `-0.723%` |
| 合并 | 8 个测量 | **27.279382** | 28.909756 | `+5.977%` |

这个短 screen 没有通过聚合相对门槛，不能被隐藏。诊断也没有显示 GPU3 上控制器失控：E42/E43
的 K9 次数为 `13/14`，route overlap 为 `0.801855/0.775607`，prediction bias 为
`-0.018847/-0.026214`。主要差异来自 standard-sampling 轨迹：dynamic verify rounds 为
95/86，observed acceptance 为 0.903720/0.925439；甚至两轮 fixed K6 在同 seed 下的 output
digest 也不同。4 个请求不足以把轨迹和进程方差平均掉。

### 4.2 24×512 正式 gate 通过

E44 按 `docs/unified_mainline_plan.md` 的完整 MMLU-Pro 24 requests × 512 output 合约运行，结果：

| candidate | GPU | TPOT | p50 | p90 | valid | 对 fixed K6 |
|---|---:|---:|---:|---:|---:|---:|
| E31 dynamic | 2 | 25.928680 | - | - | 24/24 | `-0.621%` |
| E44 dynamic | 3 | **25.704401** | 25.918 | 27.137 | 24/24 | `-1.481%` |
| historical hard gate | - | 27.498895 | - | - | - | - |

E44 比硬门槛低 6.526%，比 GPU2 上同一 dynamic profile 的 E31 低 0.865%。这里的 fixed
K6 对照 `26.090690 ms` 来自同 workload 的既有 GPU2 E00，而不是 GPU3 同进程 paired run；
所以最强结论是 GPU3 的绝对正式 gate 通过，不能从该表推导精确的跨卡加速比。

保留结果：

```text
results/model_free_dynamic_k_optimization_20260906/
  qwen_e44_gpu3_formal_gate/
```

E42/E43 的负面指标和诊断固化后，被 E44 正式 gate 取代，raw 按结果卫生规则移入可恢复回收站。
第一次被人工中止的 E42a 没有 summary/comparison，已在重跑前移入回收站且不参与任何结论。

## 5. 复现命令

DeepSeek 顺序平衡的第二轮：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases fixed_k4,model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 8 \
  --deepseek-dataset-offset 0 --cache-ratio 0 \
  --gpu 1 --dist-port-base 44720 --seed 20260719 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e41_gpu1_mmlu8_forward
```

Qwen GPU3 正式 gate：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 3 --cpus 64-96 --dist-port-base 44780 --seed 20260719 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/qwen_e44_gpu3_formal_gate
```

Qwen 继续保留主线的 `taskset 64-96` 比较合约。runtime 会提示 CPUInfer 更适合自管 NUMA
affinity，但既有 GPU2 正式 gate 也有同一提示；本节点没有在换 GPU 的同时改变 CPU 合约。
去掉外层 taskset 应作为单独的 paired 可移植性实验，不能与本节点混算。

## 6. 验证与决策

runner 定向测试为 `13 passed`；完整 dynamic-K 定向 suite 为
`156 passed, 4 subtests passed`。raw broad suite 为
`694 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`；8 个 failure 和 33 个 error
与既有历史指纹完全相同，本节点只增加普通 pass。compileall 与 `git diff --check` 通过。

本节点接受环境 manifest 实现和同服务器跨物理卡验证：DeepSeek 的两轮 paired 聚合改善
4.133%，Qwen 的正式 gate 通过。算法、K graph bucket 和 `auto` 选择均不变。证据仍局限于一台
服务器、同一 RTX 4090 型号与容量；下一步应在不同服务器/GPU 架构运行相同 manifest-aware
gate，并继续研究 workload/SLO-aware objective，而不是添加硬件名字阈值。
