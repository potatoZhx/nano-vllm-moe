# Training-Free Dynamic-K 持续优化进度（2026-09-06）

## 1. 目标与验收合同

目标是在 `research/model-free-dynamic-k` 分支替换依赖耗时数据收集和训练的 acceptance
predictor，同时优化仓库已适配的 Qwen3-30B-A3B 与 DeepSeek-V2-Lite TPOT。

性能合同沿用 `docs/unified_mainline_plan.md`：

| 模型 | 正式 workload | 历史参考 | 2% hard gate | 资源合同 |
|---|---|---:|---:|---|
| Qwen | MMLU-Pro 24 requests × 512 output | 26.959701 | 27.498895 ms/token | GPU 2，CPU 64--96 |
| DeepSeek | `per_layer_slots` 1 request × 64 output | 22.119000 | 22.561380 ms/token | GPU 0，CPUInfer 自管 NUMA affinity |

附加要求是：不加载 acceptance/verify-cost checkpoint，不生成训练集；输出 validation 必须
通过；失败、无效或被修复取代的 raw result 移入可恢复回收站。`results/` 被 gitignore，本文
记录所有保留结果的路径和 headline metric。

每个有效节点必须在同一 commit 内维护实现、README、总进度与一份独立节点文档：

| 节点 | 状态 | TPOT | 独立文档 | `auto` 决策 |
|---|---|---:|---|---|
| Qwen analytic entropy/route K6/9 | gate 通过 | 26.295574 | `model_free_dynamic_k_qwen_20260906.md` | 保持 fixed K6 |
| DeepSeek online-history K4/6 | gate 通过 | 20.867212 | `model_free_dynamic_k_deepseek_20260906.md` | 保持 fixed K4 |

## 2. 初始证据与设计选择

现有 trained predictor 的 MTBench test 在 true alpha < 0.5 区间有 +0.2236 bias，
threshold=0.85 false-safe rate 为 25.66%。因此首先限制乐观方向，而不是继续扩大训练集。

参考的 [AdaServe](https://arxiv.org/abs/2501.12162) 将动态 speculation 作为硬件感知的在线
serving policy；[AdaEDL](https://arxiv.org/abs/2410.18351) 证明 entropy 可构成
training/parameter-free early-stop signal。本系统还能看到 MoE reroute、accepted prefix、首次
拒绝、K/graph bucket 和实际 latency，因而最终采用：

1. Qwen：复用 sampler entropy，并以低于 0.5 的 route overlap 作为异常保护；
2. DeepSeek：使用 verify outcome 的 depth-conditioned prior-weighted posterior，首次拒绝后的
   token 按 censored data 忽略；
3. 两模型：history latency EWMA，只在 Kmin/Kmax 对应的精确 CUDA Graph bucket 比较 expected
   TPOT，继续需要至少 0.5 ms/token 预测收益。

## 3. 实现演进

### 3.1 Qwen

初版按 `B(q)=clamp(1-sqrt(gamma*H(q)),0,1)` 计算全词表 entropy proxy，并直接乘 route
overlap。真实 screen 发现常规 route overlap 已反映在输出 logits 中，直接相乘会重复惩罚。
最终改为 `B(q)*clamp(overlap/0.5,0,1)`，只保护异常低 overlap。

第二个热点是 predictor tail 重算 full-vocabulary softmax。最终 Sampler 返回 token 时一并返回
同一 distribution 的 entropy，draft CUDA Graph tail 延后到 sampling launch 后 replay，并在
既有 token D2H sync 前完成。K6 做完 K6/K9 决策后，K7--9 跳过 acceptance tail 与 readback。

### 3.2 DeepSeek

DeepSeek 的 26 个物理 MoE layer 已能映射到连续 feature row，analytic estimator 可以运行，
但 standard-sampling 实验表明 entropy gamma 对 policy 极敏感：默认 gamma 使 signal 过低；
放宽 gamma 又产生乐观 bias 和过长 K。

第一版 online-history 错误地把最近 signal 外推到未来 depth，仍会忽略 depth 5/6 自身更低的
条件接受率。修复后为每个 depth 独立维护：

```text
posterior_mean[d] = (8 * 0.9 + successes[d]) / (8 + observations[d])
```

接受前缀只为可观测 depth 记 success，首次拒绝位置记 failure，后续位置不记 trial。K4 时
直接取 depth 5/6 posterior 预测 K6。`online_history` source 不构造 estimator，draft hot path
也不做 entropy/route copy。

## 4. 实验入口与复现命令

统一 driver：`scripts/run_model_free_dynamic_k_optimization.py`；trace analyzer：
`scripts/analyze_model_free_dynamic_k.py`。driver 支持 `--dry-run`、`--detach`、原子 status、逐
case command/log，以及 Qwen/DeepSeek 分别正确的 GPU/CPU 资源合同。

Qwen final gate：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 42720 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e07_gate_margin050
```

DeepSeek final paired gate：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --gpu 0 --dist-port-base 42920 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e07_gate
```

DeepSeek 命令刻意没有 `taskset`。每个 case 的完整展开命令保存在其 `command.txt`；根目录
`commands.json`、`runner.status.json` 和 `comparison.json` 记录调度与 gate 状态。

分析命令：

```bash
python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/e06_screen_margin050/model_free \
  --output \
  results/model_free_dynamic_k_optimization_20260906/e06_screen_margin050/model_free/model_free_analysis.json

python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e07_gate/model_free \
  --output \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e07_gate/model_free/model_free_analysis.json
```

## 5. 实验账本

### 5.1 Qwen

| ID | 配置 / 目的 | TPOT ms/token | 结论 / raw path |
|---|---|---:|---|
| E00 | 24×512 branch fixed K6 baseline | 26.090690 | 保留：`.../e00_fixed_k6/` |
| E01 | 4×128 初版 boundary screen | 27.057708 | 有效探索；pred 0.8970、observed 0.9404；`.../e01_screen_model_free/` |
| E02 | 4×128 fixed K6 screen control | 28.003384 | 同 screen control；`.../e02_screen_fixed_k6/` |
| E03 | 24×512 初版 gate | 26.332967 | 通过 hard gate；`.../e03_gate_model_free/` |
| E04 | 只用 recent-window forecast | 29.672326 | 被 E06 修复取代，已移入回收站 |
| E05 | entropy-only | 28.361585 | 被 route anomaly guard 取代，已移入回收站 |
| E06 | 4×128 final 0.5 ms continue margin | 26.373635 | 比 E02 -5.82%；`.../e06_screen_margin050/` |
| E07 | 24×512 final gate | 26.295574 | 正式通过；`.../e07_gate_margin050/` |

E07 为 24/24 valid，p50 26.314137、p90 27.780897。相对 E00 为 +0.204884 ms/token
（+0.785%）；相对当前主线 26.602455 为 -1.153%；比 27.498895 hard gate 低 4.376%。

E06 的 397 个可观测 trial 中 prediction mean 0.898738、observed mean 0.949622、bias
-0.050884；74 次 K6 boundary decision 为 continue 20 / stop 54，K histogram
`{0:1,3:1,4:1,5:1,6:54,9:20}`，route overlap/factor mean 为 0.753422/0.990583。

### 5.2 DeepSeek

| ID | 配置 / 目的 | TPOT ms/token | 结论 / raw path |
|---|---|---:|---|
| E01 fixed | fixed K4 screen | 21.275571 | 初始 control；`.../deepseek_e01_screen/fixed_k4/` |
| E01 analytic | gamma 0.2 + route guard | 22.492714 | 总停 K4，prediction 0.3157 vs observed 0.9216；保留负面机制证据 |
| E02 | direct fixed K6 ablation | 20.823 | 比 E01 fixed K4 -2.13%；`.../deepseek_e02_fixed_k6/` |
| E03 | entropy-only, gamma 0.005 | 27.797 | 几乎总 K6，prediction 0.898 vs observed 0.822，已移入回收站 |
| E04 | 初版 online recent forecast | 24.272848 | future-depth forecast 错误，已移入回收站 |
| E05 | depth posterior，0.5 ms margin | 22.122152 | 通过历史 2% gate；`.../deepseek_e05_depth_posterior/` |
| E06 | depth posterior，zero margin | 30.371837 | K6 过多且 bias +0.0801，已移入回收站 |
| E07 fixed | 正式同轮 fixed K4 | 24.213210 | 本轮 control variance 较高；`.../deepseek_e07_gate/fixed_k4/` |
| E07 dynamic | 正式 online-history K4/6 | 20.867212 | gate 通过、同轮 -13.819%；`.../deepseek_e07_gate/model_free/` |

E07 dynamic 为 1/1 valid，decode 47.922 token/s，prediction mean 0.902431、observed mean
0.945455、bias -0.042524；10 次边界 decision 均继续，K histogram `{2:1,6:10}`。

E05 是必要的 variance 对照：prediction/observed 为 0.896337/0.923077，bias -0.026740，
K histogram `{0:1,4:13,6:1}`，TPOT 22.122152。它超过当前主线 21.544278，但仍低于历史
hard gate；E07 则同时好于当前主线、历史参考和同轮 fixed K4。由于每轮仅一请求，不能以
E07 单点宣布稳定的 13.8% 普适收益。

所有路径均相对于：

```text
results/model_free_dynamic_k_optimization_20260906/
```

## 6. 清理记录

修复后被替代的 raw source 已通过 `gio trash` 移入可恢复回收站：

```text
e04_screen_model_free_window_only/
deepseek_e03_entropy_scaled/
deepseek_e04_online_history/
deepseek_e06_zero_margin/
deepseek_dry_run/
validation_dry_run_qwen/
validation_dry_run_deepseek/
```

早期 Qwen entropy-only E05 也已在此前移入回收站。本文保留其 metric、失败原因和原逻辑
路径；没有把失败/无效 raw result 当成验收证据。

## 7. 验证

定向 suite：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python -m pytest -q \
  tests/test_model_free_acceptance.py \
  tests/test_sampling_params_and_sampler.py \
  tests/test_spec_engine_flow.py \
  tests/test_file_config.py \
  tests/test_eval_tpot_config.py \
  tests/test_model_free_dynamic_k_runner.py \
  tests/test_analyze_model_free_dynamic_k.py
```

结果为 `88 passed, 4 subtests passed`。覆盖 model-free estimator、sampler entropy、online
censored statistics、future-depth forecast、跳过 extractor 热路径、两模型完整 runtime
config、benchmark preset/command、comparison gate 和 analyzer。`compileall`、`git diff
--check` 也通过；Qwen/DeepSeek driver dry-run 均正确展开，临时 dry-run 目录在核对后移入
回收站。

维护套件沿用主线的 7 个历史文件 ignore 和 8 个明确 node deselect，结果为：

```text
653 passed, 7 skipped, 8 deselected, 7 subtests passed
```

主线记录为 `648 passed, 7 skipped, 8 deselected, 3 subtests passed`，因此新增 5 个普通测试
和 4 个 subtests 全部通过，零 failure/error。

另执行 raw broad suite：

```bash
python -m pytest -q --continue-on-collection-errors tests
```

结果为 `676 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`。8 个 failure 与主线
记录的旧 CUDA/operator/mock node 完全同名；33 个 error 均属于主线已分类的归档脚本、旧
constructor 或缺失 benchmark source。相对账本所写 31 errors，多出的两个是
`test_acceptance_position_stats.py` 和 `test_acceptance_predictor.py` 的 collection-time missing
module，普通 raw `pytest tests` 也会首先在这两个节点停止；本次修改没有引入新失败指纹。

## 8. 决策

本轮接受 Qwen `model_free_dynamic_k` 和 DeepSeek `deepseek_model_free_dynamic_k` 为 opt-in
training-free profile；benchmark preset 分别为 `k9_model_free_boundary` 与
`deepseek_v2_lite_model_free_k6`。

不修改生产 `auto`：Qwen 同 workload 的 branch fixed K6 仍快 0.785%；DeepSeek 虽正式 gate
更快，但单请求轮次在 20.867--22.122 ms/token 间波动，同轮 fixed control 也偏离历史值。
下一次晋级评估应增加 DeepSeek 请求数并做至少五个 seed 的交错 paired run。
