# Joint route/reroute training-free controller（2026-09-10）

## 1. 目标与结论

本节点在既有 continuous K=1..9 `online_guarded` MPC 上增加同一套、双模型共享的：

1. 分 depth sleeping-expert acceptance mixer；
2. 分 verify bucket 的 route/reroute cost ensemble；
3. request-local、prequential 的 action 安全回退；
4. 只读取可观测 accepted prefix 的自动 empirical-Bayes 参数校准；
5. 默认包含 Qwen 0.3125 与 DeepSeek 0.65625 最大容量的完整矩阵入口。

Qwen/DeepSeek 在相同 20% cache workload 的首轮 forward-only 实测分别为
`36.205879/39.858481 ms/token`。相对修改前同设置默认 controller 的
`35.923576/41.249914 ms/token`，delta 为 `+0.786%/-3.373%`，两项均满足允许的 5% fallback。
新候选暂保留为 `model_free_joint` opt-in；在 10%/30%/两个默认最大 ratio 的完整 oracle 验证完成
前，不替换已经发布的 `auto` 默认。

## 2. 算法

### 2.1 Acceptance：分 depth sleeping experts

每个 draft depth 独立维护 `online`、`logits`、`route` 三个 expert 的可观测 Brier loss。
某一步没有 logits 或 route 信号时，对应 expert 休眠，不用伪造 observation。局部 depth loss
用全局 request-local loss 作层级收缩，随后以 horizon-dependent Hedge 权重混合；verify 结果
到达前先预测、到达后才更新，拒绝后的 suffix 继续视为 censored。

`route` expert 同时要求：

- draft 原始 route 到实际 effective reroute 的 overlap；
- 同一请求内、因果可用的原始 route/cache residency 信号。

两者以几何组合进入概率折扣。因此 acceptance 路径不会再把 runtime cache overlap 覆盖到
effective-reroute overlap 的同一个字段中。DeepSeek `top_c=0` 的实际
`plan.flat_selected_effective` 也在 plan 生成后记录，而不是把原 route 错当 reroute 输出。

### 2.2 Verify cost：route/reroute × bucket ensemble

对每个 verify token bucket，在线维护四个单变量 monotone residual expert：

```text
cpu_route_work       = cpu_route_ratio * verify_tokens
weighted_cpu_work    = cpu_weight_mass_ratio * verify_tokens
unique_miss_work     = unique_miss_ratio * verify_tokens
reroute_gap_work     = (1 - effective_reroute_overlap)
                       * verify_tokens / sqrt(1 + signal_age)
```

它们与不带 route 的 history base 一起按 prequential relative absolute loss 做 Hedge。使用相对
而不是绝对毫秒 loss，使权重不依赖某张 GPU/某台服务器的延迟量级。每个 action/bucket 在真正
影响 MPC 前，还必须满足“joint prediction 相对 base 的 paired relative regret，其均值加一个
standard error 不大于 0”；证据不足或变差时自动回到 base history。

未加安全门控的 E178b Qwen 为 `36.895960 ms`。加入门控后 E179 为 `36.205879 ms`，改善
`1.870%`；DeepSeek 也从 E177 的 `40.982993 ms` 改善到 E180 的 `39.858481 ms`，改善
`2.744%`。这说明成本 MAE 较低并不等价于某个 K action 必然更好，paired action gate 是必要的。

### 2.3 自动校准

`scripts/calibrate_model_free_dynamic_k.py` 从短 pilot 的 profile JSON 中读取每轮
`drafted/accepted`，只构造 accepted prefix 加首次 rejection 的可观测 trial。它用 request
leave-one-out prequential Brier 选择 prior weight，以 Jeffreys shrink 得到 prior alpha；不训练
神经网络、不加载 predictor/cost checkpoint。输出同时包含审计 JSON 和可直接选择的 TOML
experiment profile。optimization runner 的 `--controller-calibration` 会校验 model family 与
cache ratio，并只给 model-free case 添加推荐参数，fixed-K oracle 不受影响。

E179/E180 pilot 自动生成：

| model / ratio | requests | observable trials | prior alpha | prior weight | signal interval |
|---|---:|---:|---:|---:|---:|
| Qwen / 0.20 | 8 | 702 | 0.852774 | 32 | 3 |
| DeepSeek / 0.20 | 16 | 701 | 0.781339 | 32 | 3 |

这些参数只证明自动流程可运行，尚未经过独立性能 gate，因此没有写入生产 profile。

## 3. 实验与组件准确性

公共条件：RTX 4090、固定 16 个 CPU expert threads、batch 1、temperature 0.8、真实 verify
bucket warmup、只跑 forward。Qwen 为 MMLU-Pro offset 8、8×128；DeepSeek 为 offset 0、
16×64；请求全部有效。

| model | old default | joint safe | delta | acceptance bias / MAE / Brier / ECE | verify base MAE → joint MAE | action gate rate |
|---|---:|---:|---:|---|---:|---:|
| Qwen | 35.923576 | 36.205879 | +0.786% | -0.038882 / 0.274922 / 0.133649 / 0.075601 | 7.530856 → 7.078389 ms | 9.16% |
| DeepSeek | 41.249914 | 39.858481 | -3.373% | -0.035466 / 0.348322 / 0.175482 / 0.072989 | 8.886110 → 6.856714 ms | 30.09% |

相对旧 controller 的 selected acceptance Brier，Qwen 从 `0.145084` 降到 `0.133649`，DeepSeek
从 `0.214902` 降到 `0.175482`。新 analyzer 还报告每种 route/reroute feature、每个 cost expert
的 prequential accuracy/平均权重及 paired fallback 前后 gate rate。当前两个 20% workload 中，
采样边界前 draft 所需 experts 已被 prefetch 放入 cache，actual effective-reroute overlap 均为
1；这不是把信号删掉，而是本轮观察到的 no-reroute 状态。跨低容量/默认容量测试必须继续报告
该字段，不能用 CPU miss ratio 冒充 effective overlap。

有效路径：

- Qwen old/new：`results/model_free_dynamic_k_optimization_20260910/e175_qwen_routework_r020/`、
  `results/model_free_dynamic_k_optimization_20260910/e179_qwen_joint_safe_r020/`；
- DeepSeek old/new：`results/model_free_dynamic_k_optimization_20260910/e176_deepseek_routework_r020/`、
  `results/model_free_dynamic_k_optimization_20260910/e180_deepseek_joint_safe_r020/`；
- 无安全门控消融：`e178b_qwen_joint_r020/`、`e177_deepseek_joint_r020/`；
- 每个 accepted run 的 `model_free_joint/model_free_analysis.json` 为组件聚合；
- `controller_calibration.json/.toml` 在 E179/E180 根目录。

复现命令模板：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen --cases model_free_joint \
  --qwen-dataset-samples 8 --qwen-dataset-offset 8 \
  --qwen-output-tokens 128 --cache-ratio 0.20 --gpu 1 \
  --warmup-verify-buckets \
  --output-root results/qwen_joint_r020

python scripts/calibrate_model_free_dynamic_k.py \
  results/qwen_joint_r020/model_free_joint \
  --model-family qwen \
  --output results/qwen_joint_r020/controller_calibration.json \
  --output-toml results/qwen_joint_r020/controller_calibration.toml

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase screen --cases model_free_joint \
  --cache-ratio 0.20 \
  --controller-calibration results/qwen_joint_r020/controller_calibration.json \
  --output-root results/qwen_joint_r020_calibrated
```

## 4. 默认最大 ratio 与下一 gate

`run_model_free_dynamic_k_capacity_matrix.py` 现在默认 dynamic case 为 `model_free_joint`，并在
用户给出的共享 0.10/0.20/0.30 之外自动追加：

- Qwen `0.3125`（40/128 slots）；
- DeepSeek `0.65625`（42/64 slots）。

可用 `--no-include-model-default-max-ratio` 显式关闭。每个 cell 仍扫描 fixed K1..9，并以相同
系统设置下的 hindsight oracle 执行 5% gate。DeepSeek 0.65625 还需要分别跑 MMLU-Pro 与历史
约 20 ms 的 `per_layer_slots` workload。本节点只提交已经通过双模型 20% gate 的实现；默认最大
ratio 的实测在下一节点记录，不提前声称通过。

## 5. 测试

定向测试覆盖 sleeping experts、route/reroute feature、scale-free Hedge、paired fallback、
analyzer、calibrator、runner 参数身份检查、连续 fixed K1..9、默认最大 ratio 展开和 benchmark
配置接线。提交前的最终测试计数记录在总进度文档。

最终定向 suite 为 `207 passed, 4 subtests passed in 9.18s`；`compileall` 与
`git diff --check` 通过。环境没有安装 `ruff`，因此没有把未执行的 lint 伪记为成功。
E181b calibration dry-run 还验证了 `expert-policy/route-cost feature/mode` 各只注入一次；生成的
命令位于
`results/model_free_dynamic_k_optimization_20260910/e181b_qwen_calibrated_dryrun/commands.json`。
