# Training-Free Dynamic-K：route-conditioned 成本闭环（2026-09-07）

## 1. 结论

step-aligned runtime route 信号已从 shadow 晋级为 Qwen 与 DeepSeek 共用的 active verify-cost
修正。它不训练模型、不加载 artifact，也不包含模型、GPU、cache ratio、服务器或 workload
专用阈值。两个 model-free experiment profile 默认启用；全局配置默认仍为 `shadow`，生产
`auto` 仍保持 fixed K6/K4。

两轮交错 paired gate 的 matched-system 结果：

| 模型 / cache ratio | fixed TPOT（geomean） | active dynamic TPOT（geomean） | paired delta | 两轮 delta | fixed / dynamic valid |
|---|---:|---:|---:|---|---:|
| Qwen / 0.30（实际 38/128） | 25.988675 | 25.393297 | **-2.291%** | -4.052%, -0.497% | 16/16；16/16 |
| DeepSeek / 0.65625（42/64） | 23.661688 | 22.812650 | **-3.588%** | -4.396%, -2.773% | 32/32；32/32 |

四个独立 pair 都优于 fixed，因而也全部通过允许的 5% fallback。Qwen 使用连续 K=1..9
action space，DeepSeek 使用连续 K=1..6；差异只是各模型已捕获 graph 的最大 K，算法和参数
完全相同。

## 2. 算法

### 2.1 因果 route proxy

复用 predictor 已经异步取得的 activation-count CPU ratio。route metadata 的
`signal_step` 必须出现在当前 speculative round 已完成的 `observation_step` 集合里；重复异步
delivery 按 `(sequence, signal_step)` 去重。无对齐信号时不修正成本。

### 2.2 请求内 prequential 成本模型

基础预测为现有 system warmup + request history 的 bucket verify cost。已完成 verify 的 residual
用请求内 monotone Welford regression 建模：

```text
residual = actual_verify_ms - bucket_history_prediction_ms
slope = max(0, covariance(route_cpu_ratio, residual) / route_variance)
slope <- slope * n / (n + online_prior_weight)
correction = shrunk_intercept + slope * (current_route_ratio - mean_route_ratio)
```

修正幅度受已观测 residual 标准差限制；`online_prior_weight=8` 与 acceptance posterior 共用，
没有新增调参常数。统计在 outcome 到达前先预测、outcome 到达后才更新，避免 target leakage。

### 2.3 在线精度门控与回退

基础模型和 route-conditioned 模型都累计严格 pre-update absolute error。只有已有观测且
route-conditioned cumulative MAE 不高于 base 时，route correction 才进入当前全局 MPC：

```text
use_route = route_signal_aligned
            and route_loss_count > 0
            and route_abs_error_sum <= base_abs_error_sum
verify_cost(K) = max(0, history_cost(K) + correction) if use_route
                 else history_cost(K)
```

同一个 correction 同时作用于当前 K 和所有候选 future K；controller 在下一个整数 graph bucket
重新读取信号并规划。数据不足、route 失准或环境发生漂移时自动退回 base expert，不需要离线
调优。`draft_tpot_model_free_route_cost_mode=shadow` 可显式保留旧纯观测行为。

## 3. 组件准确性

Qwen profile screen 路径：

`results/model_free_dynamic_k_optimization_20260907/e119_qwen_capacity030_active_route_cost_profile/`

DeepSeek paired profile 路径：

`results/model_free_dynamic_k_optimization_20260907/deepseek_e118_gpu1_capacity066_active_route_cost_paired/`

| 模型 / repeat | 对齐样本 | base verify MAE | route MAE | 改善 | signal / decision | gate pass / decision | acceptance bias |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen profile | 144 | 9.7661 | 8.7331 | **10.58%** | 425/907 | 334/907 | -0.0513 |
| DeepSeek r0 | 112 | 7.9169 | 7.1656 | **9.49%** | 277/779 | 188/779 | -0.0544 |
| DeepSeek r1 | 116 | 6.2696 | 5.5777 | **11.03%** | 233/746 | 149/746 | -0.0524 |

负 acceptance bias 表示预测仍偏保守，没有回到旧 trained predictor 的乐观方向。门控通过数低于
signal 数，证明 fallback 是实际生效的，不是只存在于配置中。analyzer 新增 active action 的
decision/signal/gate-pass 数和 applied correction 均值。

## 4. 性能实验与路径

Qwen E117（GPU 2，CPU 64--96，8 requests × 512 output）：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate \
  --cases fixed_k6,model_free_route_cost --paired-repeats 2 \
  --qwen-dataset-samples 8 --cache-ratio 0.30 \
  --warmup-verify-buckets --gpu 2 --cpus 64-96 \
  --dist-port-base 43500 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260907/e117_qwen_capacity030_active_route_cost_paired
```

DeepSeek E118（GPU 1，CPUInfer NUMA mask，16 requests × 64 output）：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate \
  --cases fixed_k4,model_free_route_cost --paired-repeats 2 \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 16 \
  --cache-ratio 0.65625 --warmup-verify-buckets \
  --gpu 1 --cpus 0-63,128-191 --dist-port-base 43600 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260907/deepseek_e118_gpu1_capacity066_active_route_cost_paired
```

每个根目录包含 `environment.json`、`execution_order.json`、`comparison.json`、原子 status，以及
`repeat_XX/<case>/` 下的命令、日志、逐请求 row、summary 和 profile（DeepSeek）。E119 保存 Qwen
的短 profile 与 `model_free_analysis.json`。所有实验都执行真实 verify-bucket warmup。因流程要求
先用实测资格决定是否提交，manifest 如实记录 parent revision `7711756` 且
`tracked_worktree_dirty=true`；对应的完整工作树 diff 由本节点提交固化。

## 5. 配置、runner 与测试

- `draft_tpot_model_free_route_cost_mode = active|shadow`；全局默认 `shadow`，两个 opt-in
  model-free profile/preset 默认 `active`。
- runner 的 `model_free_route_cost` case 固定显式传入 active，用于复现本节点；普通
  `model_free` 已使用相同 active preset。
- `--paired-repeats` 现在接受任意 `model_free*` case，screen analyzer 和 5% gate 同样适用。
- 定向 suite：`175 passed, 4 subtests passed`；另执行 `compileall`、`git diff --check`。
- raw broad suite 为 `727 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`；8/33 的
  test 名称与既有历史指纹相同，不把缺失归档脚本、旧 CUDA/operator 环境测试当作本节点回归。

## 6. 决策与下一步

接受 route-conditioned active cost 进入 Qwen/DeepSeek 共用的 opt-in continuous dynamic-K
方案，保留 shadow 作为可回退消融。生产 `auto` 不变，因为当前证据仍局限于同一服务器和
RTX 4090 class。下一步使用同一 paired runner 做 cache-ratio matrix 与其他服务器验证；若部署
环境变化，只允许运行自动化 warmup/评估，不添加环境专用算法分支。
