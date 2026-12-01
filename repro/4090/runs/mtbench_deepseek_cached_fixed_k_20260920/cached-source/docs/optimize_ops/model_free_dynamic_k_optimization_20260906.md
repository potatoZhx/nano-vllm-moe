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
| 双模型 unified online/logits/route guard | 双 gate 通过 | Qwen 25.451257；DeepSeek 19.477448 | `model_free_dynamic_k_unified_guarded_20260907.md` | 仍保持 fixed K6/K4 |
| 双模型 adaptive cost/risk controller | Qwen gate 通过；DeepSeek 多请求持平 | Qwen 25.928680；DeepSeek 24-pair 23.464417 | `model_free_dynamic_k_adaptive_risk_20260907.md` | 仍保持 fixed K6/K4 |
| cache-capacity generalization gate | DeepSeek ratio 0.50 通过 | dynamic 27.654648；fixed 28.673747 | `model_free_dynamic_k_capacity_generalization_20260907.md` | 算法与 `auto` 不变 |
| physical-device generalization + provenance | 双模型第二张物理卡通过 | Qwen 25.704401；DeepSeek dynamic/fixed 22.272302/23.232423 | `model_free_dynamic_k_device_generalization_20260907.md` | 算法与 `auto` 不变 |
| request-isolated controller state | 双模型扩样 gate 通过 | Qwen 25.560834；DeepSeek dynamic/fixed 23.204352/23.676701 | `model_free_dynamic_k_request_isolation_20260907.md` | 算法与 `auto` 不变 |
| continuous graph MPC + component accuracy | Qwen/DeepSeek 多容量 5% gate 通过 | Qwen r0.30/r0.10 28.691899/46.373468；DeepSeek r0.656/r0.10 22.474185/49.700473 | `model_free_dynamic_k_continuous_mpc_20260907.md` | 仍保持 fixed K6/K4 |
| step-aligned route-cost shadow | 双模型组件精度改善 | Qwen/DeepSeek verify MAE -12.5%/-13.5% | `model_free_dynamic_k_route_cost_shadow_20260907.md` | 保持 shadow |
| paired repeats + cost-risk shrink | 双模型 paired gate 通过 | Qwen/DeepSeek vs fixed -3.004%/-0.994% | `model_free_dynamic_k_paired_cost_risk_20260907.md` | route cost 保持 shadow |
| accuracy-gated active route cost | 双模型 paired gate 通过且组件精度改善 | Qwen/DeepSeek vs fixed **-2.291%/-3.588%** | `model_free_dynamic_k_route_cost_active_20260907.md` | model-free profile 默认 active；生产 auto 不变 |
| active route cost 低容量复验 | 双模型 aggregate 5% oracle gate 通过 | Qwen/DeepSeek r0.10 vs fixed-K1 **+2.323%/+1.859%** | `model_free_dynamic_k_low_capacity_active_20260907.md` | 同一 profile/参数自动收缩；生产 auto 不变 |
| acceptance route 双专家门控 + 自动容量矩阵 | Qwen/DeepSeek r0.10/r0.20 aggregate 均通过 | Qwen r0.10/r0.20 **-1.082%/-0.083%**；DeepSeek **+4.943%/+0.955%** | `model_free_dynamic_k_acceptance_route_gate_20260907.md` | route 按在线准确性进入 acceptance/cost；auto 不变 |
| 10%--30% 完整容量矩阵 | 六个模型/容量 cell aggregate 均通过 | Qwen r0.30 **+2.776%**；DeepSeek **+4.612%**；六 cell 几何 **+1.995%** | `model_free_dynamic_k_capacity_matrix_20260907.md` | 同一算法/参数；auto 不变 |
| 未调参请求切片泛化 | 双模型、四个单轮 pair 全部通过 | Qwen/DeepSeek r0.20 **+3.793%/+0.256%**；两 cell 几何 **+2.009%** | `model_free_dynamic_k_workload_generalization_20260907.md` | 同一算法/参数；auto 不变 |
| 自动输出长度矩阵入口 | runner 定向验证通过；runtime 不变 | `42 passed`；Q64/DS128 双层 dry-run | `model_free_dynamic_k_workload_axis_runner_20260907.md` | 下一节点跑 custom-output oracle；auto 不变 |
| 输出长度实测 + fallback 显存自适应 | Q64 完整 oracle 通过；DS128 OOM 定位并修复 | Qwen vs oracle **-1.813%**；reserve 单测 `24 passed` | `model_free_dynamic_k_output_memory_reserve_20260907.md` | DS128 从修复提交复跑；auto 不变 |
| 双模型 output/reserve 完整复验 | 两模型、四个单轮 pair 全部通过 | DeepSeek/Qwen **-0.855%/+1.359%**；两 cell 几何 **+0.246%** | `model_free_dynamic_k_output_generalization_validation_20260908.md` | shared continuous 算法与 auto 不变 |
| DeepSeek K1..9 + workload 轴 | MMLU 10%/20%/30% 单向完整 oracle 3/3 通过 | **+1.724%/+3.891%/-0.616%**；30% oracle=K2 | `model_free_dynamic_k_deepseek_k9_matrix_20260908.md` | 双模型统一 K1..9；auto 不变 |
| online/logits acceptance 准确性门控 | 双模型 10%/20%/30% 单向 gate 6/6 通过 | Qwen **+0.589%/-5.927%/+4.144%**；DeepSeek **+3.867%/-0.133%/+4.160%** | `model_free_dynamic_k_logits_accuracy_gate_20260908.md` | 三 acceptance expert 同算法自适应；auto 不变 |
| proper-scoring Brier gate | 双模型 10%/20%/30% 单向 gate 6/6 通过，5/6 优于 MAE gate | Qwen **-0.695%/-5.611%/+2.489%**；DeepSeek **+1.730%/-1.611%/+1.869%** | `model_free_dynamic_k_brier_gate_20260908.md` | 六 cell 几何 **-0.344%**；auto 不变 |
| Brier gate 未见请求切片 | 双模型单向完整 K1..9 oracle 2/2 通过 | Qwen **+1.727%**；DeepSeek **-0.793%**；几何 **+0.459%** | `model_free_dynamic_k_brier_disjoint_validation_20260908.md` | 冻结策略，仅补 DS K7--K9；auto 不变 |
| fallback 常驻 staging + 独立 block guard | 双模型长输出正序同版本 control 2/2 通过 | Qwen **-4.075%**；DeepSeek **+4.603%**；几何 **+0.170%** | `model_free_dynamic_k_fallback_staging_20260908.md` | Brier K1..9 算法不变；auto 不变 |
| route ratio × verify-token work | 双模型正序同版本 control 2/2 通过，跨 cell 成本 MAE 改善 | Qwen **-3.254%**；DeepSeek **+4.943%**；几何 **+0.761%** | `model_free_dynamic_k_route_work_cost_20260908.md` | shared K9 profile 使用 token-work；auto 不变 |
| route-work K1..9 晋级生产默认 | 配置等价测试通过，复用已冻结性能证据 | 完整容量 6/6 通过；route-work 长输出 2/2 通过 | `model_free_dynamic_k_default_promotion_20260908.md` | 两模型 `auto` 统一切换 |
| joint route/reroute controller | 双模型 20% 候选准入 | Qwen **+0.786%**；DeepSeek **-3.373%** | `model_free_dynamic_k_joint_route_controller_20260910.md` | joint 保持 opt-in |
| acceptance 配对安全冷启动 | 两模型默认最大 ratio 2/2 通过 | Qwen **+2.560%**；DeepSeek `per_layer_slots` **-6.134%** | `model_free_dynamic_k_acceptance_safe_fallback_20260910.md` | safe joint 保持 opt-in |
| 自动 model/cache 校准与八容量准入 | 两模型 10%--30% + 默认最大 ratio 8/8 通过 | 八 cell 几何 **+1.414%**；最差 **+4.372%** | `model_free_dynamic_k_auto_calibrated_capacity_20260910.md` | 为默认晋级提供完整证据 |
| paired-safe joint 晋级生产默认 | 配置/产物逐字段等价 | Qwen default **+2.560%**；DeepSeek default **+0.254%** | `model_free_dynamic_k_joint_default_promotion_20260910.md` | 两模型 `auto` 使用同一算法、各自自动 prior |

## 2. 初始证据与设计选择

现有 trained predictor 的 MTBench test 在 true alpha < 0.5 区间有 +0.2236 bias，
threshold=0.85 false-safe rate 为 25.66%。因此首先限制乐观方向，而不是继续扩大训练集。

参考的 [AdaServe](https://arxiv.org/abs/2501.12162) 将动态 speculation 作为硬件感知的在线
serving policy；[AdaEDL](https://arxiv.org/abs/2410.18351) 证明 entropy 可构成
training/parameter-free early-stop signal。本系统还能看到 MoE reroute、accepted prefix、首次
拒绝、K/graph bucket 和实际 latency。前两个提交先分别验证 Qwen analytic 与 DeepSeek online
history，第三个提交再统一为：

1. verify outcome 的 depth-conditioned prior-weighted posterior，首次拒绝后的 token 按
   censored data 忽略；
2. sampler entropy 相对因果同-depth 均值的保守 guard；
3. 复用异步 predictive-prefetch metadata 的 selected-route cached-weight guard；
4. 每四个 Kmin 决策边界采样一次 logits/route，其余边界复用 guard 并更新 online posterior；
5. history latency EWMA 只在 Kmin/Kmax 对应的精确 CUDA Graph bucket 比较 expected TPOT。

后续泛化审计发现第 5 项仍含模型专属 latency hysteresis，且未来 depth 的稀疏 posterior 会长期
停留在乐观先验。adaptive-risk 节点进一步使用请求级 pooled acceptance、单侧 lower bound、
draft/verify forecast-error EWMA 和通用 cold start；Qwen/DeepSeek 的 continue/stop 毫秒阈值均
归零。AdaServe 的硬件感知 path-probability 原则保留，但本仓库用更丰富的 verify、logits、route
resident mass 和实际 bucket latency 做训练无关决策。

随后发现 profile reset 会隐式清 controller state，导致 DeepSeek 与 Qwen 因 benchmark 采样方式
不同而拥有不同学习时域。request-isolation 节点把接受率、entropy/route reference 和成本状态
统一为请求级，并让 profile reset 只清观测数据。该时域不依赖模型、硬件或指标；warmup 和前一
prompt 也不再污染当前请求。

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

### 3.3 双模型统一 guarded online policy

最终 `online_guarded` 将上述 online posterior 与两个异常 guard 相乘：entropy lower bound 先
除以同 depth 的历史均值，再向 neutral 1.0 收缩一半；route signal 不再复制 original/executed
逐层 route，而是从 prefetch 已有的异步 metadata 计算选中 expert 的 GPU-cache resident
weight。两模型共用 `alpha0=0.9`、prior weight `8`、entropy gamma `0.2`、route floor `0.5`、
signal interval `4` 和 forecast window `3`。

该节点两模型不同的只是已验证 graph bucket 与 hardware cost hysteresis：Qwen K6/9 使用 6.0
ms/token，DeepSeek K4/6 使用 0.5/0.2 ms/token。这些值已被下一节点的在线风险成本替换。原
`analytic`、`online_history` 与中间 `hybrid` source 继续作为 opt-in 消融保留；该节点完整公式
和调用时序见 `model_free_dynamic_k_unified_guarded_20260907.md`。

### 3.4 双模型统一 adaptive cost/risk policy（continuous MPC 前一节点）

该节点算法为 `online_guarded`：未来 depth 先向本请求 pooled acceptance 收缩，并用
单侧 95% lower bound 做继续决策；history cost tracker 同时维护 draft/verify mean 和 absolute
forecast error。lookahead 分子使用额外 draft 与下一个 verify bucket 的保守成本，分母使用
lower acceptance 的 expected tokens。首次没有 verify observation 时只在 Kmin 停一轮取得本机
成本。两模型的 stop margin / continue improve 均为 0，仅 K6/9 与 K4/6 graph bucket 不同；
这些 coarse bucket 和 absolute-risk action 已由 3.7 节替换。

sampler 恢复唯一原始 RNG program，entropy 改为无 RNG 观测，避免仅打开 signal 就改变 Philox
stream；runtime route resident-mass 聚合改用 host mask 向量化，microbenchmark 下降约 23.7%。
详细设计、公式和本节点结果见 `model_free_dynamic_k_adaptive_risk_20260907.md`。

### 3.5 跨设备实验 provenance

runner 为每次运行写入 `environment.json`，记录主机 CPU/NUMA、GPU UUID/型号/PCI/显存/驱动、
实验资源参数和 Git revision，并从 comparison/status 链接它。发现失败仅写入 `query_error`，
不阻断 benchmark。算法不读取这些字段，因而环境审计不会引入 GPU/服务器专属决策分支。

### 3.6 请求级 controller 状态

旧 `get_profile(reset=True)` 同时承担 telemetry reset 和 controller reset。DeepSeek runner
逐请求 reset profile、Qwen 不 reset，因此相同配置的 posterior 与 cost EMA 生命周期不同。现在
spec engine 记录当前 `seq_id` tuple：身份变化时重置 semantic 与 cost history，同一请求内则
连续学习；profile reset 只清 `_profile`、draft-K 记录和 step traces。

候选 `round wall - draft calls` verify residual 虽在 DeepSeek 两轮改善 6.086%，但 Qwen 两卡
正式均值比 fixed K6 慢 0.366%，已撤销。最终没有加入模型/GPU/prompt 特例，详细反例、状态
消融和扩样 gate 见 `model_free_dynamic_k_request_isolation_20260907.md`。

### 3.7 连续 graph bucket、真实 warmup 与全局 MPC

Qwen graph bucket 扩为 K=1..9，DeepSeek 扩为 K=1..6；两模型都在每个整数 K 边界可退出。
controller 用 nominal expected TPOT 搜索所有更长 bucket，并在下一个整数边界重新规划。真实
speculative verify bucket warmup 提供 system-local 成本先验；acceptance optimism 和成本风险均
只修正有方向的在线 bias。完整公式和消融见
`model_free_dynamic_k_continuous_mpc_20260907.md`。

### 3.8 Step-aligned route-cost shadow

runtime route 聚合在 weighted mass 外新增 activation count 与 unique expert，并记录 metadata
`signal_step` 和使用它的 `observation_step`。只有信号来自当前 speculative round 时才与 verify
outcome 配对。request-local monotone Welford regression 对 bucket-history residual 做严格
prequential shadow 预测，先验权重复用 acceptance 的 `w0=8`；没有模型、GPU、cache 或 workload
参数。每 draft step 持续聚合因 CPU worker 竞争被拒绝，最终保持每四个 boundary 的稀疏采样。
详见 `model_free_dynamic_k_route_cost_shadow_20260907.md`。

### 3.9 交错 paired repeats 与小样本成本风险收缩

runner 新增 `--paired-repeats`：偶数 repeat 按给定 case 顺序运行，奇数 repeat 反转；先算每轮
dynamic/matched-fixed ratio，再对 ratio 做几何平均 gate，同时保留逐轮 delta、最坏值与 pass
count。未改变 controller 的 E113 Qwen paired geomean 为 +5.321%，暴露了成本风险不稳定性。

根因是 verify warmup 每 bucket 只有两条有效 residual，单个正向离群值被旧 `bias/sqrt(n)` 直接
当成完整风险，使请求长期坍缩到 K1。最终两模型统一把 signed-bias uncertainty 再乘
`n_eff/(n_eff+w0)`，复用 `w0=8`，没有新参数或模型/容量特例。详见
`model_free_dynamic_k_paired_cost_risk_20260907.md`。

### 3.10 Accuracy-gated active route cost

route-conditioned residual prediction 只在当前 `signal_step` 已完成、且其严格 prequential
cumulative MAE 不高于 base bucket-history 时进入 MPC；否则自动回退 base。两模型共用同一个
follow-the-lower-loss gate、Welford regression、`w0=8` 和连续 bucket MPC，没有模型/GPU/cache
参数。E117 Qwen 与 E118 DeepSeek 两轮交错 paired geomean 相对 matched fixed 分别为
-2.291%/-3.588%，四轮均更快；E119/DeepSeek profiles 的 route verify MAE 分别改善
10.58% 与 9.49%/11.03%。详见
`model_free_dynamic_k_route_cost_active_20260907.md`。

### 3.11 不调参的低容量回退

在干净 `3e9e6f0` 上只把 expert-cache ratio 改为 0.10，普通 `model_free` case、算法和参数均
保持不变。Qwen/DeepSeek 相对该容量既有 sweep 的最优 fixed-K1，paired geomean 分别为
`+2.3227%/+1.8586%`，满足 5% fallback。低容量 K 分布自动集中于 K1；稀疏 route 对齐下
accuracy gate 只放行 10/1215 和 12/1279 个 correction，其余决策回退 base verify history。
详见 `model_free_dynamic_k_low_capacity_active_20260907.md`。

## 4. 实验入口与复现命令

统一 driver：`scripts/run_model_free_dynamic_k_optimization.py`；trace analyzer：
`scripts/analyze_model_free_dynamic_k.py`。driver 支持 `--dry-run`、`--detach`、原子 status、逐
case command/log，以及 Qwen/DeepSeek 分别正确的 GPU/CPU 资源合同。
`--paired-repeats 2` 可一次完成 `fixed -> dynamic -> dynamic -> fixed`、逐轮比较、几何平均与
5% gate；full fixed-K cases 时同样支持逐轮 oracle。

Qwen 第一节点 gate：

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

DeepSeek 第一节点 paired gate：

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

统一算法正式 gate 与诊断：

```bash
/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 44200 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e19_qwen_unified_guarded_gate

/home/linke/miniconda3/envs/nano_moe_refactor/bin/python \
  scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases model_free \
  --gpu 0 --dist-port-base 43920 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e07_gate/fixed_k4/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e16_sampled_signal_gate

python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/e18_qwen_unified_margin600_screen/model_free \
  --output \
  results/model_free_dynamic_k_optimization_20260906/e18_qwen_unified_margin600_screen/model_free_analysis.json

python scripts/analyze_model_free_dynamic_k.py \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e16_sampled_signal_gate/model_free \
  --output \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e16_sampled_signal_gate/model_free_analysis.json
```

自适应风险节点的正式/稳健性 gate：

```bash
python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family qwen --phase gate --cases model_free \
  --gpu 2 --cpus 64-96 --dist-port-base 44480 \
  --baseline-summary \
  results/model_free_dynamic_k_optimization_20260906/e00_fixed_k6/summary.json \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/e31_qwen_risk_aware_gate

python scripts/run_model_free_dynamic_k_optimization.py \
  --model-family deepseek --phase gate --cases fixed_k4,model_free \
  --deepseek-workload mmlu_pro --deepseek-dataset-samples 8 \
  --deepseek-dataset-offset 0 --gpu 0 --dist-port-base 44520 \
  --output-root \
  results/model_free_dynamic_k_optimization_20260906/deepseek_e33_risk_aware_mmlu8_paired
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
| E08 | online-history only | 27.775787 | 有效消融；`.../e08_qwen_online_history_screen/` |
| E09 | hybrid boundary window | 28.055643 | 有效消融；`.../e09_qwen_hybrid_screen/` |
| E10 | 初版三信号，full route overlap | 27.679528 | 比 E02 -1.16%；`.../e10_qwen_online_guarded_screen/` |
| E17 | interval=4/runtime route，0.5 cost threshold | 31.433827 | K9 过多，已移入回收站 |
| E18 | 统一 predictor + 6.0 cost hysteresis | 27.624857 | 比 E02 -1.352%；`.../e18_qwen_unified_margin600_screen/` |
| E19 | 统一算法 24×512 gate | **25.451257** | 24/24 valid；`.../e19_qwen_unified_guarded_gate/` |
| E20 | signal interval 4 → 8 | 28.655479 | 比 E02 +2.329%，回退 interval=4，raw 已移入回收站 |
| E30 | adaptive-risk 4×128 screen | 27.125467 | 比 E02 -3.135%；82 decisions 中 K9 仅 2 次；保留 |
| E31 | adaptive-risk 24×512 gate | **25.928680** | 比 E00 -0.621%；24/24 valid；保留 |
| E37 | relative route-residency guard | 28.644207 | route factor 0.973823，但 K9 增至 13 次、比 E02 +2.288%；回退并清理 raw |
| E42 | GPU3 screen，fixed→dynamic | fixed 26.900 / dynamic 30.360 | `+12.865%`，与 E43 合并仍未过 screen；raw 已清理 |
| E43 | GPU3 screen，dynamic→fixed | fixed 27.659 / dynamic 27.459 | `-0.723%`；短样本方差诊断后由 E44 取代 |
| E44 | GPU3 adaptive-risk 24×512 gate | **25.704401** | 比 E00 -1.481%；24/24 valid；保留 |
| E45 | round-residual 4×128 screen | 26.994908 | 比 E02 -3.601%，但被正式 gate 否定；保留反例 raw |
| E48 | round-residual GPU2 24×512 | 26.360903 | 比 E00 +1.036%，strict gate 失败；代码撤销 |
| E49 | round-residual GPU3 24×512 | 26.011294 | 比 E00 -0.304%；两卡均值仍回退，代码撤销 |
| E54 | request-scoped state 4×128 | fixed 28.087622 / **dynamic 26.595745** | `-5.312%`；4/4 valid |
| E55 | request-scoped state 24×512 | **25.560834** | 比 E00 -2.031%；24/24 valid；正式通过 |
| E81 | ratio 0.10 fixed sweep | K1/K2/K4/K9 = **44.967458**/45.921343/51.164896/69.008965 | 已测 oracle 为 K1 |
| E82/E83 | ratio 0.10，连续 K1..9 顺序平衡 | dynamic/fixed 44.699127/45.527924 | `-1.821%`；低容量自动收缩 |
| E84/E91 | ratio 0.30，连续 K1..9 顺序平衡 | dynamic/fixed 30.627717/29.566009 | `+3.591%`；5% 内，继续优化 |
| E92 | 真实 verify bucket warmup | dynamic 30.561284 / fixed K6 28.289825 | `+8.029%`；warmup 单独无收益 |
| E93 | system bucket cost prior | 30.183516 | `+6.694%`；相邻决策仍过保守 |
| E94 | mean uncertainty | 30.585347 | `+8.114%`；absolute jitter 风险过大 |
| E95 | global bucket MPC，ratio 0.30 | **28.839111** | 比 E92 fixed K6 `+1.942%`；通过 |
| E96 | global bucket MPC，ratio 0.10 | **45.367689** | 比 E82 fixed K1 `-0.970%`；通过 |
| E104 | signed-bias risk，ratio 0.30 | **28.691899** | 比 E92 fixed K6 `+1.421%`；8/8 valid |
| E105 | signed-bias risk，ratio 0.10 | **46.373468** | 比 E82 fixed K1 `+1.225%`；8/8 valid |

E07 为 24/24 valid，p50 26.314137、p90 27.780897。相对 E00 为 +0.204884 ms/token
（+0.785%）；相对当前主线 26.602455 为 -1.153%；比 27.498895 hard gate 低 4.376%。

E06 的 397 个可观测 trial 中 prediction mean 0.898738、observed mean 0.949622、bias
-0.050884；74 次 K6 boundary decision 为 continue 20 / stop 54，K histogram
`{0:1,3:1,4:1,5:1,6:54,9:20}`，route overlap/factor mean 为 0.753422/0.990583。

E18 的 452 个可观测 trial 中 prediction/observed 为 0.906309/0.918142，bias -0.011833；
87 次边界均停 K6，K histogram `{0:1,1:1,2:1,4:3,6:87}`；entropy factor、runtime route
cached-mass、route factor mean 为 0.977886/0.769769/1.0。E19 相对 E00 为 -2.451%，相对历史
主线为 -5.595%，比 hard gate 低 7.446%。

E30 prediction/observed 为 0.923579/0.948315，bias -0.024736；global/future-lower alpha 为
0.945141/0.820203，平均 risk penalty 4.059501 ms。entropy factor、route resident overlap、
route factor 为 0.978349/0.770606/1.0。E31 相对历史主线改善 3.824%，比 hard gate 低 5.710%。

E42/E43 的 K9 次数稳定为 13/14，但 observed acceptance 与 verify rounds 随标准采样轨迹
变化，顺序平衡的 8 个短测量聚合仍比 fixed 慢 5.977%。扩大到正式 24×512 后，E44 为
25.704401 ms，低于 hard gate 6.526%，且比 GPU2 上同 profile 的 E31 快 0.865%。短 screen
负面结果被保留在账本中，不用于添加 GPU 专属阈值。

E48/E49 的 round-residual 两卡正式均值为 26.186099，比 E00 fixed K6 慢 0.366%，所以即使
DeepSeek 同候选改善也不进入共用算法。改为请求级状态后，E55 为 25.560834，比 hard gate 低
7.047%，比 E00 改善 2.031%。E54 的 81 个 round 中 K6/K9 为 63/13，prediction bias
-0.026591；请求隔离没有使 length 重新偏长。

连续全局 MPC 后，E104 的 K histogram 为
`{0:2,1:23,2:26,3:75,4:40,5:22,6:27,7:21,8:15}`，969 次全局 lookahead 中 582 次跨过
相邻局部峰值。acceptance bias/Brier/ECE 为 -0.039191/0.086511/0.060635；warm draft MAE
0.601930 ms，warm verify MAPE 15.17%。它相对相同 ratio/workload 的 fixed K6 回退 1.421%，
证明收益并非来自只允许 K6/9。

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
| E08 | 初版全 token 三信号 | 24.197360 | predictor overhead 过高，已移入回收站 |
| E09 | 只在 K4 取 full overlap | 24.207096 | full route copy 仍贵，已移入回收站 |
| E10 | E09 正式复验 | 26.005052 | 未达 gate，已移入回收站 |
| E11 | 强制 cold-start K4 | 29.032121 | 无收益，代码回退，raw 已移入回收站 |
| E12 | stop margin 0.2 | 23.543883 | 未达 gate，已移入回收站 |
| E13 | 只采 4 个 route layer | 23.792415 | route copy 仍贵，代码回退，raw 已移入回收站 |
| E14 | 复用 runtime route metadata | 22.801777 | 接近但未过 hard gate，已移入回收站 |
| E15 | runtime route 仅边界记录 | 23.403507 | 每轮边界仍偏贵，已移入回收站 |
| E16 | 统一算法，signal interval=4 | **19.477448** | 1/1 valid；`.../deepseek_e16_sampled_signal_gate/` |
| E20 | signal interval 4 → 8 | 20.564017 | 仍过 gate，但比 E16 +5.579%，回退，raw 已移入回收站 |
| E21 | shared route floor 0.5 → 0.7 | 25.346825 | route factor 0.942710 但未改变全 K6；未达 gate，已回退 |
| E22 | Shannon → Rényi-2 logit entropy | 23.299231 | 算子更轻但未达 hard gate；全 K6/guard 中性，已回退 |
| E23 | route host-mask vectorization | 32.671 | 16/16 继续 K6，暴露原 posterior 乐观；raw 已移入回收站 |
| E24 | stop margin 归零诊断 | 25.967 | 13/16 停 K4，仍未达 gate；raw 已移入回收站 |
| E25 | zero-tolerance paired | fixed 21.543 / dynamic 27.114 | 5 K6 / 11 K4；拒绝 |
| E26 | 2.5 ms threshold 诊断 | fixed 21.897 / dynamic 28.386 | 全 K4 仍因标准采样轨迹分化；阈值已回退 |
| E27 | entropy RNG stream 修复 | fixed 22.477 / dynamic 25.050 | 全 K4；共同 prefix 4→5，异步路径仍会分化 |
| E28 | hierarchical risk bound | 24.025 | 仅一次 K6；单点未达 gate |
| E29 | generic cold start | 25.044 | 16/16 停 K4；17 verify rounds 导致单点失败 |
| E32 | seed20 paired | fixed 35.794 / dynamic 23.577 | 双方未达绝对 gate，显示单请求系统方差 |
| E33 | MMLU-Pro 8×64 paired | fixed 23.777 / **dynamic 22.942** | `-3.511%`，8/8 valid；保留 |
| E34 | 原 per-layer 1×64 复验 | 30.979 | 19/19 停 K4、acceptance 0.764；未据此调参 |
| E35 | E33 交换执行顺序 | fixed 22.114 / dynamic 22.379 | `+1.196%`，负面 paired 证据 |
| E36 | MMLU-Pro offset 8 | fixed 24.333 / dynamic 25.072 | `+3.035%`，不同 prompts 负面证据 |
| E38 | cache ratio 0.50，fixed→dynamic | fixed 27.306 / dynamic 27.837 | `+1.942%`，与 E39 合并；raw 已移入回收站 |
| E39 | cache ratio 0.50，dynamic→fixed | fixed 30.041 / **dynamic 27.473** | `-8.550%`；8/8 valid，保留 |
| E40 | GPU1 default capacity，dynamic→fixed | fixed 23.015 / **dynamic 22.094** | `-4.000%`；8/8 valid，保留 |
| E41 | GPU1 default capacity，fixed→dynamic | fixed 23.450 / **dynamic 22.450** | `-4.263%`；8/8 valid，保留 |
| E46 | round-residual fixed→dynamic | fixed 23.089 / **dynamic 21.914** | `-5.089%`；候选仅 DeepSeek 有效 |
| E47 | round-residual dynamic→fixed | fixed 23.088 / **dynamic 21.453** | `-7.083%`；因 Qwen 回退未采用 |
| E50 | semantic request-local、cost engine-local | fixed 23.116 / dynamic 23.112 | `-0.019%` |
| E51 | E50 反序 | fixed 21.661 / dynamic 22.103 | `+2.041%`；跨请求成本候选拒绝 |
| E52 | all-state request-local，8 requests | fixed 22.947 / dynamic 23.836 | `+3.874%`；含单请求异常值 |
| E53 | E52 反序 | fixed 23.061 / **dynamic 22.651** | `-1.779%`；8-request 聚合仍未过 |
| E56 | request-local，16 requests 正序 | fixed 23.555 / **dynamic 23.128** | `-1.814%`；16/16 valid |
| E57 | request-local，16 requests 反序 | fixed 23.798 / **dynamic 23.281** | `-2.175%`；16/16 valid |
| E79 | ratio 0.10 fixed sweep | K1/K2/K6 = **49.145256**/52.418558/75.206985 | 已测 oracle 为 K1 |
| E80 | ratio 0.10 首次多边界 | dynamic 48.273048 / fixed K1 49.092269 | `-1.669%`；通过 |
| E97 | global MPC，ratio 0.10 | **48.382477** | 比 fixed K1 49.092269 `-1.446%`；16/16 valid |
| E98 | global MPC，ratio 0.65625 | dynamic 23.913321 / fixed K4 21.683014 | `+10.286%`；risk 过度停 K1 |
| E100 | observable optimism correction | 23.601560 | `+8.848%`；仍未过 5% |
| E101 | rectified underprediction risk | 23.248240 | `+7.219%`；随机噪声仍产生正罚项 |
| E102 | signed positive-bias risk，ratio 0.65625 | **22.474185** | `+3.649%`；16/16 valid，5% gate 通过 |
| E103 | signed positive-bias risk，ratio 0.10 | **49.700473** | 比 fixed K1 `+1.239%`；16/16 valid |

E07 dynamic 为 1/1 valid，decode 47.922 token/s，prediction mean 0.902431、observed mean
0.945455、bias -0.042524；10 次边界 decision 均继续，K histogram `{2:1,6:10}`。

E05 是必要的 variance 对照：prediction/observed 为 0.896337/0.923077，bias -0.026740，
K histogram `{0:1,4:13,6:1}`，TPOT 22.122152。它超过当前主线 21.544278，但仍低于历史
hard gate；E07 则同时好于当前主线、历史参考和同轮 fixed K4。由于每轮仅一请求，不能以
E07 单点宣布稳定的 13.8% 普适收益。

E16 的 55 个可观测 trial 中 prediction/observed 为 0.914066/0.963636，bias -0.049570；10 次
边界均继续，K histogram `{5:1,6:9}`。三个信号采样点的 runtime route cached-mass mean 为
0.719334，entropy/route factor 均为 1.0：健康 cache 下两个 guard 保持中性，由 online posterior
与实测 latency 主导。E16 相对 E07 fixed 为 -19.559%，相对历史为 -11.942%，比 hard gate 低
13.669%；单请求限制仍然适用。

E33/E35/E36 共 24 个 paired 测量汇总为 fixed/dynamic 23.408342/23.464417（`+0.240%`），
逐请求 delta 95% t interval `[-1.907367, 2.019519]` ms，dynamic 在 13/24 个请求更快。因此
最终结论是 DeepSeek 与 fixed K4 统计持平，不宣称稳定加速。E33 中 113 个边界为 3 continue /
110 stop，prediction/observed 0.893236/0.913462，bias -0.020226；route resident overlap/factor
0.810885/1.0。相较旧算法普遍 K6，新的 lower bound 已消除乐观长度失控。

E38/E39 将 DeepSeek cache ratio 从 0.65625 降到 0.50 并交换执行顺序；16 个测量汇总
fixed/dynamic 为 28.673747/27.654648（`-3.554%`）。dynamic 仅在 8/241 个边界扩展 K6，route
resident overlap 降到约 0.718，lookahead risk penalty 升到约 3.16 ms，说明同一成本/路由算法
能随容量压力收紧。driver 从此将 cache ratio 纳入 baseline 与历史 gate 可比性。

E40/E41 在另一张物理 GPU 上交换执行顺序，16 个 paired 测量汇总 fixed/dynamic 为
23.232423/22.272302（`-4.133%`）。共 241 个 verify rounds 仅 6 次扩展 K6，prediction bias
分别为 -0.053770/-0.037351；算法没有读取 GPU identity。

E50/E51 证明成本跨请求保存会携带 warmup error，聚合回退 0.977%；因此最终成本和 semantic
state 均按请求重置。E52/E53 的 8-request 聚合受单点方差影响仍回退 1.041%，没有据此添加
prompt 特例，而是把数据集扩为 16 requests。E56/E57 的 32 个 paired 测量聚合 fixed/dynamic
为 23.676701/23.204352（`-1.995%`），64/64 outputs valid。dynamic 共 499 rounds，K4/K6
为 455/16，prediction bias 为 -0.029861/-0.037041。

E102 的连续 K histogram 为 `{0:6,1:200,2:29,3:92,4:14,5:6,6:22}`；acceptance
bias/Brier/ECE 为 -0.052420/0.089920/0.061222，warm draft MAE 0.458433 ms，warm verify MAPE
9.55%。E103 在实际 6/64 slots 时自动收缩为 `{0:9,1:635,2:1,3:1}`，没有复用高容量的 K4
选择。两端都使用完全相同的 predictor/MPC/risk 公式。

### 5.3 环境溯源

新运行会生成 `environment.json`，从 comparison/status 链接所选 GPU、CPU/NUMA、驱动、
主机与 Git revision。真实 dry-run 位于 `.../provenance_manifest_smoke/`；设计、字段和跨卡
结论见 `model_free_dynamic_k_device_generalization_20260907.md`。

### 5.4 请求隔离与成本反例

最终 Qwen 证据为 `.../e54_qwen_request_scoped_screen/` 和
`.../e55_qwen_request_scoped_formal_gate/`；DeepSeek 扩样证据为
`.../deepseek_e56_request_scoped_mmlu16_forward/` 与
`.../deepseek_e57_request_scoped_mmlu16_reverse/`。E45--E53 的 residual、跨请求 cost 和
8-request 方差结果作为失败/消融证据保留，不参与最终性能结论。完整路径、命令与撤销原因见
`model_free_dynamic_k_request_isolation_20260907.md`。

### 5.5 连续 MPC、warmup 与组件准确性

E79--E105 的完整命令、对照、K/target histogram、失败原因和 acceptance/cost/route 组件指标见
`model_free_dynamic_k_continuous_mpc_20260907.md`。接受的最终证据是
`e104_qwen_capacity030_signed_bias_risk_mpc/`、
`e105_qwen_capacity010_signed_bias_risk_mpc/`、
`deepseek_e102_capacity066_signed_bias_risk_mpc/` 与
`deepseek_e103_capacity010_signed_bias_risk_mpc/`；E92--E94、E98、E100 和 E101 保留为负面消融，
不能当成通过结果。

### 5.6 路由对齐与成本 shadow

E110 Qwen 的 step-aligned route-count 对实际 CPU ratio/cost 的相关性为 0.862/0.761，在线
route-conditioned shadow 将 verify-cost MAE 从 10.985 降到 9.610 ms；E111 DeepSeek 对应为
0.679/0.614，MAE 从 6.863 降到 5.939 ms。改善分别为 12.5%/13.5%，且 shadow 不参与当前
action。

性能方面，Qwen E110 相对 fixed K6 回退 3.082%；DeepSeek 稀疏 E109 相对同卡 E108 fixed K4
回退 3.336%。E111 对较早 E108 基线显示 +8.371%，但紧邻 E112 fixed K4 本身已从 22.283 漂到
24.071 ms；E111 24.148 相对紧邻 fixed 仅 +0.321%。两种比较都保留，下一阶段 runner 必须支持
交错 paired repeats。持续每-step 聚合的 E108 +5.259% 未通过，作为负面消融保留。

### 5.7 交错配对与成本风险稳定性

只增加 paired runner、尚未收缩 risk 的 E113/E114 先作为负面/诊断对照：Qwen 两轮 delta
为 +7.334%/+3.345%，geomean +5.321% 未通过；DeepSeek 为 +1.954%/+5.613%，geomean
+3.767% 通过，但也有一个单轮超过 5%。E113 Qwen repeat0 的 361/435 rounds 选择 K1，来自
warmup residual 的小样本风险过度收费。

统一 prior shrink 后，最终结果为：

| 模型/实验 | fixed TPOT repeats | dynamic TPOT repeats | paired deltas | geomean |
|---|---:|---:|---:|---:|
| Qwen 0.30 E115 | 29.0883, 29.1688 | 29.4633, 27.0932 | +1.289%, -7.116% | **-3.004%** |
| DeepSeek 0.65625 E116 | 23.8671, 22.9245 | 23.0571, 23.2603 | -3.394%, +1.465% | **-0.994%** |

四个单独 pair 全部在 5% fallback 内，48/48 dynamic 与 48/48 fixed outputs 全部有效。Qwen
两轮合并覆盖 K1..9，DeepSeek 覆盖 K1..6；不是因人为限制 length 范围而通过。E115/E116 的
route shadow 仍分别改善两模型的 verify-cost MAE，route 没有从算法/评估中移除。

最终路径为 `e115_qwen_capacity030_shrunk_cost_risk_paired/` 与
`deepseek_e116_gpu1_capacity066_shrunk_cost_risk_paired/`；E113/E114 原始对照同样保留。完整命令、
统计公式和组件指标见 `model_free_dynamic_k_paired_cost_risk_20260907.md`。

### 5.8 Active route cost 的低容量复验（E120/E121）

Qwen E120 两轮交错 paired geomean 相对 matched/oracle fixed-K1 为 `+2.3227%`（单轮
`+2.2406%/+2.4049%`）；DeepSeek E121 为 `+1.8586%`（单轮
`-2.5290%/+6.4436%`）。两模型 aggregate 均满足 5% fallback，但 DeepSeek worst repeat 未满足，
后续矩阵必须扩大 repeats，不能只报告合并均值。

实际 K 分布分别为 Qwen `{0:13,1:1121,2:12,3:14,4:8}`、DeepSeek
`{0:21,1:1215,2:22,3:1,4:10}`，从同一连续候选自动集中到 K1，而非切换 fixed profile。
完整命令、组件准确性、provenance 和结果路径见
`model_free_dynamic_k_low_capacity_active_20260907.md`。

结果根目录分别为：

```text
results/model_free_dynamic_k_optimization_20260906/
results/model_free_dynamic_k_optimization_20260907/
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
deepseek_e08_online_guarded_screen/
deepseek_e09_online_guarded_boundary_screen/
deepseek_e10_online_guarded_gate/
deepseek_e11_online_guarded_cold_start_gate/
deepseek_e12_online_guarded_margin020_gate/
deepseek_e13_sampled_route_gate/
deepseek_e14_runtime_route_gate/
deepseek_e15_boundary_runtime_route_gate/
e17_qwen_unified_guarded_screen/
e20_qwen_signal_interval8_screen/
deepseek_e20_signal_interval8_gate/
deepseek_e21_route_floor070_gate/
deepseek_e22_renyi2_gate/
deepseek_e23_vectorized_route_gate/
deepseek_e24_zero_tolerance_gate/
deepseek_e25_zero_tolerance_paired_gate/
deepseek_e26_conservative_paired_gate/
deepseek_e27_rng_equivalent_paired_gate/
deepseek_e28_risk_aware_gate/
deepseek_e29_adaptive_cost_gate/
deepseek_e32_risk_aware_paired_seed20/
deepseek_e34_risk_aware_per_layer_gate/
deepseek_e35_risk_aware_mmlu8_reverse/
deepseek_e36_risk_aware_mmlu8_offset8/
e37_qwen_relative_route_screen/
deepseek_e38_capacity050_mmlu8/
qwen_e42_gpu3_paired_screen/
qwen_e43_gpu3_paired_screen_reverse/
```

早期 Qwen entropy-only E05 也已在此前移入回收站。本文保留其 metric、失败原因和原逻辑
路径；没有把失败/无效 raw result 当成验收证据。统一节点保留的最终证据为 DeepSeek E16、
Qwen E18/E19，以及自适应节点的 Qwen E30/E31/E44、DeepSeek E33/E40/E41。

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

统一节点扩展后的命令还加入 `tests/test_prefetch_runtime_meta.py`、
`tests/test_model_runner_prefetch.py` 和 `tests/test_config_prefetch.py`，结果为
`134 passed, 4 subtests passed`。覆盖 model-free estimator、sampler entropy、censored online
statistics、relative entropy、三信号组合、四边界采样复用、runtime route weight、跳过
extractor 热路径、两模型完整 runtime config、benchmark preset/command、comparison gate 和
analyzer。`compileall`、`git diff --check` 与文档目标存在性检查均通过。

维护套件沿用主线的 7 个历史文件 ignore 和 8 个明确 node deselect，结果为：

```text
658 passed, 7 skipped, 8 deselected, 7 subtests passed
```

前一节点记录为 `653 passed, 7 skipped, 8 deselected, 7 subtests passed`，统一节点新增 5 个
普通测试全部通过，零 failure/error。

adaptive-risk 节点的定向 suite 扩展为 `151 passed, 4 subtests passed`，新增 sampler RNG
stream、hierarchical posterior/lower bound、draft/verify error EWMA、generic cold start、route
host-mask vectorization、DeepSeek dataset workload/offset 和 baseline gate 覆盖。完整维护 suite
为 `666 passed, 7 skipped, 8 deselected, 7 subtests passed`；相对上一节点新增 8 个普通 pass。

capacity-generalization 节点的 runner 定向测试为 `9 passed`，完整 dynamic-K 定向 suite 为
`152 passed, 4 subtests passed`；维护 suite 为
`667 passed, 7 skipped, 8 deselected, 7 subtests passed`，无新增失败。

device-generalization 节点的 runner 定向测试为 `13 passed`，完整 dynamic-K 定向 suite 为
`156 passed, 4 subtests passed`。raw broad suite 为
`694 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`；相对容量节点新增 4 个普通
pass，历史 8 failure / 33 error 指纹没有变化。compileall、真实 manifest dry-run 和
`git diff --check` 通过。

request-isolation 节点的完整 dynamic-K 定向 suite 为 `158 passed, 4 subtests passed`；新增
profile reset 纯观测和新请求统一 state reset 两个普通测试。raw broad suite 为
`696 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`，既有 8/33 failure/error 指纹
不变，普通 pass 增加两个。`compileall`、`git diff --check` 与新节点文档检查通过。

continuous-MPC 节点新增连续 graph bucket、真实 verify warmup、全局跨峰搜索、可观测 optimism
收缩、有符号成本 bias、fixed-K oracle/5% gate 和组件准确性测试。核心定向 suite 为
`177 passed, 4 subtests passed`；沿用历史排除清单的全仓选择为
`692 passed, 7 skipped, 8 deselected, 7 subtests passed`。raw broad suite 为
`715 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`，8/33 历史指纹不变。

route-cost-shadow 节点的扩展定向 suite 为 `232 passed, 4 subtests passed`。新增测试覆盖 host
route weighted/count/unique 聚合、signal/observation step、同轮 temporal join、请求内 prequential
Welford regression、monotone slope guard 和 base/shadow accuracy 对比；`compileall` 与
`git diff --check` 通过。

paired-cost-risk 节点新增 alternating schedule、repeat 输出布局、within-repeat ratio/geomean、
aggregate 5% gate，以及 model-free system/request cost risk 的 prior shrink 测试。最终定向 suite
为 `235 passed, 4 subtests passed`；`compileall` 与 `git diff --check` 通过。

active-route-cost 节点新增因果 route join helper、base/route prequential MAE expert gate、active
MPC correction、双模型统一配置/runner case 和 analyzer action 统计。动态 K 定向 suite 为
`175 passed, 4 subtests passed`；`compileall` 与 `git diff --check` 通过。顶层 raw pytest 仍会
误收集 `archive/tests_adhoc/det_eager_test.py`，普通 `pytest tests` 仍先遇到下述两个历史 missing
module；这些不是本节点引入。

acceptance-route-gate 节点把无条件的 `online*entropy*route` 拆成 base 与 route 两个接受率 expert，
按请求内严格前序、可观测 prefix MAE 自动选择；没有新增阈值或模型/容量分支。analyzer 新增两个
expert 的 bias/MAE/Brier/ECE 与实际 gate action；capacity-matrix runner 自动覆盖每个整数 fixed K、
paired repeats、bucket warmup 和跨 cell 5% gate。核心定向 suite 为
`144 passed, 4 subtests passed`；扩展相关 suite 的 309 pass 与既有旧文件/旧构造失败指纹记录在
独立文档。

本节点 raw broad suite 为
`727 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`。8 个 failure 与 33 个 error 的
名称与下述既有指纹完全相同；普通 pass 相对 continuous-MPC 账本增加 12 个。

另执行 raw broad suite：

```bash
python -m pytest -q --continue-on-collection-errors tests
```

adaptive-risk 节点复跑结果为 `689 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`；
上一节点结果为 `681 passed, 7 skipped, 8 failed, 33 errors, 7 subtests passed`。8 个 failure 与主线
记录的旧 CUDA/operator/mock node 完全同名；33 个 error 均属于主线已分类的归档脚本、旧
constructor 或缺失 benchmark source。相对账本所写 31 errors，多出的两个是
`test_acceptance_position_stats.py` 和 `test_acceptance_predictor.py` 的 collection-time missing
module，普通 raw `pytest tests` 也会首先在这两个节点停止；本次修改没有引入新失败指纹。

## 8. 决策

本轮接受 Qwen `model_free_dynamic_k` 和 DeepSeek `deepseek_model_free_dynamic_k` 使用同一个
continuous global-bucket MPC `online_guarded` training-free controller；benchmark preset 分别为
`k9_model_free_boundary` 与 `deepseek_v2_lite_model_free_k6`。Qwen 可选 K1..9、DeepSeek 可选
K1..6，均不包含模型/容量专属毫秒迟滞。此前 Qwen ratio 0.30/0.10、DeepSeek ratio
0.65625/0.10 相对 matched fixed 的单次 delta 为 +1.421%/+1.225%/+3.649%/+1.239%，全部在
5% 内。更严格的 E115/E116 两轮交错 paired geomean 为 Qwen -3.004%、DeepSeek -0.994%，
四个单独 pair 也全部通过 5% fallback；两模型 acceptance bias 都保持保守方向。controller state
仍按请求隔离，system warmup cost prior 明确独立于请求状态，并用统一在线先验抑制小样本风险
噪声。

仍不修改生产 `auto`：结果只覆盖当前服务器和 RTX 4090 class，统一 profile 仍是 opt-in。
旧 carried 异步 proxy 的低相关性来自跨 verify round 错配。按 step 对齐后，Qwen/DeepSeek 的
route-count 对实际 CPU ratio correlation 为 0.862/0.679，对 verify cost 的 bucket-centered
correlation 为 0.761/0.614；request-local route-conditioned shadow 又把对应 verify-cost MAE
降低 12.5%/13.5%。交错 paired runner 已用于最终性能结论，并由 prior-shrunk cost risk 修复
一次 warmup 离群值导致的 K1 坍缩。最新 accuracy gate 将 route cost 安全接入 MPC：E117/E118
paired geomean 相对 matched fixed 为 Qwen -2.291%、DeepSeek -3.588%，组件 MAE 继续改善，且
无信号或 route loss 落后时确实回退 base。两个 model-free profile 因而统一默认 active，保留
`shadow` opt-out。0.10--0.30 cache matrix 已在下文完成；下一步在另一服务器用同一自动流程
复验，不得为了单次 TPOT 添加模型、GPU、cache ratio 或 prompt 特例。

E120/E121 又在未调参的约 10% cache 容量验证上述 profile：aggregate paired geomean 相对
该容量最优 fixed-K1 为 Qwen +2.323%、DeepSeek +1.859%。DeepSeek 一个单轮 pair 为 +6.444%，
因此下一阶段要自动化容量矩阵并增加 repeats/worst-repeat 报告；不能据 aggregate 结果声称每次
运行均稳定在 5% 内。

E122/E123 随后首次自动扫描完整连续 fixed-K oracle。Qwen 20% 为 `+2.637%`，但 DeepSeek 为
`+5.542%`，暴露 route acceptance discount 过度保守。统一的 accuracy gate 在 E124/E125 将
20% paired aggregate 改为 Qwen `-0.083%`、DeepSeek `+0.955%`；低容量 E130/E129 分别为
`-1.082%/+4.943%`。四个 cell 都满足用户允许的 aggregate 5% fallback；Qwen 20% 与 DeepSeek
10% 各有一个单轮超过 5%，已在独立文档保留，不声称逐轮稳定。

干净提交 `92737d9` 上的 E132/E133 随后完成 30% 全量扫描：Qwen 每轮 oracle K3/K7，dynamic
paired delta `+2.340%/+3.214%`，几何 `+2.776%`；DeepSeek 每轮 oracle 均为 K1，delta
`+2.270%/+7.007%`，几何 `+4.612%`。结合 10%/20%，六个 cell aggregate 全部通过，六 cell
等权几何回退 `+1.995%`，12 个单轮 pair 中 9 个通过。下一步转向更多请求 slice、repeat 与跨
服务器/GPU 验证，不为单个环境调参数。

干净提交 `1f80708` 上的 E134/E136 又使用不重叠 MMLU-Pro 切片复验约 20% cache。Qwen 两轮
oracle K3/K2，dynamic delta `+4.034%/+3.552%`，几何 `+3.793%`；DeepSeek 两轮 oracle 均为
K1，delta `+1.634%/-1.102%`，几何 `+0.256%`。四个单轮 pair 全部通过 5%，Qwen/DeepSeek
实际 action 分别覆盖 K1..9/K1..6；route-conditioned verify-cost MAE 改善 11.55%/9.31%。
E135 因无效端口 67000 在模型加载前失败，不作性能证据；只改为合法端口的 E136 完成有效
复跑。本节点仍未做 controller 调优，下一步转向输出长度/请求规模及跨服务器验证。

随后给 optimization/capacity 两层 runner 增加共享的 Qwen/DeepSeek output-token override，并
让 DeepSeek 从 `448 + output` 自动扩展 context/batched-token budget。matrix 与 direct runner
也会在启动前验证全部确定性端口不超过 65535，避免重现 E135 的晚失败。定向测试 `42 passed`；
E137/E138 dry-run 已生成 Qwen 64-token K1..9 与 DeepSeek 128-token K1..6 的完整 paired 计划。
该节点不改 runtime，下一节点从干净提交执行真实 custom-output fixed-oracle 矩阵。

## 9. DeepSeek 连续 K1..9 与 workload 轴（2026-09-08）

DeepSeek 的 `num_experts_per_tok=6` 与 speculative draft length 无关，因此删除此前 Kmax=6 的
人工差异：新增 `deepseek_v2_lite_model_free_k9`，普通 model-free profile 与 Qwen 一样覆盖
K1..9 / verify bucket 2..10，旧 K6 preset 只作为复现入口保留。capacity matrix 同时新增
`--deepseek-workload mmlu_pro|per_layer_slots`，并把 workload 写入 manifest/status/summary。

按用户要求后续只跑单次 forward，不再跑反序。DeepSeek MMLU-Pro 16×64 的 E144 repeat 00
与 E145 在实际 cache ratio 0.09375/0.203125/0.296875 相对完整 K1..9 oracle 分别为
`+1.724457%/+3.891421%/-0.616383%`，3/3 通过 5% gate；oracle 分别为 K1/K1/K2，直接证明
最优 fixed K 会随容量变化。30% dynamic 35.442909 ms 还快于 K2 的 35.662728 ms。三组 selected
acceptance bias 均为负，route-conditioned verify-cost MAE 分别改善 19.25%/11.74%/17.78%。

历史 `per_layer_slots` 单请求负载也在 E143 完整扫描：K8 两轮为 17.829/22.324 ms，dynamic
24.891/21.129 ms，严格 oracle gate 未通过。该负载显示旧 K1..6 会漏掉 K8，也显示单请求
hindsight oracle 的高方差；保留为负面诊断，不添加 prompt/model/ratio 特例。实现、全曲线、
命令、准确性和路径见 `model_free_dynamic_k_deepseek_k9_matrix_20260908.md`。matrix 默认改为
单次 forward；显式 repeats 仍可做顺序审计。定向测试 `88 passed in 3.17s`，生产 `auto` 不变。

## 10. Online/logits acceptance 准确性门控（2026-09-08）

此前 `online × entropy` 固定组成 base，无法在 entropy/logits 信号对当前请求不准时自动退回
纯 online posterior。本节点把它们拆成两个 request-local expert，再保留 route acceptance expert
作为下一层：`online → prequential-MAE(online, logits) → prequential-MAE(base, route)`。两个
gate 都只用已经完成 verify 的可观测 prefix、忽略首次拒绝后的 censored suffix，并允许累计
loss 反转后重新启用；没有新增模型、GPU、cache ratio 或 workload 阈值。

按要求只跑一次 forward。E150 的 Qwen MMLU-Pro 8×128 在实际 ratio
0.1015625/0.203125/0.296875 相对对应 forward K1/K2/K3 oracle 为
`+0.588990%/-5.926913%/+4.144056%`；E148 的 DeepSeek MMLU-Pro 16×64 相对 K1/K1/K2 为
`+3.867484%/-0.132709%/+4.160030%`。六个 cell 全部满足 5% fallback，两个 cell 快于 oracle。

Qwen 的 logits gate 使用率为 53.8%/60.5%/40.7%，DeepSeek 为 74.3%/51.6%/56.5%，显示同一
规则会随在线误差变化而不是读取静态 ratio→policy 表。六个 cell 的最终 selected acceptance
bias 均为负。route signal 仍同时进入 acceptance 与 verify-cost gate；step-aligned route-cost
修正在六档中的五档降低 shadow MAE，唯一 Qwen 10% 的 0.39% 反例由 active cost gate 自动
回退。

历史约 20 ms 单请求 workload 中，最终 gate 的 E147 为 23.114 ms，改善 E143 forward dynamic
的 24.891 ms，但仍未通过 K8=17.829 ms 的高方差 hindsight oracle。gamma=0 的 E146 为
19.696 ms，但删除 logits signal，未采用；logits 冷启动改为 online 的 E149 为 24.399 ms，也已
拒绝。完整公式、命令、组件准确性、结果路径和消融见
`model_free_dynamic_k_logits_accuracy_gate_20260908.md`。扩展定向 suite 为
`132 passed, 4 subtests passed`；生产 `auto` 继续保持 fixed K6/K4。

## 11. Proper-scoring Brier gate（2026-09-08）

离线因果回放先否决了按 verify depth 分层的 expert gate：收益很小且 DeepSeek 20% 变差。
随后把 online/logits 的 cumulative absolute loss 改为 cumulative Brier loss。Brier 是接受概率的
proper scoring rule，与 expected-TPOT 消费概率的语义一致；比较双方观测数相同，不需要学习率、
阈值或模型常量。route acceptance 与 route verify-cost 分别仍用概率 MAE 和 latency MAE，避免
在无证据时扩大改动范围。

单向 E151/E153 的 Qwen 10%/20%/30% 相对 forward K1/K2/K3 oracle 为
`-0.694810%/-5.610564%/+2.488790%`；E152 的 DeepSeek 相对 K1/K1/K2 为
`+1.730343%/-1.610605%/+1.868964%`。六项全部通过，5/6 比上一节点 MAE gate 更快，六 cell
等权几何 delta 为 `-0.344318%`。全部 selected acceptance bias 仍为负，且两模型在中高容量
继续覆盖多个整数 K，而非退化为固定 action。

E154 的历史 `per_layer_slots` 单请求结果也从 MAE gate 的 23.114 ms 改善到 21.859521 ms，但
仍未通过单轮 K8=17.829 ms 的高方差 hindsight oracle，因此继续作为负面诊断，不调专属常量。
完整实验命令、准确性表、结果路径与 action 覆盖见
`model_free_dynamic_k_brier_gate_20260908.md`。扩展定向 suite 为
`132 passed, 4 subtests passed`；生产 `auto` 仍保持 fixed K6/K4。

## 12. Brier gate 未见请求切片验证（2026-09-08）

冻结 `d05c728` 后，把 Qwen 请求换为 MMLU-Pro offset 16--23、DeepSeek 换为 offset 32--47，
不修改 controller 参数且只跑 forward。E155 Qwen 8×128 为 34.852330 ms，相对完整 K1..9
oracle K3=34.260810 ms 回退 `+1.726522%`；E156 DeepSeek 16×64 为 41.152833 ms，相对完整
oracle K1=41.481699 ms 改善 `-0.792798%`，两 cell 几何回退 `+0.458965%`。

DeepSeek 的旧 E136 只扫到 K6，因此 E157 单独补跑 K7/K8/K9，得到
61.619882/70.140070/74.113932 ms；合并 K1--K6 后确认 K1 仍为完整 K1..9 oracle，而非预设。
两个新切片的 selected acceptance bias 为 -0.053790/-0.039623，route-conditioned verify-cost
MAE 分别改善 14.80%/9.58%。全部输出有效；该节点不改 runtime，详细命令、全曲线与路径见
`model_free_dynamic_k_brier_disjoint_validation_20260908.md`。

## 13. Legacy fallback 常驻 staging（2026-09-08）

按用户要求，本节点起所有新增性能验证只跑 forward。冻结 Brier controller 后，DeepSeek
MMLU-Pro offset 48 的 K1..9、16×128 输出在第 8 个请求的大 prefill 前 OOM：CPU backend 对
prefill batch 不支持时，legacy fallback 每层用 `.to(cuda)` 临时分配 expert 权重；当时只剩
9.75 MiB，而 gate/up 需要 12 MiB。单独运行同一请求可以完成，证明是重复动态分配/碎片而非
固定 prompt 峰值。

两个模型现在共享一个按所有 loaded expert 最大 shape 与真实 dtype 创建的单-expert GPU staging
pair。CPU backend 拒绝大 batch 时按 expert 顺序复用，不再动态分配大权重。KV sizing 将已分配
staging 的 guard 与 post-sizing graph/runtime reserve 分别向上取整，防止二者因 block 整数余数
被合并；shape/reserve/copy 同时覆盖普通与 CPUInfer NUMA 分片权重。Qwen 自动得到 9 MiB
staging/2×24 MiB reserve blocks/282 usable blocks，DeepSeek 为
16.5 MiB/2×81 MiB/183 blocks；没有模型名、ratio、输出长度或显存容量常量。

最终代码的 forward-only 同版本 control：Qwen 8×64 dynamic/fixed-K3 为
`37.016611/38.588999 ms`（`-4.074704%`）；DeepSeek 16×128 dynamic/fixed-K1 为
`42.278477/40.418031 ms`（`+4.603008%`），2/2 通过 5%，两 cell 几何 delta 为
`+0.170228%`。输出 24/24 有效，verify buckets 真实 warmup。selected acceptance bias/MAE/Brier
为 Qwen `-0.061510/0.296526/0.151680`、DeepSeek
`-0.057347/0.406004/0.215188`；route-conditioned verify-cost MAE 分别改善 13.39%/19.08%。

有效结果保存在 E166--E169，组件聚合为 E166/E167 的 `model_free_analysis.json`；E160/E161
只作为 restricted-affinity 单请求显存诊断，E162 是 guard 完成前的通过结果，E165 是无 Qwen
历史 affinity 的有效但不可比结果。没有完整 summary 的 E159/E163/E164 已在
2026-09-08T05:13:07 UTC 移入系统回收站。实现、全部命令、结果路径和边界详见
`model_free_dynamic_k_fallback_staging_20260908.md`。定向测试为 `42 passed`，扩展 dynamic-K
suite 为 `174 passed, 4 subtests passed`；生产 `auto` 继续 fixed K6/K4。

## 14. Route ratio × verify token work（2026-09-08）

后续性能实验按用户要求仅做 forward，不再跑反序。旧 route-cost 只以 CPU route ratio 回归
verify residual，同一 correction 会同时加到当前与更长 K；新共享特征改为
`aligned_cpu_ratio * verify_token_count`，并为每个 MPC 候选使用 `(K+1)*batch` 独立算 feature。
Welford regression、monotone slope、prior shrink、residual-std clipping、请求隔离与 prequential
accuracy gate 全部不变，没有模型/cache/GPU/server/workload 参数。

新增 `scripts/analyze_model_free_route_cost_features.py`。E170 对 Brier 时代的 48 个 Qwen 请求/
489 个严格对齐事件与 97 个 DeepSeek 请求/363 个事件做 request-local pre-update replay；active
MAE 从 `12.481635→12.013740 ms`（-3.749%）和
`13.546136→13.396800 ms`（-1.102%）。decision replay 只重算旧日志选中的 target，已标注为
approximate，不作为性能证据。

真实 E171--E174 均只跑 forward，并在同一代码上重跑已由完整历史 K1..9 曲线确定的 oracle
action。Qwen 8×64 dynamic/K3 为 `36.375465/37.599063 ms`（`-3.254330%`）；DeepSeek
16×128 dynamic/K1 为 `42.812991/40.796420 ms`（`+4.943011%`）。两项均通过 5%，两 cell
几何 delta `+0.761014%`，输出 24/24 有效。route-conditioned MAE 相对 base 分别改善
8.59%/8.96%，selected acceptance bias 为 `-0.049601/-0.044914`。Qwen 正 action 覆盖
K1/K2/K4/K5/K9，DeepSeek 覆盖 K1/K2/K3/K4/K5/K6/K8/K9；两模型 action space 仍同为
K1..9。

两个共享 K9 experiment profile 晋级 `token_work`；schema 默认 `ratio`，历史 ratio 与 DeepSeek
K6 过程 preset 保留为 opt-in。生产 `auto` 不变。完整公式、命令、组件表和结果路径见
`model_free_dynamic_k_route_work_cost_20260908.md`。扩展 dynamic-K suite 为
`177 passed, 4 subtests passed in 9.15s`；`py_compile` 与 `git diff --check` 也通过。

## 15. Route-work K1..9 晋级 `auto` 默认（2026-09-08）

按用户决定，已通过双模型 5% gate 的 `04ad004` route-work controller 固定为 Qwen 与
DeepSeek 的 model-aware `auto` 默认。两个模型 TOML 都使用 K1..9、verify bucket 2..10、
`online_guarded` acceptance、Brier expert selector、`runtime_cache` route signal、active
route-cost 和 `token_work` 特征，且所有 predictor/verify-cost artifact path 为空。模型既有的
expert placement、prefetch、CPU backend 和 affinity 合同没有改变。

这次是配置晋级，不修改已测 runtime 算法，也不以未验证的新候选混入提交。完整容量证据仍是
Brier gate 的 10%/20%/30% forward 矩阵：Qwen
`-0.695%/-5.611%/+2.489%`，DeepSeek
`+1.730%/-1.611%/+1.869%`，6/6 通过；route-work 的真实长输出 forward 复测为 Qwen
`-3.254%`、DeepSeek `+4.943%`，2/2 通过。前者与最终版本只差 route-cost feature，后者是
最终版本但只覆盖 20%，因此文档不把两组不同 workload 合并成新的六-cell结论。

固定 K6/K4 和两个显式 model-free experiment profile 都保留为复现入口。配置解析测试验证两边
`auto` 构造得到同一 controller 字段和值，实验 profile 仍可显式选择。独立记录、结果路径、
限制和测试命令见 `model_free_dynamic_k_default_promotion_20260908.md`。扩展 suite 为
`172 passed, 4 subtests passed in 4.39s`，`git diff --check` 通过。

## 16. Joint route/reroute controller 与统计安全回退（2026-09-10）

在 production route-work 默认不变的前提下，新增 `model_free_joint` 候选：acceptance 使用分
depth `online/logits/route` sleeping-expert Brier Hedge；verify cost 使用分 bucket 的
CPU route work、weighted route work、unique miss work、effective reroute gap work 与 history
base ensemble。两条预测链都显式消费 draft 原始 route 与 actual effective reroute 输出，runtime
cache 信号不再覆盖 reroute overlap。DeepSeek `top_c=0` 从实际 execution plan 记录 effective
experts。

cost Hedge 改用 bounded relative absolute loss，消除不同 GPU/服务器毫秒量级差异；每个 action
只有在 request-local paired relative regret 的 mean + one standard error 不大于零时才能修改
MPC，否则回退 history base。forward-only E179/E180 在约 20% cache 的 Qwen 8×128 / DeepSeek
16×64 分别为 `36.205879/39.858481 ms`，相对同设置旧默认
`35.923576/41.249914 ms` 为 `+0.786%/-3.373%`，2/2 通过 5%。相对无安全门控消融又分别改善
1.870%/2.744%。selected acceptance Brier 从旧版 Qwen/DeepSeek 的 0.145084/0.214902 降为
0.133649/0.175482；同次新运行 verify base→joint MAE 为
7.530856→7.078389 ms、8.886110→6.856714 ms。

新增 training-free empirical-Bayes calibrator：只读取每个请求的 observable accepted prefix，
以 request leave-one-out Brier 选择 prior weight，并输出带 model/cache identity 的 JSON 与 TOML；
optimization runner 可校验并只对 dynamic case应用。capacity matrix 默认测试
`model_free_joint`，在共享 0.10/0.20/0.30 外自动加入 Qwen 0.3125 与 DeepSeek 0.65625 两个
production 最大 ratio，仍逐 cell 扫完整 fixed K1..9。当前只完成 20% 性能准入，两个默认最大
ratio 与 DeepSeek 历史约 20 ms workload 留到下一提交，不能提前视为通过。

设计、命令、准确性、校准产物和全部结果路径见
`model_free_dynamic_k_joint_route_controller_20260910.md`。该候选在完整容量 gate 完成前保持
opt-in，现有 `auto` 默认不变。提交前定向 suite 为
`207 passed, 4 subtests passed in 9.18s`，`compileall`、`git diff --check` 与 calibration
command dry-run 均通过；E181b 已确认推荐参数不会被 runner 重复注入。

## 17. Acceptance 配对安全冷启动与默认最大 ratio（2026-09-10）

joint controller 的旧 depth Hedge 在无证据时等权混合 online/logits/route。DeepSeek
`per_layer_slots` 只有一个请求，低估 acceptance 的 logits/route 会在最需要探索的冷启动阶段把
K 压到 1。新 `depth_safe_hedge` 以 online 为 fallback，按同 token/depth 的 Brier loss 维护
logits/route 配对 regret；只有 `mean + one standard error <= 0` 且至少两个观测时才允许对应
expert 进入 Hedge。depth 证据不足时使用 request-local global 证据。没有模型、ratio、GPU、
服务器或 latency 阈值，旧 `depth_hedge/global_gate` 均保留为 opt-in。

为使配对统计严格成立，runtime 将原先分开更新的 online/logits 与 route observation 合成一次
aligned update，并继续遵守各自 signal mask 与 censored suffix。自动 empirical-Bayes calibrator
改为推荐 safe policy；Qwen 与 DeepSeek 仍运行同一算法，pilot 只自动选择 prior alpha/weight 和
signal interval。

forward-only 默认最大 ratio 验证中，Qwen 0.3125 使用与校准 offset 8--15 不重叠的 MMLU-Pro
offset 16--23、8x128，dynamic 27.700802 ms，相对同轮 fixed K4 27.009273 ms 回退
`+2.560337%`；DeepSeek 0.65625 历史 `per_layer_slots` 1x64 中 dynamic 23.213689 ms，相对同轮
fixed K3 24.730626 ms 改善 `-6.133842%`。两项通过 5%，输出 9/9 有效，均为固定 16 CPUInfer
expert threads 与真实 bucket 2..10 warmup。DeepSeek 跨轮 K3 曾为 22.099127 ms，证明单请求
方差很高，因此这里只采用同轮 control 作性能结论。

Qwen/DeepSeek selected acceptance bias/Brier 分别为
`-0.021601/0.076657`、`+0.016230/0.108961`；verify base→joint MAE 为
`7.291512→6.985215 ms`、`4.844160→4.100140 ms`。route acceptance 与 route/reroute cost
在两个模型上均实际改变部分 action，而非只做 profile。结果位于 E187--E189，完整算法、命令、
组件表、action histogram、校准 provenance 和边界见
`model_free_dynamic_k_acceptance_safe_fallback_20260910.md`。相关 suite 为
`209 passed, 4 subtests passed in 9.52s`；production `auto` 暂不修改，等待 safe policy 的完整
10%/20%/30% K1..9 与 DeepSeek 最大 ratio 多请求 gate。

## 18. 自动 model/cache 校准与八容量准入（2026-09-10）

新增 matrix calibrator：递归过滤 dynamic profile，按实际 rounded expert slots 分组，对每组运行
request-leave-one-out empirical Bayes，并输出
`<root>/<model>/slots_NNN_ratio_0pXXXXXX/controller_calibration.{json,toml}`。capacity matrix 的
`--controller-calibration-root` 按同一 identity 自动注入每个 cell；缺文件在 GPU 启动前失败，
child runner 继续校验 model/cache/K/schema。单-cell calibrator 也拒绝少于两个请求，消除
leave-one-out 自身泄漏。

E190 从与验证切片不重叠的 observable-prefix pilots 为 Qwen/DeepSeek 各四个容量生成 alpha、
weight、interval；同一 `depth_safe_hedge + joint_work` 算法不作为搜索参数。forward-only E191--
E197 加上 E189 覆盖两模型 10%/20%/30% 与默认最大 ratio：Qwen delta 为
`+3.152799%/-0.068403%/-4.177063%/+2.560337%`，DeepSeek 为
`+2.107266%/+3.371316%/+4.371797%/+0.253614%`。8/8 通过 5%，等权几何 delta
`+1.413689%`；默认 DeepSeek 的 K1/K2/K4 同轮结果确认 K2 最优，dynamic 只回退 0.253614%。

八个 cell 的 acceptance bias 绝对值均不超过 0.025320，joint route/reroute verify-cost MAE
相对 history base 全部改善 1.02%--17.09%。acceptance 与 cost 两条链继续显式消费 draft
route/reroute 输出，并由 paired one-SE accuracy gate 决定是否改变 fallback。DeepSeek 默认
ratio 还保留 E188 `per_layer_slots` 的 -6.133842% 结果。完整参数、准确性表、数据隔离、命令、
fixed 证据边界和结果路径见
`model_free_dynamic_k_auto_calibrated_capacity_20260910.md`。本节点只提交校准/runner 基础设施，
production `auto` 的晋级留给下一独立性能提交。提交前相关扩展 suite 为
`150 passed, 4 subtests passed in 4.62s`，专项为 `17 passed in 0.09s`，compile/diff check 通过；
无筛选 collection 的既有 archive import-time/缺失 benchmark module 问题单独记录，不伪记通过。

## 19. Paired-safe joint 晋级 `auto`（2026-09-10）

八容量 gate 冻结后，只做配置晋级，不修改 runtime：Qwen/DeepSeek `auto` 共同使用 K1..9、
verify bucket 2..10、`depth_safe_hedge`、active `joint_work`、空 predictor/cost artifact 与零毫秒
margin。acceptance 显式使用 draft route expert，verify cost 显式使用 route/weight/unique-miss/
effective-reroute-gap experts；两边仍由 paired one-SE gate 安全回退。

两模型的算法字段逐项相同，但默认最大 ratio 的 observable-prefix calibrator 允许 prior 不同：
Qwen 40/128 slots 使用 alpha 0.8991537377，DeepSeek 42/64 slots 使用 0.9286649215；两边
weight 32、interval 3。effective `auto` 与 E190 对应 JSON 的六个 recommended 字段逐项
0 mismatch。对其他 cache ratio，E190 已生成相同 schema 的自动 artifact tree，capacity runner
按 rounded slots 注入，无需手调 TPOT。

性能不重新包装跨版本数字：直接复用刚冻结的同算法 forward-only E189/E191--E197 八 cell，
8/8 通过、几何 fallback 1.413689%、最差 4.371797%。默认 ratio 上 Qwen dynamic/fixed-K4 为
27.700802/27.009273 ms（+2.560337%），DeepSeek MMLU-Pro dynamic/fixed-K2 为
23.538785/23.479238 ms（+0.253614%）；DeepSeek E188 `per_layer_slots` 另为 -6.133842%。旧
`model_free_dynamic_k` profile 显式固定 global-gate、alpha 0.9/weight 8/interval 4/token-work，
joint experiment alias 也继续可用，保证过程方法不被新 auto base 静默改写。

独立决策、精确字段、结果路径、测试与外部泛化边界见
`model_free_dynamic_k_joint_default_promotion_20260910.md`。提交前扩展 suite 为
`187 passed, 4 subtests passed in 4.59s`，effective auto 与 E190 artifact 对比均为 0 mismatch，
`git diff --check` 通过。
