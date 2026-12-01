# CACHED 评估实验报告（exp/cached-eval-v2 分支）

> 依据论文仓库 `experiment_design_v2.md`（E1–E7 编号）执行。
> 实验日期：2026-08-16 ~ 08-17；分支：`exp/cached-eval-v2`（基线 commit `57ca6bd`，当前 HEAD `782ca6f`）。
> 结果核对：2026-08-18 00:01（UTC+8）。E2–E5 完成；E6 cache 轴 4/6（0.375 OOM）；E6 K 轴 6/6 完成；E7 微基准与 E1 provenance 仍待做。
> 独立归档（复制）：`/home/linke/cached-eval-v2-pack/`。
> 统计纪律：所有实验单次运行（用户决策）；greedy、seed 20260719、512-token 固定输出（ignore_eos）。

---

## 1. 实验内容总览

| ID | 实验 | 状态 | 数据目录 |
|---|---|---|---|
| E1 | 端到端 TPOT（5 系统 × 3 负载）+ Setup 补全 | 部分（CACHED 侧已重测；baseline 复用官方 CSV；provenance 待收尾） | `results/ablation_ladder/A5_cached_*` + 论文 `figs/*.csv` |
| E2 | 投机进度：逐位置接受率 α_i、K 分布、predictor 校准 | **完成** | `results/mechanism_analysis/e2_*.csv` |
| E3 | 验证期 cache 行为：updater 覆盖率、CPU-routed 分数、MB/token | **完成** | `results/mechanism_analysis/e3_cache_behavior.csv` |
| E4 | 每轮各组件忙碌时间（重叠视角） | **完成** | `results/mechanism_analysis/e4_latency_breakdown.csv` |
| E5 | 累积消融阶梯 A0→A5（MMLU-Pro ×6 档） | **完成** | `results/ablation_ladder/` |
| E6 | 敏感性：cache ratio 6 点 + fixed-K 6 点 | **部分完成**（cache 4/6，0.375 OOM；**K 轴 6/6 完成**） | `results/sensitivity_cache/`、`results/sensitivity_k/` |
| E7 | 运行时开销（在线计时 + 离线校准） | 部分（profile 聚合完成；boundary 微基准与离线时长待补） | `results/mechanism_analysis/e7_overhead.csv` |

公共设置：Qwen3-30B-A3B（`/data1/models/Qwen3-30B-A3B`），MMLU-Pro 70 样本
（`results/k6_vpb4_eval_workloads_seed20260719_20260720/inputs/mmlu_pro_validation.jsonl`），
MT-Bench 80 / HumanEval 164（`/data1/datasets/` 内置路径），`k12_transfer_step`
预设为 A5 基准配置（profile_weighted 分层容量、cache ratio 0.3125、avx2_bf16 CPU
后端 16 线程、12 层 segment、vpb=4）。

硬件与软件：AMD EPYC 9554（256 硬件线程；实验 CPU 亲和 64-96）、~1 TB host DRAM、
NVIDIA RTX 4090 24 GB ×4；torch 2.9.1+cu128、driver 580.159.03、
`nano_moe` conda 环境。

---

## 2. 实验脚本

| 脚本 | 作用 |
|---|---|
| `scripts/exp_resource_guard.py` | 资源守卫：检查目标（或自动挑选）空闲 GPU + CPU 亲和核低负载，不空闲则实验等待 |
| `scripts/run_ablation_ladder.py` | E5 消融阶梯：6 档（A0–A5）累积配置，每档先过守卫；支持 `--smoke`、`--only`、`--datasets` |
| `scripts/run_sensitivity.py` | E6 敏感性：cache 轴（fixed-K=12 口径）与 K 轴扫描 |
| `scripts/run_cached_eval_driver.sh` | 顺序驱动：E5 → 机制 run → E6 两轴（含守卫等待） |
| `scripts/analyze_mechanism_runs.py` | E2/E3/E4 聚合：从 per-sample profile JSON 提取 α_i、K 分布、MAL、cache 行为、组件计时 |
| `scripts/analyze_overhead.py` | E7 聚合：估计器计时（mean/P95）、updater/prefetch bookkeeping、metadata 字节 |
| `scripts/collect_eval_runs.py` | 收集各 run 的 summary.csv TPOT + profile 投机指标 → collected.csv |
| 论文仓库 `figs/plot_eval_figs.py` | 出图（spec_progress / cache_behavior / ablation / breakdown / sensitivity），PDF+PNG |

---

## 3. 运行与画图命令

```bash
conda activate nano_moe && cd /home/linke/nano-vllm-moe

# 0) 资源守卫（每次实验前；自动挑空闲卡）
python3 scripts/exp_resource_guard.py --gpu auto --cpus 64-96

# 1) E5 消融阶梯（先冒烟后全量）
python3 scripts/run_ablation_ladder.py --smoke
python3 scripts/run_ablation_ladder.py                      # MMLU-Pro ×6 档
python3 scripts/run_ablation_ladder.py --only A5_cached --datasets mt_bench,humaneval  # 机制 run

# 2) E6 敏感性
python3 scripts/run_sensitivity.py --axis cache             # ratio {0.125..0.4375} ×6, fixed-K12
python3 scripts/run_sensitivity.py --axis k                 # K {2,4,6,8,10,12} ×6

# 3) 聚合分析（低核运行避免干扰 GPU 实验）
taskset -c 0-31 python3 scripts/analyze_mechanism_runs.py \
    --run results/mech_a5_current_code --output results/mechanism_analysis
taskset -c 0-31 python3 scripts/analyze_overhead.py \
    --run results/mech_a5_current_code --output results/mechanism_analysis/e7_overhead.csv
taskset -c 0-31 python3 scripts/collect_eval_runs.py \
    --run results/ablation_ladder --output results/ablation_ladder/collected.csv

# 4) 画图（ktransformers 环境含 matplotlib；输出论文 figs/ + results/figures/）
/home/linke/miniconda3/envs/ktransformers/bin/python \
    /home/linke/6a0d76217a2c2568739eda21/figs/plot_eval_figs.py \
    --repo /home/linke/nano-vllm-moe --only spec,cache,ablation,breakdown
# E6 cache 轴 4 点已出左面板；K 轴完成后重新 --only sens 覆盖为双面板
```

driver 一键入口（含各阶段守卫）：

```bash
bash scripts/run_cached_eval_driver.sh    # 日志 results/exp_driver.log
```

---

## 4. 实验结果

### 4.1 E5 累积消融阶梯（MMLU-Pro，单次运行）

| 档位 | 机制增量 | TPOT (ms) | vs Offload | MAL | token 接受率 |
|---|---|---:|---:|---:|---:|
| A0 Offload | 精确 CPU–GPU offloading（heter，无投机） | 43.76 | 1.00× | — | — |
| A1 +Draft | cache-only 起草（round_robin，无偏置/无 prefetch，fixed K12） | 89.43 | 0.49× | 2.45 | 0.207 |
| A2 +Reroute | + ρ：entropy-gated 驻留偏置 | 82.86 | 0.53× | 2.75 | 0.232 |
| A3 +Updater | + U：predictive prefetch（vpb=4）+ 前瞻更新 | 32.52 | 1.35× | 7.73 | 0.652 |
| A4 +AdaptK | + κ：transfer-aware 动态 K + predictor | 31.88 | 1.37× | 5.30 | 0.764 |
| A5 CACHED | + σ/工程优化（= 官方 k12_transfer_step） | **31.44** | **1.39×** | 5.12 | 0.767 |

**解读**（对应论文 §6.4 的 cumulative framing）：
- A1/A2 单独加入草稿反而劣化（0.49×/0.53×）：低接受率（0.21/0.23）的草稿只添加
  被拒工作量——实证了"无效草稿"论点，ρ 单独不足以拯救投机；
- A3 是最大跃升（89→32.5ms 级差自 A2；vs A0 1.35×）：前瞻 prefetch 把验证期
  miss 消掉后投机的摊薄效应才兑现；
- A3 的 MAL=7.73（fixed K12 全力草稿）但 TPOT 反而略慢于 A4/A5：固定 K12 草稿
  过长，draft 时间浪费；κ 动态停在 5–6 反而更优——**κ 机制的直接证据**；
- A4→A5 的增量来自 decode-aware GEMM 等 σ 层工程优化（+1.4%）。

### 4.2 A5（当前代码）vs 官方 7/19 主结果——代码漂移校验

| Workload | 官方 run（7/19 代码，device 2） | 本次 A5（8/16 代码，device 0） | 漂移 |
|---|---:|---:|---:|
| MT-Bench | 38.61 | 31.22 | **-19.1%** |
| HumanEval | 35.14 | 33.84 | -3.7% |
| MMLU-Pro | 33.01 | 31.44 | -4.8% |

官方数字来自 `6a0d76217a2c2568739eda21/figs/early-stop.csv`；本次数字来自
`results/ablation_ladder/A5_cached_{mt_bench,humaneval,}_r0/summary.csv`
（亦已写入 `results/ablation_ladder/collected.csv`）。

⚠️ 当前实现（含 8 月 decode-aware GEMM、workload-sized warmup 等优化）显著快于
论文主图数字，MT-Bench 差距达 19%。**待决策**：论文主结果是否用当前代码重测
CACHED 侧（~2h GPU）以统一口径（见 §6 问题 P4）。

### 4.3 E2 投机进度（A5 配置，三 workload）

| Workload | 轮数 | 平均草稿长 | MAL | token 接受率 |
|---|---:|---:|---:|---:|
| MT-Bench | 6,716 | 6.60 | 5.09 | 0.771 |
| HumanEval | 13,547 | 6.62 | 5.18 | 0.783 |
| MMLU-Pro | 5,837 | 6.68 | 5.13 | 0.767 |

α_i 逐位置曲线与 K 分布见 `e2_spec_progress.csv` / `e2_k_dist.csv`（图 §5）。
Predictor 校准数据在 `e2_calibration.csv`（predicted α 系统性低于实测 α_1，
偏保守——对停止规则是安全方向）。

### 4.4 E3 验证期 cache 行为（A5 配置）

| Workload | Updater 覆盖率（pre-transfer miss=0） | CPU-routed 分数 | PCIe MB/token |
|---|---:|---:|---:|
| MT-Bench | 100%（全轮无 miss） | 46.7% | 138.5 |
| HumanEval | 100% | 50.2% | 144.3 |
| MMLU-Pro | 100% | 49.7% | 143.4 |

⚠️ 语义说明：pre-transfer 计数器在 verify CUDA-graph 路径下不落值（eager 路径
为逐层覆盖式赋值），故 hit rate 报告为"未观察到任何 miss"（no_misses_observed）
而非逐路由测量；CPU-routed 分数是逐样本 `model_cpu_route_ratio` 的均值
（draft+verify 全 forward 口径）。见 §6 问题 P2。

### 4.5 E4 每轮组件忙碌时间（A5 配置，ms/round，重叠视角）

| Workload | draft | verify | CPU experts | metadata offload | publish | prefetch wait | accept |
|---|---:|---:|---:|---:|---:|---:|---:|
| MT-Bench | 116.7 | 69.3 | 7.8 | 135.9 | 63.0 | 1.0 | 2.4 |
| HumanEval | 119.4 | 85.4 | 16.0 | 154.2 | 77.0 | 1.1 | 2.6 |
| MMLU-Pro | 117.3 | 71.1 | 13.9 | 133.9 | 63.9 | 1.1 | 2.3 |

⚠️ 各分量是**并行线程的忙碌时间**（draft/verify 计时含 GPU 等待，metadata/publish
为后台异步线程），与每轮墙钟（~5 token × 31ms ≈ 160ms）不可加和——这正是 σ
overlap 机制在工作的证据，但不可当作关键路径分解使用。

### 4.6 E7 开销（A5 配置）

| Workload | estimator mean/P95 (ms)† | updater bookkeeping (ms/round)† | prefetch bookkeeping (ms/round) | metadata 总量 (MB) |
|---|---:|---:|---:|---:|
| MT-Bench | 92.5 / 122.2 | 198.9 | 2.06 | 2,587 |
| HumanEval | 106.3 / 135.9 | 231.1 | 2.42 | 5,279 |
| MMLU-Pro | 95.4 / 123.1 | 197.9 | 2.07 | 2,294 |

† ⚠️ 语义警示：`verify_cost_last_prediction_ms` 是**影子/预测推演计时**（非在线
关键路径延迟）；updater bookkeeping = (metadata_offload + publish)/轮数，同样为
**后台异步线程忙碌时间**（与 GPU 并行，不阻塞解码）。二者不能填入论文 overhead
表的"Online latency"列（该列应为关键路径暴露延迟）。待办：用 boundary 微基准
（`bench_verify_boundary_overhead.py`）+ 关键路径事件补测（§6 问题 P3）。
prefetch bookkeeping（~2 ms/轮）与 metadata 字节是可信的。

### 4.7 软件版本与 baseline commit（E1 Setup 素材）

- torch 2.9.1+cu128 / numpy 2.4.6 / transformers 5.10.2 / triton 3.5.1 / driver 580.159.03
- KTransformers `e021c4e`(2025-08-01)、HybriMoE `508a85b`(2025-12-16)、
  MoE-SpAc `77bb9cf`(2026-03-23)、Mixtral-Offloading `ce54518`(2024-01-05)

### 4.8 E6 敏感性（cache 轴 4/6；K 轴 6/6 完成）

公共口径：MMLU-Pro 70/70，seed 20260719，512-token，`taskset -c 64-96`，GPU 0。
cache 轴与 K 轴均为 `--draft-stop-policy none`（固定草稿长）。动态对照为
E5 A5（`draft_stop_policy=tpot`，未绑核）。

**左：cache 轴（fixed K=12）**

| cache ratio | GPU slots | TPOT (ms) | MAL | token 接受率 | MB/token | 状态 |
|---|---:|---:|---:|---:|---:|---|
| 0.125 | 768 | 80.98 | 3.58 | 0.302 | 328.3 | 完成（52.7 min） |
| 0.1875 | 1152 | 51.12 | 5.08 | 0.428 | 247.2 | 完成（34.7 min） |
| 0.25 | 1536 | 39.86 | 6.40 | 0.540 | 201.4 | 完成（27.4 min） |
| 0.3125 | 1920 | **32.16** | 7.65 | 0.645 | 165.8 | 完成（22.7 min） |
| 0.375 | 2304 | — | — | — | — | **OOM**（rc=1，1.3 min） |
| 0.4375 | — | — | — | — | — | 未跑（sweep 在 0.375 中止） |

**右：K 轴（cache=0.3125，fixed K）** — `results/sensitivity_k/collected.csv`

| K | TPOT (ms) | MAL | token 接受率 | MB/token | 时长 |
|---:|---:|---:|---:|---:|---:|
| 2 | 38.96 | 1.80 | 0.905 | 133.3 | 26.9 min |
| **4** | **28.78** | 3.36 | 0.844 | 134.4 | 20.7 min |
| 6 | 30.65 | 4.66 | 0.784 | 141.4 | 21.7 min |
| 8 | 29.72 | 5.80 | 0.731 | 148.5 | 21.0 min |
| 10 | 31.69 | 6.67 | 0.673 | 160.2 | 22.2 min |
| 12 | 33.57 | 7.55 | 0.637 | 167.2 | 23.4 min |
| A5 动态 | 31.44 | 5.12 | 0.767 | 143.4 | E5（未绑核） |

K 轴六点全部 `rc=0`（`results/e6_k_axis.log:252`–`1477`）。k12 本 sweep 为 33.57 ms，
与 cache 轴同配置点 32.16 ms 差 1.4 ms（单次运行噪声）。

**解读**：
- cache 轴 TPOT 随 ratio **单调下降**，边际收益递减；0.125 是 0.3125 的 2.52×。
  MAL/接受率同步上升。C7「相对同 cache 非投机基线」仍缺 offload 对照。
- K 轴**不是干净 U 形**：最快是固定 K=4（28.78 ms），其次 K=8（29.72）、K=6（30.65）；
  K=2 最慢（38.96），K=10/12 回升到 31.7/33.6。
- **C6 未成立（本口径）**：A5 动态 31.44 ms 慢于固定 K=4/6/8。注意 A5 未绑核、
  K 轴绑核，绝对数字不完全同口径；但差距（K=4 快 8.5%）大于 k12 两次重复的 1.4 ms。
  动态停长把平均草稿停在 ~6.7（E2），靠近 K=6/8 一带，而不是最优的 K=4。

### 4.9 E6 K 轴复核（MT-Bench 16 条，K=2/4/6/12 + 同子集动态）

口径：与 §4.8 相同 fixed-K 配置，但 `--dataset mt_bench --num-samples 16`；
动态点为 `--with-dynamic`（`k12_transfer_step` / `draft_stop_policy=tpot`），
与固定点同绑核、同样本。日志：`results/e6_k_mtbench_n16_validation.log`；
汇总：`results/sensitivity_k_mtbench_n16/collected.csv`。

| K | MMLU-Pro 70（§4.8） | MT-Bench 16（复核） | 趋势一致？ |
|---:|---:|---:|---|
| 2 | 38.96 | 36.73 | K=2 最慢 |
| **4** | **28.78** | **28.13** | 固定 K 最优 |
| 6 | 30.65 | 28.66 | K=6 略慢于 K=4 |
| 12 | 33.57 | 32.82 | 大 K 明显变慢 |
| 动态 | 31.44（70 条，未绑核 E5） | **28.10**（16 条，绑核） | 见下 |

五点全部 `rc=0`（`results/e6_k_mtbench_n16_validation.log:197-969`）。

**与 MMLU-Pro 一致的结论**：
- 固定 K **不是 U 形**：K=2 最慢；K=4 为固定点最优；K=12 明显劣于 K=4/6。
- 形状在换 workload、减样本后仍成立（证据：`k2_r0/summary.csv:2`、
  `k4_r0/summary.csv:2`、`k12_r0/summary.csv:2`）。

**不一致之处（C6）**：
- MMLU-Pro 上动态（31.44 ms）慢于固定 K=4（28.78 ms，差 8.5%）。
- MT-Bench 同子集、同绑核下动态 **28.10 ms ≈ K=4 28.13 ms**（差 0.1%），
  不能重复「动态劣于所有固定点」——在该 workload 上动态与最优固定点**打平**。
- 可能原因：MT-Bench 短 prompt（~55 tok）使 transfer-aware 停长更接近 K=4–6；
  且 MMLU 动态参考来自未绑核 E5，与 K 轴绑核口径不同。论文若写 C6 需限定
  workload / 绑核口径，或补 MMLU 同绑核动态点。

---

## 5. 图

绘图脚本：论文仓库 `figs/plot_eval_figs.py`（Tol 色盲安全色板 + 形状双编码、
无双 y 轴、去上右边框、PDF+PNG 300dpi；遵循 ARS statistical visualization
standards）。输出目录：论文 `figs/`（PDF，供 LaTeX）+ 本仓库
`results/figures/`（PNG，供本报告）。

| 图 | 文件 | 数据源 |
|---|---|---|
| E2 投机进度（α_i 左 / K 分布右） | `results/figures/spec_progress.png` | e2_*.csv |
| E3 cache 行为（覆盖率 + CPU 分数） | `results/figures/cache_behavior.png` | e3_cache_behavior.csv |
| E5 消融阶梯（上 TPOT / 下 MAL） | `results/figures/ablation.png` | ablation_ladder/collected.csv |
| E4 组件忙碌时间 | `results/figures/breakdown.png` | e4_latency_breakdown.csv |
| E6 敏感性（左 cache 4 点 / 右 fixed-K 6 点） | `results/figures/sensitivity.png` | sensitivity_{cache,k}/collected.csv |

### 5.1 E2 投机进度（α_i 逐位置 | K 分布）

![spec_progress](figures/spec_progress.png)

### 5.2 E3 验证期 cache 行为（updater 覆盖率 + CPU-routed 分数）

![cache_behavior](figures/cache_behavior.png)

### 5.3 E5 累积消融阶梯（上：TPOT 与加速比 | 下：每轮接受 token 数）

![ablation](figures/ablation.png)

### 5.4 E4 每轮组件忙碌时间（重叠视角，不可加和）

![breakdown](figures/breakdown.png)

### 5.5 E6 敏感性（左：cache 轴 4 点；右：fixed-K 6 点）

![sensitivity](figures/sensitivity.png)

左面板横轴仍标 37.5%/43.8% 刻度但无数据（OOM）。右面板为固定 K=2..12；
动态 A5（31.44 ms）未画星，数字见 §4.8 表。数据：
`results/sensitivity_cache/collected.csv`、`results/sensitivity_k/collected.csv`。

---

## 6. 未完成实验进展与问题记录

### 6.1 未完成任务与后续操作手册

#### 6.1.1 E6 敏感性（K 轴完成；cache 高 ratio 放弃）

| 点 | 日志 | 目录 |
|---|---|---|
| cache 0.125–0.3125 | 各 `rc=0` | `sensitivity_cache/ratio0p*_r0/` |
| cache 0.375 / 0.4375 | OOM / 未跑 | 见 P9 |
| K=2,4,6,8,10,12 | 全部 `rc=0`（26.9/20.7/21.7/21.0/22.2/23.4 min） | `sensitivity_k/k*_r0/` + `collected.csv` |

K 轴已收集并出双面板图（`results/sensitivity_k/collected.csv`、
`results/figures/sensitivity.png`），并已同步进 `cached-eval-v2-pack/`。
cache 0.375+ 仍建议在 4090 上放弃。

首次 driver（08-16 19:27）在 cache=0.1875 因 P6 协议校验失败；08-17 00:39
以 fixed-K 口径重启 cache 轴，02:57 OOM 停扫；08-17 21:44 启动 K 轴，
08-18 00:00 六点全部 `rc=0`。

**③ 高 cache 两点（0.375 / 0.4375）**：4090 24 GB 在 slot budget=2304
时，专家 cache 初始化即 OOM（已用 23.18 GiB，剩余 192 MiB，再申请 246 MiB
失败）。OOM 发生在 `LayerExpertCache` 分配而非 KV cache，降低
`gpu_memory_utilization` **很可能不够**。建议：（a）论文曲线到 0.3125 为止并
在图注声明硬件上限；或（b）换更大显存卡补测。不要在同一 4090 上无改动重跑。

#### 6.1.2 E7 开销补测（待做，~30 min GPU + 离线收集）

**① boundary 微基准**（隔离 segment 边界本身开销，prefetch on/off 对照）：

```bash
cd /home/linke/nano-vllm-moe
python3 scripts/exp_resource_guard.py --gpu auto --cpus 64-96   # 记下选中的卡号 N
CUDA_VISIBLE_DEVICES=<N> taskset -c 64-96 python3 scripts/bench_verify_boundary_overhead.py \
    --output-dir results/verify_boundary_overhead_4090 \
    --gpu-memory-utilization 0.99 \
    --cache-ratios 0.3125 --output-lens 512 \
    --prefetch-on-max-draft-tokens-values 12 \
    --verify-off-max-draft-tokens-values 8,10,12 \
    --segment-sizes 12 --allocation-mode profile_weighted \
    --slot-buckets 4 --slot-max-bucket-ratio 2.0 \
    --slot-profile-csv pre_exps/exp_and_figs/unique/unique_count_plot_summary_n1024.csv \
    --kt-num-threads 16
```

产出 `results/verify_boundary_overhead_4090/`：选取与 prefetch-on 参考的 CPU
route 工作量相近的 verify-off K 档，二者 verify 延迟差即边界开销估计
（脚本 docstring 说明了配对方法）。

**② 离线校准时长**（论文 overhead 表 "Offline calibration/profiling" 行）：
- v3 拟合：`time python3 scripts/fit_transfer_aware_verify_cost_v3.py --help`
  确认输入 profile 路径后计时重跑——**注意先把
  `results/transfer_v3_artifact_20260719/verify_cost_v3.json` 备份**，
  重跑输出指向新目录，勿覆盖线上工件；
- predictor 训练：原始 run（`random_cache_srdp_scripts-1/res/run_20260614_133025`）
  的墙钟不可回溯（文件为整理后拷贝）；可从 `training_log.csv` 报告
  "50 epochs" + 语料规模，或重跑训练计时（成本较高，可选）；
- offline routing profile：`time python3 scripts/offline_profile.py --help`
  按同样方式计时。

**③ 关键路径在线延迟**（论文 "Online latency" 列的可信口径）：现有 profile
计时是异步/影子视角（见 §4.6 警示）。可行做法：从 E5 阶梯 A4 与 A5 的
`step_ms` 差分、boundary 微基准结果、以及 `prefetch_bookkeeping`
（~2 ms/轮，可信）组合估计；如需逐项精确值，需在 spec_engine 加关键路径
事件计时（改代码，另立任务）。

**④ 文档更新**：本报告 §4.6 表替换/补充；论文 overhead 表（evaluation.tex
199–219 行）填入可信口径的行，异步忙碌时间写入 caption 或附录。

#### 6.1.3 E1 收尾（待做，纯文档工作 ~1h）

**① provenance JSON**：按设计文档 §6 模板生成
`6a0d76217a2c2568739eda21/experiment_provenance.json`，每条实验记录
experiment_id（E1–E7）、engine commit（`git rev-parse HEAD`）、preset、
run 目录路径、seed、stochasticity 声明、planned_vs_executed、
negative_results（如 A1/A2 劣化）、known_limitations（单次运行/单模型/greedy）。

**② 论文 Setup 段数字**（evaluation.tex §6.1 占位符）：硬件软件版本见本报告
§4.7；expert cache GB 用 slot 分配器实测值（A5 run 日志中搜索 cache 初始化
行，勿用手算）；PCIe 带宽可用 `scripts/test_pcie_contention.py` 校准（可选）。

**③ E1 主结果数字**：取决于 P4 决策——采纳 (a) 则按 §6.4 重测后更新，
采纳 (b) 则保持官方数字并在图注声明。

#### 6.1.4 其他待办

- **图的视觉复查**：4 张图已生成但自动化视觉检查因 API 限流未完成；限流恢复后
  逐张检查（标注重叠/布局失衡/图例遮挡），微调后重新执行画图命令并同步
  `docs/figures/`。
- **P4 决策**：见 §6.4（用户拍板后执行）。
- **提交节奏**：E6 K 轴完成并汇总后，将 `sensitivity_*/collected.csv`、更新后的
  报告与 `docs/figures/sensitivity.*` 一并 commit 到 `exp/cached-eval-v2`。

### 6.2 问题清单（P = 已识别并处理的；D = 待决策；B = bug/缺陷待修）

- **P1** `--optimized-config` 默认值为 `k12_transfer_step`，会向消融档注入 preset
  （verify_model_mode=active 与关 predictor 冲突）→ A0–A4 及 fixed-K 档显式
  `--optimized-config none` 修复。
- **P2** verify CUDA-graph 路径下 pre-transfer 计数器不落值（eager 路径为逐层
  覆盖式赋值）→ E3 以"no misses observed"口径报告覆盖率；若论文需要逐路由
  hit rate，需启用异步 metadata 观察线程或关 verify graph 补测一次（配置不同，
  需在图注声明）。
- **P3** E7 的 estimator/bookkeeping 计时是异步/影子视角，不可填论文"Online
  latency"列 → 待 boundary 微基准 + 关键路径事件补测。
- **P4**（D）当前代码比官方 7/19 结果快 4–19%（§4.2）→ 论文主结果口径二选一：
  (a) CACHED 侧用当前代码重测统一（~2h GPU，需同步更新论文正文数字）；
  (b) 主图维持官方数字，消融/机制图图注声明"当前实现"。**建议 (a)**，
  完整重测方案见 §6.4。
- **P5** E5/E6 早期 run 未绑卡绑核（引擎默认 device 0、CPU 全机调度；官方 suite
  为 device 2 + taskset 64-96）。E5 全程 device 0 独占无干扰，结果有效但与官方
  口径存在卡位差异；已修复 runner（自动挑空闲卡 + CUDA_VISIBLE_DEVICES +
  taskset），E6 起生效。若采纳 P4(a) 重测，建议全系列统一用修复后的 runner。
- **P6** v3 verify-cost 工件协议绑定 cache_ratio=0.3125 → cache sweep 无法使用
  active 动态控制器，改用 fixed-K=12 统一口径（曲线内部自洽；动态点单独标注）。
  更彻底的做法是逐 ratio 重新校准 v3（成本高，未采纳）。
- **P7**（B）`spec_step_count` 等键在 per-sample profile 中不存在 → 聚合脚本改用
  `len(spec_step_traces)`；已修复 analyze/collect/overhead 三脚本。
- **P8**（B）监控 shell 的 `pgrep -f`/`pkill -f` 自匹配导致两个僵尸等待进程 →
  已改用文件内容轮询（`grep ALL PHASES DONE`）。
- **P9**（B）cache_ratio ≥ 0.375 在 RTX 4090 24 GB 上 OOM：slot budget=2304
  时 `LayerExpertCache.gate_up_buffer` 再申请 246 MiB 失败（进程已占 23.18 GiB，
  剩余 192 MiB）。E6 cache sweep `fail-fast` 因此停在 0.375；K 轴随后已跑完。见 §6.1.1③。
- **P10** E6 使用 `taskset -c 64-96` 时 kt_direct 打出亲和性警告（受限 33/256
  核可能让 MoE kernel 变慢）。实测 0.3125 固定 K12 TPOT=32.16 ms，与未绑核
  A3=32.52 ms 同量级，未见数量级劣化；仍作为绑核口径 caveat。

### 6.4 P4(a) 重测方案：要求与命令

**原则**：论文中所有 CACHED 侧数字统一到同一口径——当前代码（commit
`45d0eae`+）+ 自动选空闲卡（`CUDA_VISIBLE_DEVICES`）+ `taskset -c 64-96` 绑核 +
seed 20260719 + 512-token 固定输出。baseline（KTransformers / HybriMoE /
MoE-SpAc / Mixtral-Offloading）为独立系统，不受本仓库代码漂移影响，**不需要
重测**，沿用论文 `figs/{kt,MoE-SpAc,hybrimoe+mixtral}.csv`。

**重测范围**（优先级从高到低）：

| # | 内容 | 必要性 | GPU 时长 |
|---|---|---|---|
| R1 | CACHED 端到端 TPOT，3 workload（E1 主图数字来源） | 必须 | ~2.0 h |
| R2 | 机制 run（A5 三 workload 的 profile，E2/E3/E4/E7 数据源） | 建议（与 R1 是**同一批 run**，一次完成） | （含在 R1） |
| R3 | 消融阶梯 A0–A5（MMLU-Pro ×6，与主图同口径） | 建议（若采纳重测，消融图数字也应同口径） | ~2.5 h |
| R4 | E6 敏感性 | cache 0.125–0.3125 已是新口径；K 轴 2026-08-17 21:44 已启动（k=2 完成）。0.375/0.4375 受 4090 显存限制，见 P9 | K 轴剩余 ~2 h |

> 说明：现有 `ablation_ladder/` 的 8 个 run 是"当前代码、device 0、**未绑核**"
> 口径；重测将改为绑核口径。E5 档间相对结论不受影响，绝对数字可能小幅变化。

**命令**（在 `nano_moe` 环境、仓库根目录执行；runner 自动挑空闲卡并绑核，
建议串行执行保证单卡独占）：

```bash
cd /home/linke/nano-vllm-moe

# R1+R2：CACHED 主结果 + 机制 run（一个命令覆盖三 workload）
python3 scripts/run_ablation_ladder.py --only A5_cached \
    --datasets mmlu_pro,mt_bench,humaneval
# 产出：results/ablation_ladder/A5_cached_r0（mmlu）、A5_cached_{mt_bench,humaneval}_r0
# 注意：会覆盖同名目录，如需保留旧口径结果请先备份或重命名（加 _unpinned 后缀）。

# R3：消融阶梯同口径重测（可选，建议在 R1 完成后执行）
python3 scripts/run_ablation_ladder.py

# 聚合 + 画图（重测完成后）
taskset -c 0-31 python3 scripts/collect_eval_runs.py \
    --run results/ablation_ladder --output results/ablation_ladder/collected.csv
mkdir -p results/mech_a5_current_code/{mt_bench,humaneval,mmlu_pro}
ln -sfn $(pwd)/results/ablation_ladder/A5_cached_mt_bench_r0/mt_bench_*_profiles results/mech_a5_current_code/mt_bench/
ln -sfn $(pwd)/results/ablation_ladder/A5_cached_humaneval_r0/humaneval_*_profiles results/mech_a5_current_code/humaneval/
ln -sfn $(pwd)/results/ablation_ladder/A5_cached_r0/mmlu_pro_*_profiles results/mech_a5_current_code/mmlu_pro/
taskset -c 0-31 python3 scripts/analyze_mechanism_runs.py \
    --run results/mech_a5_current_code --output results/mechanism_analysis
taskset -c 0-31 python3 scripts/analyze_overhead.py \
    --run results/mech_a5_current_code --output results/mechanism_analysis/e7_overhead.csv
/home/linke/miniconda3/envs/ktransformers/bin/python \
    /home/linke/6a0d76217a2c2568739eda21/figs/plot_eval_figs.py \
    --repo /home/linke/nano-vllm-moe --only spec,cache,ablation,breakdown
```

**重测后需同步更新的论文资产**（数字交叉校验清单）：

1. `figs/early-stop.csv` 的 CACHED 行（tpot_ms_mean ×3）与 `figs/plot_tpot_bar.py`
   重新出图（tpot_bar.pdf / tps_bar.pdf）；
2. `sections/evaluation.tex` §6.2 正文 TPOT 数字（当前 38.6/35.1/33.0 ms）与
   全部加速比（vs KTransformers 1.39/1.62/2.04×、vs Mixtral-Offloading
   7.36/8.57/8.62×、vs HybriMoE 1.87/2.07/2.24×、vs MoE-SpAc
   1.57/1.32/1.67×、最强 baseline 1.32–1.67×）——加速比随新 TPOT 重算；
3. abstract / introduction 中的加速比区间（注意统一口径，见设计文档风险 R6）；
4. 本报告 §4.1/§4.2 表格与 `docs/figures/` 图；
5. `experiment_provenance.json`：记录重测的 commit hash 与 run 目录。

### 6.3 时间线摘要

| 时间 | 事件 |
|---|---|
| 08-16 14:43 | E5 阶梯启动（driver，含 4 个阶段） |
| 08-16 18:10 | E5 完成（6 档全过，rc=0） |
| 08-16 19:27 | 机制 run 完成；E6 cache 第一点因 P6 协议校验失败，driver 停 |
| 08-17 00:39 | E6 以 fixed-K 口径 + 自动选卡（device 0）重启 |
| 08-17 00:5x | E2/E3/E4/E5/E7 聚合完成，本报告初版生成 |
| 08-17 01:31 | E6 cache=0.125 完成（rc=0，52.7 min） |
| 08-17 02:06 | E6 cache=0.1875 完成（rc=0，34.7 min） |
| 08-17 02:33 | E6 cache=0.25 完成（rc=0，27.4 min） |
| 08-17 02:56 | E6 cache=0.3125 完成（rc=0，22.7 min） |
| 08-17 02:57 | E6 cache=0.375 CUDA OOM（rc=1）；sweep 中止，K 轴当时未启动 |
| 08-17 21:22 | 核对全部 run：E2–E5 完成；E6 cache 中断；收集 cache 4 点并出左面板图 |
| 08-17 21:44 | E6 K 轴启动（GPU 0，fixed-K，`--draft-stop-policy none`） |
| 08-17 22:11 | E6 K=2 完成（rc=0，26.9 min，TPOT 38.96 ms）；k=4 开始 |
| 08-17 22:15 | 将文档/结果/画图脚本复制到 `/home/linke/cached-eval-v2-pack/` |
| 08-17 22:32 | K=4 完成（28.78 ms） |
| 08-17 22:54 | K=6 完成（30.65 ms） |
| 08-17 23:15 | K=8 完成（29.72 ms） |
| 08-17 23:37 | K=10 完成（31.69 ms） |
| 08-18 00:00 | K=12 完成（33.57 ms）；K 轴六点 `all selected points completed` |
| 08-18 00:01 | 收集 `sensitivity_k/collected.csv`，重画双面板，更新本报告 |
| 08-18 16:0x | MT-Bench 16 条 K 轴复核完成（k2/4/6/12 + 动态）；见 §4.9 |
