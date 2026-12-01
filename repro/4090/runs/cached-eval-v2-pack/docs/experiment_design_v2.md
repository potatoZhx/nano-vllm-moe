# CACHED 实验设计方案（v2，全新设计）

> 本方案**不沿用** `evaluation_plan.md` 的旧 11 实验设计，而是以已发表顶会论文的
> 评估范式（moe_papers/ 中的 MoE-APEX、MoE-Lightning、SiDA-MoE、D2MoE 等）与
> [academic-research-skills](https://github.com/Imbad0202/academic-research-skills)
> （ARS）的方法论为输入，对照 nano-vllm-moe 源码能力从零设计。
> 所有实验均已核实可由现有 CLI / 预设执行；统计纪律：**所有实验单次运行**（详见 §5）。

---

## 1. 设计原则与证据链框架

### 1.1 三源设计输入

**（a）顶会评估范式**（moe_papers 提炼）：

| 参考论文 | 证据主线 | 对本方案的采纳 |
|---|---|---|
| MoE-APEX（ASPLOS'26） | methodology → E2E → component analysis → overhead | "组件分析解释收益 + overhead 收尾"的证据链闭合；消融采用其 component analysis 框架 |
| MoE-Lightning（ASPLOS'25） | real workload E2E 先行 → policy ablation → hardware/policy 扫描 | E2E 先行；真实 workload 而非合成；敏感性扫描的组织方式 |
| D2MoE（MobiCom'25） | E2E → overhead → ablation | predictor/估计器开销必须单独报告 |
| Cloud-Grade Local MoE（OSDI'26） | 实验严格跟随声明的 SLO | TPOT 是全文唯一声明的优化目标，所有实验只围绕它 |
| SiDA-MoE（MLSys'24） | memory → latency/throughput → predictor | memory/显存维度与延迟并重；cache 预算扫描作为主敏感性轴 |
| Klotski（ASPLOS'25） | throughput → resource behavior → ablation | 资源行为（cache/传输）分析解释端到端收益 |

注：MoE-SpAc（arXiv 2603.09983，未正式发表）在本文中**仅作为对比 baseline 系统**，
其评估结构不作为本设计的范式参考。

**（b）ARS 方法论**（显式应用，见 §2 与 §6）：
- Claim–Experiment 对齐审计：每条论文 claim 绑定 experiment_id，审计结论只能是
  ALIGNED / OVERSTATED / NOT_SUPPORTED_BY_PROVENANCE / PROVENANCE_INSUFFICIENT；
- 实验溯源 schema（experiment_provenance）：每条实验记录必须含 repro_lock 块
  （模型、prompt、材料、随机性声明）、planned_vs_executed（跳过须给理由）、
  negative_results 与 known_limitations（可为空但**必须存在**，缺失即 FAIL）；
- 诚实报告纪律（benchmark report pattern）：样本量与运行次数强制披露、caveats
  非空、无方差数据时显式承认而非沉默。

**（c）工程落地性**（nano-vllm-moe 源码核实结论）：
- 官方主结果 run `results/transfer_v3_active_screen_u000_20260719/` 已保存三个
  workload 全部 per-sample profile JSON（MT-Bench 80 / HumanEval 164 / MMLU-Pro 70），
  其中含每轮 `spec_step_traces`（drafted_tokens / accepted_draft_tokens /
  reject_position / predicted_alpha）与 cache/传输计数器 → **两张机制分析图零
  GPU 成本**；
- 消融与敏感性开关全部存在于 `scripts/bench_eval_workload_tpot.py`：
  `--inference-mode {standard,heter,spec}`、`--draft-reroute-policy {entropy_cache_bias,
  round_robin, drop_miss, bounded_cache_bias, similarity_replace}`、
  `--cache-strategy {lru,lfu,adaptive,lfu_rankguard,...}`、
  `--prefetch-runtime-kind {legacy,predictive,dual_queue}`、
  `--draft-stop-policy {none,alpha_threshold,tpot}`、`--spec-enable-prefetch`、
  `--verify-prefetch-max-per-boundary`、`--cache-ratios`、
  `--max-draft-tokens-values`、`--allocation-modes {uniform,profile_weighted}`、
  `--optimized-config {k12_transfer_step,k6_decode,...}`。

### 1.2 评估叙事：5 个 RQ

| RQ | 问题 | 回答它的实验 |
|---|---|---|
| RQ1 | 单卡受限解码下，CACHED 的 TPOT 相比无损 offloading 系统快多少？ | E1 |
| RQ2 | 收益从哪里来？（投机进度、验证期 cache 行为、每轮延迟结构） | E2 / E3 / E4 |
| RQ3 | 四个机制 ρ（cache-conditioned drafting）、U（dual-horizon updater）、κ（transfer-aware adaptive K）、σ（segmented overlap）各贡献多少？ | E5（阶梯消融） |
| RQ4 | 对 cache 预算与 draft 长度多敏感？自适应是否优于任何固定点？ | E6 |
| RQ5 | 在线开销与离线校准成本是否可接受？ | E7 |

---

## 2. Claim–Experiment 对齐矩阵（ARS §260 规范）

论文当前的核心 claims 与证据绑定（审计用；执行后按结果复核 verdict）：

| Claim ID | 论文表述（出处） | 绑定实验 | 产出图表 | 预期 verdict |
|---|---|---|---|---|
| C1 | CACHED 在三个 workload 上 TPOT 最低（abstract / §6.2） | E1 | tpot_bar.pdf | ALIGNED（数据已有） |
| C2 | 相对最强 baseline 加速 1.32–1.67×（§6.2） | E1 | 同上 | ALIGNED（注意与 abstract 1.32–1.67、intro 1.39–1.67 的口径统一，见 §8 风险 R6） |
| C3 | 投机草稿真正摊薄目标调用而非添加被拒工作量（§6.3 开头） | E2 | spec_progress.pdf | 待测 |
| C4 | dual-horizon updater 在验证前完成专家驻留，miss 不落入 host 路径（§6.3） | E3 | cache_behavior.pdf | 待测 |
| C5 | 逐机制累积贡献（§6.4：cache-only drafting 产生 updater 消费的证据，updater 改变 controller 看到的端点成本，segmented 执行决定传输窗口能否实现） | E5 | ablation.pdf | 待测 |
| C6 | transfer-aware κ 自动逼近最优 K（design §3.5） | E6 右面板 | sensitivity 图 2 | 待测 |
| C7 | TPOT 对 cache 压力自适应；低 cache 时投机收益更大（design §3.2 推论） | E6 左面板 | sensitivity 图 1 | 待测 |
| C8 | 在线开销不在关键路径、离线校准一次性（§6.5） | E7 | overhead 表 | 待测 |
| C9 | 输出分布与目标模型完全一致（background §2.3 / design 契约） | 无（intended_evidence_kind = 理论论证） | 无 | 由 speculative acceptance 的分布一致性定理保证（design §3.3 exact acceptance 契约），不设实验验证；验证阶段使用目标模型原始路由与权重，近似仅存在于草稿侧 |
| C10 | PCIe 传输被 overlap 吸收（σ 机制） | E4 | 延迟分解图 | 待测 |

每条实验执行后回填 §6 的 provenance 记录，并按 ARS 判定：
- 实测支撑原表述 → ALIGNED；
- 只支撑较弱表述（如收益小于 claim）→ OVERSTATED，需改写论文措辞；
- 不支撑 → NOT_SUPPORTED，需修改 claim 或解释。

---

## 3. 实验规格（E1–E8）

通用约定（适用于全部实验）：
- 机器：本机（AMD EPYC 9554 64 核 / 256 硬件线程，~1 TB host DRAM，RTX 4090 24 GB
  为 CUDA device 2，CPU 亲和列表 64-96，PCIe 4.0）；
- 模型：Qwen3-30B-A3B（`/data1/models/Qwen3-30B-A3B`），非专家参数 + KV 驻留 GPU，
  专家 pinned host DRAM；
- 环境：`/home/linke/miniconda3/envs/nano_moe/bin/python`，工作目录
  `/home/linke/nano-vllm-moe`，`CUDA_VISIBLE_DEVICES=2`，seed 20260719；
- 主 harness：`scripts/bench_eval_workload_tpot.py`；套件封装：
  `scripts/run_eval_workload_tpot_suite.py`（mmlu_pro 70 / mt_bench 80 / humaneval 164，
  自动合并 tpot_summary.csv / tpot_rows.csv / suite_status.json）；
- 输出约定：512-token 固定输出（`--output-lens 512 --ignore-eos true`，与官方
  run 一致），greedy（temperature=0）；
- 全部实验**单次运行**，不重复（§5 说明该纪律的后果与补偿手段）。

---

### E1 端到端 TPOT 主实验（RQ1；数据已存在，协议化）

**目的**：确立 C1/C2。CACHED 与 4 个无损 baseline 在同一机器、同一模型、同输出
约定下的 TPOT 对比。

**设计**：
- 系统：CACHED（`k12_transfer_step` 预设：profile_weighted 分层容量、cache ratio
  0.3125、K_max=12、tpot 停止策略 + transfer_aware_step、vpb=4、12 层 segment、
  avx2_bf16 CPU 后端 16 线程）；baseline：KTransformers、HybriMoE、MoE-SpAc、
  Mixtral-Offloading（均为已有实测 CSV）；
- Workload：MT-Bench 80 / HumanEval 164 / MMLU-Pro 70；
- 指标：mean TPOT（排除首 token）、P50/P90/P99（已在 rows.csv）。

**数据来源**：CACHED 官方 run
`nano-vllm-moe/results/transfer_v3_active_screen_u000_20260719/`（TPOT 38.61 /
35.14 / 33.01 ms 与论文一致）；baseline 数据 `figs/{kt,MoE-SpAc,hybrimoe+mixtral}.csv`。

**执行动作**（无 GPU）：补齐每系统的 provenance 记录（§6），核对 baseline commit
hash 与配置口径，输出 Setup 段硬件/软件细节（§4 表 S-1）。

---

### E2 投机进度分析（RQ2；纯分析，零 GPU）

**目的**：确立 C3——草稿在摊薄目标调用。产出 `figs/spec_progress.pdf`。

**指标定义**（精确公式，避免歧义）：
- 逐位置条件接受率：α_i = #rounds(accepted ≥ i) / #rounds(drafted ≥ i)，i = 1..8；
- 选定 K 分布：P(K = k) = #rounds(drafted_tokens = k) / total rounds，k = 1..12；
- 平均接受长度 MAL = Σ accepted_tokens / #rounds；
- Predictor 校准：predicted_alpha（trace 内已存）与实测 α 的逐位置对照
  （可靠性图 + 误差分位数），支撑 κ 的"校准不确定性界"设计。

**数据来源**：官方 run 三个 dataset 目录下的 `*_profiles/sample*.json` 内
`spec_step_traces`（每 sample 约 72 轮，字段：drafted_tokens、accepted_draft_tokens、
reject_position、predicted_alpha）。若 official run 的 predicted_alpha 缺失，则补
一次带 `NANOVLLM_ACCEPTANCE_TRACE_PROBS=1` 的诊断 run（同配置，~35 分钟，可选）。

**产出**：双面板图（左：α_i 折线，3 条 workload 线；右：K 分布分组柱，1–12），
规格与 evaluation.tex 图注一致；MAL 数字入正文。

---

### E3 验证期 cache 行为（RQ2；纯分析，零 GPU）

**目的**：确立 C4——updater 提前驻留专家、miss 不走 host 路径。产出
`figs/cache_behavior.pdf`。

**指标定义**：
- 验证期 cache 命中率 = 1 − `model_pre_transfer_cache_miss_sum` /
  `model_pre_transfer_active_count_sum`（verify 前各层 active 路由中已驻留比例）；
- CPU-routed 专家分数 = `model_verify_cpu_routes_sum` / 总路由数；
- PCIe 传输量 = `model_prefetch_published_bytes`（含 by_source 分解：draft-live /
  verify-history / prefill-history）/ committed tokens（MB/token）。

**数据来源**：同 E2 的 per-sample profile JSON（计数器已核实存在；by_source 字段
`model_prefetch_completed_bytes_by_source`）。

**产出**：分组柱图（每 workload 两柱：命中率实心、CPU 分数斜纹）+ caption 报告
三 workload 的 MB/token（填 evaluation.tex 149 行占位符）。

---

### E4 每轮延迟分解（RQ2；纯分析聚合，支撑 C10）

**目的**：展示一轮 = draft / verify-GPU / CPU expert / PCIe stall / metadata /
boundary 的延迟结构，证明传输与 CPU 执行被 σ overlap 吸收。

**数据来源**：profile 计时器（`spec_draft_ms`、`spec_verify_ms`、
`model_cpu_compute_ms`、`model_prefetch_wait_ms`、`model_metadata_offload_ms`、
`model_verify_segment_graph_replay_enqueue_ms`、`model_publish_ms`）；必要时用
`scripts/run_latency_breakdown.py` / `run_tpot_performance_breakdown.py` 复核。

**产出**：堆叠柱图（3 workload），建议放附录或作为 §6.3 的文字支撑（正文引用
数字，图入附录，避免主文超长）。

---

### E5 累积消融阶梯（RQ3；需新跑，~2.4 h，**关键实验**）

**目的**：确立 C5。六档累积，每档加一个机制，MMLU-Pro 单 workload、单次运行。

| 档位 | 新增机制 | CLI 配置（相对上一档的增量） |
|---|---|---|
| A0 Offload | 精确 CPU–GPU offloading（无投机） | `--inference-mode heter --enable-heterogeneous`（cache + CPU fallback，cache ratio / 分层容量与其余档对齐） |
| A1 +Draft | cache-only 起草（无驻留偏置、无更新、固定 K） | `--inference-mode spec --draft-reroute-policy round_robin --draft-stop-policy none --max-draft-tokens 12 --spec-enable-prefetch false`（cache 冻结：miss 走 CPU，不换入） |
| A2 +Reroute | ρ：entropy-gated 驻留偏置 | `--draft-reroute-policy entropy_cache_bias` |
| A3 +Updater | U：dual-horizon 更新 + 分层容量 | `--spec-enable-prefetch true --prefetch-runtime-kind predictive --verify-prefetch-max-per-boundary 4 --allocation-modes profile_weighted` |
| A4 +AdaptK | κ：transfer-aware 自适应 K + predictor | `--draft-stop-policy tpot --draft-tpot-stop-rule transfer_aware_step`（+ acceptance predictor 开关，对齐 k12_transfer_step） |
| A5 CACHED | σ + 全部工程优化 | `--optimized-config k12_transfer_step`（= 官方评分配置） |

**执行协议**：
- 每档 `scripts/bench_eval_workload_tpot.py --request-mode <mmlu_pro> --num-samples 70
  --output-lens 512 --ignore-eos true`，输出目录
  `results/ablation_ladder/A{0..5}_<name>_r0`；
- **执行前校验**（pre-flight）：用 A5 的 run manifest（保存完整生效 config）逐档
  diff，确认每档只改目标开关、其余与 A5 对齐（尤其 cache 布局、GEMM 配置、
  CPU 线程）；A0 的 heter 模式等价性需对照 `examples/heterogeneous_speed_compare.py`
  的既有用法确认 CLI 组合有效；
- 每档记录：TPOT（左轴柱）+ MAL（右轴菱形），与 evaluation.tex ablation 图注
  规格一致；同时记录 E2/E3 同源机制指标（α、命中率），用于解释档间差异。

**产出**：`figs/ablation.pdf`（6 档竖柱 + 菱形折线，值标注于柱顶）。

**预期结论模式与 caveat**：若某档 TPOT 不单调下降（例如 A1 因无效草稿劣化），
如实报告并解释——累积阶梯的价值恰在于暴露机制耦合（论文 §6.4 开头已预告
"cumulative design matters"）。

---

### E6 敏感性分析（RQ4；需补跑 ~5 h）→ 新增 Sensitivity 小节

**目的**：确立 C6/C7。writing_review 要求的 Sensitivity 小节目前在 evaluation.tex
中缺失，本实验补齐。

**左面板：cache 预算扫描**
- CACHED 在 cache_ratio ∈ {0.1875, 0.25, 0.375, 0.4375} 补跑（0.125 与 0.3125
  已有：`k12_transfer_step_ratio0125_single` 与官方 run），单 workload
  （MMLU-Pro），`--cache-ratios <r>`，其余同 k12_transfer_step；
- 每点同时记录 TPOT、verify 命中率、CPU 分数（复用 E3 公式）→ 一张双 y 折线
  （TPOT 左轴、命中率右轴），展示"cache 越紧、投机补偿越强"的交叉行为；
- baseline 对照点：KTransformers 不受 cache ratio 影响（无专家 cache 概念）、
  MoE-SpAc 在 2 个点（0.1875 / 0.3125）对照即可（其配置若不支持则只报 CACHED
  曲线并在 caveat 说明）。

**右面板：draft 长度扫描**
- fixed K ∈ {2, 4, 6, 8, 10, 12}（`--draft-stop-policy none --max-draft-tokens K`，
  或 `--optimized-config k6_decode` 风格）vs 动态（k12_transfer_step，图中特标）；
- 双 y 折线：左轴 TPOT、右轴 MAL/接受率；动态点应落在所有固定点的 Pareto 前沿
  之下（确立 C6）。

**产出**：`figs/sensitivity.pdf` 双面板 + 新小节文本（~1 段 + 图）。

---

### E7 开销测量（RQ5；计数器聚合 + 微基准，~0.5 h）

**目的**：确立 C8，填 evaluation.tex overhead 表全部 5 行（当前全为占位符）。

| 表行 | 测量方法 | 数据来源 |
|---|---|---|
| Acceptance & cost estimation | per-draft-step 估计器耗时 mean / P95 | profile 的 predictor/停止策略计时器（`draft_initial_policy_ms` 等）从官方 run 聚合；若分布字段缺失，补一次带计时的短 run |
| Updater bookkeeping | metadata offload + publish 计时 | `model_metadata_offload_ms`、`model_publish_ms`（已存） |
| Segmented graph boundaries | 边界 enqueue + kt_hybrid 元数据等待 | `model_verify_segment_graph_replay_enqueue_ms` 等（已存）+ `scripts/bench_verify_boundary_overhead.py`（prefetch on/off 对照，隔离边界本身开销） |
| Online route/cache metadata | 峰值元数据内存 + 字节数 | `model_metadata_offload_bytes`（已存）+ staging/predictor 显存（`torch.cuda.max_memory_allocated` 差分或 config 推导） |
| Offline calibration/profiling | v3 verify-cost 拟合时长、predictor 训练时长、offline routing profile 时长 | `fit_transfer_aware_verify_cost_v3.py` 运行记录 / `random_cache_srdp_scripts-1/res/run_20260614_133025` 训练日志 / `offline_profile.py` 运行时长 |

**产出**：overhead 表（evaluation.tex 199–219 行）+ 若干数字入正文（如
"estimator P95 < 0.x ms，占一轮的 y%"）。

---

## 4. Setup 段补全清单（evaluation.tex 占位符）

| 项 | 值 | 来源 |
|---|---|---|
| CPU | AMD EPYC 9554 64-Core（实验用核：64-96 亲和列表） | /proc/cpuinfo + suite 脚本 |
| Host 内存 | ~1 TB（pinned 池占用量待报告） | free + loader 配置 |
| GPU / PCIe | RTX 4090 24 GB，PCIe 4.0 ×16（device 2） | 机型规格 + 实测带宽可选用 `test_pcie_contention.py` 校准 |
| 软件版本 | torch / CUDA / driver / KTransformers CPUInfer 版本 | nano_moe 环境 `pip list` 采集 |
| 精度 / CPU 后端 / 线程 | BF16 权重、avx2_bf16、16 线程 | k12_transfer_step 预设 |
| Expert cache（0.3125） | = 0.3125 × 48 层 × 128 experts × 单 expert 字节（BF16 ≈ 2×47 MB 权重文件口径）——**以 slot 分配器实测值报告**，避免手算误差 | cache 初始化日志 |
| Baseline commit hash | 4 个 baseline 的版本 | 各仓库 git log |

---

## 5. 统计与诚实报告协议（单次运行纪律）

所有实验单次运行（用户决策）。按 ARS 诚实报告纪律处理：

1. **不虚构方差**：论文不报告 run-to-run std；改用 workload 内 per-request 分布
   （P50/P90/P99 已在 rows.csv）刻画稳定性，并声明"单次运行"于 Setup；
2. **以敏感性代替重复测量**：E6 的多点趋势 + 三 workload 的一致次序作为结论
   稳健性的主要证据（趋势翻转比单点噪声更不易被偶然因素制造）；
3. **强制 caveats**（写入论文或本方案 §8）：
   - 单次运行，未报告跨运行方差（参照 3080 机器历史：同配置三进程 TPOT
     pop-std ≈ 1.4–1.6 ms，即 ~2%，可作量级参照但不入正文数字）；
   - 单模型（Qwen3-30B-A3B）局限（论文 limitations 已有）；
   - greedy-only（最严格验证条件，evaluation_plan 遗产理由仍成立）；
4. **数字交叉校验**：所有入论文数字可从 provenance（§6）的 result 目录一键复算；
5. **negative_results 与 known_limitations 字段**：每条实验记录必须包含（可为空
   数组，但不得缺失）——例：若 A1 档劣于 A0，必须记录为 negative result 并在
   论文中解释，不得静默丢弃。

---

## 6. 实验溯源（Provenance）记录规范

每条实验（E1–E8 各一条）执行时生成一条记录（建议集中存放
`experiment_provenance.json`，随论文 repo 提交）：

```json
{
  "experiment_id": "E5-ablation-ladder",
  "repro_lock": {
    "schema_version": "1.0",
    "stochasticity_declaration": "greedy decode, seed 20260719, fixed 512-token outputs (ignore_eos)",
    "ars_version": "v3.3.5 方法论（人工遵循，非工具链执行）",
    "model": "Qwen3-30B-A3B @ /data1/models/Qwen3-30B-A3B",
    "prompts": "MMLU-Pro 70 样本（/data1/datasets/mmlu_pro/）",
    "materials": {
      "engine_commit": "<nano-vllm-moe git hash>",
      "preset": "k12_transfer_step",
      "config_dump": "<run manifest 路径>",
      "hardware": "EPYC 9554 + RTX 4090 (device 2), CUDA_VISIBLE_DEVICES=2, CPU 64-96"
    }
  },
  "planned_vs_executed": [
    {"experiment_id": "A0", "executed": true, "result_dir": "results/ablation_ladder/A0_heter_r0"},
    {"experiment_id": "A1", "executed": false, "skip_reason": "<若有跳过必须给理由>"}
  ],
  "negative_results": [],
  "known_limitations": ["单次运行，无跨运行方差"]
}
```

对应 ARS claim_intent：论文 §2 矩阵中每条 claim 的绑定实验 id 必须能解析到
本节记录（防悬空引用）；执行完成后回填 alignment verdict。

---

## 7. 执行计划与 GPU 预算（总计 ≈ 8 h，单卡串行；E1 按约定最后执行）

```
阶段 0（0 GPU，~半天人力/脚本）
├── E2/E3/E4 聚合与绘图（官方 run 数据已齐）
└── E5 pre-flight：逐档 config diff 校验

阶段 1（~0.5 h GPU）
└── E7 微基准（boundary on/off + 估计器计时补充）

阶段 2（~2.4 h GPU）
└── E5 消融阶梯 A0→A5（MMLU-Pro ×6）

阶段 3（~5 h GPU）
├── E6 左：cache ratio 补 4 点（+baseline 2 点，视支持情况）
└── E6 右：fixed K 6 点 + 动态（动态点可复用官方 run，若配置完全一致）

阶段 4（0 GPU）
├── E1 provenance 补全 + Setup 段数字采集（§4 表；最后执行）
├── 全部图表定稿（figs/*.pdf，与 evaluation.tex 占位符一一对应）
├── 数字回填 + claim 对齐复核（§2 矩阵 verdict 回填）
└── provenance JSON 定稿提交
```

优先级：E5 > E6 > E7 > E2/E3/E4 绘图 > E1（最后）。若 GPU 时间受限，
砍 E6 的 baseline 对照点。

每次实验启动前的资源守卫：确认目标 GPU（device 2）显存占用近零、无其他
compute 进程；CPU 亲和列表（64-96）无其他负载，避免跨实验干扰。

---

## 8. Reviewer 风险清单与预防

| # | 风险 | 预防 |
|---|---|---|
| R1 | 单次运行被质疑统计显著性 | §5 协议：per-request 分布 + 敏感性趋势 + 显式 caveat；引 3080 历史方差量级（~2%）作非正式参照 |
| R2 | 消融档位耦合（A1 劣化不单调） | 如实报告并解释——论文已预告 cumulative design 的解释框架；档间差异用 E5 同源记录的机制指标（α、命中率）归因 |
| R3 | baseline 配置不公平 | 全部同机同模型同输出约定；§4 记录各 baseline commit hash 与配置口径；cache 预算对齐说明（各系统"等效容量"换算表，报告各系统最大可行容量 / OOM 边界） |
| R4 | cache ratio 表述不实（4090 上不可能 0.75） | 只报实测可行的 0.125–0.4375 区间，并报告 GB 绝对值（§4 表） |
| R5 | 无损性质疑 | 理论论证为主：验证阶段使用目标模型原始路由与权重，speculative acceptance 的分布一致性定理保证无损（design 契约）；近似仅存在于草稿侧且被验证校正。若 reviewer 要求，可在 rebuttal 阶段补验 |
| R6 | 加速比口径不一致（abstract 1.32–1.67 vs intro 1.39–1.67 vs MMLU-Pro 2.04） | E1 复核时统一："相对逐 workload 最强 baseline"与"相对最强单一 baseline (KTransformers)"两种口径二选一并在首次出现处定义 |
| R7 | overhead 表数字无 provenance | E7 每行绑定来源（§3-E7 表），可复算 |
| R8 | 敏感性结论过拟合单 workload | E6 用 MMLU-Pro（差异最大的 workload，最能暴露机制行为）；若时间允许加 MT-Bench 复核关键拐点 |

---

## 9. 与 evaluation.tex 占位符的映射总表

| 占位符 / 缺失项 | 位置 | 由哪个实验填充 |
|---|---|---|
| `figs/spec_progress.pdf` 不存在 | §6.3 图 2 | E2 |
| `figs/cache_behavior.pdf` 不存在 | §6.3 图 3 | E3 |
| `figs/ablation.pdf` 不存在 | §6.4 图 4 | E5 |
| 传输量 MB/token 三个 `\placeholder{X}` | §6.3 图 3 caption | E3 |
| overhead 表 5 行 `\resultcell` | §6.5 表 1 | E7 |
| 硬件/软件细节（注释占位） | §6.1 | E1（§4 表） |
| expert cache GB `\placeholder{X}` | §6.1 | E1（§4 表） |
| Sensitivity 小节缺失 | writing_review 要求 | E6（新增小节） |
