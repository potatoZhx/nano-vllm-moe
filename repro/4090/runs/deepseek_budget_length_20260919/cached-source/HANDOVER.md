# HANDOVER — nano-vllm-moe 重构与性能优化交接文档

> 更新：2026-08-16。工作副本：`/home/linke/nano-vllm-moe-refactor`，分支 `refactor/structure`（tag `refactor-phase-complete`）。
> **原仓库 `/home/linke/nano-vllm-moe` 从未被改动**（用户正在其 `exp/cached-eval-v2` 分支上工作）。

---

## 1. 两项工作线的状态

| 工作线 | 状态 | 产出 |
|---|---|---|
| A. 全仓库结构重构 | ✅ 完成，已验证 | 10 个 commit（`1b50b79..6880c7c` + 文档 commit），TPOT 无回退 |
| B. 性能优化战役（降 TPOT） | 🔄 刚启动 | 诊断完成、候选清单就绪、迭代协议建立；第一批实验未跑 |

---

## 2. 环境与资产（必须先读）

### 2.1 路径与隔离

- **工作副本**：`/home/linke/nano-vllm-moe-refactor`（`cp -a` 自原仓库，含 `.git` 与 9.1GB `results/`）。
- **Python 环境**：conda env `nano_moe_refactor`（克隆自 `nano_moe`），其中 `pip install -e .` 指向副本。
- **原环境**：`nano_moe` env 的 editable 安装仍指向原仓库（已验证），互不干扰。
- **硬件**：4× RTX 4090（24GB），基准固定用 **GPU 2**（`CUDA_VISIBLE_DEVICES=2`，NUMA node1，亲和 CPU 64-127/192-255）；2× AMD EPYC 9554（Zen4，256 逻辑核，**无 AMX**，avx2_bf16 是正确后端）。
- **CPU 亲和结论（已核实，无需再查）**：基准的 `taskset 64-96` = node1 的 33 个**物理核**（核 64 的 SMT 兄弟是 192，不在集合内），与 GPU2 同节点 → 亲和性本来就正确。剩余杠杆是 `kt_num_threads=16 < 33` 可用核。

### 2.2 两个基准参照（`results/refactor_baseline/baseline.json`）

- **k6_vpb4**（固定 K=6，无停止策略）：TPOT mean **28.262 ms**（mmlu_pro 24 样本，seed 20260719）
- **k12_transfer_step**（K=12 + 动态 draft 长度 transfer_aware_step + v3 成本模型 + predictor）：TPOT mean **31.007 ms**
- 运行噪声：±1.5%（多次实测 29.0-30.8 区间）；**优化采纳门槛：较当前最优改善 >2%**。

### 2.3 常用命令（全部在副本根目录、`conda activate nano_moe_refactor` 下）

```bash
# 完整 k12 基准（~13 分钟，含引擎加载）—— 优化迭代用
REFACTOR_BASELINE_OUT_ROOT=results/opt/<实验名> bash scripts/refactor_baseline.sh k12

# k6 对照
REFACTOR_BASELINE_OUT_ROOT=results/opt/<实验名> bash scripts/refactor_baseline.sh k6

# 结构冒烟门（pytest 子集 + k12 + 对比 baseline.json）
python scripts/refactor_smoke_check.py check            # 完整门
python scripts/refactor_smoke_check.py check --skip-tests --reuse-smoke  # 复用上次结果重评

# grouped GEMM tiling 微基准（GPU 空闲时）
CUDA_VISIBLE_DEVICES=2 python benchmarks/micro/bench_grouped_gemm_tilings.py --iters 150

# pytest 快速子集（11 个 CPU 文件，基线 = 2 个固有失败）
python -m pytest -q tests/test_mode_config.py tests/test_config_prefetch.py tests/test_config_predictive_prefetch.py \
  tests/test_llm_engine_mode_dispatch.py tests/test_block_manager_draft.py tests/test_cache_strategy.py \
  tests/test_draft_scheduler.py tests/test_acceptance.py tests/test_eval_tpot_config.py \
  tests/test_bench_eval_workload_tpot.py tests/test_cpu_expert_weights.py
```

**已知 2 个固有测试失败（改动前就失败，不是回归）**：
- `tests/test_mode_config.py::TestInferenceModeConfig::test_mode_resolution_from_legacy_flags`（测试用了不存在的假模型路径）
- `tests/test_config_prefetch.py::TestConfigPrefetch::test_kt_direct_cpu_backend_is_opt_in`（kt_capture_bs 期望值未跟上 WIP 变更）

### 2.4 两个已踩过的坑

1. **`--skip-existing` 默认 true**：eval_tpot 第二次跑同输出目录会**静默复用缓存**，结果完全相同。`refactor_baseline.sh` 已强制 `--skip-existing false`；自建实验务必带上。
2. **引擎在温度 0.8 采样下跨运行非确定**：输出 digest 0/24 匹配但全部通过 harness 自带校验。所以验收只能用「TPOT 单侧门 + ok_count/校验标志/完整长度」，不能用输出逐位对比。

---

## 3. 工作线 A：重构成果速览

详细架构见 `docs/architecture.md`；废弃分级见 `docs/deprecation_status.md` + `docs/config_inventory_and_deprecation.md`。

### 3.1 核心包结构变化

| 文件 | 之前 | 之后 |
|---|---|---|
| `nanovllm/engine/model_runner.py` | 6052 行 | **1463 行门面** + 5 个逐字搬移的 mixin（见下） |
| `nanovllm/config.py` | 436 行单文件 | `config/` 包：flat Config（139 字段+分域横幅+DEPRECATED 标注）+ `validation.py` 分域校验 + `env.py` 34 环境变量注册表 |
| `nanovllm/engine/speculative/spec_engine.py` | 1216 行 | 1066 行 + `tpot_tracker.py`（170 行 mixin）；`speculative_step` 加 A-E 五阶段横幅 |
| `nanovllm/expert/prefetcher.py` | 3875 行 | `expert/prefetcher/` 包：`indexes.py`(776) `base.py`(2012, P1) `predictive.py`(405, 主线) `dual_queue.py`(788, P2-L) |
| `models/qwen3_moe.py` | router topk ×4 重复 | 统一 `moe_router_topk()`（数值等价） |

新增 mixin 模块：`engine/prefetch_wiring.py`(1567)、`engine/profiling.py`(634)、`engine/speculative/cost_proxy.py`(714)、`engine/execution/cudagraph/{decode,draft,verify}.py`(135/480/1176)。

### 3.2 仓库外围

- `archive/`：pre_exps(98 文件)、motivation、random_cache_srdp、phase2/3 benchmark、一次性 debug 脚本、tests 杂项（git mv 保留历史）。
- `benchmarks/`：eval_tpot（从包内迁出）+ `micro/`（16 个微基准）；`scripts/` 只留活跃主链。
- `artifacts/`：eval_tpot 默认值引用的 tracked 产物（slot profile CSV、acceptance predictor run）——所有活代码引用已更新。
- README/pyproject 重写为 `nano-vllm-moe` v0.3.0。

### 3.3 验证记录（每阶段一个门）

| 门 | k12 TPOT | 结论 |
|---|---|---|
| Phase 0 基线 | 31.007 | 记录 |
| Phase 1 | 29.085 | PASS |
| Phase 2（真实重跑） | 30.848 | PASS（-0.51%） |
| Phase 3 graph 提取 | 30.275 | PASS（-2.36%） |
| Phase 3 终验 | 29.033 | PASS（-6.37%） |
| Phase 4+5 | 29.721 | PASS（-4.15%） |
| **终验 k12（动态 draft）** | **30.094** | **PASS（-2.94%）** |
| 终验 k6 | 28.112 | PASS（-0.5%） |

pytest 每次门都维持「2 固有失败 + 86 通过」基线。

### 3.4 兼容性约束（改代码前必读）

- `LLMEngine` 用 `dataclasses.fields(Config)` 过滤 kwargs → Config 必须保持 flat 单 dataclass。
- 测试直接导入 `nanovllm.engine.model_runner.ModelRunner`、`scripts.bench_eval_workload_tpot`（re-export shim）→ 导入路径不可变。
- 测试 patch `nanovllm.config.os` / `nanovllm.config.AutoConfig` 作为锚点 → 包 `__init__` 必须保留这两个名字。
- CUDA graph 对张量地址/形状敏感；mixin 方法引用大量 `self.*` 状态 → 纯搬家安全，重组状态布局危险。
- 模块级单例（`_RouteBufferCache`、kt_direct 全局运行时）→ 统一规范导入路径，避免双导入。

### 3.5 已声明未做（跟进清单，均在 architecture.md §8）

1. prefetcher 三队列的聚合逻辑三份拷贝未合并（`indexes.py` 内有标注）。
2. `speculative_step` 的 7 条停止规则未提取为策略类。
3. `cpu_backend.py` 两个 forward ~90% 重复未合并（都是 P2 后端）。
4. `kt_backend.py` 双重 `_detect_amx_hardware` 未去重。
5. P0 配置字段（4 个）已标注待删。

---

## 4. 工作线 B：性能优化战役（接力点）

**目标**：保留动态 draft 长度、预取等全部机制，用算子/调参/算法优化降低 k12 TPOT。**每次得到更优版本：写 `docs/optimize_ops/<实验名>.md` + commit 一次**（用户明确要求）。

### 4.1 已完成的诊断（结论可信，不必重做）

**4090 上的时间构成**（来自 `_smoke` k12 profile，24 请求平均）：
- **draft 阶段 63.5%**（~9644ms/请求 ≈ 18.9ms/输出token；~150ms/spec-step，其中每 draft-forward ~15ms）
- **verify 阶段 34.4%**（~5214ms/请求；~62.5ms/verify-call，约 64 次/请求）
- acceptance ~1%，prefetch 等待 0.5%（非热点）
- ⚠️ 与归档的 3080 时代结论（verify 占 70%）**相反**——4090 的 dense verify buckets + kt_hybrid 已把 verify 压低，**draft 是当前主战场**。
- draft forward ~15ms 对比 ~0.03ms 计算理想值 → **draft 是开销主导**（图重放/预测器/元数据/Python 循环），不是算力瓶颈。

**grouped GEMM 微基准**（`benchmarks/micro/bench_grouped_gemm_tilings.py`，4090 实测）：
- 3080 固定表在 4090 上已接近最优（autotune 全面更差）；手扫候选最好 1.03-1.08x。
- 最大单项：decode M=8 的 gate_up 有 1.08x（`M16 N128 K32 w4 s4`）；verify 段 M=48-104 约 1.03-1.04x。
- 估算端到端收益仅 ~1-2% TPOT → **优先级降为中等**，但实现成本低（见候选 D）。
- 内核已跳过空槽位组（`if m_size > 0`），无需再做。

**历史分析复用**：`docs/archive/tpot_optimization_final_review_20260813.md` 有完整的 P0-P2 机会清单（§7）与 draft per-op 拆解（§8.5：attention ~6.9ms、GPU cached MoE ~5.4ms、reroute+metadata+features ~1.9ms per draft call，3080 口径）。

### 4.2 候选实验队列（按 预期收益/成本 排序）

| # | 候选 | 类型 | 改动 | 预期 | 风险 |
|---|---|---|---|---|---|
| B1 | `cache_ratio 0.3125 → 0.375`（槽位 41→48） | 调参 | 仅 CLI（`--cache-ratios 0.375`） | 更多常驻专家 → draft 命中↑ + verify CPU 尾↓；历史文档称"增加 active experts"为 P0 高潜力 | KV 显存（gpu_mem_util 0.99，需跑 `validate_kv_cache_capacity`，runner 会自动校验） |
| B2 | `kt_num_threads 16 → 24 / 32` | 调参 | 仅 CLI（`--kt-num-threads`） | CPU 专家尾↓（verify 34% + draft CPU 路由） | 线程过多竞争 |
| B3 | `verify_prefetch_max_per_boundary 4 → 6` | 调参 | 仅 CLI | verify 段预取更满 → CPU miss↓ | PCIe 争用（有 vpb 上限保护逻辑） |
| B4 | grouped GEMM 4090 配置表 | 算子 | `fixed_qwen3_moe_config` 按 SM 数/GPU 名分派 4090 表（用微基准赢家） | ~1-2% | 低（可 env 回退） |
| B5 | `kt_direct_backend` 试 `llamafile_bf16`/`llamafile_f16` | 算子 | 仅 CLI（可能需 `--kt-llamafile-extension-path`） | Zen4 上 llamafile kernel 或更快 | 需要扩展；行为等价性未知 |
| B6 | `draft_prefetch_max_per_boundary 4 → 6` | 调参 | 仅 CLI | draft 段预取↑ | 同 B3 |
| B7 | attention/RoPE/norm 小核融合、metadata 合批（历史 §8.5 组合） | 算子 | 代码 | 中 | 中，需逐项验证 |

### 4.3 迭代协议（照做即可）

1. 每个候选一次 k12 运行：`REFACTOR_BASELINE_OUT_ROOT=results/opt/<实验名> bash scripts/refactor_baseline.sh k12`（GPU 2 空闲时）。
2. 读取 `results/opt/<实验名>/k12_transfer_step_mmlu24/summary.csv` 的 `tpot_ms_mean`、`ok_count`。
3. 判定：`ok_count=24` 且无 validation error 且 TPOT **较 min(31.007, 当前最优) 改善 >2%** → 采纳。
4. 采纳动作：
   - 若是 CLI 参数：把参数写入 `scripts/refactor_baseline.sh` 与 `scripts/run_eval_workload_tpot_suite.py` 对应 preset（保持基准口径一致），或新建 preset。
   - 若是代码：合入并确认 `NANOVLLM_GROUPED_GEMM_FIXED_QWEN3` 类逃生阀。
   - 写 `docs/optimize_ops/<实验名>_<日期>.md`：动机、改动、数字（前后 TPOT、样本数、seed）、复现命令、风险与回退。
   - `git add -A && git commit`（消息模板：`perf(<area>): <one-line> (tpot <old> -> <new> ms)`）。
   - 更新本文件 §4.4 的战绩表。
5. 相邻候选可组合复测（组合后仍需 >2% 才作为新基线）。
6. 结构性改动（非纯参数）额外跑 `python scripts/refactor_smoke_check.py check` 完整门。

### 4.4 战绩表（每采纳一次填一行）

| 日期 | 实验 | TPOT (ms) | 相对基线 | commit |
|---|---|---|---|---|
| 2026-08-16 | （基线记录） | 31.007 | — | cdd1d2c |
| — | — | — | — | — |

### 4.5 重要注意事项

- profile-on 会把 TPOT 从 ~30ms 放大到 ~88ms（历史文档 §8.5 明确警告）→ **验收一律用 instrumentation-off 的正常路径**。
- op-event 计时自带 sync，只能看占比不能看绝对值。
- 改动数值路径（kernel/量化）必须额外跑 `tests/test_cpu_moe_correctness.py` 与输出 sanity（digest 分布、max_repeated_token_run）。
- 单次 24 样本噪声 ±1.5%；边界结论（±2% 附近）需第二次运行确认。

---

## 5. 交接后第一周建议

1. 跑 B1（cache_ratio 0.375）与 B2（kt threads 32）——纯 CLI，各 13 分钟，是当前性价比最高的两个。
2. 若 B1 采纳：继续试 0.4375，找到 KV 容量边界（runner 的 KV 校验会拦截超限）。
3. 实现 B4（grouped GEMM 4090 表）：把微基准赢家写进 `fixed_qwen3_moe_config`，按 `torch.cuda.get_device_properties().multi_processor_count` 分派，保留 3080 表与 env 逃生阀。
4. B1+B2+B4 组合复测，若 >2% 则作为新基线 commit。
5. 之后按 §4.2 队列继续；结构性优化（B7）参考历史文档 §8.5 的可回退小提交原则。
