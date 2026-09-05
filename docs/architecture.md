# nano-vllm-moe Architecture

Updated 2026-09-05 for the unified mainline. This document describes the
current code layout; `docs/config_inventory_and_deprecation.md` and
`docs/deprecation_status.md` cover configuration grading.

## 1. Bird's-eye view

```
                        ┌──────────────────────────────────────────────┐
                        │  LLM(LLMEngine)            engine/llm_engine │
                        │  add_request → Scheduler → step() dispatch   │
┌──────────────┐  texts │   ├─ prefill ──────┐                          │
│ LLM.generate │ ─────> │   ├─ decode (std)  ├─> ModelRunner.call(...) │
└──────────────┘        │   └─ decode (spec) ──> SpeculativeEngine     │
                        └──────────────────────────────────────────────┘
                                     │ rank 0 ──shm RPC──> worker ranks (TP)
                                     ▼
        ┌──────────────────────── ModelRunner (facade, engine/model_runner.py) ─────────────────────┐
        │  __init__/TP-RPC/prepare_*  + run / run_draft / run_verify hot paths                     │
        │  composed of mixins (verbatim-extracted, see §4)                                         │
        └──────────────────────────────────────────────────────────────────────────────────────────┘
                                     ▼
   models/qwen3_moe.py  ── MoE block variants ──>  layers/fuse_moe/*
   (router → MoEExecutionPlan → GPU slot grouped-GEMM ‖ CPU kt_direct → deterministic combine)
                                     ▲
   expert/ : LayerExpertCache (GPU slots) · placement plans · prefetch runtimes · runtime-meta recorder
```

Three execution modes (`Config.inference_mode`): `standard` (dense GPU, upstream behavior), `heter` (CPU-expert offloading, no speculation), `spec` (offloading + self-speculative decoding — the benchmarked mainline).

## 2. Request flow

1. `LLMEngine.add_request` tokenizes and registers a `Sequence` (`engine/sequence.py`) with the `Scheduler` (`engine/scheduler.py`), which implements prefill-priority continuous batching over `BlockManager` (`engine/block_manager.py`) — hash-chained 256-token blocks give prefix caching plus draft-KV reservation/rollback for speculation.
2. `LLMEngine.step` picks one of three branches:
   - **prefill** → `ModelRunner.run(seqs, is_prefill=True)`;
   - **standard decode** → `ModelRunner.run(seqs, is_prefill=False)` (bucketed decode CUDA graph or eager);
   - **spec decode** → `SpeculativeEngine.speculative_step` (`engine/speculative/spec_engine.py`), internally organized in five phases (see the banners in the method):
     - *Phase A — draft loop*: `run_draft` per step; the selected Qwen and DeepSeek defaults use fixed K=6/K=4, while the explicit Qwen `k12_transfer_step` alternative records per-step acceptance and verify-cost predictions to decide when to stop;
     - *Phase B — rollback*: free draft KV, rewind tokens;
     - *Phase C — verify inputs*: re-append draft tokens so verify runs as a prefix-cached prefill; optional prefetch wait;
     - *Phase D — verify forward*: one `run_verify` call (per-layer prefix CUDA graphs, kt_hybrid variant when CPU experts participate);
     - *Phase E — acceptance*: `standard_sampling` acceptance per seq, KV commit, token rebuild.
3. `Scheduler.postprocess` appends sampled tokens and finishes sequences at EOS / `max_tokens`.

TP ranks > 0 are separate processes driven by shared-memory RPC (`write_shm`/`read_shm`/`call` in the ModelRunner facade); only method names + pickled `Sequence`s cross the boundary.

## 3. Heterogeneous MoE execution path

For every MoE layer (`Qwen3MoeHeterogeneousSparseMoeBlock` or
`DeepseekV2HeterogeneousSparseMoeBlock` in `models/`):

1. **Router** — `moe_router_topk()` (fp32 softmax → topk → optional renorm), shared by all block variants.
2. **Plan** — `MoEExecutionPlan` built by `expert/placement.py` per phase:
   - prefill/verify split plan: cache-hit routes → GPU (slot-major grouped layout), miss routes → CPU task layout;
   - draft plan: substitution LUT maps uncached experts onto cached ones (reroute policy `entropy_cache_bias`), graph-safe fixed shapes;
   - verify plans: cache-fill variants (deprecated P2) and the kt_hybrid graph plan.
3. **GPU side** — slot-major grouped GEMM (Triton kernel in `layers/fuse_moe/grouped_gemm.py`) against `LayerExpertCache` slot buffers (`expert/cache.py`), gate_up → SiLU-mul → down.
4. **CPU side** — `layers/fuse_moe/heterogeneous.py` dispatches to the configured backend (`kt_direct` = KTransformers CPUInfer direct binding on the mainline; torch/torch_packed/fused/kt_kernel are deprecated P2), overlapping CPU and GPU work when profitable.
5. **Combine** — deterministic scatter into a route buffer + weighted sum, bitwise-equal to the pure-GPU path.

## 4. Expert prefetching

- `expert/runtime_meta.py` records per-layer routing metadata off-GPU asynchronously.
- `expert/prefetcher/` (package split of the former 3875-line module):
  - `indexes.py` — three candidate queue implementations (global warm-start [P1], segment index [mainline], dual-queue index [P2-L]); **the runtime-meta aggregation block is still triplicated across them — unifying it is the main remaining dedup follow-up**;
  - `base.py` — `PrefetchRuntime` (legacy submission paths, P1);
  - `predictive.py` — `PredictivePrefetchRuntime` (**mainline**): strict source separation, phase-1 cold start, round-loaded eviction protection, verify-layer budgeted submission;
  - `dual_queue.py` — `DualQueuePrefetchRuntime` (P2-L).
- Wiring lives in `engine/prefetch_wiring.py` (worker threads, metadata enqueue/flush, perfect-match tracing).

## 5. Engine package layout (post-refactor)

| Module | Lines (approx) | Role |
|---|---|---|
| `engine/model_runner.py` | 1460 | facade: init, TP RPC, prepare_*, run/run_draft/run_verify |
| `engine/prefetch_wiring.py` | 1570 | prefetch worker threads + metadata + perfect-match trace (mixin) |
| `engine/profiling.py` | 630 | get_profile, torch-profile export, verify timing family (mixin) |
| `engine/speculative/spec_engine.py` | 1070 | speculative orchestration (5-phase step) |
| `engine/speculative/tpot_tracker.py` | 170 | expected-TPOT math + EWMA costs (mixin) |
| `engine/speculative/cost_proxy.py` | 710 | v3 verify-cost model load/predict/round (mixin) |
| `engine/execution/cudagraph/{decode,draft,verify}.py` | 135/480/1180 | the three CUDA-graph families (mixins) |

All extractions are verbatim method moves into mixins composed by `ModelRunner` / `SpeculativeEngine`; hot-path function bodies are byte-identical to the pre-refactor code (verified by smoke-gated TPOT runs).

## 6. Configuration

`nanovllm/config/` provides the flat runtime `Config`, file-driven resolution,
domain validators, and the compatibility environment registry. The public
typed schema is `configs/options.toml`; model and opt-in experiment profiles
are in `configs/models/` and `configs/experiments/`. Grading evidence:
`docs/config_inventory_and_deprecation.md`.

## 7. Benchmarks

- `benchmarks/eval_tpot/` — the per-request TPOT harness (CLI, cases, datasets, metrics, reporting, runner). `k6_vpb4` is the selected Qwen default, `k12_transfer_step` is the retained dynamic-K alternative, and `deepseek_v2_lite_fixed_k4` is the DeepSeek path.
- `benchmarks/micro/` — micro-benchmarks and profile analyzers.
- `scripts/` — suite drivers, offline profile artifact chain (`offline_profile.py` + `offline_profile_lib.py`), cost-model fit/collect/validate/analyze chain, `refactor_baseline.sh` + `refactor_smoke_check.py` (refactor gates).
- `artifacts/` — tracked artifacts referenced by benchmark defaults (slot
  profile CSV, compact reroute activation frequencies, and the retained
  acceptance-predictor run).

## 8. Known follow-ups

1. Unify the triplicated runtime-meta aggregation in `expert/prefetcher/indexes.py`.
2. Extract the seven stop rules inside `speculative_step` into strategy classes (`engine/speculative/stop_policy.py`); the transfer-aware math block is the natural first candidate.
3. Unify `TorchPackedCpuMoeBackend` / `FusedTorchCpuMoeBackend` forwards (~90% duplicated; both P2 backends).
4. Remove the second `_detect_amx_hardware` definition in `layers/fuse_moe/kt_backend.py` after confirming identity.
5. P0 config fields (`spec_verify_eager`, `prefetch_draft_layer_enabled`, `gpu_plan_builder_*`) are annotation-marked and can be deleted on the next cleanup pass; P1/P2 groups per `docs/deprecation_status.md`.
