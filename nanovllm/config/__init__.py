"""Engine configuration.

One flat :class:`Config` dataclass keeps the historical field surface (every
consumer accesses ``config.<field>`` directly, and ``LLMEngine`` filters kwargs
through ``dataclasses.fields(Config)``). Organization comes from:

* domain banner sections below, each mapping to a validator in
  ``nanovllm/config/validation.py``;
* inline ``DEPRECATED`` markers that mirror the grading in
  ``docs/config_inventory_and_deprecation.md``:
  - P0: dead (no reader anywhere)
  - P1: only reachable from deprecated legacy code paths
  - P2: superseded experimental policies, kept for reproducibility
  - FIXED: value is effectively pinned by benchmarks/derivation

Environment knobs are registered in ``nanovllm/config/env.py``.
"""
from dataclasses import dataclass, field

# Back-compat patch anchors: tests patch "nanovllm.config.os.path.isdir" and
# "nanovllm.config.AutoConfig.from_pretrained" (both mutate the shared os
# module / AutoConfig class, so the validators in validation.py observe them).
import os  # noqa: F401  (patch anchor, see above)
from transformers import AutoConfig  # noqa: F401  (patch anchor, see above)

from nanovllm.config.validation import (
    finalize,
    validate_cpu_expert,
    validate_engine,
    validate_execution,
    validate_prefetch,
    validate_speculative,
    validate_tpot_stop,
)

__all__ = ["Config", "build_config", "resolve_config"]


@dataclass
class Config:
    # ============================ Engine core ============================
    model: str
    inference_mode: str = "standard"  # standard | heter | spec | auto
    max_num_batched_tokens: int = 16384
    max_num_seqs: int = 512  # FIXED: benchmarks pin this to 1
    max_model_len: int = 4096
    # Total synthetic prefill tokens used to profile transient CUDA memory
    # before sizing the KV cache.  Zero preserves the legacy
    # max_num_batched_tokens behavior.  Deployments may set this to their
    # largest unchunked prefill workload while retaining a longer decode
    # context in max_model_len.
    warmup_model_tokens: int = 0
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    dist_port: int = 2333
    enforce_eager: bool = False
    hf_config: object | None = None  # derived: loaded in finalize()
    eos: int = -1  # derived: set by LLMEngine from the tokenizer
    kvcache_block_size: int = 256
    num_kvcache_blocks: int = -1  # derived: set during KV allocation
    enable_heterogeneous: bool = False  # FIXED: derived from inference_mode
    enable_speculative: bool = False  # FIXED: derived from inference_mode
    cuda_readback_mode: str = "pageable"  # pageable | pinned; synchronous Python results
    # engine-level profiling switches
    spec_profile: bool = False
    engine_profile: bool = False
    engine_profile_cuda_sync: bool = True
    perf_profile_level: str = "basic"  # basic | detailed
    profile_nvtx_ranges: bool = False
    draft_torch_profile_dir: str = ""
    verify_torch_profile_dir: str = ""

    # ========================= Speculative decoding =========================
    max_draft_tokens: int = 8
    draft_top_c: int = 0  # DEPRECATED(P2-F): top-c CPU-expert draft experiment; benchmarks pin 0
    draft_reroute_policy: str = "entropy_cache_bias"
    # P2 options: round_robin / drop_miss / bounded_cache_bias / similarity_replace
    draft_reroute_gamma0: float = 4.0
    draft_reroute_miss_gate: float = 0.25
    draft_reroute_protect_top1: bool = True
    draft_reroute_artifact: str = ""
    acceptance_strategy: str = "standard_sampling"
    # P2 options: greedy / standard / sampling / spec_sampling
    acceptance_threshold: float = 0.7  # DEPRECATED(P2-J): only threshold-style acceptance uses it
    draft_scheduler: str = "simple"  # FIXED: only "simple" is implemented
    spec_verify_eager: bool = True  # DEPRECATED(P0): no reader
    spec_verify_miss_policy: str = "cache_fill"  # mainline: "cpu"; P2: cache_fill / cache_fill_no_cpu
    spec_enable_prefetch: bool = False
    # On-GPU acceptance signal for the draft path. ``trained`` retains the
    # archived MLP checkpoint; ``model_free`` uses full-vocabulary draft entropy
    # and original/rerouted MoE gate overlap without an offline artifact.
    acceptance_predictor_enabled: bool = False
    acceptance_predictor_kind: str = "trained"
    acceptance_predictor_path: str = ""
    acceptance_predictor_step_horizon: int = 32
    acceptance_model_free_source: str = "analytic"
    acceptance_model_free_entropy_gamma: float = 0.2
    acceptance_model_free_svip_mode: str = "entropy"
    acceptance_model_free_route_kl_scale: float = 2.0
    acceptance_model_free_route_discount: bool = True
    acceptance_model_free_route_floor: float = 0.5
    acceptance_model_free_route_source: str = "overlap"
    acceptance_model_free_signal_interval: int = 1
    acceptance_model_free_online_prior_alpha: float = 0.9
    acceptance_model_free_online_prior_weight: float = 8.0
    # ``depth_hedge`` mixes online/logit/route experts independently at each
    # draft depth using causal Brier loss. ``depth_safe_hedge`` adds a paired
    # one-SE gate against the online expert for portable cold-start fallback;
    # ``global_gate`` reproduces the first model-free mainline.
    acceptance_model_free_expert_policy: str = "global_gate"
    # Profile-only truth collection for the v3 route/cache/transfer pipeline.
    # This does not enable an active policy or require a fitted v3 artifact.
    transfer_aware_profile: bool = False
    draft_alpha_stop_threshold: float = 0.85  # DEPRECATED(P2-C): legacy alpha_threshold stop policy
    # Dynamic draft-length stop policy driven by the acceptance predictor.
    #   "none"            -> always draft the full budget
    #   "alpha_threshold" -> legacy: stop when every seq's alpha < threshold
    #   "tpot"            -> stop when expected per-output-token latency stops
    #                        decreasing (cost-aware, cumulative acceptance)
    draft_stop_policy: str = "tpot"

    # ===================== Expert cache & prefetching =====================
    cache_strategy: str = "lru"  # mainline: lru; P2: lfu / adaptive / lfu_rankguard / lfu_rankguard_online
    rank_guard_threshold: float = 0.15  # DEPRECATED(P2-G): only lfu_rankguard strategies
    rank_guard_ema_alpha: float = 0.95  # DEPRECATED(P2-G): only lfu_rankguard strategies
    prefetch_strategy: str = "history_window"  # DEPRECATED(P1): only legacy runtime ranks with it
    prefetch_staging_slots_per_layer: int = 2
    prefetch_max_inflight: int = 8
    prefetch_transfer_stream_count: int = 1
    prefetch_step_budget: int = 4
    cache_eviction_budget_per_step: int = 2
    prefetch_verify_wait_ms: float = 0.0  # FIXED: 0 = opportunistic consumption by design
    prefetch_global_queue_capacity: int = 4096  # DEPRECATED(P1): only legacy runtime consumes the queue
    prefetch_history_decay: float = 0.9
    prefetch_history_ttl_steps: int = 64
    prefetch_source_weight_prefill: float = 1.0
    prefetch_source_weight_verify: float = 1.2
    prefetch_source_weight_draft: float = 1.5
    prefetch_activation_count_weight: float = 0.1
    prefetch_age_penalty: float = 0.02
    prefetch_use_prefill_history: bool = True  # DEPRECATED(P1): only base-class observe path
    prefetch_use_verify_history: bool = True  # DEPRECATED(P1): only base-class observe path
    prefetch_use_draft_live: bool = True  # DEPRECATED(P1): only base-class observe path
    prefetch_draft_layer_enabled: bool = True  # DEPRECATED(P0): no reader
    prefetch_verify_layer_enabled: bool = True  # DEPRECATED(P1): layer-granular verify hook, forced off on mainline
    prefetch_verify_layer_safety_ratio: float = 0.8  # DEPRECATED(P1): layer-granular verify hook
    prefetch_verify_layer_min_compute_ms: float = 0.05  # DEPRECATED(P1)
    prefetch_verify_layer_transfer_bandwidth_gbps: float = 12.0  # DEPRECATED(P1)
    prefetch_verify_layer_max_budget: int = 2  # DEPRECATED(P1)
    prefetch_metadata_host_buffer_pool_size: int = 3
    prefetch_runtime_mode: str = "baseline_staging"  # derived for predictive/dual_queue; P1: baseline_staging / draft_direct_active
    prefetch_runtime_kind: str = "legacy"  # mainline: predictive; P1: legacy; P2-L: dual_queue
    # Predictive prefetcher: fraction of layer compute used as the verify-prefetch
    # transfer budget, confining prefetch to roughly the attention window so the
    # MoE-stage demand-load keeps PCIe bandwidth (E.13, approach A).
    prefetch_verify_attention_ratio: float = 0.3
    # Phase-1 cold-start prefetch budget (number of experts) for segment n-1.
    predictive_admission_policy: str = "lru"  # lru | signal | lru_margin
    predictive_admission_margin: float = 0.0
    predictive_draft_drain: bool = True
    predictive_target_wait: bool = False
    predictive_next_segment: bool = False
    predictive_reroute_confidence: bool = False
    predictive_index_fast_path: bool = False
    predictive_phase1_budget: int = 4
    # Prefer recent verify-route candidates over lifetime access frequency for
    # predictive phase-1. Opt-in so existing deployments keep their policy.
    predictive_phase1_recent_verify: bool = False
    predictive_verify_history_early_publish: bool = False
    prefetch_metadata_cpu_backend: str = "torch"  # torch | numpy
    prefetch_metadata_stats_backend: str = "torch"  # CPU route statistics: torch | numpy
    prefetch_metadata_worker_yield: bool = False  # yield outside locks between metadata items
    prefetch_metadata_gpu_backend: str = "torch"  # torch | triton (small decode histograms)
    # Fuse each CUDA cache mapping commit into one prewarmed tiny kernel.
    # Opt-in so existing deployments retain their mapping update path.
    fused_cache_lut_updates: bool = False
    # Publish deferred cache mappings from persistent device scalar tensors.
    # Experimental and mutually exclusive with other publication modes.
    device_lut_scalar_copy: bool = False
    # Commit deferred host mappings in ticket order, then batch device LUT
    # publication by layer. Experimental and disabled by default.
    batch_deferred_publish: bool = False
    deferred_weight_copy: str = "torch"  # torch | triton (paired D2D kernel)
    prefetch_packed_transfer: bool = False  # adjacent CPU weights + staging for one H2D
    prefetch_packed_host_slab_experts: int = 0  # 0: per-expert allocation; Qwen 7 experts nearly fills 64 MiB
    predictive_lru_frequency_tiebreak: bool = False  # frequency only when recency is equal
    predictive_verify_history_window: str = "decay"  # decay | latest (per-layer replacement)
    predictive_history_retain_residents: bool = False
    predictive_history_expire_on_observe: bool = False
    predictive_history_backfill: bool = False  # draft-empty layers use fresh history after primary candidates
    predictive_metadata_early_publish: bool = False
    predictive_candidate_streaming: bool = False
    predictive_candidate_snapshots: bool = False
    predictive_snapshot_reuse_unchanged: bool = False
    predictive_snapshot_incremental_order: bool = False
    predictive_rank_cache_lazy: bool = False  # rebuild bounded-query ordering only when queried
    predictive_admission_prune: bool = False  # skip lower scores after a layer rejects its best remaining candidate
    # Dual-queue segment prefetcher. A single segment size drives both draft and
    # verify graphs so queue segment ids have identical layer ranges.
    # The whole dual_queue block is DEPRECATED(P2-L): full implementation with
    # dedicated bench, superseded on the TPOT mainline.
    dual_queue_segment_size: int = 12
    dual_queue_ground_truth_decay: float = 0.9
    dual_queue_ground_truth_ttl_rounds: int = 64
    dual_queue_ground_truth_count_weight: float = 0.1
    dual_queue_budget_safety_ratio: float = 0.8
    dual_queue_segment_time_ema_alpha: float = 0.2
    dual_queue_secondary_index_weight: float = 0.5
    # Submit the next verify segment only after the current CUDA graph replay
    # has been enqueued. Experimental; the established pre-replay path remains
    # the default.
    dual_queue_verify_submit_after_replay: bool = False
    # Make profile collection wait for outstanding dual-queue segment timing
    # events. Metadata publication keeps its existing independent lifecycle.
    dual_queue_timing_block: bool = False
    draft_prefetch_frontier_granularity: str = "segment"  # FIXED: segment; P1: iteration / layer options
    draft_prefetch_segment_size: int = 12
    draft_prefetch_segment_host_buffer_pool_size: int = 0
    draft_prefetch_visible_budget_ms: float = 3.0
    cost_auto_calibrate: bool = False
    cost_calibration_repeats: int = 3
    predictive_segment_fence: bool = False
    # Segment-safe predictive updates may write H2D directly into an active
    # slot after the source-segment fence. ``empty`` only uses vacant slots;
    # ``all`` may overwrite a resident from the disjoint target segment.
    predictive_segment_direct_active_mode: str = "off"  # off | empty | all
    predictive_verify_submit_after_replay: bool = False
    predictive_dynamic_budget: bool = False
    predictive_adaptive_verify_budget: bool = False
    predictive_draft_budget_ratio: float = 0.35
    predictive_verify_budget_ratio: float = 0.8
    predictive_budget_ema_alpha: float = 0.2
    draft_prefetch_min_per_boundary: int = 0  # FIXED: benchmarks pin 0
    draft_prefetch_max_per_boundary: int = 4
    verify_prefetch_tpot_dynamic_budget_enabled: bool = False  # DEPRECATED(P2-D): 20260709 experiment, not adopted
    verify_prefetch_tpot_dynamic_budget_token_threshold: int = 10  # DEPRECATED(P2-D)
    verify_prefetch_tpot_dynamic_budget_small: int = 4  # DEPRECATED(P2-D)

    # ===================== Heterogeneous CPU experts =====================
    # Explicit offload baseline; slots=0 retains its legacy "all experts" meaning.
    heterogeneous_gpu_cache_enabled: bool = True
    heterogeneous_slots_per_layer: int = 0
    # Optional physical-layer-indexed allocation.  An empty list keeps the
    # scalar/profile allocator; 0 means all routed experts for that layer.
    heterogeneous_slots_per_layer_list: list[int] = field(default_factory=list)
    heterogeneous_slot_allocation: str = "uniform"  # "uniform" | "profile_weighted"
    heterogeneous_slot_buckets: int = 4
    heterogeneous_slot_max_bucket_ratio: float = 2.0
    heterogeneous_slot_profile_csv: str = ""
    cpu_expert_pin_memory: bool = False  # FIXED: benchmarks pin True; ~60s cost for 61GB model
    cpu_expert_execution_enabled: bool = False  # FIXED: derived from heterogeneous mode
    cpu_expert_backend: str = "torch"  # mainline: kt_direct (+ torch debug); P2: torch_packed / fused / kt_kernel
    cpu_expert_workspace_max_routes: int = 8192
    cpu_expert_packed_min_routes: int = 32  # DEPRECATED(P2-E): packed/fused backends only
    cpu_expert_strict_dtype: bool = True
    cpu_expert_num_threads: int = 4
    cpu_expert_parallel_mode: str = "serial"  # DEPRECATED(P2-E): benchmarks pin serial
    cpu_gpu_parallel_execution_enabled: str = "auto"  # "off" | "on" | "auto"
    cpu_gpu_parallel_min_cpu_route_ratio: float = 0.0  # only used when mode="on"
    kt_method: str = "BF16"  # DEPRECATED(P1): passed to kt_kernel but unused in its body
    kt_num_threads: int = 0                # kt-kernel CPU threads (0=auto)
    kt_threadpool_count: int = 1           # kt-kernel NUMA sub-pools
    kt_chunked_prefill_size: int = 4096    # kt-kernel prefill chunk size
    kt_direct_backend: str = "auto"         # auto | amx_bf16 | avx2_bf16 | llamafile_bf16 | llamafile_f16
    kt_graph_output_copy: str = "dma"       # dma | mapped: small pinned graph results via SMs
    # Optional path to KTransformers' fixed legacy cpuinfer_ext.  The
    # llamafile backends can also import cpuinfer_ext normally when it is
    # installed in the active environment.
    kt_llamafile_extension_path: str = ""
    kt_single_weight: bool = True
    kt_numa_nodes: list[int] = field(default_factory=list)
    kt_capture_bs: list[int] = field(default_factory=lambda: [1, 2, 4, 8, 16, 32])
    gpu_plan_builder_enabled: bool = False  # DEPRECATED(P0): no reader
    gpu_plan_builder_fallback: bool = True  # DEPRECATED(P0): no reader

    # ========================= CUDA graph families =========================
    draft_cuda_graph_enabled: bool = True
    draft_cuda_graph_max_bs: int = 512
    draft_cuda_graph_bucket_steps: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    draft_cuda_graph_cpu_backend: str = "none"  # DEPRECATED(P2-F): experimental top_c>0 graph bridge
    verify_cuda_graph: bool = False
    verify_cuda_graph_auto_complete: bool = True
    verify_cuda_graph_bucket_steps: list[int] = field(default_factory=lambda: [4, 8, 12, 16])
    # Group cached verify routes first while retaining a fixed route tensor.
    # Qwen-only experiment, disabled by default.
    verify_compact_gpu_routes: bool = False
    # Route every Qwen verify expert through kt_direct CPU execution.
    verify_all_cpu_experts: bool = False
    # Optional physical-layer graph segment size; 0 preserves the existing
    # verify_prefetch_segment_size coupling.
    verify_graph_segment_size_override: int = 0
    # Logical metadata publication segment size; 0 follows graph boundaries.
    verify_metadata_segment_size: int = 0
    verify_defer_segment_metadata: bool = True
    verify_cuda_graph_kt_hybrid: bool = False  # FIXED: derived from backend + miss policy
    verify_prefetch_segment_size: int = 12
    verify_prefetch_visible_budget_ms: float = 12.0
    verify_prefetch_min_per_boundary: int = 0  # FIXED: benchmarks pin 0
    verify_prefetch_max_per_boundary: int = 4

    # ===================== TPOT stop policy family =====================
    draft_tpot_td_ms: float = 19.0         # fixed per-draft-step time (v1; EWMA-miss fallback)
    draft_tpot_tv_ms: float = 80.0         # DEPRECATED(P2-A): fixed per-verify time (v1 static model)
    draft_tpot_cost_model: str = "static"  # "static" (P2) | "history" (mainline)
    draft_tpot_history_alpha: float = 0.2
    draft_tpot_model_free_forecast_window: int = 3
    draft_tpot_min_steps: int = 0
    draft_tpot_stop_margin: float = 0.0
    # Stop unless optimistic T(K+1) beats conservative T(K) by this many ms.
    # 0 keeps the previous equality test; a small positive value ignores
    # sub-millisecond lookahead noise that otherwise walks K=7 to K=11.
    draft_tpot_continue_min_improve_ms: float = 0.0
    draft_tpot_stop_patience: int = 1  # DEPRECATED(P2-A): legacy stop rules only
    draft_tpot_lookahead_cache_credit_ms_per_step: float = 0.0  # DEPRECATED(P2-A)
    draft_tpot_short_verify_penalty_ms: float = 0.0  # DEPRECATED(P2-A): history-model experiment
    draft_tpot_verify_cost_floor_ms: float = 0.0  # DEPRECATED(P2-A): history-model experiment
    # Uncertainty used by the one-step transfer-aware rule.  The policy stops
    # only when optimistic T(K+1) is still worse than conservative T(K).
    draft_tpot_alpha_error_p90: float = 0.05
    draft_tpot_draft_error_p90_ms: float = 1.0
    draft_tpot_uncertainty_scale: float = 1.0
    draft_tpot_stop_rule: str = "first_increase"  # includes model_free_boundary and retained legacy rules
    # Request-local route-conditioned correction for the training-free verify
    # history model. ``active`` is additionally protected by a prequential
    # accuracy gate and falls back to the unconditioned history estimate.
    draft_tpot_model_free_route_cost_mode: str = "shadow"  # "shadow" | "active"
    # ``token_work`` lets the same predicted CPU route ratio express the
    # increasing CPU work of larger verify shapes. ``ratio`` retains the
    # original length-independent correction for controlled comparisons.
    draft_tpot_model_free_route_cost_feature: str = "ratio"  # ratio | token_work | joint_work
    draft_tpot_verify_model_mode: str = "off"  # "off" | "shadow" | "active"
    draft_tpot_verify_model_path: str = ""
    draft_tpot_alpha_calibration_path: str = ""

    def __post_init__(self):
        # Domain validators in the exact order of the original monolithic
        # __post_init__; see nanovllm/config/validation.py.
        validate_engine(self)
        validate_speculative(self)
        validate_prefetch(self)
        validate_cpu_expert(self)
        validate_execution(self)
        validate_tpot_stop(self)
        finalize(self)


# Imported after Config is defined to avoid a circular import during schema
# correspondence checks.
from nanovllm.config.file_config import build_config, resolve_config  # noqa: E402
