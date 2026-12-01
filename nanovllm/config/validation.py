"""Per-domain validation for :class:`nanovllm.config.Config`.

Each validator is a verbatim slice of the original monolithic
``Config.__post_init__`` (config.py before the 2026-08 refactor), grouped by
domain. ``Config.__post_init__`` invokes them in the exact original order:

    engine -> speculative -> prefetch -> cpu_expert -> execution -> tpot_stop

Cross-domain mutation is intentional and preserved: the prefetch validator
forces CUDA-graph fields for dual_queue, the cpu_expert validator unions
``kt_capture_bs`` with verify buckets, and the execution validator derives
``verify_cuda_graph_kt_hybrid``. See docs/deprecation_status.md for the
P0/P1/P2 grading referenced in comments.
"""
from __future__ import annotations

import os

from transformers import AutoConfig

from nanovllm.config.hf_config import normalize_hf_config


def validate_engine(cfg) -> None:
    """Core engine + inference-mode resolution (original lines 178-209, 324)."""
    assert os.path.isdir(cfg.model)
    assert cfg.kvcache_block_size % 256 == 0
    assert 1 <= cfg.tensor_parallel_size <= 8
    assert 1024 <= cfg.dist_port <= 65535

    valid_modes = {"standard", "heter", "spec", "auto"}
    assert cfg.inference_mode in valid_modes, f"invalid inference_mode: {cfg.inference_mode}"

    # Backward-compatible inference from legacy flags.
    if cfg.inference_mode == "auto" or (
        cfg.inference_mode == "standard" and (cfg.enable_heterogeneous or cfg.enable_speculative)
    ):
        if cfg.enable_speculative:
            cfg.inference_mode = "spec"
        elif cfg.enable_heterogeneous:
            cfg.inference_mode = "heter"
        else:
            cfg.inference_mode = "standard"

    if cfg.inference_mode == "standard":
        cfg.enable_speculative = False
    elif cfg.inference_mode == "heter":
        cfg.enable_heterogeneous = True
        cfg.enable_speculative = False
    else:  # spec
        cfg.enable_heterogeneous = True
        cfg.enable_speculative = True

    assert cfg.cuda_readback_mode in {"pageable", "pinned"}
    assert cfg.prefetch_metadata_cpu_backend in {"torch", "numpy"}
    assert cfg.prefetch_metadata_stats_backend in {"torch", "numpy"}
    assert cfg.perf_profile_level in {"basic", "detailed"}
    if cfg.profile_nvtx_ranges or cfg.draft_torch_profile_dir or cfg.verify_torch_profile_dir:
        assert cfg.engine_profile, (
            "NVTX and one-shot torch traces require engine_profile=True"
        )


def validate_speculative(cfg) -> None:
    """Draft/acceptance/reroute/predictor checks (original lines 186-189, 211-223, 283-284, 344-351)."""
    valid_stop_policies = {"none", "alpha_threshold", "tpot"}
    assert cfg.draft_stop_policy in valid_stop_policies, (
        f"invalid draft_stop_policy: {cfg.draft_stop_policy}"
    )

    assert cfg.max_draft_tokens >= 1
    assert cfg.draft_top_c >= 0
    assert cfg.draft_reroute_policy in {
        "round_robin",
        "drop_miss",
        "entropy_cache_bias",
        "bounded_cache_bias",
        "similarity_replace",
    }
    if cfg.draft_reroute_policy != "round_robin":
        assert cfg.draft_top_c == 0, "draft reroute policies are implemented only for draft_top_c=0"
    assert cfg.draft_reroute_gamma0 >= 0.0
    assert 0.0 <= cfg.draft_reroute_miss_gate <= 1.0
    if cfg.draft_reroute_policy == "similarity_replace":
        assert cfg.draft_reroute_artifact, "similarity_replace requires draft_reroute_artifact"

    assert cfg.acceptance_strategy in {"greedy", "standard", "standard_sampling", "sampling", "spec_sampling"}
    assert cfg.spec_verify_miss_policy in {"cpu", "cache_fill", "cache_fill_no_cpu"}

    assert cfg.acceptance_predictor_kind in {"trained", "model_free"}
    assert cfg.acceptance_predictor_step_horizon >= 1
    model_free_source = str(
        getattr(cfg, "acceptance_model_free_source", "analytic")
    )
    assert model_free_source in {
        "analytic",
        "svip_entropy",
        "online_history",
        "hybrid",
        "online_guarded",
    }
    assert cfg.acceptance_model_free_entropy_gamma >= 0.0
    assert getattr(cfg, "acceptance_model_free_svip_mode", "entropy") in {
        "entropy",
        "reroute_kl",
        "reroute_entropy",
    }
    assert float(
        getattr(cfg, "acceptance_model_free_route_kl_scale", 2.0)
    ) >= 0.0
    assert 0.0 <= cfg.acceptance_model_free_route_floor <= 1.0
    assert cfg.acceptance_model_free_route_source in {"overlap", "runtime_cache"}
    assert cfg.acceptance_model_free_signal_interval >= 1
    assert 0.0 <= float(
        getattr(cfg, "acceptance_model_free_online_prior_alpha", 0.9)
    ) <= 1.0
    assert float(
        getattr(cfg, "acceptance_model_free_online_prior_weight", 8.0)
    ) >= 0.0
    assert getattr(
        cfg, "acceptance_model_free_expert_policy", "global_gate"
    ) in {"global_gate", "depth_hedge", "depth_safe_hedge"}
    if cfg.acceptance_predictor_enabled:
        assert cfg.inference_mode == "spec", "acceptance predictor requires spec mode"
        if cfg.acceptance_predictor_kind == "trained":
            assert cfg.acceptance_predictor_path, (
                "trained acceptance predictor requires acceptance_predictor_path"
            )
        else:
            assert not (
                model_free_source
                in {"online_history", "hybrid", "online_guarded"}
                and cfg.draft_stop_policy != "tpot"
            ), "online-feedback acceptance requires draft_stop_policy='tpot'"
    if cfg.transfer_aware_profile:
        assert cfg.acceptance_predictor_enabled, (
            "transfer-aware profile requires acceptance_predictor_enabled=True"
        )
        if cfg.acceptance_predictor_kind == "model_free":
            assert cfg.acceptance_model_free_route_discount, (
                "model-free transfer-aware profiling requires route recording"
            )
            assert cfg.acceptance_model_free_route_source == "overlap", (
                "model-free transfer-aware profiling requires full route overlap"
            )


def validate_prefetch(cfg) -> None:
    """Cache strategy + all prefetch/dual-queue checks and forcing (original lines 224, 235-282)."""
    assert cfg.cache_strategy in {"lru", "lfu", "adaptive", "lfu_rankguard", "lfu_rankguard_online"}
    assert 0.0 <= cfg.rank_guard_threshold <= 1.0
    assert 0.0 < cfg.rank_guard_ema_alpha <= 1.0
    assert cfg.prefetch_strategy in {"noop", "history_window"}
    assert cfg.prefetch_staging_slots_per_layer >= 0
    assert cfg.prefetch_max_inflight >= 0
    assert cfg.prefetch_transfer_stream_count >= 1
    assert cfg.prefetch_step_budget >= 0
    assert cfg.cache_eviction_budget_per_step >= 0
    assert cfg.prefetch_verify_wait_ms >= 0.0
    assert cfg.prefetch_global_queue_capacity >= 0
    assert 0.0 <= cfg.prefetch_history_decay <= 1.0
    assert cfg.prefetch_history_ttl_steps >= 1
    assert 0.0 < cfg.prefetch_verify_layer_safety_ratio <= 1.0
    assert cfg.prefetch_verify_layer_min_compute_ms >= 0.0
    assert cfg.prefetch_verify_layer_transfer_bandwidth_gbps > 0.0
    assert cfg.prefetch_verify_layer_max_budget >= 0
    assert cfg.prefetch_metadata_host_buffer_pool_size >= 1
    assert cfg.prefetch_runtime_kind in {"legacy", "predictive", "dual_queue"}
    assert 0.0 < cfg.prefetch_verify_attention_ratio <= 1.0
    assert cfg.predictive_admission_policy in {"lru", "signal", "lru_margin"}
    assert cfg.predictive_admission_margin >= 0.0
    if cfg.predictive_admission_prune:
        assert cfg.predictive_next_segment and cfg.predictive_admission_policy in {"signal", "lru_margin"}, "admission pruning requires cyclic signal/margin admission"
    assert cfg.predictive_verify_history_window in {"decay", "latest"}
    if cfg.predictive_verify_history_window != "decay":
        assert cfg.predictive_next_segment, "latest verify history requires cyclic prefetch"
    if cfg.predictive_history_retain_residents:
        assert cfg.predictive_next_segment, "retaining historical residents requires cyclic prefetch"
    if cfg.predictive_history_expire_on_observe:
        assert cfg.predictive_next_segment, "observation-time history expiry requires cyclic prefetch"
    if cfg.predictive_history_backfill:
        assert cfg.predictive_next_segment and cfg.predictive_admission_policy == "lru", "history backfill requires cyclic prefetch with plain victim selection"
        assert not cfg.transfer_aware_profile and cfg.draft_tpot_stop_rule != "transfer_aware_step", "shadow transfer model does not model history backfill"
    if cfg.predictive_snapshot_reuse_unchanged:
        assert cfg.predictive_candidate_snapshots, "unchanged candidate reuse requires published snapshots"
    if cfg.predictive_snapshot_incremental_order:
        assert cfg.predictive_snapshot_reuse_unchanged, "incremental candidate order requires unchanged candidate reuse"
    if cfg.predictive_candidate_snapshots:
        assert cfg.predictive_candidate_streaming and cfg.predictive_rank_cache_lazy and cfg.predictive_metadata_early_publish, "candidate snapshots require streaming, lazy rank, and early publication"
        assert not cfg.predictive_admission_prune, "snapshot candidate order and canonical admission can have different generations; pruning is unsupported"
        assert not cfg.transfer_aware_profile and cfg.draft_tpot_stop_rule != "transfer_aware_step", "shadow transfer model does not consume published candidate versions"
    if cfg.predictive_metadata_early_publish:
        assert cfg.predictive_next_segment, "early metadata candidates require cyclic prefetch"
    if cfg.predictive_candidate_streaming:
        assert cfg.predictive_next_segment, "candidate streaming requires cyclic prefetch"
        assert not cfg.predictive_history_backfill, "streaming does not yet merge protected history backfill"
    if cfg.predictive_rank_cache_lazy:
        assert cfg.predictive_next_segment, "lazy prefetch rank cache requires cyclic prefetch"
    if cfg.predictive_lru_frequency_tiebreak:
        assert cfg.prefetch_runtime_kind == "predictive" and cfg.cache_strategy == "lru", "frequency tie-break requires predictive LRU"
        assert cfg.predictive_admission_policy in {"lru", "lru_margin"}, "signal admission selects a different victim order"
        assert not cfg.transfer_aware_profile and cfg.draft_tpot_stop_rule != "transfer_aware_step", "shadow transfer model does not model frequency tie-break"
    assert cfg.deferred_weight_copy in {"torch", "triton"}
    assert cfg.prefetch_metadata_gpu_backend in {"torch", "triton"}
    assert cfg.prefetch_packed_host_slab_experts >= 0
    if cfg.prefetch_packed_host_slab_experts:
        assert cfg.prefetch_packed_transfer, "packed host slabs require packed transfers"
    if cfg.predictive_target_wait:
        assert cfg.predictive_next_segment, "target stream waits require cyclic segment mode"
        assert not cfg.batch_deferred_publish, "target stream waits require per-ticket LUT publication"
    if cfg.predictive_admission_policy != "lru" or not cfg.predictive_draft_drain:
        assert cfg.predictive_next_segment, "signal admission / opportunistic publication requires cyclic mode"
    if cfg.predictive_next_segment or cfg.predictive_reroute_confidence:
        assert cfg.prefetch_runtime_kind == "predictive", "cyclic/confidence prefetch requires predictive runtime"
    if cfg.predictive_next_segment:
        assert not cfg.enforce_eager, "cyclic segment prefetch requires CUDA segment graphs"
    assert cfg.predictive_phase1_budget >= 0
    assert cfg.dual_queue_segment_size >= 1
    assert 0.0 <= cfg.dual_queue_ground_truth_decay <= 1.0
    assert cfg.dual_queue_ground_truth_ttl_rounds >= 1
    assert cfg.dual_queue_ground_truth_count_weight >= 0.0
    assert 0.0 < cfg.dual_queue_budget_safety_ratio <= 1.0
    assert 0.0 < cfg.dual_queue_segment_time_ema_alpha <= 1.0
    assert 0.0 <= cfg.dual_queue_secondary_index_weight <= 1.0
    if (
        cfg.dual_queue_verify_submit_after_replay
        or cfg.dual_queue_timing_block
    ) and cfg.prefetch_runtime_kind != "dual_queue":
        raise ValueError(
            "dual_queue_verify_submit_after_replay and dual_queue_timing_block "
            "require prefetch_runtime_kind='dual_queue'"
        )
    if cfg.prefetch_runtime_kind in {"predictive", "dual_queue"}:
        # The predictive prefetcher reuses the segment-indexed integration
        # gates in model_runner; force the mode so those gates fire.
        cfg.prefetch_runtime_mode = "draft_segment_indexed"
    if cfg.prefetch_runtime_kind == "dual_queue":
        assert not cfg.enforce_eager, "dual_queue requires CUDA graph execution"
        assert cfg.cpu_expert_backend == "kt_direct", "dual_queue verify requires cpu_expert_backend=kt_direct"
        assert cfg.spec_verify_miss_policy == "cpu", "dual_queue verify requires spec_verify_miss_policy=cpu"
        cfg.draft_prefetch_frontier_granularity = "segment"
        cfg.draft_prefetch_segment_size = int(cfg.dual_queue_segment_size)
        cfg.verify_prefetch_segment_size = int(cfg.dual_queue_segment_size)
        cfg.draft_cuda_graph_enabled = True
        cfg.verify_cuda_graph = True
        cfg.verify_cuda_graph_kt_hybrid = True
    assert cfg.prefetch_runtime_mode in {"baseline_staging", "draft_direct_active", "draft_segment_indexed"}
    publication_modes = (
        cfg.device_lut_scalar_copy,
        cfg.fused_cache_lut_updates,
        cfg.batch_deferred_publish,
    )
    if sum(bool(mode) for mode in publication_modes) > 1:
        raise ValueError(
            "device_lut_scalar_copy, fused_cache_lut_updates, and "
            "batch_deferred_publish are mutually exclusive"
        )
    if cfg.verify_all_cpu_experts:
        if cfg.verify_compact_gpu_routes:
            raise ValueError(
                "verify_all_cpu_experts and verify_compact_gpu_routes are mutually exclusive"
            )
        if cfg.inference_mode != "spec":
            raise ValueError("verify_all_cpu_experts requires inference_mode='spec'")
        if cfg.cpu_expert_backend != "kt_direct":
            raise ValueError("verify_all_cpu_experts requires cpu_expert_backend='kt_direct'")
        if cfg.spec_verify_miss_policy != "cpu":
            raise ValueError("verify_all_cpu_experts requires spec_verify_miss_policy='cpu'")
        if not cfg.verify_cuda_graph:
            raise ValueError("verify_all_cpu_experts requires verify_cuda_graph=true")
    assert cfg.draft_prefetch_frontier_granularity in {"iteration", "segment", "layer"}
    assert cfg.draft_prefetch_segment_size >= 1
    assert cfg.draft_prefetch_segment_host_buffer_pool_size >= 0
    assert cfg.draft_prefetch_visible_budget_ms >= 0.0
    assert cfg.cost_calibration_repeats >= 3
    assert 0 < cfg.predictive_budget_ema_alpha <= 1
    assert 0 <= cfg.predictive_draft_budget_ratio <= 1
    assert 0 <= cfg.predictive_verify_budget_ratio <= 1
    if cfg.predictive_dynamic_budget and not cfg.cost_auto_calibrate:
        raise ValueError("predictive_dynamic_budget requires cost_auto_calibrate")
    if cfg.predictive_adaptive_verify_budget:
        if not cfg.predictive_dynamic_budget or not cfg.predictive_verify_submit_after_replay:
            raise ValueError("adaptive verify budget requires dynamic budgets and post-replay submission")
        if cfg.prefetch_transfer_stream_count != 1:
            raise ValueError("adaptive verify feedback currently requires one transfer stream")
    if cfg.predictive_dynamic_budget and not cfg.predictive_segment_fence:
        raise ValueError("predictive_dynamic_budget requires device segment fences")
    if cfg.predictive_verify_submit_after_replay and not cfg.predictive_segment_fence:
        raise ValueError("post-replay predictive submission requires device segment fences")
    if cfg.predictive_segment_direct_active_mode != "off":
        if not cfg.predictive_segment_fence:
            raise ValueError("segment-safe direct active writes require device segment fences")
    if cfg.predictive_segment_fence or cfg.predictive_dynamic_budget:
        if cfg.prefetch_runtime_kind != "predictive" or not cfg.predictive_next_segment:
            raise ValueError("calibrated segment prefetch requires predictive cyclic mode")
    if cfg.predictive_segment_fence:
        if cfg.enforce_eager or not cfg.spec_enable_prefetch:
            raise ValueError("device segment fences require prefetch and CUDA graphs")
        if cfg.batch_deferred_publish:
            raise ValueError("segment fences require individual target publication")
        cfg.predictive_target_wait = True
    if (cfg.predictive_segment_direct_active_mode != "off"
            and not cfg.predictive_target_wait):
        raise ValueError("segment-safe direct active writes require target waits")
    assert cfg.draft_prefetch_min_per_boundary >= 0
    assert cfg.draft_prefetch_max_per_boundary >= cfg.draft_prefetch_min_per_boundary
    if cfg.verify_graph_segment_size_override < 0:
        raise ValueError("verify_graph_segment_size_override must be >= 0")
    if cfg.verify_metadata_segment_size < 0:
        raise ValueError("verify_metadata_segment_size must be >= 0")
    if bool(cfg.verify_graph_segment_size_override) != bool(
        cfg.verify_metadata_segment_size
    ):
        raise ValueError(
            "verify_graph_segment_size_override and verify_metadata_segment_size "
            "must be enabled together"
        )


def validate_cpu_expert(cfg) -> None:
    """Slot allocation + CPU/kt backends + kt_capture_bs union (original lines 225-234, 285-323)."""
    if not cfg.heterogeneous_gpu_cache_enabled:
        if cfg.inference_mode != "heter" or cfg.enable_speculative:
            raise ValueError("disabled GPU expert cache requires inference_mode='heter' (no speculative draft)")
        if cfg.cpu_expert_backend != "kt_direct" or cfg.spec_verify_miss_policy != "cpu":
            raise ValueError("disabled GPU expert cache requires cpu_expert_backend='kt_direct' and CPU misses")
        if cfg.spec_enable_prefetch:
            raise ValueError("disabled GPU expert cache cannot enable the prefetch updater")
        if cfg.heterogeneous_slots_per_layer_list or cfg.heterogeneous_slot_allocation != "uniform":
            raise ValueError("disabled GPU expert cache cannot use an explicit or profile_weighted slot allocation")
        # This derived field is not a public CLI option. Pure offload necessarily
        # executes routed experts on CPU, including generic-config CLI callers.
        cfg.cpu_expert_execution_enabled = True
    _complete_verify_cuda_graph_buckets(cfg)
    if isinstance(cfg.heterogeneous_slots_per_layer_list, str):
        try:
            cfg.heterogeneous_slots_per_layer_list = [
                int(value.strip())
                for value in cfg.heterogeneous_slots_per_layer_list.split(",")
                if value.strip()
            ]
        except ValueError as error:
            raise ValueError(
                "heterogeneous_slots_per_layer_list must be comma-separated integers"
            ) from error
    if any(
        isinstance(value, bool) or not isinstance(value, int)
        for value in cfg.heterogeneous_slots_per_layer_list
    ):
        raise TypeError(
            "heterogeneous_slots_per_layer_list entries must be integers"
        )
    if any(value < 0 for value in cfg.heterogeneous_slots_per_layer_list):
        raise ValueError(
            "heterogeneous_slots_per_layer_list entries must be non-negative"
        )
    if (
        cfg.heterogeneous_slots_per_layer_list
        and cfg.heterogeneous_slot_allocation != "uniform"
    ):
        raise ValueError(
            "heterogeneous_slots_per_layer_list is explicit and cannot be combined "
            "with heterogeneous_slot_allocation='profile_weighted'"
        )
    assert cfg.heterogeneous_slot_allocation in {"uniform", "profile_weighted"}, (
        f"invalid heterogeneous_slot_allocation: {cfg.heterogeneous_slot_allocation}"
    )
    assert 2 <= cfg.heterogeneous_slot_buckets <= 4
    assert cfg.heterogeneous_slot_max_bucket_ratio > 1.0
    if cfg.heterogeneous_slot_allocation == "profile_weighted":
        assert cfg.draft_reroute_artifact or cfg.heterogeneous_slot_profile_csv, (
            "profile_weighted slot allocation requires draft_reroute_artifact or "
            "heterogeneous_slot_profile_csv"
        )

    assert cfg.cpu_expert_backend in {"torch", "torch_packed", "fused", "kt_kernel", "kt_direct"}
    assert cfg.cpu_expert_workspace_max_routes >= 1
    assert cfg.cpu_expert_packed_min_routes >= 1
    assert cfg.cpu_expert_num_threads >= 1
    assert cfg.cpu_expert_parallel_mode in {"serial", "expert_parallel", "auto"}
    assert cfg.cpu_gpu_parallel_execution_enabled in {"off", "on", "auto"}
    assert 0.0 <= cfg.cpu_gpu_parallel_min_cpu_route_ratio <= 1.0
    assert cfg.kt_num_threads >= 0
    assert cfg.kt_threadpool_count >= 1
    assert cfg.kt_chunked_prefill_size >= 1
    assert cfg.kt_graph_output_copy in {"dma", "mapped"}
    assert cfg.kt_direct_backend in {
        "auto",
        "amx_bf16",
        "avx2_bf16",
        "llamafile_bf16",
        "llamafile_f16",
    }
    if cfg.kt_direct_backend.startswith("llamafile_") and cfg.kt_llamafile_extension_path:
        assert os.path.isfile(cfg.kt_llamafile_extension_path), (
            "kt_llamafile_extension_path must point to cpuinfer_ext when "
            "using a llamafile kt_direct_backend"
        )
    assert not cfg.kt_numa_nodes or len(cfg.kt_numa_nodes) == cfg.kt_threadpool_count
    # kt_direct embeds pinned host pointers in CUDA-graph host callbacks.
    # Every verify bucket therefore needs a persistent buffer; a temporary
    # buffer can be replaced while later buckets are captured and leave an
    # earlier graph with a stale pointer.  Keep the public knob, but make
    # the safe relationship automatic for every entry point.
    cfg.kt_capture_bs = sorted(
        {
            *(int(batch_size) for batch_size in cfg.kt_capture_bs),
            *(
                int(batch_size)
                for batch_size in cfg.verify_cuda_graph_bucket_steps
            ),
        }
    )
    assert cfg.kt_capture_bs
    assert all(batch_size >= 1 for batch_size in cfg.kt_capture_bs)


def _complete_verify_cuda_graph_buckets(cfg) -> None:
    """Normalize verify buckets and add the maximum single-request verify rows."""
    raw = cfg.verify_cuda_graph_bucket_steps
    if isinstance(raw, str):
        try:
            raw = [int(value.strip()) for value in raw.split(",") if value.strip()]
        except ValueError as error:
            raise ValueError(
                "verify_cuda_graph_bucket_steps must be comma-separated integers"
            ) from error
    if not isinstance(raw, (list, tuple)):
        raise TypeError("verify_cuda_graph_bucket_steps must be a list of integers")
    if not raw:
        raise ValueError("verify_cuda_graph_bucket_steps must not be empty")
    if any(isinstance(value, bool) or not isinstance(value, int) for value in raw):
        raise TypeError("verify_cuda_graph_bucket_steps entries must be integers")
    if any(int(value) < 1 for value in raw):
        raise ValueError("verify_cuda_graph_bucket_steps entries must be positive")

    buckets = {int(value) for value in raw}
    if (
        bool(cfg.verify_cuda_graph)
        and bool(cfg.enable_speculative)
        and bool(cfg.verify_cuda_graph_auto_complete)
    ):
        buckets.add(int(cfg.max_draft_tokens) + 1)
    cfg.verify_cuda_graph_bucket_steps = sorted(buckets)


def validate_execution(cfg) -> None:
    """CUDA graph families + verify prefetch boundary knobs (original lines 325-341)."""
    assert cfg.draft_cuda_graph_max_bs >= 1
    assert len(cfg.draft_cuda_graph_bucket_steps) > 0
    assert all(x >= 1 for x in cfg.draft_cuda_graph_bucket_steps)
    assert cfg.draft_cuda_graph_cpu_backend in {"none", "fused", "fused_sync"}
    assert len(cfg.verify_cuda_graph_bucket_steps) > 0
    assert all(x >= 1 for x in cfg.verify_cuda_graph_bucket_steps)
    assert cfg.verify_prefetch_segment_size >= 1
    assert cfg.verify_prefetch_visible_budget_ms >= 0.0
    assert cfg.verify_prefetch_max_per_boundary >= cfg.verify_prefetch_min_per_boundary
    if cfg.verify_cuda_graph and cfg.enforce_eager:
        cfg.verify_cuda_graph = False
    if (
        cfg.verify_cuda_graph
        and cfg.cpu_expert_backend == "kt_direct"
        and cfg.spec_verify_miss_policy == "cpu"
    ):
        cfg.verify_cuda_graph_kt_hybrid = True
        cfg.prefetch_verify_layer_enabled = False


def validate_tpot_stop(cfg) -> None:
    """TPOT stop-policy family checks incl. transfer_aware_step (original lines 352-424)."""
    assert cfg.draft_tpot_cost_model in {"static", "history"}
    assert 0.0 < cfg.draft_tpot_history_alpha <= 1.0
    assert cfg.draft_tpot_model_free_forecast_window >= 1
    assert cfg.draft_tpot_min_steps >= 0
    assert cfg.draft_tpot_stop_margin >= 0.0
    assert cfg.draft_tpot_continue_min_improve_ms >= 0.0
    assert cfg.draft_tpot_stop_patience >= 1
    assert cfg.draft_tpot_lookahead_cache_credit_ms_per_step >= 0.0
    assert cfg.draft_tpot_short_verify_penalty_ms >= 0.0
    assert cfg.draft_tpot_verify_cost_floor_ms >= 0.0
    assert 0.0 <= cfg.draft_tpot_alpha_error_p90 <= 1.0
    assert cfg.draft_tpot_draft_error_p90_ms >= 0.0
    assert cfg.draft_tpot_uncertainty_scale >= 0.0
    assert cfg.draft_tpot_stop_rule in {
        "first_increase",
        "best_margin",
        "lookahead",
        "lookahead_hysteresis",
        "bucket_lookahead",
        "model_free_boundary",
        "transfer_aware_step",
    }
    assert cfg.draft_tpot_model_free_route_cost_mode in {"shadow", "active"}
    assert cfg.draft_tpot_model_free_route_cost_feature in {
        "ratio",
        "token_work",
        "joint_work",
    }
    assert cfg.draft_tpot_verify_model_mode in {"off", "shadow", "active"}
    if cfg.draft_tpot_model_free_route_cost_mode == "active":
        assert cfg.draft_stop_policy == "tpot", (
            "active model-free route cost requires draft_stop_policy='tpot'"
        )
        assert cfg.draft_tpot_stop_rule == "model_free_boundary", (
            "active model-free route cost requires model_free_boundary"
        )
        assert cfg.draft_tpot_cost_model == "history", (
            "active model-free route cost requires online history costs"
        )
        assert cfg.acceptance_predictor_enabled, (
            "active model-free route cost requires acceptance signals"
        )
        assert cfg.acceptance_predictor_kind == "model_free", (
            "active model-free route cost requires the model-free predictor"
        )
        assert cfg.acceptance_model_free_source in {
            "online_guarded",
            "svip_entropy",
        }, (
            "active model-free route cost requires online_guarded or "
            "svip_entropy signals"
        )
        assert cfg.acceptance_model_free_route_discount, (
            "active model-free route cost requires route recording"
        )
        assert cfg.acceptance_model_free_route_source == "runtime_cache", (
            "active model-free route cost requires runtime-cache routes"
        )
    if cfg.draft_tpot_alpha_calibration_path:
        assert cfg.acceptance_predictor_enabled, (
            "alpha calibration requires acceptance_predictor_enabled=True"
        )
        assert cfg.acceptance_predictor_kind == "trained", (
            "offline alpha calibration applies only to the trained predictor"
        )
        assert os.path.isfile(cfg.draft_tpot_alpha_calibration_path), (
            "draft_tpot_alpha_calibration_path must be a calibration artifact"
        )
    if cfg.draft_tpot_verify_model_mode != "off":
        assert cfg.draft_tpot_verify_model_path, (
            "draft_tpot_verify_model_path is required for shadow/active mode"
        )
        assert cfg.acceptance_predictor_enabled, (
            "verify cost route proxy requires acceptance_predictor_enabled=True"
        )
        if cfg.acceptance_predictor_kind == "model_free":
            assert cfg.acceptance_model_free_route_discount, (
                "model-free verify cost proxy requires route recording"
            )
            assert cfg.acceptance_model_free_route_source == "overlap", (
                "model-free verify cost proxy requires full route overlap"
            )
    if cfg.draft_tpot_verify_model_mode == "active":
        assert cfg.draft_stop_policy == "tpot", (
            "active verify cost model requires draft_stop_policy='tpot'"
        )
    if cfg.draft_tpot_stop_rule == "bucket_lookahead":
        assert cfg.draft_tpot_verify_model_mode == "active", (
            "bucket_lookahead requires draft_tpot_verify_model_mode='active'"
        )
    if cfg.draft_tpot_stop_rule == "model_free_boundary":
        verify_buckets = {
            int(value) for value in cfg.verify_cuda_graph_bucket_steps
        }
        assert cfg.draft_stop_policy == "tpot", (
            "model_free_boundary requires draft_stop_policy='tpot'"
        )
        assert cfg.acceptance_predictor_enabled, (
            "model_free_boundary requires acceptance_predictor_enabled=True"
        )
        assert cfg.acceptance_predictor_kind == "model_free", (
            "model_free_boundary requires acceptance_predictor_kind='model_free'"
        )
        assert cfg.draft_tpot_verify_model_mode == "off", (
            "model_free_boundary does not use a trained verify-cost model"
        )
        assert cfg.draft_tpot_cost_model == "history", (
            "model_free_boundary requires the online history cost model"
        )
        assert cfg.verify_cuda_graph, (
            "model_free_boundary requires verify CUDA graphs"
        )
        assert cfg.draft_tpot_min_steps >= 1, (
            "model_free_boundary requires draft_tpot_min_steps >= 1"
        )
        assert cfg.max_draft_tokens > cfg.draft_tpot_min_steps, (
            "model_free_boundary requires a non-empty dynamic K range"
        )
        assert cfg.draft_tpot_min_steps + 1 in verify_buckets, (
            "model_free_boundary minimum K must fill an exact verify graph bucket"
        )
        assert cfg.max_draft_tokens + 1 in verify_buckets, (
            "model_free_boundary maximum K must fill an exact verify graph bucket"
        )
    if cfg.draft_tpot_stop_rule == "transfer_aware_step":
        dense_buckets = {5, 7, 8, 9, 10, 11, 12, 13}
        assert cfg.draft_tpot_verify_model_mode in {"shadow", "active"}, (
            "transfer_aware_step requires draft_tpot_verify_model_mode="
            "'shadow' or 'active'"
        )
        assert cfg.draft_stop_policy == "tpot", (
            "transfer_aware_step requires draft_stop_policy='tpot'"
        )
        assert cfg.max_draft_tokens == 12, (
            "transfer_aware_step is validated only with max_draft_tokens=12"
        )
        assert cfg.draft_tpot_min_steps == 6, (
            "transfer_aware_step is validated only with draft_tpot_min_steps=6; "
            "min_steps=4 collapses to K=4 on this 4090 path"
        )
        assert cfg.verify_cuda_graph, (
            "transfer_aware_step requires verify CUDA graphs"
        )
        assert dense_buckets.issubset(
            {int(value) for value in cfg.verify_cuda_graph_bucket_steps}
        ), (
            "transfer_aware_step requires dense verify buckets "
            "5,7,8,9,10,11,12,13"
        )
        assert cfg.draft_tpot_lookahead_cache_credit_ms_per_step == 0.0, (
            "transfer_aware_step does not use legacy lookahead cache credit"
        )
    assert cfg.verify_prefetch_tpot_dynamic_budget_token_threshold >= 1
    assert cfg.verify_prefetch_tpot_dynamic_budget_small >= 0


def finalize(cfg) -> None:
    """Post-validation finalization (original lines 426-436)."""
    cfg.hf_config = normalize_hf_config(AutoConfig.from_pretrained(cfg.model))
    _validate_explicit_layer_slots(cfg)
    if cfg.prefetch_runtime_kind == "dual_queue":
        assert cfg.prefetch_staging_slots_per_layer >= 1, (
            "dual_queue requires prefetch_staging_slots_per_layer >= 1"
        )
        assert int(cfg.hf_config.num_hidden_layers) > int(cfg.dual_queue_segment_size), (
            "dual_queue requires at least two segments"
        )
    cfg.max_model_len = min(cfg.max_model_len, cfg.hf_config.max_position_embeddings)
    assert cfg.max_num_batched_tokens >= cfg.max_model_len
    assert cfg.warmup_model_tokens >= 0


def _moe_layer_indices(hf_config) -> list[int]:
    """Return physical hidden-layer indices which own routed experts."""
    num_layers = int(hf_config.num_hidden_layers)
    if getattr(hf_config, "model_type", "") == "deepseek_v2":
        first = int(getattr(hf_config, "first_k_dense_replace", 0))
        frequency = int(getattr(hf_config, "moe_layer_freq", 1))
        return [
            layer_idx
            for layer_idx in range(num_layers)
            if layer_idx >= first and layer_idx % frequency == 0
        ]

    num_experts = int(getattr(hf_config, "num_experts", 0))
    sparse_step = int(getattr(hf_config, "decoder_sparse_step", 1))
    dense_only = {int(value) for value in getattr(hf_config, "mlp_only_layers", [])}
    return [
        layer_idx
        for layer_idx in range(num_layers)
        if num_experts > 0
        and layer_idx not in dense_only
        and (layer_idx + 1) % sparse_step == 0
    ]


def _validate_explicit_layer_slots(cfg) -> None:
    requested = list(cfg.heterogeneous_slots_per_layer_list)
    if not requested:
        return

    num_layers = int(cfg.hf_config.num_hidden_layers)
    if len(requested) != num_layers:
        raise ValueError(
            "heterogeneous_slots_per_layer_list must have one entry per physical "
            f"hidden layer: expected {num_layers}, got {len(requested)}"
        )

    num_experts = int(getattr(cfg.hf_config, "num_experts", 0))
    if num_experts <= 0:
        raise ValueError(
            "heterogeneous_slots_per_layer_list requires a model with routed experts"
        )
    oversized = [
        (layer_idx, value)
        for layer_idx, value in enumerate(requested)
        if value > num_experts
    ]
    if oversized:
        layer_idx, value = oversized[0]
        raise ValueError(
            "heterogeneous_slots_per_layer_list exceeds routed-expert capacity at "
            f"physical layer {layer_idx}: requested {value}, capacity {num_experts}"
        )

    moe_layers = _moe_layer_indices(cfg.hf_config)
    effective_buckets = {
        num_experts if requested[layer_idx] == 0 else requested[layer_idx]
        for layer_idx in moe_layers
    }
    if len(effective_buckets) > int(cfg.heterogeneous_slot_buckets):
        raise ValueError(
            "heterogeneous_slots_per_layer_list produces "
            f"{len(effective_buckets)} compiled slot shapes {sorted(effective_buckets)}, "
            "which exceeds heterogeneous_slot_buckets="
            f"{cfg.heterogeneous_slot_buckets}"
        )
