from dataclasses import MISSING, fields
from pathlib import Path
import tomllib

import pytest

from nanovllm.config import Config
from nanovllm.config.cli import build_parser, parse_and_resolve
from nanovllm.config.file_config import (
    DERIVED_FIELDS,
    HardwareInfo,
    load_option_specs,
    resolve_config,
    user_config_fields,
    build_config,
    dump_effective_config,
)
from nanovllm.scheduling.draft_reroute_profile import load_draft_reroute_profile


QWEN = "/data1/models/Qwen3-30B-A3B"
DEEPSEEK = "/data1/models/DeepSeek-V2-Lite"
RTX_4090 = HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,))

EXPERIMENT_ONLY_FIELDS = (
    "engine_profile",
    "spec_profile",
    "profile_nvtx_ranges",
    "device_lut_scalar_copy",
    "batch_deferred_publish",
    "verify_compact_gpu_routes",
    "verify_all_cpu_experts",
    "dual_queue_verify_submit_after_replay",
    "dual_queue_timing_block",
)

SHARED_DYNAMIC_K_ALGORITHM_FIELDS = (
    "draft_stop_policy",
    "draft_tpot_cost_model",
    "draft_tpot_stop_rule",
    "draft_tpot_stop_margin",
    "draft_tpot_continue_min_improve_ms",
    "draft_tpot_model_free_forecast_window",
    "draft_tpot_model_free_route_cost_mode",
    "draft_tpot_model_free_route_cost_feature",
    "draft_tpot_verify_model_mode",
    "draft_tpot_verify_model_path",
    "draft_tpot_alpha_calibration_path",
    "acceptance_predictor_enabled",
    "acceptance_predictor_kind",
    "acceptance_predictor_path",
    "acceptance_model_free_source",
    "acceptance_model_free_entropy_gamma",
    "acceptance_model_free_route_discount",
    "acceptance_model_free_route_floor",
    "acceptance_model_free_route_source",
    "acceptance_model_free_expert_policy",
)

CAPACITY_CALIBRATED_FIELDS = (
    "acceptance_model_free_signal_interval",
    "acceptance_model_free_online_prior_alpha",
    "acceptance_model_free_online_prior_weight",
)

ADAPTIVE_CACHE_UPDATE_FIELDS = (
    "kt_graph_output_copy",
    "cuda_readback_mode",
    "prefetch_metadata_cpu_backend",
    "predictive_verify_history_early_publish",
    "verify_defer_segment_metadata",
    "predictive_next_segment",
    "predictive_reroute_confidence",
    "prefetch_packed_transfer",
    "predictive_candidate_streaming",
    "predictive_rank_cache_lazy",
    "predictive_metadata_early_publish",
    "predictive_candidate_snapshots",
    "predictive_snapshot_reuse_unchanged",
    "predictive_snapshot_incremental_order",
    "cost_auto_calibrate",
    "cost_calibration_repeats",
    "predictive_segment_fence",
    "predictive_dynamic_budget",
    "predictive_budget_ema_alpha",
    "predictive_verify_submit_after_replay",
    "predictive_adaptive_verify_budget",
)


def test_schema_config_and_cli_user_fields_are_identical():
    specs = load_option_specs()
    expected = user_config_fields(Config)
    parser = build_parser()
    cli_dests = {
        action.dest
        for action in parser._actions
        if action.dest in expected
    }
    assert set(specs) == expected == cli_dests
    assert not (DERIVED_FIELDS & set(specs))
    assert len({spec.cli for spec in specs.values()}) == len(specs)


def test_schema_base_defaults_are_exact_dataclass_defaults():
    specs = load_option_specs()
    for field in fields(Config):
        if field.name not in specs:
            continue
        default = field.default
        if default is MISSING:
            default = field.default_factory()
        assert specs[field.name].default == default, field.name


def test_qwen_mapped_output_can_be_rolled_back_without_changing_other_defaults(monkeypatch):
    monkeypatch.setattr("nanovllm.config.file_config.detect_hardware", lambda: RTX_4090)
    config, resolution = build_config(QWEN, config="auto", kt_graph_output_copy="dma")
    assert config.kt_graph_output_copy == "dma"
    assert config.max_draft_tokens == 9
    assert config.spec_enable_prefetch is True
    assert resolution.values["kt_graph_output_copy"] == "dma"
    deepseek, _, _ = resolve_config(DEEPSEEK, "auto", hardware=RTX_4090)
    assert deepseek["kt_graph_output_copy"] == "mapped"


def test_qwen_readback_and_metadata_profiles_are_explicit(monkeypatch):
    monkeypatch.setattr("nanovllm.config.file_config.detect_hardware", lambda: RTX_4090)
    default, _ = build_config(QWEN, config="auto")
    assert default.cuda_readback_mode == "pinned"
    assert default.prefetch_metadata_cpu_backend == "torch"
    assert default.predictive_verify_history_early_publish is False
    assert default.verify_defer_segment_metadata is True
    rollback, _ = build_config(QWEN, config="auto", cuda_readback_mode="pageable")
    assert rollback.cuda_readback_mode == "pageable"
    pipeline, _ = build_config(QWEN, config="qwen_prefetch_pipeline")
    assert pipeline.cuda_readback_mode == "pinned"
    assert pipeline.prefetch_metadata_cpu_backend == "numpy"
    assert pipeline.predictive_verify_history_early_publish is True
    assert pipeline.verify_defer_segment_metadata is False
    assert pipeline.max_draft_tokens == default.max_draft_tokens == 9
    assert pipeline.heterogeneous_slots_per_layer == default.heterogeneous_slots_per_layer == 42
    deepseek, _ = build_config(DEEPSEEK, config="auto")
    assert deepseek.cuda_readback_mode == "pinned"
    assert deepseek.prefetch_metadata_cpu_backend == "torch"


def test_qwen_auto_profile_selects_validated_model_free_dynamic_k_defaults():
    values, resolution, _ = resolve_config(QWEN, "auto", hardware=RTX_4090)
    assert resolution.profiles == ("qwen3-30b-a3b",)
    expected = {
        "inference_mode": "spec",
        "gpu_memory_utilization": 0.99,
        "kt_graph_output_copy": "mapped",
        "heterogeneous_slots_per_layer": 42,
        "heterogeneous_slot_allocation": "profile_weighted",
        "heterogeneous_slot_profile_csv": (
            "artifacts/slot_profiles/unique_count_plot_summary_n1024.csv"
        ),
        "max_draft_tokens": 9,
        "draft_reroute_policy": "entropy_cache_bias",
        "draft_reroute_artifact": (
            "artifacts/reroute/qwen3-30b-a3b-act-frequency.safetensors"
        ),
        "draft_stop_policy": "tpot",
        "draft_tpot_cost_model": "history",
        "draft_tpot_stop_rule": "model_free_boundary",
        "draft_tpot_min_steps": 1,
        "draft_tpot_model_free_route_cost_mode": "active",
        "draft_tpot_model_free_route_cost_feature": "joint_work",
        "draft_tpot_verify_model_mode": "off",
        "acceptance_predictor_enabled": True,
        "acceptance_predictor_kind": "model_free",
        "acceptance_predictor_path": "",
        "acceptance_model_free_source": "svip_entropy",
        "acceptance_model_free_svip_mode": "reroute_entropy",
        "acceptance_model_free_route_kl_scale": 1.25,
        "acceptance_model_free_route_source": "runtime_cache",
        "acceptance_model_free_expert_policy": "depth_safe_hedge",
        "acceptance_model_free_signal_interval": 1,
        "acceptance_model_free_online_prior_alpha": 0.8991537376586742,
        "acceptance_model_free_online_prior_weight": 32.0,
        "spec_verify_miss_policy": "cpu",
        "spec_enable_prefetch": True,
        "prefetch_runtime_kind": "predictive",
        "prefetch_runtime_mode": "draft_segment_indexed",
        "prefetch_staging_slots_per_layer": 0,
        "prefetch_max_inflight": 48,
        "prefetch_step_budget": 32,
        "prefetch_packed_transfer": True,
        "prefetch_packed_host_slab_experts": 7,
        "predictive_next_segment": True,
        "predictive_reroute_confidence": True,
        "predictive_candidate_streaming": True,
        "predictive_rank_cache_lazy": True,
        "predictive_metadata_early_publish": True,
        "predictive_candidate_snapshots": True,
        "predictive_snapshot_reuse_unchanged": True,
        "predictive_snapshot_incremental_order": True,
        "cost_auto_calibrate": True,
        "predictive_segment_fence": True,
        "predictive_segment_direct_active_mode": "all",
        "predictive_dynamic_budget": True,
        "predictive_draft_budget_ratio": 0.45,
        "predictive_verify_submit_after_replay": True,
        "predictive_adaptive_verify_budget": True,
        "draft_prefetch_max_per_boundary": 3,
        "verify_prefetch_max_per_boundary": 32,
        "predictive_phase1_budget": 2,
        "predictive_phase1_recent_verify": True,
        "fused_cache_lut_updates": True,
        "verify_cuda_graph": True,
        "verify_cuda_graph_bucket_steps": list(range(2, 11)),
        "cpu_expert_backend": "kt_direct",
        "kt_num_threads": 16,
        "kt_direct_backend": "avx2_bf16",
        "kt_single_weight": True,
    }
    assert {name: values[name] for name in expected} == expected
    assert all(
        resolution.sources[name] == "profile:qwen3-30b-a3b"
        for name in expected
    )
    assert all(values[name] is False for name in EXPERIMENT_ONLY_FIELDS)

    artifact_path = Path(values["draft_reroute_artifact"])
    assert artifact_path.is_file()
    profile = load_draft_reroute_profile(
        str(artifact_path), num_experts=128, expected_layers=48, expected_top_k=8
    )
    assert profile.act_freq is not None
    assert tuple(profile.act_freq.shape) == (48, 128)
    assert profile.cond_sim is None
    assert profile.skip_err is None
    assert (
        profile.metadata["source_sha256"]
        == "7affd4b6d6aa6ab122b9311fe17c42a7ea072db3812929dfbd0ecbdae193e72e"
    )


def test_model_free_dynamic_k_experiment_profile_is_explicit_alias():
    values, resolution, _ = resolve_config(
        QWEN, "model_free_dynamic_k", hardware=RTX_4090
    )

    assert resolution.profiles == (
        "qwen3-30b-a3b",
        "model_free_dynamic_k",
    )
    assert values["max_draft_tokens"] == 9
    assert values["draft_tpot_min_steps"] == 1
    assert values["draft_tpot_stop_rule"] == "model_free_boundary"
    assert values["draft_tpot_cost_model"] == "history"
    assert values["acceptance_predictor_enabled"] is True
    assert values["acceptance_predictor_kind"] == "model_free"
    assert values["acceptance_predictor_path"] == ""
    assert values["acceptance_model_free_source"] == "online_guarded"
    assert values["acceptance_model_free_entropy_gamma"] == 0.2
    assert values["acceptance_model_free_route_discount"] is True
    assert values["acceptance_model_free_route_source"] == "runtime_cache"
    assert values["acceptance_model_free_signal_interval"] == 4
    assert values["draft_tpot_continue_min_improve_ms"] == 0.0
    assert values["draft_tpot_model_free_route_cost_mode"] == "active"
    assert values["draft_tpot_model_free_route_cost_feature"] == "token_work"
    assert values["acceptance_model_free_expert_policy"] == "global_gate"
    assert values["draft_tpot_verify_model_mode"] == "off"
    assert values["verify_cuda_graph_bucket_steps"] == list(range(2, 11))


def test_deepseek_auto_profile_selects_validated_model_free_dynamic_k_defaults():
    values, resolution, _ = resolve_config(DEEPSEEK, "auto", hardware=RTX_4090)
    assert resolution.profiles == ("deepseek-v2-lite",)
    assert values["max_draft_tokens"] == 6
    assert values["draft_stop_policy"] == "tpot"
    assert values["draft_tpot_stop_rule"] == "model_free_boundary"
    assert values["draft_tpot_cost_model"] == "history"
    assert values["draft_tpot_min_steps"] == 3
    assert values["draft_tpot_model_free_route_cost_mode"] == "active"
    assert values["draft_tpot_model_free_route_cost_feature"] == "joint_work"
    assert values["draft_tpot_verify_model_mode"] == "off"
    assert values["acceptance_predictor_enabled"] is True
    assert values["acceptance_predictor_kind"] == "model_free"
    assert values["acceptance_predictor_path"] == ""
    assert values["acceptance_model_free_source"] == "online_guarded"
    assert values["acceptance_model_free_route_source"] == "runtime_cache"
    assert values["acceptance_model_free_expert_policy"] == "depth_safe_hedge"
    assert values["acceptance_model_free_signal_interval"] == 3
    assert values["acceptance_model_free_online_prior_alpha"] == pytest.approx(
        0.9286649214659686
    )
    assert values["acceptance_model_free_online_prior_weight"] == 32.0
    assert values["fused_cache_lut_updates"] is True
    assert values["heterogeneous_slots_per_layer"] == 42
    assert values["prefetch_staging_slots_per_layer"] == 0
    assert values["prefetch_max_inflight"] == 32
    assert values["prefetch_step_budget"] == 24
    assert values["draft_prefetch_segment_size"] == 9
    assert values["verify_prefetch_segment_size"] == 12
    assert values["draft_prefetch_max_per_boundary"] == 2
    assert values["verify_prefetch_max_per_boundary"] == 24
    assert values["prefetch_packed_transfer"] is True
    assert values["prefetch_packed_host_slab_experts"] == 3
    assert values["predictive_segment_fence"] is True
    assert values["predictive_segment_direct_active_mode"] == "all"
    assert values["predictive_dynamic_budget"] is True
    assert values["predictive_adaptive_verify_budget"] is True
    assert values["predictive_verify_submit_after_replay"] is True
    assert values["predictive_phase1_recent_verify"] is False
    assert values["predictive_phase1_budget"] == 4
    assert values["verify_cuda_graph_bucket_steps"] == [4, 5, 6, 7]
    assert values["cpu_expert_backend"] == "kt_direct"
    assert values["kt_graph_output_copy"] == "mapped"
    assert values["kt_single_weight"] is False
    assert all(values[name] is False for name in EXPERIMENT_ONLY_FIELDS)


def test_qwen_auto_uses_svip_while_deepseek_keeps_online_guarded():
    qwen, _, _ = resolve_config(QWEN, "auto", hardware=RTX_4090)
    deepseek, _, _ = resolve_config(DEEPSEEK, "auto", hardware=RTX_4090)

    shared_without_source = tuple(
        name for name in SHARED_DYNAMIC_K_ALGORITHM_FIELDS
        if name != "acceptance_model_free_source"
    )
    assert {name: qwen[name] for name in shared_without_source} == {
        name: deepseek[name] for name in shared_without_source
    }
    assert qwen["acceptance_model_free_source"] == "svip_entropy"
    assert qwen["acceptance_model_free_svip_mode"] == "reroute_entropy"
    assert qwen["acceptance_model_free_route_kl_scale"] == pytest.approx(1.25)
    assert deepseek["acceptance_model_free_source"] == "online_guarded"
    assert {
        name: qwen[name] for name in CAPACITY_CALIBRATED_FIELDS
    } == {
        "acceptance_model_free_signal_interval": 1,
        "acceptance_model_free_online_prior_alpha": pytest.approx(
            0.8991537376586742
        ),
        "acceptance_model_free_online_prior_weight": 32.0,
    }
    assert {
        name: deepseek[name] for name in CAPACITY_CALIBRATED_FIELDS
    } == {
        "acceptance_model_free_signal_interval": 3,
        "acceptance_model_free_online_prior_alpha": pytest.approx(
            0.9286649214659686
        ),
        "acceptance_model_free_online_prior_weight": 32.0,
    }


@pytest.mark.parametrize(
    ("model", "profile"),
    (
        (QWEN, "model_free_dynamic_k_joint"),
        (DEEPSEEK, "deepseek_model_free_dynamic_k_joint"),
    ),
)
def test_joint_route_controller_profiles_remain_explicit_aliases(model, profile):
    values, resolution, _ = resolve_config(
        model, profile, hardware=RTX_4090
    )
    assert resolution.profiles[-1] == profile
    assert values["max_draft_tokens"] == 9
    assert values["verify_cuda_graph_bucket_steps"] == list(range(2, 11))
    assert (
        values["acceptance_model_free_expert_policy"]
        == "depth_safe_hedge"
    )
    assert values["draft_tpot_model_free_route_cost_feature"] == "joint_work"
    assert values["draft_tpot_model_free_route_cost_mode"] == "active"


def test_deepseek_dynamic_k_adaptive_budget_profile_resolves_tuned_runtime():
    values, resolution, _ = resolve_config(
        DEEPSEEK,
        "deepseek_dynamic_k_cache_update_adaptive_budget",
        hardware=RTX_4090,
    )

    assert resolution.profiles == (
        "deepseek-v2-lite",
        "deepseek_dynamic_k_cache_update_adaptive_budget",
    )
    assert values["max_draft_tokens"] == 6
    assert values["verify_cuda_graph_bucket_steps"] == [4, 5, 6, 7]
    assert values["draft_tpot_model_free_route_cost_feature"] == "joint_work"
    assert values["acceptance_model_free_expert_policy"] == "depth_safe_hedge"
    assert values["draft_reroute_policy"] == "round_robin"
    assert values["draft_tpot_min_steps"] == 3
    assert values["kt_num_threads"] == 16
    assert values["kt_single_weight"] is False
    assert values["prefetch_packed_host_slab_experts"] == 3
    assert values["draft_prefetch_segment_size"] == 9
    assert values["verify_prefetch_segment_size"] == 12
    assert values["draft_prefetch_max_per_boundary"] == 2
    assert values["predictive_draft_budget_ratio"] == pytest.approx(0.35)
    assert values["verify_prefetch_max_per_boundary"] == 24
    assert values["predictive_verify_budget_ratio"] == pytest.approx(0.8)
    assert values["prefetch_max_inflight"] == 32
    assert values["prefetch_step_budget"] == 24
    assert all(values[name] for name in ADAPTIVE_CACHE_UPDATE_FIELDS if name not in {
        "predictive_verify_history_early_publish",
    })
    assert values["predictive_verify_history_early_publish"] is False


def test_deepseek_direct_active_is_a_controlled_adaptive_variant():
    baseline, _, _ = resolve_config(
        DEEPSEEK,
        "deepseek_dynamic_k_cache_update_adaptive_budget",
        hardware=RTX_4090,
    )
    candidate, resolution, _ = resolve_config(
        DEEPSEEK,
        "deepseek_dynamic_k_cache_update_direct_all",
        hardware=RTX_4090,
    )

    assert resolution.profiles == (
        "deepseek-v2-lite",
        "deepseek_dynamic_k_cache_update_direct_all",
    )
    assert {
        name for name, value in candidate.items() if value != baseline[name]
    } == {"predictive_segment_direct_active_mode"}
    assert candidate["predictive_segment_direct_active_mode"] == "all"
    assert candidate["prefetch_staging_slots_per_layer"] == 0
    assert candidate["heterogeneous_slots_per_layer"] == 42


def test_qwen_dynamic_k_adaptive_budget_uses_svip_entropy_with_reroute():
    values, resolution, _ = resolve_config(
        QWEN, "qwen_dynamic_k_cache_update_adaptive_budget", hardware=RTX_4090
    )

    assert resolution.profiles == (
        "qwen3-30b-a3b",
        "qwen_dynamic_k_cache_update_adaptive_budget",
    )
    assert values["acceptance_model_free_source"] == "svip_entropy"
    assert values["acceptance_model_free_entropy_gamma"] == pytest.approx(0.2)
    assert values["acceptance_model_free_svip_mode"] == "reroute_entropy"
    assert values["acceptance_model_free_route_kl_scale"] == pytest.approx(1.25)
    assert values["acceptance_model_free_signal_interval"] == 1
    assert values["acceptance_model_free_route_discount"] is True
    assert values["acceptance_model_free_route_source"] == "runtime_cache"
    assert values["predictive_reroute_confidence"] is True
    assert values["draft_tpot_model_free_route_cost_mode"] == "active"
    assert values["draft_tpot_model_free_route_cost_feature"] == "joint_work"
    assert values["predictive_segment_direct_active_mode"] == "off"
    assert values["prefetch_staging_slots_per_layer"] == 2
    assert values["heterogeneous_slots_per_layer"] == 40


@pytest.mark.parametrize(
    ("profile", "mode"),
    (
        ("qwen_dynamic_k_cache_update_direct_empty", "empty"),
        ("qwen_dynamic_k_cache_update_direct_all", "all"),
    ),
)
def test_qwen_direct_active_profiles_are_controlled_variants(profile, mode):
    baseline, _, _ = resolve_config(
        QWEN, "qwen_dynamic_k_cache_update_adaptive_budget", hardware=RTX_4090
    )
    candidate, resolution, _ = resolve_config(
        QWEN, profile, hardware=RTX_4090
    )

    assert resolution.profiles == ("qwen3-30b-a3b", profile)
    differences = {
        name for name, value in candidate.items() if value != baseline[name]
    }
    expected = {"predictive_segment_direct_active_mode"}
    if mode == "all":
        expected.add("prefetch_staging_slots_per_layer")
        expected.add("heterogeneous_slots_per_layer")
        assert candidate["prefetch_staging_slots_per_layer"] == 0
        assert candidate["heterogeneous_slots_per_layer"] == 42
    assert differences == expected
    assert candidate["predictive_segment_direct_active_mode"] == mode


def test_qwen_and_deepseek_dynamic_k_adaptive_profiles_share_cache_pipeline():
    qwen, _, _ = resolve_config(
        QWEN, "qwen_dynamic_k_cache_update_adaptive_budget", hardware=RTX_4090
    )
    deepseek, _, _ = resolve_config(
        DEEPSEEK,
        "deepseek_dynamic_k_cache_update_adaptive_budget",
        hardware=RTX_4090,
    )

    shared_dynamic = tuple(
        name
        for name in SHARED_DYNAMIC_K_ALGORITHM_FIELDS
        if name != "acceptance_model_free_source"
    )
    shared = shared_dynamic + ADAPTIVE_CACHE_UPDATE_FIELDS
    assert {name: qwen[name] for name in shared} == {
        name: deepseek[name] for name in shared
    }
    assert qwen["draft_tpot_min_steps"] == 1
    assert deepseek["draft_tpot_min_steps"] == 3
    assert qwen["max_draft_tokens"] == 9
    assert deepseek["max_draft_tokens"] == 6
    assert qwen["acceptance_model_free_source"] == "svip_entropy"
    assert deepseek["acceptance_model_free_source"] == "online_guarded"
    assert qwen["verify_cuda_graph_bucket_steps"] == list(range(2, 11))
    assert deepseek["verify_cuda_graph_bucket_steps"] == [4, 5, 6, 7]


def test_deepseek_model_free_dynamic_k_experiment_profile_is_explicit_alias():
    values, resolution, _ = resolve_config(
        DEEPSEEK, "deepseek_model_free_dynamic_k", hardware=RTX_4090
    )

    assert resolution.profiles == (
        "deepseek-v2-lite",
        "deepseek_model_free_dynamic_k",
    )
    assert values["max_draft_tokens"] == 9
    assert values["draft_tpot_min_steps"] == 1
    assert values["draft_tpot_stop_rule"] == "model_free_boundary"
    assert values["draft_tpot_cost_model"] == "history"
    assert values["acceptance_predictor_enabled"] is True
    assert values["acceptance_predictor_kind"] == "model_free"
    assert values["acceptance_model_free_source"] == "online_guarded"
    assert values["acceptance_model_free_entropy_gamma"] == 0.2
    assert values["acceptance_model_free_route_discount"] is True
    assert values["acceptance_model_free_route_source"] == "runtime_cache"
    assert values["acceptance_model_free_signal_interval"] == 4
    assert values["acceptance_model_free_online_prior_alpha"] == 0.9
    assert values["acceptance_model_free_online_prior_weight"] == 8.0
    assert values["draft_tpot_stop_margin"] == 0.0
    assert values["draft_tpot_continue_min_improve_ms"] == 0.0
    assert values["draft_tpot_model_free_route_cost_mode"] == "active"
    assert values["draft_tpot_model_free_route_cost_feature"] == "token_work"
    assert values["draft_tpot_verify_model_mode"] == "off"
    assert values["verify_cuda_graph_bucket_steps"] == list(range(2, 11))


@pytest.mark.parametrize(
    ("model", "profile", "source", "min_k", "max_k"),
    (
        (QWEN, "model_free_dynamic_k", "online_guarded", 1, 9),
        (
            DEEPSEEK,
            "deepseek_model_free_dynamic_k",
            "online_guarded",
            1,
            9,
        ),
    ),
)
def test_model_free_experiment_profiles_build_valid_runtime_config(
    model, profile, source, min_k, max_k, monkeypatch
):
    monkeypatch.setattr(
        "nanovllm.config.file_config.detect_hardware", lambda: RTX_4090
    )

    config, resolution = build_config(model, config=profile)

    assert resolution.profiles[-1] == profile
    assert config.acceptance_predictor_enabled is True
    assert config.acceptance_predictor_kind == "model_free"
    assert config.acceptance_model_free_source == source
    assert config.draft_tpot_stop_rule == "model_free_boundary"
    assert config.draft_tpot_model_free_route_cost_feature == "token_work"
    assert config.acceptance_model_free_expert_policy == "global_gate"
    assert config.draft_tpot_min_steps == min_k
    assert config.max_draft_tokens == max_k
    assert min_k + 1 in config.verify_cuda_graph_bucket_steps
    assert max_k + 1 in config.verify_cuda_graph_bucket_steps


@pytest.mark.parametrize(
    ("model", "max_draft_tokens", "verify_buckets"),
    (
        (QWEN, 9, list(range(2, 11))),
        (DEEPSEEK, 6, [4, 5, 6, 7]),
    ),
)
def test_validated_auto_profiles_build_flat_runtime_config(
    model, max_draft_tokens, verify_buckets, monkeypatch
):
    monkeypatch.setattr(
        "nanovllm.config.file_config.detect_hardware", lambda: RTX_4090
    )
    config, resolution = build_config(model, config="auto")

    assert config.inference_mode == "spec"
    assert config.enable_heterogeneous is True
    assert config.enable_speculative is True
    assert config.max_draft_tokens == max_draft_tokens
    assert config.draft_stop_policy == "tpot"
    assert config.draft_tpot_stop_rule == "model_free_boundary"
    assert config.acceptance_predictor_enabled is True
    assert config.acceptance_predictor_kind == "model_free"
    assert config.acceptance_predictor_path == ""
    assert config.draft_tpot_model_free_route_cost_feature == "joint_work"
    assert config.acceptance_model_free_expert_policy == "depth_safe_hedge"
    required_verify_bucket = max_draft_tokens + 1
    assert config.verify_cuda_graph_bucket_steps == verify_buckets
    assert required_verify_bucket in config.verify_cuda_graph_bucket_steps
    assert required_verify_bucket in config.kt_capture_bs
    assert resolution.sources["verify_cuda_graph_bucket_steps"].startswith(
        "profile:"
    )
    assert all(getattr(config, name) is False for name in EXPERIMENT_ONLY_FIELDS)


def test_precedence_override_explicit_profile_auto_and_base(tmp_path):
    profile = tmp_path / "profile.toml"
    profile.write_text(
        """
[profile]
name = "precedence-test"
base = "auto"
model_types = ["qwen3_moe"]
[values]
max_draft_tokens = 6
engine_profile = true
""".strip(),
        encoding="utf-8",
    )
    values, resolution, _ = resolve_config(
        QWEN,
        profile,
        {"max_draft_tokens": 3},
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
    )
    assert values["max_draft_tokens"] == 3
    assert resolution.sources["max_draft_tokens"] == "override"
    assert values["engine_profile"] is True
    assert resolution.sources["engine_profile"] == "profile:precedence-test"
    assert resolution.sources["max_model_len"] == "base"


def test_auto_hardware_mismatch_requires_explicit_generic():
    mismatch = HardwareInfo(("NVIDIA GeForce RTX 3080",), (10.0,))
    with pytest.raises(ValueError, match="config='generic'"):
        resolve_config(QWEN, "auto", hardware=mismatch)
    values, resolution, _ = resolve_config(QWEN, "generic", hardware=mismatch)
    assert resolution.profiles == ()
    assert values["max_model_len"] == 4096


def test_model_applicability_rejects_qwen_predictor_on_deepseek():
    with pytest.raises(ValueError, match="does not apply"):
        resolve_config(
            "/data1/models/DeepSeek-V2-Lite",
            "generic",
            {"acceptance_predictor_enabled": True},
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
        )

    values, _, _ = resolve_config(
        "/data1/models/DeepSeek-V2-Lite",
        "generic",
        {"acceptance_predictor_enabled": False},
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
    )
    assert values["acceptance_predictor_enabled"] is False

    values, _, _ = resolve_config(
        "/data1/models/DeepSeek-V2-Lite",
        "generic",
        {
            "acceptance_predictor_enabled": True,
            "acceptance_predictor_kind": "model_free",
        },
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
    )
    assert values["acceptance_predictor_enabled"] is True
    assert values["acceptance_predictor_kind"] == "model_free"


def test_cli_alias_conflict_and_override(capsys, monkeypatch):
    monkeypatch.setattr(
        "nanovllm.config.file_config.detect_hardware",
        lambda: HardwareInfo(("NVIDIA GeForce RTX 4090",), (23.5,)),
    )
    with pytest.raises(SystemExit):
        parse_and_resolve(
            ["--model", QWEN, "--config", "auto", "--optimized-config", "generic"]
        )
    _, resolution = parse_and_resolve(
        ["--model", QWEN, "--config", "auto", "--max-draft-tokens", "3"]
    )
    assert resolution.values["max_draft_tokens"] == 3
    assert resolution.sources["max_draft_tokens"] == "override"
    dumped = tomllib.loads(dump_effective_config(resolution))
    assert dumped["values"]["max_draft_tokens"] == 3
    assert dumped["sources"]["max_draft_tokens"] == "override"


def test_cli_parses_explicit_per_layer_slots():
    values = ",".join(["32", "36", "40", "42"] * 12)
    _, resolution = parse_and_resolve(
        [
            "--model",
            QWEN,
            "--config",
            "generic",
            "--heterogeneous-slots-per-layer-list",
            values,
        ]
    )
    assert resolution.values["heterogeneous_slots_per_layer_list"] == [
        32,
        36,
        40,
        42,
    ] * 12


def test_unknown_python_override_is_rejected():
    with pytest.raises(TypeError, match="unknown engine configuration override"):
        resolve_config(
            QWEN,
            "generic",
            {"not_an_engine_option": 1},
            hardware=HardwareInfo((), ()),
        )


def test_legacy_mode_flags_remain_accepted_by_python_api():
    config, _ = build_config(
        QWEN,
        config="generic",
        enable_heterogeneous=True,
        enable_speculative=False,
    )
    assert config.inference_mode == "heter"
    assert config.enable_heterogeneous is True


def test_cache_update_experiment_retains_best_baseline_and_enables_causal_confidence(monkeypatch):
    monkeypatch.setattr("nanovllm.config.file_config.detect_hardware", lambda: RTX_4090)
    baseline, _ = build_config(QWEN, config="qwen_best_20260911")
    cyclic, _ = build_config(QWEN, config="qwen_cache_update")
    assert cyclic.predictive_next_segment and cyclic.predictive_reroute_confidence
    assert not baseline.predictive_next_segment and not baseline.predictive_reroute_confidence
    for name in SHARED_DYNAMIC_K_ALGORITHM_FIELDS + CAPACITY_CALIBRATED_FIELDS:
        assert getattr(cyclic, name) == getattr(baseline, name), name
    for name in ("heterogeneous_slots_per_layer", "kt_graph_output_copy", "cuda_readback_mode",
                 "prefetch_metadata_cpu_backend", "verify_defer_segment_metadata"):
        assert getattr(cyclic, name) == getattr(baseline, name), name
