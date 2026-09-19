from dataclasses import fields
import pytest
import json

from benchmarks.eval_tpot.cases import build_cases
from benchmarks.eval_tpot.config import (
    TRANSFER_AWARE_V3_ARTIFACT,
    configure_optimized_env,
    parse_args,
)
from benchmarks.eval_tpot.runtime import build_llm_kwargs
from nanovllm.config import Config


def test_parse_args_resolves_preset_and_manual_overrides(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--request-mode",
            "per_layer_slots",
            "--optimized-config",
            "k6_decode",
            "--cache-ratios",
            "0.075",
            "--verify-cuda-graph-bucket-steps",
            "3,4,5,6,7",
            "--cpu-expert-pin-memory",
            "false",
            "--kt-threadpool-count",
            "2",
            "--kt-numa-nodes",
            "0,1",
        ]
    )

    case = build_cases(args)[0]
    assert case["cache_ratio"] == 0.075
    assert case["max_draft_tokens"] == 6
    assert args.decode_driver == "generate"
    assert args.cpu_expert_pin_memory is False
    assert args._optimized_config_applied["manual_overrides"]["cache_ratios"] == "0.075"


def test_parse_args_accepts_ktransformers_sampling_filters(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--top-k",
            "20",
            "--top-p",
            "0.95",
        ]
    )

    assert args.top_k == 20
    assert args.top_p == 0.95


def test_default_optimized_config_is_validated_k6_decode(tmp_path):
    args = parse_args(["--output-dir", str(tmp_path)])

    assert args.optimized_config == "k6_decode"
    assert args.max_draft_tokens_values == "6"
    assert args.cache_ratios == "0.3125"
    assert args.draft_stop_policy == "none"
    assert args.acceptance_predictor_enabled is False
    assert args.kt_num_threads == 16
    assert args.kt_direct_backend == "avx2_bf16"
    assert args.decode_driver == "generate"
    assert args.fused_cache_lut_updates is True
    assert args.predictive_phase1_budget == 2
    assert args.predictive_phase1_recent_verify is True
    assert args._acceptance_predictor_resolution["effective"] is False
    env = configure_optimized_env(args)
    assert env["NANOVLLM_GROUPED_GEMM_FIXED_QWEN3"] == "1"


def test_model_free_boundary_preset_needs_no_checkpoint(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k9_model_free_boundary",
        ]
    )

    assert args.max_draft_tokens_values == "9"
    assert args.draft_tpot_min_steps == 1
    assert args.draft_tpot_stop_rule == "model_free_boundary"
    assert args.draft_tpot_cost_model == "history"
    assert args.draft_tpot_model_free_forecast_window == 3
    assert args.acceptance_predictor_enabled is True
    assert args.acceptance_predictor_kind == "model_free"
    assert args.acceptance_predictor_path == ""
    assert args.acceptance_model_free_source == "online_guarded"
    assert args.acceptance_model_free_entropy_gamma == 0.2
    assert args.acceptance_model_free_route_discount is True
    assert args.draft_tpot_continue_min_improve_ms == 0.0
    assert args.acceptance_model_free_route_floor == 0.5
    assert args.acceptance_model_free_route_source == "runtime_cache"
    assert args.acceptance_model_free_signal_interval == 4
    assert args.draft_tpot_model_free_route_cost_mode == "active"
    assert args.draft_tpot_model_free_route_cost_feature == "token_work"
    assert args.draft_tpot_verify_model_mode == "off"
    assert args.warmup_verify_buckets is False
    env = configure_optimized_env(args)
    assert env["NANOVLLM_GROUPED_GEMM_FIXED_QWEN3"] == "1"
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=128)
    assert kwargs["acceptance_model_free_route_floor"] == 0.5
    assert kwargs["acceptance_model_free_route_source"] == "runtime_cache"
    assert kwargs["acceptance_model_free_signal_interval"] == 4
    assert kwargs["draft_tpot_model_free_route_cost_mode"] == "active"
    assert kwargs["draft_tpot_model_free_route_cost_feature"] == "token_work"
    assert kwargs["draft_tpot_model_free_forecast_window"] == 3
    assert not set(kwargs) - {field.name for field in fields(Config)}


def test_model_free_route_cost_can_be_enabled_without_model_artifact(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k9_model_free_boundary",
            "--draft-tpot-model-free-route-cost-mode",
            "active",
        ]
    )

    assert args.draft_tpot_model_free_route_cost_mode == "active"
    assert args.draft_tpot_model_free_route_cost_feature == "token_work"
    assert args.draft_tpot_verify_model_mode == "off"
    assert args.acceptance_predictor_path == ""
    kwargs = build_llm_kwargs(
        args, build_cases(args)[0], 0, num_experts=128
    )
    assert kwargs["draft_tpot_model_free_route_cost_mode"] == "active"
    assert kwargs["draft_tpot_model_free_route_cost_feature"] == "token_work"
    assert not set(kwargs) - {field.name for field in fields(Config)}


def test_verify_bucket_warmup_is_explicitly_opt_in(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k9_model_free_boundary",
            "--warmup-verify-buckets",
            "true",
        ]
    )

    assert args.warmup_verify_buckets is True


def test_model_free_boundary_rejects_non_boundary_min_k(tmp_path):
    with pytest.raises(ValueError, match="fill exact verify buckets"):
        parse_args(
            [
                "--output-dir",
                str(tmp_path),
                "--optimized-config",
                "k9_model_free_boundary",
                "--draft-tpot-min-steps",
                "3",
                "--verify-cuda-graph-bucket-steps",
                "2,3,5,7,10",
            ]
        )


def test_k12_transfer_step_allows_fused_cache_lut_fallback(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k12_transfer_step",
            "--fused-cache-lut-updates",
            "false",
        ]
    )

    assert args.fused_cache_lut_updates is False
    assert (
        args._optimized_config_applied["manual_overrides"][
            "fused_cache_lut_updates"
        ]
        is False
    )


def test_k12_transfer_step_allows_phase1_policy_fallback(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k12_transfer_step",
            "--predictive-phase1-budget",
            "4",
            "--predictive-phase1-recent-verify",
            "false",
        ]
    )

    assert args.predictive_phase1_budget == 4
    assert args.predictive_phase1_recent_verify is False
    assert args._optimized_config_applied["manual_overrides"] == {
        "predictive_phase1_budget": 4,
        "predictive_phase1_recent_verify": False,
    }


def test_deepseek_fixed_k4_preset_enables_prefetch_without_predictor(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "deepseek_v2_lite_fixed_k4",
        ]
    )

    assert args.cache_ratios == "0.65625"
    assert args.max_draft_tokens_values == "4"
    assert args.allocation_modes == "uniform"
    assert args.profile_artifact == ""
    assert args.slot_profile_csv == ""
    assert args.spec_enable_prefetch is True
    assert args.predictive_phase1_budget == 4
    assert args.verify_prefetch_max_per_boundary == 4
    assert args.draft_reroute_policy == "round_robin"
    assert args.draft_stop_policy == "none"
    assert args.acceptance_predictor_enabled is False
    assert args.verify_cuda_graph_bucket_steps == "5"
    assert args.temperature == 0.8
    assert args.acceptance_strategy == "standard_sampling"
    assert args.fused_cache_lut_updates is True
    assert (
        args._optimized_config_applied["applied"][
            "fused_cache_lut_updates"
        ]
        is True
    )


def test_deepseek_dynamic_k_direct_preset_matches_default_runtime(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "deepseek_v2_lite_dynamic_k_direct",
        ]
    )

    assert args.cache_ratios == "0.65625"
    assert args.max_draft_tokens_values == "6"
    assert args.segment_sizes == "12"
    assert args.draft_prefetch_segment_size == 9
    assert args.prefetch_staging_slots_per_layer == 0
    assert args.prefetch_max_inflight == 32
    assert args.prefetch_step_budget == 24
    assert args.draft_prefetch_max_per_boundary == 2
    assert args.verify_prefetch_max_per_boundary == 24
    assert args.draft_tpot_min_steps == 3
    assert args.draft_tpot_stop_rule == "model_free_boundary"
    assert args.draft_tpot_cost_model == "history"
    assert args.acceptance_predictor_enabled is True
    assert args.acceptance_predictor_kind == "model_free"
    assert args.acceptance_model_free_source == "online_guarded"
    assert args.acceptance_model_free_route_source == "runtime_cache"
    assert args.acceptance_model_free_signal_interval == 3
    assert args.draft_tpot_model_free_route_cost_mode == "active"
    assert args.draft_tpot_model_free_route_cost_feature == "joint_work"
    assert args.acceptance_model_free_online_prior_alpha == pytest.approx(
        0.9286649214659686
    )
    assert args.acceptance_model_free_online_prior_weight == 32.0
    assert args.acceptance_model_free_expert_policy == "depth_safe_hedge"
    assert args.kt_single_weight is False
    assert args.verify_cuda_graph_bucket_steps == "4,5,6,7"
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=64)
    assert kwargs["draft_prefetch_segment_size"] == 9
    assert kwargs["verify_prefetch_segment_size"] == 12
    assert kwargs["prefetch_max_inflight"] == 32
    assert kwargs["prefetch_step_budget"] == 24
    assert kwargs["draft_prefetch_max_per_boundary"] == 2
    assert kwargs["verify_prefetch_max_per_boundary"] == 24
    assert kwargs["kt_single_weight"] is False


def test_deepseek_model_free_k6_preset_uses_all_exact_boundaries(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "deepseek_v2_lite_model_free_k6",
        ]
    )

    assert args.cache_ratios == "0.65625"
    assert args.max_draft_tokens_values == "6"
    assert args.draft_tpot_min_steps == 1
    assert args.draft_tpot_stop_rule == "model_free_boundary"
    assert args.draft_tpot_cost_model == "history"
    assert args.acceptance_predictor_enabled is True
    assert args.acceptance_predictor_kind == "model_free"
    assert args.acceptance_predictor_path == ""
    assert args.acceptance_model_free_source == "online_guarded"
    assert args.acceptance_model_free_entropy_gamma == 0.2
    assert args.acceptance_model_free_route_discount is True
    assert args.acceptance_model_free_route_source == "runtime_cache"
    assert args.acceptance_model_free_signal_interval == 4
    assert args.draft_tpot_model_free_route_cost_mode == "active"
    assert args.draft_tpot_model_free_route_cost_feature == "ratio"
    assert args.draft_tpot_stop_margin == 0.0
    assert args.acceptance_model_free_online_prior_alpha == 0.9
    assert args.acceptance_model_free_online_prior_weight == 8.0
    assert args.draft_tpot_continue_min_improve_ms == 0.0
    assert args.verify_cuda_graph_bucket_steps == "2,3,4,5,6,7"
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=64)
    assert kwargs["max_draft_tokens"] == 6
    assert kwargs["acceptance_predictor_kind"] == "model_free"
    assert kwargs["acceptance_model_free_source"] == "online_guarded"
    assert kwargs["acceptance_model_free_route_source"] == "runtime_cache"
    assert kwargs["acceptance_model_free_signal_interval"] == 4
    assert kwargs["draft_tpot_model_free_route_cost_mode"] == "active"
    assert kwargs["draft_tpot_model_free_route_cost_feature"] == "ratio"
    assert kwargs["verify_cuda_graph_bucket_steps"] == [2, 3, 4, 5, 6, 7]
    assert not set(kwargs) - {field.name for field in fields(Config)}


def test_deepseek_model_free_k9_preset_matches_shared_action_space(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "deepseek_v2_lite_model_free_k9",
        ]
    )

    assert args.max_draft_tokens_values == "9"
    assert args.verify_cuda_graph_bucket_steps == "2,3,4,5,6,7,8,9,10"
    assert args.acceptance_model_free_source == "online_guarded"
    assert args.draft_tpot_model_free_route_cost_mode == "active"
    assert args.draft_tpot_model_free_route_cost_feature == "token_work"
    kwargs = build_llm_kwargs(args, build_cases(args)[0], 0, num_experts=64)
    assert kwargs["max_draft_tokens"] == 9
    assert kwargs["verify_cuda_graph_bucket_steps"] == list(range(2, 11))
    assert not set(kwargs) - {field.name for field in fields(Config)}


def test_qwen_transfer_aware_draft_accepts_existing_explicit_artifact(tmp_path):
    model_dir = tmp_path / "qwen"
    model_dir.mkdir()
    (model_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3_moe"}), encoding="utf-8"
    )
    custom_artifact = tmp_path / "custom_verify_cost.json"
    custom_artifact.write_text("{}", encoding="utf-8")

    args = parse_args(
        [
            "--output-dir",
            str(tmp_path / "out"),
            "--optimized-config",
            "k12_transfer_step",
            "--model-path",
            str(model_dir),
            "--draft-tpot-verify-model-path",
            str(custom_artifact),
        ]
    )
    assert args.draft_tpot_verify_model_path == str(custom_artifact)


def test_k3_3080_preset_encodes_measured_low_latency_topology(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k3_3080",
        ]
    )

    assert args.cache_ratios == "0.075"
    assert args.max_draft_tokens_values == "3"
    assert args.verify_cuda_graph_bucket_steps == "4"
    assert args.kt_direct_backend == "llamafile_bf16"
    assert args.kt_num_threads == 16
    assert args.kt_threadpool_count == 2
    assert args.kt_numa_nodes == "0,1"
    assert args.cpu_expert_pin_memory is False
    assert args.gpu_memory_utilization == 0.996


def test_k1_f16_3080_preset_encodes_measured_tpot_optimum(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k1_f16_3080",
        ]
    )

    assert args.cache_ratios == "0.09375"
    assert args.max_draft_tokens_values == "1"
    assert args.segment_sizes == "16"
    assert args.verify_prefetch_max_per_boundary == 2
    assert args.prefetch_staging_slots_per_layer == 0
    assert args.verify_cuda_graph_bucket_steps == "2"
    assert args.kt_direct_backend == "llamafile_f16"
    assert args.kt_capture_bs == "1,2,4,8,16,32"
    assert args.kt_num_threads == 16
    assert args.kt_threadpool_count == 2
    assert args.kt_numa_nodes == "0,1"
    assert args.draft_stop_policy == "none"
    assert args.acceptance_predictor_enabled is False
    assert args.cpu_expert_pin_memory is False
    assert args.gpu_memory_utilization == 0.996
    assert args.warmup_model_tokens == 1024

    env = configure_optimized_env(args)
    assert env["NANOVLLM_GROUPED_GEMM_FIXED_QWEN3"] == "1"


def test_manual_warmup_model_tokens_override_preset(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k1_f16_3080",
            "--warmup-model-tokens",
            "2048",
        ]
    )

    assert args.warmup_model_tokens == 2048
    assert args._optimized_config_applied["manual_overrides"]["warmup_model_tokens"] == 2048


def test_k2_dynamic_f16_3080_preset_retains_best_dynamic_policy(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k2_dynamic_f16_3080",
        ]
    )

    assert args.max_draft_tokens_values == "2"
    assert args.draft_stop_policy == "tpot"
    assert args.draft_tpot_td_ms == 97.0
    assert args.draft_tpot_tv_ms == 100.0
    assert args.draft_tpot_min_steps == 1
    assert args.draft_tpot_stop_rule == "first_increase"
    assert args.acceptance_predictor_enabled is True
    assert args.verify_cuda_graph_bucket_steps == "2,3"
    assert args.gpu_memory_utilization == 0.97
    assert args.warmup_model_tokens == 1024

    env = configure_optimized_env(args)
    assert env["NANOVLLM_GROUPED_GEMM_FIXED_QWEN3"] == "1"


def test_dynamic_preset_costs_can_be_overridden_explicitly(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k2_dynamic_f16_3080",
            "--draft-tpot-td-ms",
            "95",
        ]
    )

    assert args.draft_tpot_td_ms == 95.0
    assert args._optimized_config_applied["manual_overrides"]["draft_tpot_td_ms"] == 95.0


def test_active14_dynamic_preset_retains_workload_sized_tpot_optimum(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k2_dynamic_f16_3080_active14",
        ]
    )

    assert args.cache_ratios == "0.109375"
    assert args.max_draft_tokens_values == "2"
    assert args.draft_stop_policy == "tpot"
    assert args.draft_tpot_td_ms == 97.0
    assert args.draft_tpot_tv_ms == 100.0
    assert args.acceptance_predictor_enabled is True
    assert args.verify_cuda_graph_bucket_steps == "2,3"
    assert args.gpu_memory_utilization == 0.98
    assert args.warmup_model_tokens == 1024

    env = configure_optimized_env(args)
    assert env["NANOVLLM_GROUPED_GEMM_FIXED_QWEN3"] == "1"


def test_parse_args_auto_completes_fixed_k_verify_bucket(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k6_decode",
            "--verify-cuda-graph-bucket-steps",
            "3,4,5,6",
        ]
    )
    assert args._requested_verify_cuda_graph_bucket_steps == [3, 4, 5, 6]
    assert args.verify_cuda_graph_bucket_steps == "3,4,5,6,7"


def test_parse_args_explicit_bucket_override_can_allow_fallback(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--optimized-config",
            "k6_decode",
            "--verify-cuda-graph-auto-complete",
            "false",
            "--verify-cuda-graph-bucket-steps",
            "3,4,5,6",
        ]
    )
    assert args.verify_cuda_graph_auto_complete is False
    assert args.verify_cuda_graph_bucket_steps == "3,4,5,6"


def test_parse_args_requires_total_verify_rows_for_true_batch(tmp_path):
    try:
        parse_args(
            [
                "--output-dir",
                str(tmp_path),
                "--optimized-config",
                "k6_decode",
                "--batch-size",
                "3",
                "--verify-cuda-graph-bucket-steps",
                "7,14,20",
            ]
        )
    except ValueError as error:
        assert "requires a bucket >= 21" in str(error)
    else:
        raise AssertionError("batch verify buckets must cover all packed rows")


def test_profile_mode_implications_are_resolved_in_one_parse_step(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--latency-breakdown-profile",
            "true",
        ]
    )

    assert args.collect_profile is True
    assert args.engine_profile is True
    assert args.engine_profile_cuda_sync is False
    assert args.save_profile_json is True


def test_llm_kwargs_match_config_schema_and_preserve_topology(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--request-mode",
            "per_layer_slots",
            "--optimized-config",
            "k6_decode",
            "--cache-ratios",
            "0.075",
            "--cpu-expert-pin-memory",
            "false",
            "--kt-num-threads",
            "16",
            "--kt-threadpool-count",
            "2",
            "--kt-numa-nodes",
            "0,1",
            "--batch-size",
            "3",
            "--verify-cuda-graph-bucket-steps",
            "7,14,21",
            "--fused-cache-lut-updates",
            "true",
        ]
    )
    case = build_cases(args)[0]

    kwargs = build_llm_kwargs(args, case, 3, num_experts=128)

    config_fields = {field.name for field in fields(Config)}
    assert not set(kwargs) - config_fields
    assert kwargs["dist_port"] == args.dist_port_base + 3
    assert kwargs["heterogeneous_slots_per_layer"] == 10
    assert kwargs["cpu_expert_pin_memory"] is False
    assert kwargs["kt_num_threads"] == 16
    assert kwargs["kt_threadpool_count"] == 2
    assert kwargs["kt_numa_nodes"] == [0, 1]
    assert kwargs["max_num_seqs"] == 3
    assert kwargs["fused_cache_lut_updates"] is True
    assert kwargs["device_lut_scalar_copy"] is False
    assert kwargs["batch_deferred_publish"] is False
    assert kwargs["verify_compact_gpu_routes"] is False
    assert kwargs["verify_all_cpu_experts"] is False
    assert kwargs["verify_graph_segment_size_override"] == 0
    assert kwargs["verify_metadata_segment_size"] == 0
    assert kwargs["predictive_phase1_recent_verify"] is True


def test_llm_kwargs_accept_explicit_per_layer_slots(tmp_path):
    explicit = ",".join(["32", "36", "40", "42"] * 12)
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--request-mode",
            "per_layer_slots",
            "--optimized-config",
            "none",
            "--allocation-modes",
            "uniform",
            "--heterogeneous-slots-per-layer-list",
            explicit,
        ]
    )
    case = build_cases(args)[0]
    kwargs = build_llm_kwargs(args, case, 0, num_experts=128)
    assert kwargs["heterogeneous_slots_per_layer_list"] == [32, 36, 40, 42] * 12


def test_eval_cli_rejects_explicit_slots_with_profile_allocation(tmp_path):
    with pytest.raises(ValueError, match="requires --allocation-modes=uniform"):
        parse_args(
            [
                "--output-dir",
                str(tmp_path),
                "--heterogeneous-slots-per-layer-list",
                ",".join(["32"] * 48),
            ]
        )


def test_llm_kwargs_keep_every_verify_bucket_buffer_persistent(tmp_path):
    args = parse_args(
        [
            "--output-dir",
            str(tmp_path),
            "--request-mode",
            "per_layer_slots",
            "--optimized-config",
            "k6_decode",
            "--verify-cuda-graph-bucket-steps",
            "3,4,5,6,7",
            "--kt-capture-bs",
            "1,2,4,8",
        ]
    )
    case = build_cases(args)[0]

    kwargs = build_llm_kwargs(args, case, 0, num_experts=128)

    assert kwargs["kt_capture_bs"] == [1, 2, 3, 4, 5, 6, 7, 8]
