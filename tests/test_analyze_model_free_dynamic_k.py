import json

import pytest

from scripts.analyze_model_free_dynamic_k import analyze_profile_files


def test_analyzer_uses_only_observable_acceptance_trials(tmp_path):
    profile = tmp_path / "sample.json"
    profile.write_text(
        json.dumps(
            {
                "spec_model_free_global_alpha": 0.82,
                "spec_model_free_global_observation_count": 12,
                "spec_draft_tpot_draft_error_ema": 0.25,
                "spec_draft_tpot_verify_error_ema": 1.5,
                "spec_draft_tpot_draft_prediction_bias_ema": -0.05,
                "spec_draft_tpot_verify_prediction_bias_ema": 0.3,
                "spec_draft_tpot_draft_underprediction_error_ema": 0.1,
                "spec_draft_tpot_verify_underprediction_error_ema": 0.8,
                "model_cpu_route_ratio": 0.7,
                "model_cpu_weight_mass_ratio": 0.4,
                "model_realized_cpu_expert_count": 12.5,
                "model_pre_transfer_cache_miss": 8.0,
                "model_prefetch_submit_count": 10,
                "model_prefetch_completed_count": 9,
                "model_prefetch_late_count": 1,
                "model_prefetch_consumed_count": 15,
                "model_verify_call_records": [
                    {
                        "call_index": 0,
                        "token_count": 7,
                        "metadata_available": True,
                        "metadata_pre_transfer_active_count_sum": 100.0,
                        "metadata_cpu_routes_sum": 30.0,
                        "total_ms": 50.0,
                    }
                ],
                "spec_step_traces": [
                    {
                        "draft_steps_actual": 6,
                        "draft_call_ms": [8.0, 16.0],
                        "draft_cost_prediction_ms": [10.0, 12.0],
                        "draft_cost_prediction_observation_count": [0, 1],
                        "verify_token_count": 7,
                        "verify_accept_ready_ms": 50.0,
                        "verify_history_cost_prediction_ms": 40.0,
                        "verify_history_cost_observation_count": 1,
                        "model_free_route_cost_base_prediction_ms": 40.0,
                        "model_free_route_cost_shadow_prediction_ms": 45.0,
                        "model_free_route_cost_shadow_correction_ms": 5.0,
                        "model_free_route_cost_feature": 2.8,
                        "model_free_route_cost_feature_mode": "token_work",
                        "model_free_route_cost_slope_ms_per_feature": 0.4,
                        "model_free_route_cost_accuracy_gate_before_outcome": True,
                        "model_free_route_cost_accuracy_gate_after_outcome": False,
                        "model_free_route_cost_snapshot": {
                            "cpu_ratio": 0.35,
                            "weighted_cpu_ratio": 0.4,
                            "unique_miss_ratio": 0.5,
                            "reroute_overlap": 0.6,
                            "signal_age": 1.0,
                            "reroute_age": 2.0,
                        },
                        "model_free_route_cost_ensemble_predictions_ms": {
                            "base": 40.0,
                            "weighted_cpu_work": 45.0,
                        },
                        "model_free_route_cost_ensemble_weights": {
                            "base": 0.25,
                            "weighted_cpu_work": 0.75,
                        },
                        "sequences": [
                            {
                                "accepted_draft_tokens": 2,
                                "predicted_alpha": [0.9, 0.8, 0.7, 0.6],
                                "predicted_alpha_steps": [1, 2, 3, 4],
                                "model_free_entropy_lower_bound": [0.9] * 4,
                                "model_free_entropy_factor": [0.8] * 4,
                                "model_free_route_overlap": [0.6] * 4,
                                "model_free_route_factor": [1.0] * 4,
                                "model_free_online_alpha": [0.85] * 4,
                                "model_free_acceptance_online_alpha": [
                                    0.85,
                                    0.85,
                                    0.85,
                                    0.85,
                                ],
                                "model_free_acceptance_logits_alpha": [
                                    0.95,
                                    0.9,
                                    0.8,
                                    0.7,
                                ],
                                "model_free_acceptance_logits_accuracy_gate": [
                                    True,
                                    False,
                                    True,
                                    True,
                                ],
                                "model_free_acceptance_base_alpha": [
                                    0.95,
                                    0.9,
                                    0.8,
                                    0.7,
                                ],
                                "model_free_acceptance_route_alpha": [
                                    0.75,
                                    0.7,
                                    0.6,
                                    0.5,
                                ],
                                "model_free_acceptance_route_accuracy_gate": [
                                    True,
                                    False,
                                    True,
                                    True,
                                ],
                                "model_free_acceptance_route_signal": [
                                    True,
                                    False,
                                    True,
                                    True,
                                ],
                                "model_free_runtime_route_weighted_cpu_ratio": [
                                    0.4,
                                    0.4,
                                ],
                                "model_free_runtime_route_cpu_ratio": [
                                    0.35,
                                    0.3,
                                ],
                                "model_free_runtime_route_unique_miss_ratio": [
                                    0.5,
                                    0.45,
                                ],
                                "model_free_runtime_route_unique_miss_count": [
                                    8.0,
                                    7.0,
                                ],
                                "model_free_runtime_route_signal_step": [9, 10],
                                "model_free_runtime_route_observation_step": [
                                    10,
                                    11,
                                ],
                            }
                        ],
                        "draft_tpot_costs": [
                            {
                                "lookahead_draft_len": 9,
                                "lookahead_horizon": 3,
                                "lookahead_global_candidate_count": 4,
                                "lookahead_global_nominal_tpot_ms": 25.0,
                                "forecast_alpha_mean": 0.7,
                                "forecast_alpha_lower_mean": 0.6,
                                "forecast_alpha_action_mean": 0.68,
                                "forecast_optimism_bias": 0.02,
                                "lookahead_tpot_ms": 26.0,
                                "lookahead_tpot_nominal_ms": 25.0,
                                "draft_cost_uncertainty_ms": 0.25,
                                "lookahead_verify_uncertainty_ms": 1.5,
                                "route_cost_action_enabled": 1.0,
                                "route_cost_signal_available": 1.0,
                                "route_cost_accuracy_gate": 1.0,
                                "route_cost_active_correction_ms": 5.0,
                                "route_cost_lookahead_active_correction_ms": 7.0,
                                "cost_cold_start": 1,
                                "stop_decision": 1,
                            }
                        ],
                    }
                ],
                "spec_draft_tpot_verify_observation_count_by_len": {
                    "7": 3,
                },
            }
        ),
        encoding="utf-8",
    )

    result = analyze_profile_files([profile])

    assert result["draft_k_histogram"] == {"6": 1}
    assert result["observed_acceptance_trial_count"] == 3
    assert result["observed_acceptance_mean"] == pytest.approx(2 / 3)
    assert result["observed_prediction_mean"] == pytest.approx(0.8)
    assert result["observed_prediction_minus_outcome"] == pytest.approx(
        0.8 - 2 / 3
    )
    assert result["boundary_stop_count"] == 1
    assert result["global_lookahead_decision_count"] == 1
    assert result["local_hump_crossing_count"] == 0
    assert result["lookahead_target_histogram"] == {"9": 1}
    assert result["entropy_factor_mean"] == pytest.approx(0.8)
    assert result["online_alpha_mean"] == pytest.approx(0.85)
    assert result["global_alpha_mean"] == pytest.approx(0.82)
    assert result["global_observation_count_mean"] == 12
    assert result["draft_cost_error_ema_mean_ms"] == pytest.approx(0.25)
    assert result["verify_cost_error_ema_mean_ms"] == pytest.approx(1.5)
    assert result[
        "draft_cost_prediction_bias_ema_mean_ms"
    ] == pytest.approx(-0.05)
    assert result[
        "verify_cost_prediction_bias_ema_mean_ms"
    ] == pytest.approx(0.3)
    assert result[
        "draft_cost_underprediction_error_ema_mean_ms"
    ] == pytest.approx(0.1)
    assert result[
        "verify_cost_underprediction_error_ema_mean_ms"
    ] == pytest.approx(0.8)
    assert result["cpu_route_ratio_mean"] == pytest.approx(0.7)
    assert result["cpu_weight_mass_ratio_mean"] == pytest.approx(0.4)
    assert result["realized_cpu_expert_count_mean"] == pytest.approx(12.5)
    assert result["pre_transfer_cache_miss_mean"] == pytest.approx(8.0)
    assert result["prefetch_completion_ratio_mean"] == pytest.approx(0.9)
    assert result["prefetch_late_ratio_mean"] == pytest.approx(0.1)
    assert result["prefetch_consumed_per_submit_mean"] == pytest.approx(1.5)
    assert result["forecast_alpha_lower_mean"] == pytest.approx(0.6)
    assert result["forecast_alpha_action_mean"] == pytest.approx(0.68)
    assert result["forecast_optimism_bias_mean"] == pytest.approx(0.02)
    assert result["lookahead_risk_penalty_mean_ms"] == pytest.approx(1.0)
    assert result["cost_cold_start_decision_count"] == 1
    acceptance = result["acceptance_predictor_accuracy"]
    assert acceptance["count"] == 3
    assert acceptance["bias"] == pytest.approx(0.8 - 2 / 3)
    assert acceptance["mae"] == pytest.approx(1 / 3)
    assert acceptance["brier_score"] == pytest.approx(0.18)
    assert acceptance["expected_calibration_error"] == pytest.approx(1 / 3)
    assert acceptance["by_depth"]["3"]["bias"] == pytest.approx(0.7)
    acceptance_experts = result["acceptance_expert_accuracy"]
    assert acceptance_experts["online"]["count"] == 2
    assert acceptance_experts["online"]["mae"] == pytest.approx(0.5)
    assert acceptance_experts["logits"]["mae"] == pytest.approx(0.425)
    assert acceptance_experts["logits_active_action"] == {
        "signal_count": 3,
        "accuracy_gate_pass_count": 3,
        "gate_pass_rate": pytest.approx(1.0),
    }
    assert acceptance_experts["base"]["count"] == 2
    assert acceptance_experts["base"]["mae"] == pytest.approx(0.425)
    assert acceptance_experts["route"]["mae"] == pytest.approx(0.425)
    assert acceptance_experts["active_action"] == {
        "signal_count": 3,
        "accuracy_gate_pass_count": 3,
        "gate_pass_rate": pytest.approx(1.0),
    }
    cost = result["cost_model_accuracy"]
    assert cost["draft_all"]["count"] == 2
    assert cost["draft_all"]["bias"] == pytest.approx(-1.0)
    assert cost["draft_all"]["mae"] == pytest.approx(3.0)
    assert cost["draft_warm"]["count"] == 1
    assert cost["draft_warm"]["mae"] == pytest.approx(4.0)
    assert cost["verify_all"]["bias"] == pytest.approx(-10.0)
    assert cost["verify_all"]["mae"] == pytest.approx(10.0)
    assert cost["verify_all"]["mape"] == pytest.approx(0.2)
    route_cost = cost["route_conditioned_shadow"]
    assert route_cost["base"]["mae"] == pytest.approx(10.0)
    assert route_cost["route_conditioned"]["mae"] == pytest.approx(5.0)
    assert route_cost["correction_mean_ms"] == pytest.approx(5.0)
    assert route_cost["feature_mode_counts"] == {"token_work": 1}
    assert route_cost["feature_mean"] == pytest.approx(2.8)
    assert route_cost["slope_ms_per_feature_mean"] == pytest.approx(0.4)
    assert route_cost["joint_signal_mean"]["reroute_overlap"] == pytest.approx(0.6)
    assert route_cost["paired_fallback"]["gate_before_rate"] == pytest.approx(1.0)
    assert route_cost["paired_fallback"]["gate_after_rate"] == pytest.approx(0.0)
    assert route_cost["ensemble_expert_accuracy"]["weighted_cpu_work"][
        "mae"
    ] == pytest.approx(5.0)
    assert route_cost["ensemble_expert_accuracy"]["weighted_cpu_work"][
        "weight_mean"
    ] == pytest.approx(0.75)
    assert route_cost["active_action"] == {
        "decision_count": 1,
        "signal_count": 1,
        "accuracy_gate_pass_count": 1,
        "applied_correction_mean_ms": pytest.approx(5.0),
        "applied_correction_abs_mean_ms": pytest.approx(5.0),
        "applied_lookahead_correction_mean_ms": pytest.approx(7.0),
        "applied_lookahead_correction_abs_mean_ms": pytest.approx(7.0),
    }
    assert cost["verify_by_token_count"]["7"]["count"] == 1
    assert cost["observed_verify_bucket_counts"] == {"7": 3}
    route = result["route_workload_accuracy"]
    assert route["cpu_route_ratio"]["count"] == 1
    assert route["cpu_route_ratio"]["prediction_mean"] == pytest.approx(0.4)
    assert route["cpu_route_ratio"]["outcome_mean"] == pytest.approx(0.3)
    assert route["gpu_route_ratio"]["bias"] == pytest.approx(-0.1)
    assert route["by_verify_token_count"]["7"]["mae"] == pytest.approx(0.1)
    alignment = route["runtime_signal_alignment"]
    assert alignment["available_round_ratio"] == pytest.approx(1.0)
    assert alignment["aligned_round_ratio"] == pytest.approx(1.0)
    assert alignment["aligned_signal_count"] == 1
    assert alignment["signal_age_steps_mean"] == pytest.approx(1.0)
    aligned = route["aligned_proxies"]
    assert aligned["weighted_route_mass"]["cpu_route_ratio"]["mae"] == (
        pytest.approx(0.1)
    )
    assert aligned["activation_route_count"]["cpu_route_ratio"]["mae"] == (
        pytest.approx(0.0)
    )
    assert aligned["unique_expert_ratio"]["cpu_route_ratio"]["mae"] == (
        pytest.approx(0.15)
    )
