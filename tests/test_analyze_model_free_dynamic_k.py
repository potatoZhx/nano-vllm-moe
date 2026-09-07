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
                "spec_step_traces": [
                    {
                        "draft_steps_actual": 6,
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
                            }
                        ],
                        "draft_tpot_costs": [
                            {
                                "lookahead_draft_len": 9,
                                "lookahead_horizon": 3,
                                "forecast_alpha_mean": 0.7,
                                "forecast_alpha_lower_mean": 0.6,
                                "lookahead_tpot_ms": 26.0,
                                "lookahead_tpot_nominal_ms": 25.0,
                                "draft_cost_uncertainty_ms": 0.25,
                                "lookahead_verify_uncertainty_ms": 1.5,
                                "cost_cold_start": 1,
                                "stop_decision": 1,
                            }
                        ],
                    }
                ]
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
    assert result["entropy_factor_mean"] == pytest.approx(0.8)
    assert result["online_alpha_mean"] == pytest.approx(0.85)
    assert result["global_alpha_mean"] == pytest.approx(0.82)
    assert result["global_observation_count_mean"] == 12
    assert result["draft_cost_error_ema_mean_ms"] == pytest.approx(0.25)
    assert result["verify_cost_error_ema_mean_ms"] == pytest.approx(1.5)
    assert result["forecast_alpha_lower_mean"] == pytest.approx(0.6)
    assert result["lookahead_risk_penalty_mean_ms"] == pytest.approx(1.0)
    assert result["cost_cold_start_decision_count"] == 1
