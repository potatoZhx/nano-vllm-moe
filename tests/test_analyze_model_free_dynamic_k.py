import json

import pytest

from scripts.analyze_model_free_dynamic_k import analyze_profile_files


def test_analyzer_uses_only_observable_acceptance_trials(tmp_path):
    profile = tmp_path / "sample.json"
    profile.write_text(
        json.dumps(
            {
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
                                "lookahead_tpot_ms": 25.0,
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
