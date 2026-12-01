import json

import pytest

from scripts.analyze_model_free_route_cost_features import (
    analyze_profile_files,
)


def test_route_cost_feature_replay_is_request_local_and_prequential(tmp_path):
    for sample_index in range(2):
        profile = tmp_path / f"sample{sample_index:04d}.json"
        profile.write_text(
            json.dumps(
                {
                    "spec_step_traces": [
                        {
                            "draft_steps_actual": draft_len,
                            "verify_token_count": draft_len + 1,
                            "verify_accept_ready_ms": outcome,
                            "model_free_route_cost_proxy": proxy,
                            "model_free_route_cost_base_prediction_ms": 10.0,
                        }
                        for draft_len, proxy, outcome in (
                            (1, 0.50, 8.0),
                            (2, 0.50, 9.0),
                            (3, 0.50, 10.0),
                            (4, 0.50, 11.0),
                            (5, 0.50, 12.0),
                        )
                    ]
                }
            )
        )

    result = analyze_profile_files([tmp_path], prior_weight=0.0)

    assert result["profile_file_count"] == 2
    assert result["aligned_event_count"] == 10
    ratio = result["features"]["ratio"]
    token_work = result["features"]["token_work"]
    # Every request starts cold: the first event of both files falls back.
    assert ratio["active_gate_pass_count"] == 4
    assert token_work["active_gate_pass_count"] == 8
    assert token_work["active"]["mae_ms"] < ratio["active"]["mae_ms"]
    assert result["token_work_active_mae_delta_vs_ratio_pct"] < 0.0


def test_route_cost_feature_replay_ignores_unaligned_traces(tmp_path):
    profile = tmp_path / "sample0000.json"
    profile.write_text(
        json.dumps(
            {
                "spec_step_traces": [
                    {
                        "verify_token_count": 2,
                        "verify_accept_ready_ms": 10.0,
                        "model_free_route_cost_base_prediction_ms": 9.0,
                    }
                ]
            }
        )
    )

    result = analyze_profile_files([profile])

    assert result["trace_count"] == 1
    assert result["aligned_event_count"] == 0
    assert result["features"]["ratio"]["base"]["mae_ms"] is None
    assert result["features"]["token_work"]["base"]["mae_ms"] is None
