import json
import tomllib

import pytest

from scripts.calibrate_model_free_dynamic_k import _toml, calibrate


def _profile(path, rounds, *, ratio=0.2):
    traces = []
    for drafted, accepted in rounds:
        traces.append(
            {
                "draft_steps_actual": drafted,
                "sequences": [
                    {"accepted_draft_tokens": accepted}
                ],
            }
        )
    path.write_text(
        json.dumps(
            {
                "spec_step_traces": traces,
                "verify_cost_measurement": {
                    "protocol": {
                        "cache_ratio": ratio,
                        "max_draft_tokens": 9,
                    }
                },
            }
        ),
        encoding="utf-8",
    )


def test_calibrator_uses_observable_prefix_and_emits_profile(tmp_path):
    first = tmp_path / "sample0000.json"
    second = tmp_path / "sample0001.json"
    _profile(first, [(4, 2), (3, 3)])
    _profile(second, [(2, 0), (4, 4)])

    report = calibrate(
        [tmp_path],
        model_family="qwen",
        prior_weight_candidates=[1.0, 2.0, 4.0],
    )

    # Observable trials are accepted prefix plus at most the first rejection:
    # (3 + 3) + (1 + 4) = 11, with nine successes.
    assert report["observable_trial_count"] == 11
    assert report["observable_success_count"] == 9
    assert report["recommended"][
        "acceptance_model_free_online_prior_alpha"
    ] == pytest.approx(9.5 / 12.0)
    assert report["recommended"][
        "acceptance_model_free_signal_interval"
    ] == 3
    assert report["recommended"][
        "draft_tpot_model_free_route_cost_feature"
    ] == "joint_work"
    assert set(report["candidate_scores"]) == {"1", "2", "4"}

    parsed = tomllib.loads(_toml(report, "calibrated-qwen-r20"))
    assert parsed["profile"]["base"] == "auto"
    assert parsed["profile"]["model_types"] == ["qwen3_moe"]
    assert parsed["values"]["acceptance_model_free_expert_policy"] == (
        "depth_safe_hedge"
    )


def test_calibrator_rejects_mixed_cache_ratios(tmp_path):
    _profile(tmp_path / "sample0000.json", [(2, 1)], ratio=0.1)
    _profile(tmp_path / "sample0001.json", [(2, 1)], ratio=0.2)
    with pytest.raises(ValueError, match="one cache ratio"):
        calibrate(
            [tmp_path],
            model_family="deepseek",
            prior_weight_candidates=[1.0],
        )


def test_calibrator_rejects_single_request_leakage(tmp_path):
    _profile(tmp_path / "sample0000.json", [(2, 1)], ratio=0.2)
    with pytest.raises(ValueError, match="at least two request profiles"):
        calibrate(
            [tmp_path],
            model_family="qwen",
            prior_weight_candidates=[1.0],
        )
