import json

from scripts.calibrate_model_free_dynamic_k_matrix import calibrate_matrix


def _profile(path, *, ratio, dynamic=True):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "spec_step_traces": [
                    {
                        "draft_steps_actual": 3,
                        "sequences": [{"accepted_draft_tokens": 2}],
                    }
                ],
                "verify_cost_measurement": {
                    "case": {
                        "optimized_config": "k9_model_free_boundary",
                        "acceptance_predictor_enabled": dynamic,
                    },
                    "protocol": {
                        "cache_ratio": ratio,
                        "max_draft_tokens": 9,
                    },
                },
            }
        ),
        encoding="utf-8",
    )


def test_matrix_calibrator_groups_ratios_and_ignores_fixed_profiles(tmp_path):
    inputs = tmp_path / "profiles"
    for ratio, tag in ((0.1, "010"), (0.2, "020")):
        _profile(inputs / tag / "sample0000.json", ratio=ratio)
        _profile(inputs / tag / "sample0001.json", ratio=ratio)
    _profile(
        inputs / "fixed" / "sample0000.json",
        ratio=0.1,
        dynamic=False,
    )

    output = tmp_path / "calibrations"
    manifest = calibrate_matrix(
        [inputs],
        model_family="qwen",
        output_root=output,
        prior_weight_candidates=[1.0, 2.0],
    )

    assert [cell["slots"] for cell in manifest["cells"]] == [13, 26]
    assert all(cell["request_count"] == 2 for cell in manifest["cells"])
    for cell in manifest["cells"]:
        root = output / "qwen" / cell["label"]
        assert (root / "controller_calibration.json").is_file()
        assert (root / "controller_calibration.toml").is_file()
    assert (output / "qwen_calibrations.json").is_file()
