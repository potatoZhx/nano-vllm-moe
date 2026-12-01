import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.run_model_free_dynamic_k_capacity_matrix as matrix


def _args(tmp_path):
    return SimpleNamespace(
        python="/env/python",
        paired_repeats=2,
        mmlu_pro_path="/data/mmlu.jsonl",
        qwen_model_path="/models/qwen",
        deepseek_model_path="/models/deepseek",
        qwen_gpu="2",
        deepseek_gpu="1",
        qwen_cpus="64-96",
        deepseek_cpus="0-255",
        qwen_dataset_samples=8,
        qwen_dataset_offset=3,
        qwen_output_tokens=96,
        deepseek_dataset_samples=16,
        deepseek_dataset_offset=5,
        deepseek_output_tokens=128,
        deepseek_workload="mmlu_pro",
        seed=7,
        dist_port_base=44000,
        warmup_verify_buckets=True,
        skip_resource_guard=False,
        controller_calibration_root="",
    )


def test_matrix_defaults_to_one_forward_sweep(tmp_path):
    args = matrix.build_parser().parse_args(
        ["--output-root", str(tmp_path / "matrix")]
    )

    assert args.paired_repeats == 1
    assert args.dynamic_case == "model_free_joint"
    assert args.include_model_default_max_ratio is True


@pytest.mark.parametrize(
    ("model_family", "expected"),
    [("qwen", list(range(1, 10))), ("deepseek", list(range(1, 10)))],
)
def test_matrix_searches_complete_continuous_fixed_k_space(
    model_family, expected
):
    assert [
        int(case.removeprefix("fixed_k"))
        for case in matrix._fixed_cases(model_family)
    ] == expected


@pytest.mark.parametrize("model_family", ["qwen", "deepseek"])
def test_cell_command_uses_same_model_free_case_and_full_oracle(
    tmp_path, model_family
):
    command = matrix._cell_command(
        _args(tmp_path),
        model_family=model_family,
        cache_ratio=0.2,
        output_root=tmp_path / model_family,
        cell_index=1,
    )
    cases = command[command.index("--cases") + 1].split(",")
    assert cases == [*matrix._fixed_cases(model_family), "model_free_joint"]
    assert command[command.index("--cache-ratio") + 1] == "0.2"
    assert command[command.index("--paired-repeats") + 1] == "2"
    assert command[command.index("--dist-port-base") + 1] == "45000"
    assert "--warmup-verify-buckets" in command
    if model_family == "qwen":
        assert "--qwen-dataset-samples" in command
        assert "--qwen-dataset-offset" in command
        assert "--deepseek-workload" not in command
        assert command[command.index("--qwen-output-tokens") + 1] == "96"
    else:
        assert command[command.index("--deepseek-workload") + 1] == "mmlu_pro"
        assert "--deepseek-dataset-samples" in command
        assert "--deepseek-dataset-offset" in command
        assert command[command.index("--deepseek-output-tokens") + 1] == "128"


def test_cell_command_resolves_calibration_by_rounded_capacity(tmp_path):
    args = _args(tmp_path)
    args.controller_calibration_root = str(tmp_path / "calibrations")
    command = matrix._cell_command(
        args,
        model_family="qwen",
        cache_ratio=0.3125,
        output_root=tmp_path / "cell",
        cell_index=0,
    )

    calibration = Path(
        command[command.index("--controller-calibration") + 1]
    )
    assert calibration == (
        tmp_path
        / "calibrations"
        / "qwen"
        / "slots_040_ratio_0p312500"
        / "controller_calibration.json"
    )


def test_matrix_rejects_port_range_before_any_cell_launch():
    with pytest.raises(ValueError, match="last=67190"):
        matrix._validate_dist_port_range(
            base=67000,
            model_families=["qwen"],
            ratios=[0.2],
            paired_repeats=2,
        )


def test_duplicate_ratios_that_round_to_same_capacity_are_rejected():
    with pytest.raises(ValueError, match="duplicate slot capacities"):
        matrix._validate_unique_capacities(["deepseek"], [0.1, 0.101])


def test_default_matrix_adds_each_models_own_max_ratio(tmp_path, monkeypatch):
    monkeypatch.setattr(matrix, "_atomic_json", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(matrix.Path, "exists", lambda _path: True)
    commands = []
    monkeypatch.setattr(
        matrix,
        "_cell_command",
        lambda _args, *, model_family, cache_ratio, output_root, cell_index: (
            commands.append((model_family, cache_ratio)) or ["true"]
        ),
    )
    assert matrix.main(
        [
            "--output-root",
            str(tmp_path / "matrix"),
            "--cache-ratios",
            "0.10,0.20,0.30",
            "--dry-run",
        ]
    ) == 0
    assert ("qwen", 0.3125) in commands
    assert ("deepseek", 0.65625) in commands


def test_component_accuracy_aggregation_is_count_weighted(tmp_path):
    paths = []
    for index, (count, bias, base_mae, route_mae, histogram) in enumerate(
        [
            (2, -0.1, 10.0, 8.0, {"1": 2, "2": 1}),
            (6, -0.3, 20.0, 15.0, {"2": 3, "3": 2}),
        ]
    ):
        payload = {
            "draft_k_histogram": histogram,
            "lookahead_target_histogram": {"2": count},
            "acceptance_predictor_accuracy": {
                "count": count,
                "prediction_mean": 0.5,
                "outcome_mean": 0.7,
                "bias": bias,
                "mae": 0.4,
                "brier_score": 0.2,
                "expected_calibration_error": 0.1,
            },
            "acceptance_expert_accuracy": {
                "online": {
                    "count": count,
                    "prediction_mean": 0.7,
                    "outcome_mean": 0.7,
                    "bias": 0.0,
                    "mae": 0.2 + index * 0.1,
                    "brier_score": 0.1,
                    "expected_calibration_error": 0.05,
                },
                "logits": {
                    "count": count,
                    "prediction_mean": 0.6,
                    "outcome_mean": 0.7,
                    "bias": -0.1,
                    "mae": 0.3 + index * 0.1,
                    "brier_score": 0.15,
                    "expected_calibration_error": 0.1,
                },
                "logits_active_action": {
                    "signal_count": count,
                    "accuracy_gate_pass_count": index + 1,
                },
                "base": {
                    "count": count,
                    "prediction_mean": 0.6,
                    "outcome_mean": 0.7,
                    "bias": -0.1,
                    "mae": 0.3 + index * 0.1,
                    "brier_score": 0.15,
                    "expected_calibration_error": 0.1,
                },
                "route": {
                    "count": count,
                    "prediction_mean": 0.5,
                    "outcome_mean": 0.7,
                    "bias": -0.2,
                    "mae": 0.4 + index * 0.1,
                    "brier_score": 0.2,
                    "expected_calibration_error": 0.2,
                },
                "active_action": {
                    "signal_count": count,
                    "accuracy_gate_pass_count": index + 1,
                },
            },
            "cost_model_accuracy": {
                "verify_warm": {
                    "count": count,
                    "prediction_mean": 30.0,
                    "outcome_mean": 31.0,
                    "bias": -1.0,
                    "mae": 2.0,
                    "mape": 0.1,
                    "rmse": 3.0,
                },
                "route_conditioned_shadow": {
                    "base": {
                        "count": count,
                        "bias": -2.0,
                        "mae": base_mae,
                        "mape": 0.2,
                        "rmse": 11.0,
                    },
                    "route_conditioned": {
                        "count": count,
                        "bias": -1.0,
                        "mae": route_mae,
                        "mape": 0.15,
                        "rmse": 9.0,
                    },
                    "active_action": {
                        "decision_count": count * 10,
                        "signal_count": count,
                        "accuracy_gate_pass_count": index + 1,
                    },
                },
            },
        }
        path = tmp_path / f"analysis-{index}.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        paths.append(path)

    result = matrix._aggregate_component_accuracy(paths)

    assert result is not None
    assert result["acceptance"]["count"] == 8
    assert result["acceptance"]["bias"] == pytest.approx(-0.25)
    assert result["acceptance_online"]["count"] == 8
    assert result["acceptance_online"]["mae"] == pytest.approx(0.275)
    assert result["acceptance_logits"]["mae"] == pytest.approx(0.375)
    assert result["acceptance_logits_active_action"] == {
        "signal_count": 8,
        "accuracy_gate_pass_count": 3,
        "gate_pass_rate": pytest.approx(3 / 8),
    }
    assert result["acceptance_base"]["count"] == 8
    assert result["acceptance_base"]["mae"] == pytest.approx(0.375)
    assert result["acceptance_route"]["mae"] == pytest.approx(0.475)
    assert result["acceptance_route_active_action"] == {
        "signal_count": 8,
        "accuracy_gate_pass_count": 3,
        "gate_pass_rate": pytest.approx(3 / 8),
    }
    assert result["draft_k_histogram"] == {"1": 2, "2": 4, "3": 2}
    assert result["chosen_positive_k_values"] == [1, 2, 3]
    assert result["route_base"]["mae"] == pytest.approx(17.5)
    assert result["route_conditioned"]["mae"] == pytest.approx(13.25)
    assert result["route_conditioned"]["mae_improvement_pct"] == pytest.approx(
        (1.0 - 13.25 / 17.5) * 100.0
    )
    assert result["route_active_action"]["decision_count"] == 80
    assert result["route_active_action"]["gate_pass_rate"] == pytest.approx(
        3 / 80
    )


def test_cell_summary_reports_geomean_worst_repeat_and_accuracy(tmp_path):
    root = tmp_path / "cell"
    root.mkdir()
    comparison = {
        "rows": [
            {"case": "fixed_k1", "tpot_ms_mean": 20.0},
            {
                "case": "model_free",
                "tpot_ms_mean": 20.5,
                "fixed_oracle_case": "fixed_k1",
                "fixed_oracle_cases_by_repeat": ["fixed_k1", "fixed_k2"],
                "fixed_oracle_tpot_ms": 20.0,
                "paired_delta_vs_fixed_oracle_pct_geomean": 2.5,
                "paired_delta_vs_fixed_oracle_pct_values": [1.0, 4.0],
                "paired_delta_vs_fixed_oracle_pct_worst": 4.0,
                "paired_fixed_oracle_pass_count": 2,
                "passes_fixed_oracle_5pct": True,
            },
        ]
    }
    (root / "comparison.json").write_text(
        json.dumps(comparison), encoding="utf-8"
    )
    ratio = matrix._ratio_identity("deepseek", 0.1)

    result = matrix._cell_summary(
        model_family="deepseek",
        workload="mmlu_pro",
        ratio=ratio,
        output_root=root,
    )

    assert result["rounded_slots_per_layer"] == 6
    assert result["workload"] == "mmlu_pro"
    assert result["fixed_oracle_cases_by_repeat"] == ["fixed_k1", "fixed_k2"]
    assert result["paired_delta_vs_fixed_oracle_pct_geomean"] == 2.5
    assert result["paired_delta_vs_fixed_oracle_pct_worst"] == 4.0
    assert result["passes_fixed_oracle_5pct"] is True
    assert result["component_accuracy"] is None


def test_dry_run_materializes_cross_model_capacity_plan(tmp_path):
    python_path = tmp_path / "python"
    qwen_path = tmp_path / "qwen"
    deepseek_path = tmp_path / "deepseek"
    dataset_path = tmp_path / "mmlu.jsonl"
    python_path.touch()
    qwen_path.mkdir()
    deepseek_path.mkdir()
    dataset_path.touch()
    output_root = tmp_path / "matrix"

    assert matrix.main(
        [
            "--output-root",
            str(output_root),
            "--cache-ratios",
            "0.1,0.2",
            "--python",
            str(python_path),
            "--mmlu-pro-path",
            str(dataset_path),
            "--qwen-model-path",
            str(qwen_path),
            "--deepseek-model-path",
            str(deepseek_path),
            "--dry-run",
        ]
    ) == 0

    commands = json.loads((output_root / "commands.json").read_text())
    assert len(commands) == 6
    assert all(
        "model_free_joint"
        in command[command.index("--cases") + 1].split(",")
        for command in commands.values()
    )
    manifest = json.loads((output_root / "environment.json").read_text())
    assert manifest["fixed_oracle_search"] == (
        "complete_continuous_integer_space"
    )
    assert manifest["warmup_verify_buckets"] is True
    assert manifest["workloads"] == {
        "qwen": "mmlu_pro",
        "deepseek": "mmlu_pro",
    }
    status = json.loads((output_root / "runner.status.json").read_text())
    assert status["state"] == "dry_run_complete"


def test_deepseek_per_layer_matrix_does_not_require_dataset(tmp_path):
    python_path = tmp_path / "python"
    model_path = tmp_path / "deepseek"
    python_path.touch()
    model_path.mkdir()
    output_root = tmp_path / "matrix"

    assert matrix.main(
        [
            "--output-root",
            str(output_root),
            "--model-families",
            "deepseek",
            "--cache-ratios",
            "0.65625",
            "--deepseek-workload",
            "per_layer_slots",
            "--python",
            str(python_path),
            "--mmlu-pro-path",
            str(tmp_path / "missing.jsonl"),
            "--deepseek-model-path",
            str(model_path),
            "--dry-run",
        ]
    ) == 0

    commands = json.loads((output_root / "commands.json").read_text())
    command = next(iter(commands.values()))
    cases = command[command.index("--cases") + 1].split(",")
    assert cases == [
        *(f"fixed_k{k}" for k in range(1, 10)),
        "model_free_joint",
    ]
    assert command[command.index("--deepseek-workload") + 1] == (
        "per_layer_slots"
    )
    assert "--deepseek-dataset-samples" not in command
    manifest = json.loads((output_root / "environment.json").read_text())
    assert manifest["workloads"] == {"deepseek": "per_layer_slots"}
