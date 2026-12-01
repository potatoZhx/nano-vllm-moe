import json
from types import SimpleNamespace

import pytest

import scripts.run_model_free_dynamic_k_optimization as runner
from scripts.run_model_free_dynamic_k_optimization import (
    _benchmark_command,
    _comparison,
    _environment_manifest,
    _execution_schedule,
    _format_cpu_set,
    _paired_comparison,
    _validate_dist_port_range,
    main,
)


def _args(tmp_path, phase: str):
    return SimpleNamespace(
        model_family="qwen",
        phase=phase,
        gpu="2",
        cpus="64-96",
        python="/env/python",
        model_path="/models/qwen",
        mmlu_pro_path="/data/mmlu.jsonl",
        deepseek_workload="per_layer_slots",
        deepseek_dataset_samples=8,
        deepseek_dataset_offset=0,
        qwen_dataset_samples=0,
        qwen_dataset_offset=0,
        qwen_output_tokens=0,
        deepseek_output_tokens=0,
        cache_ratio=0.0,
        paired_repeats=1,
        seed=20260719,
        dist_port_base=42600,
    )


def test_screen_command_enables_traces_and_short_workload(tmp_path):
    command = _benchmark_command(
        _args(tmp_path, "screen"),
        case="model_free",
        output_dir=tmp_path / "screen",
        case_index=0,
    )
    joined = " ".join(command)
    assert "--optimized-config k9_model_free_boundary" in joined
    assert "--num-samples 4" in joined
    assert "--output-lens 128" in joined
    assert "--engine-profile true" in joined


def test_gate_command_matches_mainline_contract_without_profile_overhead(tmp_path):
    command = _benchmark_command(
        _args(tmp_path, "gate"),
        case="fixed_k6",
        output_dir=tmp_path / "gate",
        case_index=1,
    )
    joined = " ".join(command)
    assert command[:3] == ["taskset", "--cpu-list", "64-96"]
    assert "--optimized-config k6_decode" in joined
    assert "--num-samples 24" in joined
    assert "--output-lens 512" in joined
    assert "--engine-profile false" in joined
    assert "--fail-on-output-validation-error true" in joined
    assert "--dist-port-base 42610" in joined


def test_qwen_dataset_override_expands_capacity_screen(tmp_path):
    args = _args(tmp_path, "screen")
    args.qwen_dataset_samples = 8
    args.qwen_dataset_offset = 16
    command = _benchmark_command(
        args,
        case="model_free",
        output_dir=tmp_path / "capacity_screen",
        case_index=0,
    )
    joined = " ".join(command)
    assert "--num-samples 8" in joined
    assert "--sample-offset 16" in joined
    assert "--output-lens 128" in joined


def test_qwen_output_override_is_shared_by_screen_cases(tmp_path):
    args = _args(tmp_path, "screen")
    args.qwen_output_tokens = 64
    command = _benchmark_command(
        args,
        case="model_free",
        output_dir=tmp_path / "short_output",
        case_index=0,
    )

    assert "--output-lens 64" in " ".join(command)


def test_runner_can_opt_in_to_real_verify_bucket_warmup(tmp_path):
    args = _args(tmp_path, "screen")
    args.warmup_verify_buckets = True
    command = _benchmark_command(
        args,
        case="model_free",
        output_dir=tmp_path / "bucket_warmup",
        case_index=0,
    )

    assert "--warmup-verify-buckets true" in " ".join(command)


@pytest.mark.parametrize("model_family", ["qwen", "deepseek"])
def test_runner_route_cost_case_enables_same_active_algorithm(
    tmp_path, model_family
):
    args = _args(tmp_path, "screen")
    args.model_family = model_family
    if model_family == "deepseek":
        args.deepseek_workload = "mmlu_pro"
    command = _benchmark_command(
        args,
        case="model_free_route_cost",
        output_dir=tmp_path / model_family,
        case_index=0,
    )

    assert (
        "--draft-tpot-model-free-route-cost-mode active"
        in " ".join(command)
    )


def test_runner_applies_calibration_only_to_model_free_case(tmp_path):
    args = _args(tmp_path, "screen")
    args.controller_calibration_values = {
        "acceptance_model_free_online_prior_alpha": 0.84,
        "acceptance_model_free_online_prior_weight": 16.0,
        "acceptance_model_free_signal_interval": 3,
    }
    dynamic = " ".join(
        _benchmark_command(
            args,
            case="model_free_joint",
            output_dir=tmp_path / "dynamic",
            case_index=0,
        )
    )
    fixed = " ".join(
        _benchmark_command(
            args,
            case="fixed_k3",
            output_dir=tmp_path / "fixed",
            case_index=1,
        )
    )
    assert "--acceptance-model-free-online-prior-alpha 0.84" in dynamic
    assert "--acceptance-model-free-online-prior-weight 16.0" in dynamic
    assert "--acceptance-model-free-signal-interval 3" in dynamic
    assert "--acceptance-model-free-online-prior-alpha" not in fixed


def test_fixed_k_oracle_case_space_is_continuous():
    assert {
        int(name.removeprefix("fixed_k"))
        for name in runner.MODEL_SPECS["qwen"]["cases"]
        if name.startswith("fixed_k")
    } == set(range(1, 10))
    assert {
        int(name.removeprefix("fixed_k"))
        for name in runner.MODEL_SPECS["deepseek"]["cases"]
        if name.startswith("fixed_k")
    } == set(range(1, 10))


def test_paired_schedule_reverses_case_order_on_odd_repeats():
    assert _execution_schedule(["fixed_k4", "model_free"], 3) == [
        (0, "fixed_k4"),
        (0, "model_free"),
        (1, "model_free"),
        (1, "fixed_k4"),
        (2, "fixed_k4"),
        (2, "model_free"),
    ]


def test_runner_rejects_case_port_range_above_tcp_limit():
    with pytest.raises(ValueError, match="last=65600"):
        _validate_dist_port_range(65500, 11)


def test_paired_comparison_gates_on_geomean_of_within_repeat_ratios(
    tmp_path,
):
    common = {
        "dataset": "mmlu_pro",
        "sample_count": 8,
        "max_output_tokens": 64,
        "batch_size": 1,
        "cache_ratio": 0.3,
        "ok_count": 8,
    }
    repeats = [
        {
            "fixed_k4": (
                tmp_path / "r0-fixed.json",
                dict(common, tpot_ms_mean=20.0),
            ),
            "model_free": (
                tmp_path / "r0-dynamic.json",
                dict(common, tpot_ms_mean=22.0),
            ),
        },
        {
            "fixed_k4": (
                tmp_path / "r1-fixed.json",
                dict(common, tpot_ms_mean=40.0),
            ),
            "model_free": (
                tmp_path / "r1-dynamic.json",
                dict(common, tpot_ms_mean=40.0),
            ),
        },
    ]

    result = _paired_comparison(
        repeats,
        baseline_summary=None,
        model_family="deepseek",
        execution_order=[],
    )
    dynamic = next(
        row for row in result["rows"] if row["case"] == "model_free"
    )

    assert result["comparison_mode"] == "interleaved_paired_repeats"
    assert result["paired_repeat_count"] == 2
    assert dynamic["tpot_ms_mean"] == pytest.approx((22.0 * 40.0) ** 0.5)
    assert dynamic["total_ok_count"] == 16
    assert dynamic["ok_count"] == 8
    assert dynamic["paired_delta_vs_fixed_oracle_pct_values"] == pytest.approx(
        [10.0, 0.0]
    )
    assert dynamic[
        "paired_delta_vs_fixed_oracle_pct_geomean"
    ] == pytest.approx(((1.1**0.5) - 1.0) * 100.0)
    assert dynamic["passes_fixed_oracle_5pct"] is True
    assert dynamic["paired_fixed_oracle_pass_count"] == 1


@pytest.mark.parametrize(
    ("model_family", "case", "preset", "fixed_k", "buckets"),
    [
        ("qwen", "fixed_k2", "k6_decode", "2", "3"),
        ("qwen", "fixed_k7", "k6_decode", "7", "8"),
        ("qwen", "fixed_k9", "k6_decode", "9", "10"),
        (
            "deepseek",
            "fixed_k1",
            "deepseek_v2_lite_fixed_k4",
            "1",
            "2",
        ),
        (
            "deepseek",
            "fixed_k3",
            "deepseek_v2_lite_fixed_k4",
            "3",
            "4",
        ),
        (
            "deepseek",
            "fixed_k9",
            "deepseek_v2_lite_fixed_k4",
            "9",
            "10",
        ),
    ],
)
def test_fixed_k_oracle_commands_use_ratio_matched_runtime(
    tmp_path, model_family, case, preset, fixed_k, buckets
):
    args = _args(tmp_path, "screen")
    args.model_family = model_family
    if model_family == "deepseek":
        args.deepseek_workload = "mmlu_pro"
    command = _benchmark_command(
        args,
        case=case,
        output_dir=tmp_path / case,
        case_index=0,
    )
    joined = " ".join(command)
    assert f"--optimized-config {preset}" in joined
    assert f"--max-draft-tokens-values {fixed_k}" in joined
    if buckets is not None:
        assert f"--verify-cuda-graph-bucket-steps {buckets}" in joined


def test_comparison_rejects_mismatched_workload_contract(tmp_path):
    baseline_path = tmp_path / "baseline.json"
    baseline_path.write_text(
        json.dumps(
            {
                "summaries": [
                    {
                        "dataset": "mmlu_pro",
                        "sample_count": 24,
                        "max_output_tokens": 512,
                        "batch_size": 1,
                        "cache_ratio": 0.3125,
                        "tpot_ms_mean": 26.0,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    candidate = {
        "dataset": "mmlu_pro",
        "sample_count": 4,
        "max_output_tokens": 128,
        "batch_size": 1,
        "cache_ratio": 0.3125,
        "ok_count": 4,
        "tpot_ms_mean": 27.0,
    }
    result = _comparison(
        {"model_free": (tmp_path / "candidate.json", candidate)},
        baseline_path,
    )

    assert result["rows"][0]["baseline_comparable"] is False
    assert result["rows"][0]["historical_gate_comparable"] is False
    assert result["rows"][0]["passes_historical_2pct_gate"] is None
    assert result["rows"][0]["baseline_mismatch_fields"] == [
        "sample_count",
        "max_output_tokens",
    ]
    assert "delta_vs_fixed_ms" not in result["rows"][0]


def test_deepseek_command_uses_unrestricted_cpuinfer_affinity(tmp_path):
    args = SimpleNamespace(
        model_family="deepseek",
        phase="screen",
        cpus="0-255",
        python="/env/python",
        model_path="/models/deepseek",
        mmlu_pro_path="/data/mmlu.jsonl",
        deepseek_workload="per_layer_slots",
        deepseek_dataset_samples=8,
        deepseek_dataset_offset=0,
        cache_ratio=0.0,
        seed=20260719,
        dist_port_base=42800,
    )
    command = _benchmark_command(
        args,
        case="model_free",
        output_dir=tmp_path / "deepseek",
        case_index=0,
    )
    joined = " ".join(command)
    assert command[0] == "/env/python"
    assert "taskset" not in command
    assert "--optimized-config deepseek_v2_lite_model_free_k9" in joined
    assert "--request-mode per_layer_slots" in joined
    assert "--num-samples 1" in joined
    assert "--output-lens 64" in joined
    assert "--max-num-batched-tokens 512" in joined
    assert "--engine-profile true" in joined


def test_deepseek_dataset_command_uses_paired_multi_request_contract(tmp_path):
    args = SimpleNamespace(
        model_family="deepseek",
        phase="gate",
        cpus="0-255",
        python="/env/python",
        model_path="/models/deepseek",
        mmlu_pro_path="/data/mmlu.jsonl",
        deepseek_workload="mmlu_pro",
        deepseek_dataset_samples=8,
        deepseek_dataset_offset=8,
        cache_ratio=0.5,
        seed=20260719,
        dist_port_base=42800,
    )
    command = _benchmark_command(
        args,
        case="model_free",
        output_dir=tmp_path / "deepseek_dataset",
        case_index=0,
    )
    joined = " ".join(command)
    assert "taskset" not in command
    assert "--dataset mmlu_pro" in joined
    assert "--request-mode dataset" in joined
    assert "--mmlu-pro-path /data/mmlu.jsonl" in joined
    assert "--num-samples 8" in joined
    assert "--sample-offset 8" in joined
    assert "--output-lens 64" in joined
    assert "--max-input-tokens 448" in joined
    assert "--cache-ratios 0.5" in joined


def test_deepseek_output_override_expands_context_budget(tmp_path):
    args = _args(tmp_path, "screen")
    args.model_family = "deepseek"
    args.deepseek_workload = "mmlu_pro"
    args.deepseek_output_tokens = 128
    command = _benchmark_command(
        args,
        case="model_free",
        output_dir=tmp_path / "long_output",
        case_index=0,
    )
    joined = " ".join(command)

    assert "--output-lens 128" in joined
    assert "--max-num-batched-tokens 576" in joined
    assert "--max-model-len 576" in joined


def test_deepseek_comparison_uses_its_64_token_gate(tmp_path):
    candidate = {
        "dataset": "per_layer_slots",
        "sample_count": 1,
        "max_output_tokens": 64,
        "batch_size": 1,
        "cache_ratio": 0.65625,
        "ok_count": 1,
        "tpot_ms_mean": 22.0,
    }
    result = _comparison(
        {"model_free": (tmp_path / "candidate.json", candidate)},
        None,
        model_family="deepseek",
    )

    assert result["historical_mainline_tpot_ms"] == 22.119
    assert result["rows"][0]["historical_gate_comparable"] is True
    assert result["rows"][0]["passes_historical_2pct_gate"] is True


def test_dataset_comparison_records_fixed_baseline_gate(tmp_path):
    fixed = {
        "dataset": "mmlu_pro",
        "sample_count": 8,
        "max_output_tokens": 64,
        "batch_size": 1,
        "cache_ratio": 0.5,
        "ok_count": 8,
        "tpot_ms_mean": 24.0,
    }
    candidate = dict(fixed, tpot_ms_mean=23.5)
    result = _comparison(
        {
            "fixed_k4": (tmp_path / "fixed.json", fixed),
            "model_free": (tmp_path / "candidate.json", candidate),
        },
        None,
        model_family="deepseek",
    )

    candidate_row = next(
        row for row in result["rows"] if row["case"] == "model_free"
    )
    assert candidate_row["historical_gate_comparable"] is False
    assert candidate_row["passes_historical_2pct_gate"] is None
    assert candidate_row["passes_historical_tolerance"] is None
    assert candidate_row["passes_fixed_baseline"] is True
    assert candidate_row["passes_fixed_baseline_5pct"] is True


def test_comparison_reports_best_ratio_matched_fixed_k_oracle(tmp_path):
    common = {
        "dataset": "mmlu_pro",
        "sample_count": 16,
        "max_output_tokens": 64,
        "batch_size": 1,
        "cache_ratio": 0.1,
        "ok_count": 16,
    }
    fixed_k1 = dict(common, tpot_ms_mean=64.0)
    fixed_k2 = dict(common, tpot_ms_mean=60.0)
    fixed_k4 = dict(common, tpot_ms_mean=61.0)
    dynamic = dict(common, tpot_ms_mean=60.9)
    result = _comparison(
        {
            "fixed_k4": (tmp_path / "fixed4.json", fixed_k4),
            "fixed_k1": (tmp_path / "fixed1.json", fixed_k1),
            "fixed_k2": (tmp_path / "fixed2.json", fixed_k2),
            "model_free": (tmp_path / "dynamic.json", dynamic),
        },
        None,
        model_family="deepseek",
    )
    candidate_row = next(
        row for row in result["rows"] if row["case"] == "model_free"
    )
    assert candidate_row["fixed_oracle_case"] == "fixed_k2"
    assert candidate_row["fixed_oracle_tpot_ms"] == 60.0
    assert candidate_row["delta_vs_fixed_oracle_pct"] == pytest.approx(1.5)
    assert candidate_row["passes_fixed_oracle_2pct"] is True
    assert candidate_row["passes_fixed_oracle_5pct"] is True
    assert result["performance_fallback_pct"] == 5.0
    assert candidate_row["requested_cache_ratio"] == 0.1
    assert candidate_row["rounded_slots_per_layer"] == 6
    assert candidate_row["rounded_cache_ratio"] == pytest.approx(6 / 64)


@pytest.mark.parametrize(
    ("dynamic_tpot", "passes"),
    [(62.99, True), (63.01, False)],
)
def test_fixed_oracle_gate_allows_at_most_five_percent_fallback(
    tmp_path, dynamic_tpot, passes
):
    common = {
        "dataset": "mmlu_pro",
        "sample_count": 8,
        "max_output_tokens": 64,
        "batch_size": 1,
        "cache_ratio": 0.3,
        "ok_count": 8,
    }
    result = _comparison(
        {
            "fixed_k3": (
                tmp_path / "fixed.json",
                dict(common, tpot_ms_mean=60.0),
            ),
            "model_free": (
                tmp_path / "dynamic.json",
                dict(common, tpot_ms_mean=dynamic_tpot),
            ),
        },
        None,
        model_family="deepseek",
    )
    candidate_row = next(
        row for row in result["rows"] if row["case"] == "model_free"
    )
    assert candidate_row["passes_fixed_oracle_5pct"] is passes


def test_comparison_rejects_different_cache_capacity(tmp_path):
    fixed = {
        "dataset": "mmlu_pro",
        "sample_count": 8,
        "max_output_tokens": 64,
        "batch_size": 1,
        "cache_ratio": 0.65625,
        "ok_count": 8,
        "tpot_ms_mean": 24.0,
    }
    candidate = dict(fixed, cache_ratio=0.5, tpot_ms_mean=23.0)
    result = _comparison(
        {
            "fixed_k4": (tmp_path / "fixed.json", fixed),
            "model_free": (tmp_path / "candidate.json", candidate),
        },
        None,
        model_family="deepseek",
    )

    candidate_row = next(
        row for row in result["rows"] if row["case"] == "model_free"
    )
    assert candidate_row["baseline_comparable"] is False
    assert candidate_row["baseline_mismatch_fields"] == ["cache_ratio"]
    assert "passes_fixed_baseline" not in candidate_row


def test_driver_rejects_missing_external_baseline_before_launch(tmp_path):
    python_path = tmp_path / "python"
    model_path = tmp_path / "model"
    dataset_path = tmp_path / "mmlu.jsonl"
    python_path.touch()
    model_path.mkdir()
    dataset_path.touch()

    with pytest.raises(FileNotFoundError, match="missing-baseline.json"):
        main(
            [
                "--model-family",
                "qwen",
                "--dry-run",
                "--output-root",
                str(tmp_path / "output"),
                "--python",
                str(python_path),
                "--model-path",
                str(model_path),
                "--mmlu-pro-path",
                str(dataset_path),
                "--baseline-summary",
                str(tmp_path / "missing-baseline.json"),
            ]
        )

    assert not (tmp_path / "output").exists()


def test_environment_manifest_records_unmatched_gpu_and_cpu_contract(monkeypatch):
    def fake_output(command):
        if command[0] == "nvidia-smi":
            return (
                "2, GPU-two, NVIDIA RTX 4090, 00000000:81:00.0, 24564, 580.00\n"
                "3, GPU-three, NVIDIA RTX 4090, 00000000:E1:00.0, 24564, 580.00",
                None,
            )
        if command == ["git", "rev-parse", "HEAD"]:
            return "abc123", None
        if command == ["git", "status", "--porcelain", "--untracked-files=no"]:
            return " M README.md", None
        raise AssertionError(command)

    monkeypatch.setattr(runner, "_command_output", fake_output)
    monkeypatch.setattr(runner.os, "sched_getaffinity", lambda _pid: {0, 1, 4})
    args = _args(None, "gate")
    args.gpu = "9"
    manifest = _environment_manifest(args)

    assert manifest["experiment"]["gpu_selector"] == "9"
    assert manifest["experiment"]["requested_cpu_list"] == "64-96"
    assert manifest["gpu"]["selected"] is None
    assert "did not match" in manifest["gpu"]["query_error"]
    assert manifest["host"]["runner_allowed_cpu_list"] == "0-1,4"
    assert manifest["repository"]["revision"] == "abc123"
    assert manifest["repository"]["tracked_worktree_dirty"] is True


def test_environment_manifest_matches_gpu_uuid(monkeypatch):
    monkeypatch.setattr(
        runner,
        "_command_output",
        lambda command: (
            ("3, GPU-three, NVIDIA RTX 4090, E1:00.0, 24564, 580.00", None)
            if command[0] == "nvidia-smi"
            else ("", None)
        ),
    )
    args = _args(None, "screen")
    args.gpu = "GPU-three"
    manifest = _environment_manifest(args)

    assert manifest["gpu"]["query_error"] is None
    assert manifest["gpu"]["selected"]["index"] == "3"
    assert manifest["gpu"]["selected"]["memory_total_mib"] == "24564"


def test_format_cpu_set_compacts_ranges():
    assert _format_cpu_set([]) == ""
    assert _format_cpu_set([0, 1, 2, 4, 7, 8]) == "0-2,4,7-8"


def test_dry_run_links_environment_manifest_from_status(tmp_path):
    python_path = tmp_path / "python"
    model_path = tmp_path / "model"
    dataset_path = tmp_path / "mmlu.jsonl"
    output_path = tmp_path / "output"
    python_path.touch()
    model_path.mkdir()
    dataset_path.touch()

    assert main(
        [
            "--model-family",
            "qwen",
            "--dry-run",
            "--output-root",
            str(output_path),
            "--python",
            str(python_path),
            "--model-path",
            str(model_path),
            "--mmlu-pro-path",
            str(dataset_path),
            "--gpu",
            "3",
        ]
    ) == 0

    manifest = json.loads((output_path / "environment.json").read_text())
    status = json.loads((output_path / "runner.status.json").read_text())
    assert manifest["experiment"]["gpu_selector"] == "3"
    assert status["state"] == "dry_run_complete"
    assert status["environment"] == str(output_path / "environment.json")


def test_dry_run_materializes_alternating_paired_repeat_layout(tmp_path):
    python_path = tmp_path / "python"
    model_path = tmp_path / "model"
    dataset_path = tmp_path / "mmlu.jsonl"
    output_path = tmp_path / "output"
    python_path.touch()
    model_path.mkdir()
    dataset_path.touch()

    assert main(
        [
            "--model-family",
            "qwen",
            "--dry-run",
            "--paired-repeats",
            "2",
            "--output-root",
            str(output_path),
            "--python",
            str(python_path),
            "--model-path",
            str(model_path),
            "--mmlu-pro-path",
            str(dataset_path),
        ]
    ) == 0

    execution_order = json.loads(
        (output_path / "execution_order.json").read_text()
    )
    assert [item["run_name"] for item in execution_order] == [
        "repeat_00/fixed_k6",
        "repeat_00/model_free",
        "repeat_01/model_free",
        "repeat_01/fixed_k6",
    ]
    assert (
        output_path / "repeat_01" / "model_free" / "command.txt"
    ).is_file()
    manifest = json.loads((output_path / "environment.json").read_text())
    assert manifest["experiment"]["paired_repeats"] == 2
