import json
from types import SimpleNamespace

import pytest

import scripts.run_model_free_dynamic_k_optimization as runner
from scripts.run_model_free_dynamic_k_optimization import (
    _benchmark_command,
    _comparison,
    _environment_manifest,
    _format_cpu_set,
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
        cache_ratio=0.0,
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
    assert "--optimized-config deepseek_v2_lite_model_free_k6" in joined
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
    assert candidate_row["passes_fixed_baseline"] is True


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
