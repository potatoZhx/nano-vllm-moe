from types import SimpleNamespace

import json

from scripts.run_model_free_dynamic_k_optimization import (
    _benchmark_command,
    _comparison,
)


def _args(tmp_path, phase: str):
    return SimpleNamespace(
        model_family="qwen",
        phase=phase,
        cpus="64-96",
        python="/env/python",
        model_path="/models/qwen",
        mmlu_pro_path="/data/mmlu.jsonl",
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
