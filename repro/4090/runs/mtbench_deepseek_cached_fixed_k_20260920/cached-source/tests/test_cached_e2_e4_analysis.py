from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]


def load_analyzer():
    path = REPO / "scripts" / "analyze_mechanism_runs.py"
    spec = importlib.util.spec_from_file_location("analyze_mechanism_runs", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["analyze_mechanism_runs"] = module
    spec.loader.exec_module(module)
    return module


def write_summary(run_dir: Path, dataset: str = "mmlu_pro") -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "tpot_ms_mean"])
        writer.writeheader()
        writer.writerow({"dataset": dataset, "tpot_ms_mean": "30.0"})


def write_profiles(run_dir: Path, profiles: list[dict]) -> None:
    profile_dir = run_dir / "case_profiles"
    profile_dir.mkdir(parents=True, exist_ok=True)
    for index, payload in enumerate(profiles):
        (profile_dir / f"sample{index:04d}.json").write_text(
            json.dumps(payload),
            encoding="utf-8",
        )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def complete_profiles() -> list[dict]:
    return [
        {
            "spec_step_traces": [
                {
                    "sequences": [
                        {
                            "drafted_tokens": 3,
                            "accepted_draft_tokens": 2,
                            "predicted_alpha": [0.8, 0.6, 0.4],
                        }
                    ]
                },
                {
                    "sequences": [
                        {
                            "drafted_tokens": 1,
                            "accepted_draft_tokens": 1,
                        }
                    ]
                },
            ],
            "model_verify_pre_transfer_cache_miss_sum": 2,
            "model_verify_pre_transfer_active_count_sum": 10,
            "model_verify_execution_cpu_routes_sum": 4,
            "model_verify_execution_active_routes_sum": 8,
            "model_prefetch_published_bytes": 6_000_000,
            "spec_accepted_tokens_total": 3,
            "spec_run_verify_calls": 2,
            "spec_draft_ms": 20,
            "spec_verify_ms": 10,
            "model_cpu_compute_ms": 4,
            "model_prefetch_wait_ms": 2,
            "model_metadata_offload_ms": 8,
            "spec_accept_ms": 6,
            "spec_start_draft_ms": 0.2,
            "spec_prepare_verify_ms": 0.4,
            "model_publish_ms": 1,
        },
        {
            "model_cpu_route_ratio": 0.25,
        },
    ]


def test_e2_acceptance_k_and_calibration_exact_values() -> None:
    analyzer = load_analyzer()
    result = analyzer.analyze_e2(complete_profiles())
    assert result["profile_count"] == 2
    assert result["trace_profile_count"] == 1
    assert result["missing_trace_profile_count"] == 1
    assert result["total_rounds"] == 2
    assert result["drafted_mean"] == pytest.approx(2.0)
    assert result["mal"] == pytest.approx(1.5)
    assert result["token_acceptance"] == pytest.approx(0.75)
    assert result["conditional"][1] == pytest.approx(1.0)
    assert result["conditional"][2] == pytest.approx(1.0)
    assert result["conditional"][3] == pytest.approx(0.0)
    assert result["conditional"][4] is None
    assert result["k_hist"] == {3: 1, 1: 1}
    assert result["predicted_count"] == {1: 1, 2: 1, 3: 1}
    assert result["predicted_sum"][2] == pytest.approx(0.6)


def test_e3_prefers_verify_route_totals_and_tracks_metric_coverage() -> None:
    analyzer = load_analyzer()
    result = analyzer.analyze_e3(complete_profiles())
    assert result["verify_hit_rate"] == pytest.approx(0.8)
    assert result["verify_hit_scope"] == "verify_pre_transfer_routes"
    assert result["verify_hit_profiles"] == 1
    assert result["cpu_routed_frac"] == pytest.approx(0.5)
    assert result["cpu_frac_scope"] == "verify_execution_routes"
    assert result["cpu_metric_profiles"] == 1
    assert result["mb_per_token"] == pytest.approx(1.2)
    assert result["transfer_metric_profiles"] == 1


def test_missing_cache_and_latency_fields_remain_blank_not_perfect_or_zero(
    tmp_path: Path,
) -> None:
    analyzer = load_analyzer()
    run_dir = tmp_path / "run"
    write_summary(run_dir)
    write_profiles(
        run_dir,
        [
            {
                "spec_step_traces": [
                    {
                        "sequences": [
                            {"drafted_tokens": 2, "accepted_draft_tokens": 1}
                        ]
                    }
                ],
                "model_cpu_route_ratio": 0.25,
                "spec_draft_ms": 0.0,
            }
        ],
    )
    output = tmp_path / "analysis"
    analyzer.analyze(run_dir, output, datasets=["mmlu_pro"])

    cache = read_csv(output / "e3_cache_behavior.csv")[0]
    assert cache["verify_hit_rate"] == ""
    assert cache["verify_hit_scope"] == "unavailable"
    assert cache["verify_hit_profiles"] == "0"
    assert cache["cpu_routed_frac"] == "0.2500"
    assert cache["cpu_frac_scope"] == "profile_cpu_route_ratio_mean"
    assert cache["mb_per_token"] == ""
    assert cache["transfer_metric_profiles"] == "0"

    latency = {
        row["component"]: row
        for row in read_csv(output / "e4_latency_breakdown.csv")
    }
    assert latency["draft"]["busy_ms_per_round"] == "0.0000"
    assert latency["draft"]["measured_rounds"] == "1"
    assert latency["verify"]["busy_ms_per_round"] == ""
    assert latency["verify"]["measured_rounds"] == "0"
    assert latency["verify"]["missing_profiles"] == "1"


def test_analysis_writes_all_stable_csvs_and_manifest(tmp_path: Path) -> None:
    analyzer = load_analyzer()
    run_dir = tmp_path / "run"
    write_summary(run_dir)
    write_profiles(run_dir, complete_profiles())
    output = tmp_path / "analysis"
    manifest = analyzer.analyze(run_dir, output, datasets=["mmlu_pro"])

    expected = {
        "e2_spec_progress.csv",
        "e2_k_dist.csv",
        "e2_summary.csv",
        "e2_calibration.csv",
        "e3_cache_behavior.csv",
        "e4_latency_breakdown.csv",
    }
    assert set(manifest["outputs"]) == expected
    assert expected <= {path.name for path in output.glob("*.csv")}
    assert manifest["datasets_analyzed"] == ["mmlu_pro"]
    assert manifest["inputs"]["mmlu_pro"]["profile_count"] == 2

    summary = read_csv(output / "e2_summary.csv")[0]
    assert summary == {
        "dataset": "mmlu_pro",
        "profile_count": "2",
        "trace_profile_count": "1",
        "missing_trace_profile_count": "1",
        "rounds": "2",
        "drafted_mean": "2.000",
        "mal": "1.500",
        "token_acceptance": "0.7500",
        "status": "ok",
    }
    k_rows = read_csv(output / "e2_k_dist.csv")
    assert k_rows[0]["rounds"] == "1"
    assert k_rows[0]["frac_rounds_pct"] == "50.000"
    assert k_rows[2]["rounds"] == "1"
    assert k_rows[2]["fraction"] == "0.500000"


def test_discovery_requires_map_when_multiple_dataset_runs_exist(tmp_path: Path) -> None:
    analyzer = load_analyzer()
    for name in ["first", "second"]:
        run = tmp_path / name
        write_summary(run)
        write_profiles(run, complete_profiles()[:1])
    with pytest.raises(ValueError, match="multiple runs"):
        analyzer.discover_dataset_dirs(tmp_path, ["mmlu_pro"])

    discovered, missing = analyzer.discover_dataset_dirs(
        tmp_path,
        ["mmlu_pro"],
        dataset_map="mmlu_pro=second",
    )
    assert discovered == {"mmlu_pro": (tmp_path / "second").resolve()}
    assert missing == []


def test_allow_missing_dataset_is_explicit_and_manifested(tmp_path: Path) -> None:
    analyzer = load_analyzer()
    run_dir = tmp_path / "run"
    write_summary(run_dir)
    write_profiles(run_dir, complete_profiles()[:1])
    output = tmp_path / "analysis"
    manifest = analyzer.analyze(
        run_dir,
        output,
        datasets=["mmlu_pro", "humaneval"],
        allow_missing_datasets=True,
    )
    assert manifest["datasets_analyzed"] == ["mmlu_pro"]
    assert manifest["datasets_missing"] == ["humaneval"]


def test_empty_profile_json_is_an_error(tmp_path: Path) -> None:
    analyzer = load_analyzer()
    path = tmp_path / "sample0000.json"
    path.touch()
    with pytest.raises(ValueError, match="empty profile"):
        analyzer.load_profiles([path])
