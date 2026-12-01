from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[1]


def load_script(name: str):
    path = REPO / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def load_repo_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def online_profiles() -> list[dict]:
    return [
        {
            "spec_step_traces": [{}, {}],
            "model_acceptance_readback_ms": 4.0,
            "model_acceptance_readback_count": 2,
            "model_verify_cost_proxy_total_ms": 6.0,
            "model_verify_cost_proxy_prediction_count": 3,
            "model_verify_cost_model_predict_ms": 1.5,
            "model_draft_segment_indexed_prefetch_visible_overhead_ms": 10.0,
            "model_verify_segment_prefetch_visible_overhead_ms": 4.0,
            "model_verify_segment_prefetch_bookkeeping_ms": 2.0,
            "model_metadata_offload_ms": 8.0,
            "model_publish_ms": 2.0,
            "model_metadata_offload_bytes": 4_000_000,
        },
        {},
    ]


def test_online_overhead_uses_actual_timers_and_explicit_coverage() -> None:
    analyzer = load_script("analyze_overhead")
    result = analyzer.analyze_online(online_profiles())
    assert result["profile_count"] == 2
    assert result["rounds"] == 2
    assert result["acceptance_readback_ms_per_call"] == pytest.approx(2.0)
    assert result["acceptance_metric_profiles"] == 1
    assert result["verify_cost_proxy_ms_per_prediction"] == pytest.approx(2.0)
    assert result["verify_cost_proxy_metric_profiles"] == 1
    assert result["verify_cost_model_predict_ms_total"] == pytest.approx(1.5)
    assert result["draft_prefetch_visible_ms_per_round"] == pytest.approx(5.0)
    assert result["verify_prefetch_visible_ms_per_round"] == pytest.approx(2.0)
    assert result["verify_prefetch_bookkeeping_ms_per_round"] == pytest.approx(1.0)
    assert result["background_update_busy_ms_per_round"] == pytest.approx(5.0)
    assert result["metadata_offload_mb_total"] == pytest.approx(4.0)
    assert result["metadata_offload_mb_per_round"] == pytest.approx(2.0)


def test_missing_online_counter_is_blank_while_recorded_zero_stays_numeric() -> None:
    analyzer = load_script("analyze_overhead")
    result = analyzer.analyze_online(
        [
            {
                "spec_step_traces": [{}],
                "model_verify_segment_prefetch_visible_overhead_ms": 0.0,
            }
        ]
    )
    row = analyzer.format_online_row("mmlu_pro", result)
    assert row["acceptance_readback_ms_total"] == ""
    assert row["acceptance_metric_profiles"] == 0
    assert row["verify_prefetch_visible_ms_per_round"] == "0.000000"
    assert row["verify_visible_metric_profiles"] == 1
    assert row["metadata_offload_mb_total"] == ""


def boundary_comparison() -> dict:
    return {
        "output_len": 64,
        "cache_ratio": 0.3125,
        "segment_size": 12,
        "repeat": 0,
        "prefetch_on_k": 12,
        "verify_off_k": 8,
        "prefetch_on_verify_ms": 30.0,
        "verify_off_verify_ms": 31.5,
        "verify_delta_ms": 1.5,
        "verify_delta_pct": 5.0,
        "cpu_work_delta_pct": 1.0,
        "prefetch_on_visible_boundary_ms_per_call": 0.2,
        "prefetch_on_rank_ms_per_call": 0.05,
        "prefetch_on_boundary_submit_per_call": 4.0,
        "prefetch_on_boundary_mb_per_call": 16.0,
        "prefetch_on_cpu_routes_per_call": 100.0,
        "verify_off_cpu_routes_per_call": 101.0,
        "prefetch_on_tokens_per_call": 13.0,
        "verify_off_tokens_per_call": 9.0,
        "prefetch_on_hit_rate": 0.75,
        "verify_off_hit_rate": 0.76,
        "prefetch_on_acceptance": 0.8,
        "verify_off_acceptance": 0.81,
        "prefetch_on_graph_coverage": 1.0,
        "verify_off_graph_coverage": 1.0,
    }


def test_boundary_summary_wiring_preserves_comparison_and_failure(tmp_path: Path) -> None:
    analyzer = load_script("analyze_overhead")
    path = tmp_path / "summary.json"
    path.write_text(
        json.dumps(
            {
                "metadata": {"model_path": "/model"},
                "comparisons": [boundary_comparison()],
                "failures": [
                    {"case": {"mode": "verify_prefetch_off"}, "error": "fixture"}
                ],
            }
        ),
        encoding="utf-8",
    )
    rows, failures, record = analyzer.load_boundary_summary(path)
    assert rows == [boundary_comparison()]
    assert failures == [
        {"case": '{"mode": "verify_prefetch_off"}', "error": "fixture"}
    ]
    assert record["status"] == "loaded"
    assert record["comparison_count"] == 1
    assert record["failure_count"] == 1
    assert len(record["sha256"]) == 64


def test_boundary_summary_rejects_incomplete_comparison(tmp_path: Path) -> None:
    analyzer = load_script("analyze_overhead")
    path = tmp_path / "summary.json"
    path.write_text(
        json.dumps({"comparisons": [{"output_len": 64}], "failures": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing fields"):
        analyzer.load_boundary_summary(path)


def test_current_boundary_comparison_output_is_accepted(tmp_path: Path) -> None:
    analyzer = load_script("analyze_overhead")
    boundary = load_repo_module(
        "bench_verify_boundary_overhead_e7",
        REPO / "benchmarks" / "micro" / "bench_verify_boundary_overhead.py",
    )
    common = {
        "output_len": 64,
        "cache_ratio": 0.3125,
        "segment_size": 12,
        "repeat": 0,
        "verify_cpu_routes_per_call": 100.0,
        "verify_forward_ms_avg": 30.0,
        "verify_tokens_per_call": 13.0,
        "route_hit_rate": 0.75,
        "acceptance_rate": 0.8,
        "verify_graph_coverage": 1.0,
        "verify_segment_prefetch_visible_overhead_per_call_ms": 0.2,
        "verify_segment_prefetch_rank_per_call_ms": 0.05,
        "verify_segment_prefetch_submit_per_call": 4.0,
        "verify_segment_submitted_mb_per_call": 16.0,
    }
    comparisons = boundary._comparison_rows(
        [
            {**common, "mode": "verify_prefetch_on", "max_draft_tokens": 12},
            {**common, "mode": "verify_prefetch_off", "max_draft_tokens": 8},
        ]
    )
    path = tmp_path / "summary.json"
    path.write_text(
        json.dumps({"comparisons": comparisons, "failures": []}),
        encoding="utf-8",
    )
    rows, failures, record = analyzer.load_boundary_summary(path)
    assert rows == comparisons
    assert failures == []
    assert record["comparison_count"] == 1


def write_profile_run(run_dir: Path) -> None:
    run_dir.mkdir(parents=True)
    with (run_dir / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["dataset", "tpot_ms_mean"])
        writer.writeheader()
        writer.writerow({"dataset": "mmlu_pro", "tpot_ms_mean": "30"})
    profile_dir = run_dir / "case_profiles"
    profile_dir.mkdir()
    for index, profile in enumerate(online_profiles()):
        (profile_dir / f"sample{index:04d}.json").write_text(
            json.dumps(profile),
            encoding="utf-8",
        )


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def test_e7_analysis_writes_online_boundary_failures_and_manifest(tmp_path: Path) -> None:
    analyzer = load_script("analyze_overhead")
    run = tmp_path / "run"
    write_profile_run(run)
    boundary = tmp_path / "boundary.json"
    boundary.write_text(
        json.dumps(
            {
                "metadata": {"output_dir": "/fixture"},
                "comparisons": [boundary_comparison()],
                "failures": [],
            }
        ),
        encoding="utf-8",
    )
    output = tmp_path / "analysis" / "e7_overhead.csv"
    manifest = analyzer.analyze(
        run,
        output,
        datasets=["mmlu_pro"],
        boundary_summary=boundary,
    )

    online = read_csv(output)[0]
    assert online["acceptance_readback_ms_per_call"] == "2.000000"
    assert online["verify_cost_proxy_ms_per_prediction"] == "2.000000"
    assert online["background_update_busy_ms_per_round"] == "5.000000"
    assert online["semantics"].startswith("actual_online_counters")
    boundary_rows = read_csv(output.with_name("e7_boundary.csv"))
    assert boundary_rows[0]["verify_delta_ms"] == "1.5"
    assert read_csv(output.with_name("e7_boundary_failures.csv")) == []
    assert manifest["boundary"]["status"] == "loaded"
    assert manifest["boundary"]["comparison_count"] == 1
    assert (output.with_name("e7_analysis_manifest.json")).is_file()


def test_e7_analysis_without_boundary_writes_header_only_and_status(tmp_path: Path) -> None:
    analyzer = load_script("analyze_overhead")
    run = tmp_path / "run"
    write_profile_run(run)
    output = tmp_path / "e7_overhead.csv"
    manifest = analyzer.analyze(run, output, datasets=["mmlu_pro"])
    assert manifest["boundary"] == {"status": "not_provided"}
    assert read_csv(output.with_name("e7_boundary.csv")) == []
    assert read_csv(output.with_name("e7_boundary_failures.csv")) == []
