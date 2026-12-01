#!/usr/bin/env python3
"""Aggregate CACHED E7 online counters and boundary-benchmark output.

All unavailable counters remain blank with coverage columns. Predicted verify
latency is never reported as estimator execution latency, and asynchronous busy
time is labelled separately from exposed critical-path overhead.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from analyze_mechanism_runs import (  # noqa: E402
    DATASETS,
    csv_values,
    discover_dataset_dirs,
    format_optional,
    load_profiles,
    optional_number,
    profile_files,
    profile_rounds,
    write_rows,
)


ONLINE_FIELDS = [
    "dataset",
    "profile_count",
    "rounds",
    "round_metric_profiles",
    "acceptance_readback_ms_total",
    "acceptance_readback_count",
    "acceptance_readback_ms_per_call",
    "acceptance_metric_profiles",
    "verify_cost_proxy_ms_total",
    "verify_cost_prediction_count",
    "verify_cost_proxy_ms_per_prediction",
    "verify_cost_proxy_metric_profiles",
    "verify_cost_model_predict_ms_total",
    "verify_cost_model_metric_profiles",
    "draft_prefetch_visible_ms_per_round",
    "draft_visible_metric_profiles",
    "verify_prefetch_visible_ms_per_round",
    "verify_visible_metric_profiles",
    "verify_prefetch_bookkeeping_ms_per_round",
    "verify_bookkeeping_metric_profiles",
    "background_update_busy_ms_per_round",
    "background_update_metric_profiles",
    "metadata_offload_mb_total",
    "metadata_offload_mb_per_round",
    "metadata_metric_profiles",
    "semantics",
]

BOUNDARY_FIELDS = [
    "output_len",
    "cache_ratio",
    "segment_size",
    "repeat",
    "prefetch_on_k",
    "verify_off_k",
    "prefetch_on_verify_ms",
    "verify_off_verify_ms",
    "verify_delta_ms",
    "verify_delta_pct",
    "cpu_work_delta_pct",
    "prefetch_on_visible_boundary_ms_per_call",
    "prefetch_on_rank_ms_per_call",
    "prefetch_on_boundary_submit_per_call",
    "prefetch_on_boundary_mb_per_call",
    "prefetch_on_cpu_routes_per_call",
    "verify_off_cpu_routes_per_call",
    "prefetch_on_tokens_per_call",
    "verify_off_tokens_per_call",
    "prefetch_on_hit_rate",
    "verify_off_hit_rate",
    "prefetch_on_acceptance",
    "verify_off_acceptance",
    "prefetch_on_graph_coverage",
    "verify_off_graph_coverage",
]

BOUNDARY_FAILURE_FIELDS = ["case", "error"]


def total_with_coverage(
    profiles: list[dict[str, Any]],
    key: str,
) -> tuple[float | None, int]:
    values = [
        value
        for profile in profiles
        if (value := optional_number(profile, key)) is not None
    ]
    return (sum(values), len(values)) if values else (None, 0)


def paired_total(
    profiles: list[dict[str, Any]],
    first_key: str,
    second_key: str,
) -> tuple[float | None, float | None, int]:
    first_total = 0.0
    second_total = 0.0
    measured = 0
    for profile in profiles:
        first = optional_number(profile, first_key)
        second = optional_number(profile, second_key)
        if first is None or second is None:
            continue
        first_total += first
        second_total += second
        measured += 1
    if not measured:
        return None, None, 0
    return first_total, second_total, measured


def per_round_total(
    profiles: list[dict[str, Any]],
    keys: tuple[str, ...],
) -> tuple[float | None, int, int]:
    total = 0.0
    measured_rounds = 0
    measured_profiles = 0
    for profile in profiles:
        rounds = profile_rounds(profile)
        values = [optional_number(profile, key) for key in keys]
        if rounds is None or any(value is None for value in values):
            continue
        total += sum(float(value) for value in values if value is not None)
        measured_rounds += rounds
        measured_profiles += 1
    return (
        total / measured_rounds if measured_rounds else None,
        measured_rounds,
        measured_profiles,
    )


def analyze_online(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    rounds_by_profile = [profile_rounds(profile) for profile in profiles]
    rounds = sum(value for value in rounds_by_profile if value is not None)
    round_profiles = sum(value is not None for value in rounds_by_profile)

    acceptance_ms, acceptance_count, acceptance_profiles = paired_total(
        profiles,
        "acceptance_readback_ms",
        "acceptance_readback_count",
    )
    proxy_ms, proxy_count, proxy_profiles = paired_total(
        profiles,
        "verify_cost_proxy_total_ms",
        "verify_cost_proxy_prediction_count",
    )
    model_predict_ms, model_predict_profiles = total_with_coverage(
        profiles,
        "verify_cost_model_predict_ms",
    )
    draft_visible, _, draft_visible_profiles = per_round_total(
        profiles,
        ("draft_segment_indexed_prefetch_visible_overhead_ms",),
    )
    verify_visible, _, verify_visible_profiles = per_round_total(
        profiles,
        ("verify_segment_prefetch_visible_overhead_ms",),
    )
    verify_bookkeeping, _, verify_bookkeeping_profiles = per_round_total(
        profiles,
        ("verify_segment_prefetch_bookkeeping_ms",),
    )
    background_busy, _, background_profiles = per_round_total(
        profiles,
        ("metadata_offload_ms", "publish_ms"),
    )
    metadata_bytes, metadata_profiles = total_with_coverage(
        profiles,
        "metadata_offload_bytes",
    )
    metadata_rounds = sum(
        current_rounds
        for profile in profiles
        if optional_number(profile, "metadata_offload_bytes") is not None
        and (current_rounds := profile_rounds(profile)) is not None
    )

    return {
        "profile_count": len(profiles),
        "rounds": rounds,
        "round_metric_profiles": round_profiles,
        "acceptance_readback_ms_total": acceptance_ms,
        "acceptance_readback_count": acceptance_count,
        "acceptance_readback_ms_per_call": (
            acceptance_ms / acceptance_count
            if acceptance_ms is not None and acceptance_count
            else None
        ),
        "acceptance_metric_profiles": acceptance_profiles,
        "verify_cost_proxy_ms_total": proxy_ms,
        "verify_cost_prediction_count": proxy_count,
        "verify_cost_proxy_ms_per_prediction": (
            proxy_ms / proxy_count if proxy_ms is not None and proxy_count else None
        ),
        "verify_cost_proxy_metric_profiles": proxy_profiles,
        "verify_cost_model_predict_ms_total": model_predict_ms,
        "verify_cost_model_metric_profiles": model_predict_profiles,
        "draft_prefetch_visible_ms_per_round": draft_visible,
        "draft_visible_metric_profiles": draft_visible_profiles,
        "verify_prefetch_visible_ms_per_round": verify_visible,
        "verify_visible_metric_profiles": verify_visible_profiles,
        "verify_prefetch_bookkeeping_ms_per_round": verify_bookkeeping,
        "verify_bookkeeping_metric_profiles": verify_bookkeeping_profiles,
        "background_update_busy_ms_per_round": background_busy,
        "background_update_metric_profiles": background_profiles,
        "metadata_offload_mb_total": (
            metadata_bytes / 1e6 if metadata_bytes is not None else None
        ),
        "metadata_offload_mb_per_round": (
            metadata_bytes / 1e6 / metadata_rounds
            if metadata_bytes is not None and metadata_rounds
            else None
        ),
        "metadata_metric_profiles": metadata_profiles,
        "semantics": "actual_online_counters;visible_and_background_times_not_additive",
    }


def format_online_row(dataset: str, result: dict[str, Any]) -> dict[str, Any]:
    integer_fields = {
        "profile_count",
        "rounds",
        "round_metric_profiles",
        "acceptance_metric_profiles",
        "verify_cost_proxy_metric_profiles",
        "verify_cost_model_metric_profiles",
        "draft_visible_metric_profiles",
        "verify_visible_metric_profiles",
        "verify_bookkeeping_metric_profiles",
        "background_update_metric_profiles",
        "metadata_metric_profiles",
    }
    count_fields = {"acceptance_readback_count", "verify_cost_prediction_count"}
    row: dict[str, Any] = {"dataset": dataset}
    for field in ONLINE_FIELDS[1:]:
        value = result[field]
        if field in integer_fields:
            row[field] = int(value)
        elif field in count_fields:
            row[field] = format_optional(value, 0)
        elif field == "semantics":
            row[field] = value
        else:
            row[field] = format_optional(value, 6)
    return row


def load_boundary_summary(
    path: Path | None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], dict[str, Any]]:
    if path is None:
        return [], [], {"status": "not_provided"}
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("boundary summary must contain a JSON object")
    comparisons = payload.get("comparisons")
    failures = payload.get("failures", [])
    if not isinstance(comparisons, list) or not isinstance(failures, list):
        raise ValueError("boundary summary comparisons/failures must be lists")
    rows: list[dict[str, Any]] = []
    for index, comparison in enumerate(comparisons):
        if not isinstance(comparison, dict):
            raise ValueError(f"boundary comparison {index} must be an object")
        missing = [field for field in BOUNDARY_FIELDS if field not in comparison]
        if missing:
            raise ValueError(f"boundary comparison {index} missing fields: {missing}")
        rows.append({field: comparison[field] for field in BOUNDARY_FIELDS})
    failure_rows: list[dict[str, str]] = []
    for index, failure in enumerate(failures):
        if not isinstance(failure, dict):
            raise ValueError(f"boundary failure {index} must be an object")
        failure_rows.append(
            {
                "case": json.dumps(failure.get("case", {}), sort_keys=True),
                "error": str(failure.get("error", "")),
            }
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return rows, failure_rows, {
        "status": "loaded",
        "path": str(path),
        "sha256": digest,
        "comparison_count": len(rows),
        "failure_count": len(failure_rows),
        "benchmark_metadata": payload.get("metadata", {}),
    }


def analyze(
    run_root: Path,
    output_path: Path,
    *,
    datasets: list[str],
    dataset_map: str = "",
    allow_missing_datasets: bool = False,
    boundary_summary: Path | None = None,
) -> dict[str, Any]:
    discovered, missing = discover_dataset_dirs(
        run_root,
        datasets,
        dataset_map=dataset_map,
        allow_missing=allow_missing_datasets,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    online_rows: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}
    for dataset in datasets:
        if dataset not in discovered:
            continue
        paths = profile_files(discovered[dataset])
        profiles = load_profiles(paths)
        online_rows.append(format_online_row(dataset, analyze_online(profiles)))
        inputs[dataset] = {
            "run_dir": str(discovered[dataset]),
            "profile_count": len(paths),
            "profile_files": [str(path) for path in paths],
        }
    write_rows(output_path, ONLINE_FIELDS, online_rows)

    boundary_rows, boundary_failures, boundary_record = load_boundary_summary(
        boundary_summary
    )
    boundary_path = output_path.with_name("e7_boundary.csv")
    boundary_failures_path = output_path.with_name("e7_boundary_failures.csv")
    write_rows(boundary_path, BOUNDARY_FIELDS, boundary_rows)
    write_rows(
        boundary_failures_path,
        BOUNDARY_FAILURE_FIELDS,
        boundary_failures,
    )

    manifest = {
        "schema_version": 1,
        "run_root": str(run_root),
        "datasets_requested": datasets,
        "datasets_analyzed": [dataset for dataset in datasets if dataset in discovered],
        "datasets_missing": missing,
        "inputs": inputs,
        "online_output": str(output_path),
        "boundary_output": str(boundary_path),
        "boundary_failures_output": str(boundary_failures_path),
        "boundary": boundary_record,
        "counter_policy": {
            "estimator": "actual acceptance readback and verify-cost proxy compute timers",
            "missing": "blank; never coerced to zero",
            "background": "reported separately and not added to critical-path time",
        },
    }
    manifest_path = output_path.with_name("e7_analysis_manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--dataset-map", default="")
    parser.add_argument("--allow-missing-datasets", action="store_true")
    parser.add_argument(
        "--boundary-summary",
        type=Path,
        default=None,
        help="Optional summary.json from bench_verify_boundary_overhead.py.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = analyze(
            args.run.expanduser().resolve(),
            args.output.expanduser().resolve(),
            datasets=csv_values(str(args.datasets)),
            dataset_map=str(args.dataset_map),
            allow_missing_datasets=bool(args.allow_missing_datasets),
            boundary_summary=(
                args.boundary_summary.expanduser().resolve()
                if args.boundary_summary is not None
                else None
            ),
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"[overhead] FAILED: {error}")
        return 1
    print(
        f"[overhead] analyzed {len(manifest['datasets_analyzed'])} datasets; "
        f"output={args.output} boundary={manifest['boundary']['status']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
