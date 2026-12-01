#!/usr/bin/env python3
"""Aggregate CACHED E2--E4 mechanism tables from evaluation profiles.

The analysis is CPU-only. Missing counters remain blank with an explicit scope
or coverage count; absent CUDA-graph counters are never reinterpreted as a
perfect measurement and absent latency components are never converted to zero.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


DATASETS = ("mt_bench", "humaneval", "mmlu_pro")
MAX_POSITION = 8
MAX_K = 12
E4_COMPONENTS = (
    ("draft", "spec_draft_ms"),
    ("verify", "spec_verify_ms"),
    ("cpu_expert", "cpu_compute_ms"),
    ("prefetch_wait", "prefetch_wait_ms"),
    ("metadata_offload", "metadata_offload_ms"),
    ("accept", "spec_accept_ms"),
    ("rollback", "spec_rollback_ms"),
    ("start_draft", "spec_start_draft_ms"),
    ("prepare_verify", "spec_prepare_verify_ms"),
    ("publish", "publish_ms"),
)


def csv_values(specification: str) -> list[str]:
    values = [item.strip() for item in specification.split(",") if item.strip()]
    if not values:
        raise ValueError("dataset selection must not be empty")
    unknown = sorted(set(values) - set(DATASETS))
    if unknown:
        raise ValueError(f"unsupported datasets: {unknown}")
    if len(values) != len(set(values)):
        raise ValueError("dataset selection must not contain duplicates")
    return values


def parse_dataset_map(run_root: Path, specification: str) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for raw in specification.split(","):
        if not raw.strip():
            continue
        if "=" not in raw:
            raise ValueError(f"dataset map entry must be DATASET=PATH: {raw}")
        dataset, path_text = (item.strip() for item in raw.split("=", 1))
        if dataset not in DATASETS or not path_text:
            raise ValueError(f"invalid dataset map entry: {raw}")
        if dataset in mapping:
            raise ValueError(f"duplicate dataset map entry: {dataset}")
        path = Path(path_text).expanduser()
        mapping[dataset] = (path if path.is_absolute() else run_root / path).resolve()
    return mapping


def profile_files(run_dir: Path) -> list[Path]:
    return sorted(
        path
        for profile_dir in run_dir.rglob("*_profiles")
        if profile_dir.is_dir()
        for path in profile_dir.glob("sample*.json")
    )


def summary_datasets(path: Path) -> set[str]:
    if not path.is_file():
        return set()
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            str(row.get("dataset", "")).strip()
            for row in csv.DictReader(stream)
            if str(row.get("dataset", "")).strip()
        }


def discover_dataset_dirs(
    run_root: Path,
    datasets: list[str],
    *,
    dataset_map: str = "",
    allow_missing: bool = False,
) -> tuple[dict[str, Path], list[str]]:
    explicit = parse_dataset_map(run_root, dataset_map)
    discovered: dict[str, Path] = {}
    missing: list[str] = []
    summaries = sorted(run_root.rglob("summary.csv"))
    for dataset in datasets:
        if dataset in explicit:
            candidates = [explicit[dataset]]
        else:
            candidates = sorted(
                {
                    summary.parent.resolve()
                    for summary in summaries
                    if dataset in summary_datasets(summary)
                }
            )
            conventional = [
                run_root / dataset,
                run_root / "datasets" / dataset,
            ]
            candidates.extend(
                path.resolve()
                for path in conventional
                if path.is_dir() and profile_files(path)
            )
            candidates = sorted(set(candidates))
        candidates = [path for path in candidates if path.is_dir() and profile_files(path)]
        if not candidates:
            if allow_missing:
                missing.append(dataset)
                continue
            raise FileNotFoundError(
                f"no profile-bearing run directory for {dataset!r} under {run_root}"
            )
        if len(candidates) > 1:
            choices = ", ".join(str(path) for path in candidates)
            raise ValueError(
                f"multiple runs found for {dataset!r}: {choices}; use --dataset-map"
            )
        discovered[dataset] = candidates[0]
    return discovered, missing


def load_profiles(paths: Iterable[Path]) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for path in paths:
        if path.stat().st_size <= 0:
            raise ValueError(f"empty profile JSON: {path}")
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"profile JSON must contain an object: {path}")
        profiles.append(payload)
    if not profiles:
        raise ValueError("profile selection must not be empty")
    return profiles


def optional_number(profile: dict[str, Any], key: str) -> float | None:
    candidates = (key,) if key.startswith("model_") else (key, f"model_{key}")
    for candidate in candidates:
        value = profile.get(candidate)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return float(value)
    return None


def profile_rounds(profile: dict[str, Any]) -> int | None:
    if "spec_step_traces" not in profile:
        return None
    traces = profile["spec_step_traces"]
    if not isinstance(traces, list):
        raise ValueError("spec_step_traces must be a list when present")
    return len(traces)


def analyze_e2(
    profiles: list[dict[str, Any]],
    *,
    max_position: int = MAX_POSITION,
    max_k: int = MAX_K,
) -> dict[str, Any]:
    eligible = defaultdict(int)
    accepted_at = defaultdict(int)
    k_hist = defaultdict(int)
    predicted_sum = defaultdict(float)
    predicted_count = defaultdict(int)
    total_rounds = 0
    total_drafted = 0
    total_accepted = 0
    trace_profiles = 0

    for profile in profiles:
        rounds = profile_rounds(profile)
        if rounds is None:
            continue
        trace_profiles += 1
        for step in profile["spec_step_traces"]:
            if not isinstance(step, dict):
                raise ValueError("spec_step_traces entries must be objects")
            sequences = step.get("sequences", [])
            if not isinstance(sequences, list):
                raise ValueError("trace sequences must be a list")
            for sequence in sequences:
                if not isinstance(sequence, dict):
                    raise ValueError("trace sequence entries must be objects")
                drafted = int(sequence.get("drafted_tokens", 0) or 0)
                accepted = int(sequence.get("accepted_draft_tokens", 0) or 0)
                if drafted < 0 or accepted < 0 or accepted > drafted:
                    raise ValueError(
                        f"invalid drafted/accepted counts: {drafted}/{accepted}"
                    )
                if drafted == 0:
                    continue
                if drafted > max_k:
                    raise ValueError(f"observed draft K={drafted} exceeds max K={max_k}")
                total_rounds += 1
                total_drafted += drafted
                total_accepted += accepted
                k_hist[drafted] += 1
                predicted = sequence.get("predicted_alpha")
                if predicted is not None and not isinstance(predicted, list):
                    raise ValueError("predicted_alpha must be a list when present")
                for position in range(1, max_position + 1):
                    if drafted >= position:
                        eligible[position] += 1
                        if accepted >= position:
                            accepted_at[position] += 1
                        if (
                            isinstance(predicted, list)
                            and position <= len(predicted)
                            and isinstance(predicted[position - 1], (int, float))
                        ):
                            predicted_sum[position] += float(predicted[position - 1])
                            predicted_count[position] += 1

    conditional = {
        position: (
            accepted_at[position] / eligible[position]
            if eligible[position]
            else None
        )
        for position in range(1, max_position + 1)
    }
    return {
        "profile_count": len(profiles),
        "trace_profile_count": trace_profiles,
        "missing_trace_profile_count": len(profiles) - trace_profiles,
        "total_rounds": total_rounds,
        "drafted_mean": total_drafted / total_rounds if total_rounds else None,
        "mal": total_accepted / total_rounds if total_rounds else None,
        "token_acceptance": (
            total_accepted / total_drafted if total_drafted else None
        ),
        "status": "ok" if total_rounds else "no_trace_rounds",
        "eligible": dict(eligible),
        "accepted_at": dict(accepted_at),
        "conditional": conditional,
        "k_hist": dict(k_hist),
        "predicted_sum": dict(predicted_sum),
        "predicted_count": dict(predicted_count),
    }


def complete_pair(
    profiles: list[dict[str, Any]],
    numerator_key: str,
    denominator_key: str,
) -> tuple[float, float, int]:
    numerator = 0.0
    denominator = 0.0
    measured = 0
    for profile in profiles:
        current_num = optional_number(profile, numerator_key)
        current_den = optional_number(profile, denominator_key)
        if current_num is None or current_den is None:
            continue
        numerator += current_num
        denominator += current_den
        measured += 1
    return numerator, denominator, measured


def analyze_e3(profiles: list[dict[str, Any]]) -> dict[str, Any]:
    misses, active, hit_profiles = complete_pair(
        profiles,
        "verify_pre_transfer_cache_miss_sum",
        "verify_pre_transfer_active_count_sum",
    )
    if hit_profiles == 0:
        hit_rate = None
        hit_scope = "unavailable"
    elif active <= 0.0:
        hit_rate = None
        hit_scope = "zero_denominator"
    else:
        if misses < 0.0 or misses > active:
            raise ValueError(f"invalid verify cache miss/active totals: {misses}/{active}")
        hit_rate = 1.0 - misses / active
        hit_scope = "verify_pre_transfer_routes"

    cpu_routes, active_routes, cpu_profiles = complete_pair(
        profiles,
        "verify_execution_cpu_routes_sum",
        "verify_execution_active_routes_sum",
    )
    if cpu_profiles and active_routes > 0.0:
        if cpu_routes < 0.0 or cpu_routes > active_routes:
            raise ValueError(
                f"invalid verify CPU/active route totals: {cpu_routes}/{active_routes}"
            )
        cpu_fraction = cpu_routes / active_routes
        cpu_scope = "verify_execution_routes"
    else:
        ratios = [
            value
            for profile in profiles
            if (value := optional_number(profile, "cpu_route_ratio")) is not None
        ]
        if ratios:
            if any(value < 0.0 or value > 1.0 for value in ratios):
                raise ValueError("CPU route ratios must be between 0 and 1")
            cpu_fraction = sum(ratios) / len(ratios)
            cpu_profiles = len(ratios)
            cpu_scope = "profile_cpu_route_ratio_mean"
        else:
            cpu_fraction = None
            cpu_profiles = 0
            cpu_scope = "unavailable"

    published = 0.0
    committed = 0.0
    transfer_profiles = 0
    for profile in profiles:
        current_bytes = optional_number(profile, "prefetch_published_bytes")
        current_accepted = optional_number(profile, "spec_accepted_tokens_total")
        current_verify = optional_number(profile, "spec_run_verify_calls")
        if None in {current_bytes, current_accepted, current_verify}:
            continue
        published += float(current_bytes)
        committed += float(current_accepted) + float(current_verify)
        transfer_profiles += 1
    return {
        "profile_count": len(profiles),
        "verify_hit_rate": hit_rate,
        "verify_hit_scope": hit_scope,
        "verify_hit_profiles": hit_profiles,
        "cpu_routed_frac": cpu_fraction,
        "cpu_frac_scope": cpu_scope,
        "cpu_metric_profiles": cpu_profiles,
        "mb_per_token": (
            published / 1e6 / committed
            if transfer_profiles and committed > 0.0
            else None
        ),
        "transfer_metric_profiles": transfer_profiles,
        "committed_tokens": committed if transfer_profiles else None,
        "published_gb": published / 1e9 if transfer_profiles else None,
    }


def analyze_e4(profiles: list[dict[str, Any]]) -> list[dict[str, Any]]:
    total_rounds = sum(rounds or 0 for profile in profiles if (rounds := profile_rounds(profile)) is not None)
    rows: list[dict[str, Any]] = []
    for component, key in E4_COMPONENTS:
        total_ms = 0.0
        measured_rounds = 0
        measured_profiles = 0
        for profile in profiles:
            rounds = profile_rounds(profile)
            value = optional_number(profile, key)
            if rounds is None or value is None:
                continue
            total_ms += value
            measured_rounds += rounds
            measured_profiles += 1
        rows.append(
            {
                "component": component,
                "total_rounds": total_rounds,
                "measured_rounds": measured_rounds,
                "measured_profiles": measured_profiles,
                "missing_profiles": len(profiles) - measured_profiles,
                "busy_ms_per_round": (
                    total_ms / measured_rounds if measured_rounds else None
                ),
                "semantics": "overlapped_busy_time_not_additive",
            }
        )
    return rows


def format_optional(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def write_rows(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def analyze(
    run_root: Path,
    output_dir: Path,
    *,
    datasets: list[str],
    dataset_map: str = "",
    allow_missing_datasets: bool = False,
) -> dict[str, Any]:
    discovered, missing = discover_dataset_dirs(
        run_root,
        datasets,
        dataset_map=dataset_map,
        allow_missing=allow_missing_datasets,
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    e2_progress: list[dict[str, Any]] = []
    e2_k: list[dict[str, Any]] = []
    e2_summary: list[dict[str, Any]] = []
    e2_calibration: list[dict[str, Any]] = []
    e3_rows: list[dict[str, Any]] = []
    e4_rows: list[dict[str, Any]] = []
    inputs: dict[str, Any] = {}

    for dataset in datasets:
        if dataset not in discovered:
            continue
        paths = profile_files(discovered[dataset])
        profiles = load_profiles(paths)
        inputs[dataset] = {
            "run_dir": str(discovered[dataset]),
            "profile_count": len(paths),
            "profile_files": [str(path) for path in paths],
        }

        e2 = analyze_e2(profiles)
        for position in range(1, MAX_POSITION + 1):
            e2_progress.append(
                {
                    "dataset": dataset,
                    "position": position,
                    "eligible_rounds": e2["eligible"].get(position, 0),
                    "accepted_rounds": e2["accepted_at"].get(position, 0),
                    "conditional_acceptance": format_optional(
                        e2["conditional"][position], 4
                    ),
                }
            )
            count = e2["predicted_count"].get(position, 0)
            e2_calibration.append(
                {
                    "dataset": dataset,
                    "position": position,
                    "predicted_alpha_mean": (
                        format_optional(e2["predicted_sum"].get(position, 0.0) / count, 4)
                        if count
                        else ""
                    ),
                    "actual_alpha": format_optional(
                        e2["conditional"][position], 4
                    ),
                    "n_predictions": count,
                }
            )
        for k in range(1, MAX_K + 1):
            rounds = e2["k_hist"].get(k, 0)
            fraction = rounds / e2["total_rounds"] if e2["total_rounds"] else None
            e2_k.append(
                {
                    "dataset": dataset,
                    "k": k,
                    "rounds": rounds,
                    "fraction": format_optional(fraction, 6),
                    "frac_rounds_pct": format_optional(
                        None if fraction is None else 100.0 * fraction, 3
                    ),
                }
            )
        e2_summary.append(
            {
                "dataset": dataset,
                "profile_count": e2["profile_count"],
                "trace_profile_count": e2["trace_profile_count"],
                "missing_trace_profile_count": e2["missing_trace_profile_count"],
                "rounds": e2["total_rounds"],
                "drafted_mean": format_optional(e2["drafted_mean"], 3),
                "mal": format_optional(e2["mal"], 3),
                "token_acceptance": format_optional(e2["token_acceptance"], 4),
                "status": e2["status"],
            }
        )

        e3 = analyze_e3(profiles)
        e3_rows.append(
            {
                "dataset": dataset,
                "profile_count": e3["profile_count"],
                "verify_hit_rate": format_optional(e3["verify_hit_rate"], 4),
                "verify_hit_scope": e3["verify_hit_scope"],
                "verify_hit_profiles": e3["verify_hit_profiles"],
                "cpu_routed_frac": format_optional(e3["cpu_routed_frac"], 4),
                "cpu_frac_scope": e3["cpu_frac_scope"],
                "cpu_metric_profiles": e3["cpu_metric_profiles"],
                "mb_per_token": format_optional(e3["mb_per_token"], 3),
                "transfer_metric_profiles": e3["transfer_metric_profiles"],
                "committed_tokens": format_optional(e3["committed_tokens"], 0),
                "published_gb": format_optional(e3["published_gb"], 6),
            }
        )
        for row in analyze_e4(profiles):
            e4_rows.append(
                {
                    "dataset": dataset,
                    **{
                        key: (
                            format_optional(value, 4)
                            if key == "busy_ms_per_round"
                            else value
                        )
                        for key, value in row.items()
                    },
                }
            )

    outputs = {
        "e2_spec_progress.csv": (
            ["dataset", "position", "eligible_rounds", "accepted_rounds", "conditional_acceptance"],
            e2_progress,
        ),
        "e2_k_dist.csv": (
            ["dataset", "k", "rounds", "fraction", "frac_rounds_pct"],
            e2_k,
        ),
        "e2_summary.csv": (
            [
                "dataset", "profile_count", "trace_profile_count",
                "missing_trace_profile_count", "rounds", "drafted_mean", "mal",
                "token_acceptance", "status",
            ],
            e2_summary,
        ),
        "e2_calibration.csv": (
            ["dataset", "position", "predicted_alpha_mean", "actual_alpha", "n_predictions"],
            e2_calibration,
        ),
        "e3_cache_behavior.csv": (
            [
                "dataset", "profile_count", "verify_hit_rate", "verify_hit_scope",
                "verify_hit_profiles", "cpu_routed_frac", "cpu_frac_scope",
                "cpu_metric_profiles", "mb_per_token", "transfer_metric_profiles",
                "committed_tokens", "published_gb",
            ],
            e3_rows,
        ),
        "e4_latency_breakdown.csv": (
            [
                "dataset", "component", "total_rounds", "measured_rounds",
                "measured_profiles", "missing_profiles", "busy_ms_per_round",
                "semantics",
            ],
            e4_rows,
        ),
    }
    for filename, (fieldnames, rows) in outputs.items():
        write_rows(output_dir / filename, fieldnames, rows)

    manifest = {
        "schema_version": 1,
        "run_root": str(run_root),
        "datasets_requested": datasets,
        "datasets_analyzed": [dataset for dataset in datasets if dataset in discovered],
        "datasets_missing": missing,
        "inputs": inputs,
        "outputs": sorted(outputs),
        "missing_field_policy": {
            "cache_hit": "blank unless miss and active counters have a positive denominator",
            "cpu_routes": "verify-route totals, else mean profile cpu_route_ratio, else blank",
            "latency": "blank unless the component and trace-round denominator are present",
        },
    }
    (output_dir / "analysis_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument(
        "--dataset-map",
        default="",
        help="Optional DATASET=relative/or/absolute/run/path entries.",
    )
    parser.add_argument("--allow-missing-datasets", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        datasets = csv_values(str(args.datasets))
        manifest = analyze(
            args.run.expanduser().resolve(),
            args.output.expanduser().resolve(),
            datasets=datasets,
            dataset_map=str(args.dataset_map),
            allow_missing_datasets=bool(args.allow_missing_datasets),
        )
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as error:
        print(f"[mech] FAILED: {error}")
        return 1
    print(
        f"[mech] analyzed {len(manifest['datasets_analyzed'])} datasets; "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
