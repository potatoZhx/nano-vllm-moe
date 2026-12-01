#!/usr/bin/env python3
"""Collect E1/E5 TPOT and speculative metrics into one stable CSV."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


FIELDS = [
    "label",
    "dataset",
    "tpot_ms_mean",
    "tpot_ms_p50",
    "tpot_ms_p90",
    "tpot_ms_p99",
    "rounds",
    "drafted_mean",
    "mal",
    "token_acceptance",
    "verify_hit_rate",
    "cpu_routed_frac",
    "mb_per_token",
]


def find_dataset_dir(run_dir: Path, dataset: str) -> Path | None:
    for candidate in (run_dir / dataset, run_dir / "datasets" / dataset):
        if candidate.is_dir():
            return candidate
    summary = run_dir / "summary.csv"
    if summary.is_file():
        with summary.open(newline="", encoding="utf-8") as stream:
            first = next(csv.DictReader(stream), {})
        if first.get("dataset", dataset) == dataset:
            return run_dir
    return None


def number(profile: dict[str, Any], key: str) -> float:
    for candidate in (key, f"model_{key}"):
        value = profile.get(candidate)
        if isinstance(value, (int, float)):
            return float(value)
    return 0.0


def load_profiles(dataset_dir: Path) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for profile_dir in sorted(dataset_dir.glob("*_profiles")):
        for path in sorted(profile_dir.glob("sample*.json")):
            if path.stat().st_size <= 0:
                raise ValueError(f"empty profile JSON: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict):
                raise ValueError(f"profile JSON must be an object: {path}")
            profiles.append(payload)
    return profiles


def speculative_metrics(profiles: list[dict[str, Any]]) -> dict[str, float | None]:
    rounds = sum(len(profile.get("spec_step_traces") or []) for profile in profiles)
    drafted = sum(number(profile, "spec_draft_tokens_total") for profile in profiles)
    accepted = sum(number(profile, "spec_accepted_tokens_total") for profile in profiles)
    verify_calls = sum(number(profile, "spec_run_verify_calls") for profile in profiles)
    miss = sum(number(profile, "verify_pre_transfer_cache_miss_sum") for profile in profiles)
    active = sum(number(profile, "verify_pre_transfer_active_count_sum") for profile in profiles)
    cpu_routes = sum(number(profile, "verify_execution_cpu_routes_sum") for profile in profiles)
    active_routes = sum(number(profile, "verify_execution_active_routes_sum") for profile in profiles)
    published_bytes = sum(number(profile, "prefetch_published_bytes") for profile in profiles)
    committed = accepted + verify_calls
    return {
        "rounds": float(rounds),
        "drafted_mean": drafted / rounds if rounds else 0.0,
        "mal": accepted / rounds if rounds else 0.0,
        "token_acceptance": accepted / drafted if drafted else 0.0,
        "verify_hit_rate": 1.0 - miss / active if active > 0.0 else None,
        "cpu_routed_frac": cpu_routes / active_routes if active_routes > 0.0 else None,
        "mb_per_token": published_bytes / 1e6 / committed if committed > 0.0 else None,
    }


def parse_label_map(run_root: Path, specification: str) -> dict[str, Path]:
    if not specification.strip():
        return {
            path.name: path
            for path in sorted(run_root.iterdir())
            if (
                path.is_dir()
                and not path.name.startswith(".")
                and (
                    (path / "summary.csv").is_file()
                    or (path / "datasets").is_dir()
                )
            )
        }
    mapping: dict[str, Path] = {}
    for item in specification.split(","):
        if not item.strip():
            continue
        if "=" not in item:
            raise ValueError(f"label map entry must be LABEL=PATH: {item}")
        label, relative = (part.strip() for part in item.split("=", 1))
        if not label or not relative:
            raise ValueError(f"invalid label map entry: {item}")
        if label in mapping:
            raise ValueError(f"duplicate label in map: {label}")
        mapping[label] = (run_root / relative).resolve()
    if not mapping:
        raise ValueError("label map must not be empty")
    return mapping


def read_tpot(dataset_dir: Path, dataset: str) -> dict[str, str]:
    path = dataset_dir / "summary.csv"
    if not path.is_file():
        raise FileNotFoundError(f"missing summary CSV: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for row in rows:
        if row.get("dataset", dataset) in {dataset, ""}:
            return row
    raise ValueError(f"summary CSV has no row for {dataset}: {path}")


def collect_rows(
    run_root: Path,
    *,
    datasets: list[str],
    label_map: str = "",
    allow_missing: bool = False,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for label, run_dir in parse_label_map(run_root, label_map).items():
        for dataset in datasets:
            dataset_dir = find_dataset_dir(run_dir, dataset)
            if dataset_dir is None:
                if allow_missing:
                    continue
                raise FileNotFoundError(
                    f"missing dataset {dataset!r} below label {label!r}: {run_dir}"
                )
            tpot = read_tpot(dataset_dir, dataset)
            metrics = speculative_metrics(load_profiles(dataset_dir))
            rows.append(
                {
                    "label": label,
                    "dataset": dataset,
                    "tpot_ms_mean": tpot.get("tpot_ms_mean", ""),
                    "tpot_ms_p50": tpot.get("tpot_ms_p50", ""),
                    "tpot_ms_p90": tpot.get("tpot_ms_p90", ""),
                    "tpot_ms_p99": tpot.get("tpot_ms_p99", ""),
                    "rounds": str(int(metrics["rounds"] or 0)),
                    "drafted_mean": f"{float(metrics['drafted_mean'] or 0.0):.3f}",
                    "mal": f"{float(metrics['mal'] or 0.0):.3f}",
                    "token_acceptance": f"{float(metrics['token_acceptance'] or 0.0):.4f}",
                    "verify_hit_rate": (
                        ""
                        if metrics["verify_hit_rate"] is None
                        else f"{float(metrics['verify_hit_rate']):.4f}"
                    ),
                    "cpu_routed_frac": (
                        ""
                        if metrics["cpu_routed_frac"] is None
                        else f"{float(metrics['cpu_routed_frac']):.4f}"
                    ),
                    "mb_per_token": (
                        ""
                        if metrics["mb_per_token"] is None
                        else f"{float(metrics['mb_per_token']):.3f}"
                    ),
                }
            )
    return rows


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", default="mmlu_pro")
    parser.add_argument(
        "--label-map",
        default="",
        help="Optional comma-separated LABEL=relative/run/path mapping.",
    )
    parser.add_argument("--allow-missing", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    datasets = [item.strip() for item in args.datasets.split(",") if item.strip()]
    if not datasets:
        raise SystemExit("--datasets must not be empty")
    rows = collect_rows(
        args.run.resolve(),
        datasets=datasets,
        label_map=str(args.label_map),
        allow_missing=bool(args.allow_missing),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[collect] wrote {args.output} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
