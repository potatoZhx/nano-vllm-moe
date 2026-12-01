#!/usr/bin/env python3
"""Collect a CACHED E6 point manifest, including OOM/failure rows."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any


SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from collect_eval_runs import (  # noqa: E402
    find_dataset_dir,
    load_profiles,
    read_tpot,
    speculative_metrics,
)


FIELDS = [
    "axis",
    "label",
    "kind",
    "value",
    "dataset",
    "status",
    "return_code",
    "duration_sec",
    "gpu",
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
    "error",
]


def _format_optional(value: float | None, digits: int) -> str:
    return "" if value is None else f"{float(value):.{digits}f}"


def collect_manifest_rows(
    manifest_path: Path,
    *,
    allow_incomplete: bool = False,
) -> list[dict[str, str]]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1 or not isinstance(payload.get("points"), list):
        raise ValueError(f"invalid E6 manifest schema: {manifest_path}")
    axis = str(payload.get("axis", ""))
    dataset = str(payload.get("dataset", ""))
    rows: list[dict[str, str]] = []
    for point in payload["points"]:
        status = str(point.get("status", "pending"))
        if status not in {"pending", "running", "completed", "oom", "failed"}:
            raise ValueError(
                f"unknown point status {status!r}: {point.get('label', '')!r}"
            )
        row = {field: "" for field in FIELDS}
        row.update(
            {
                "axis": axis,
                "label": str(point.get("label", "")),
                "kind": str(point.get("kind", "")),
                "value": str(point.get("value", "")),
                "dataset": dataset,
                "status": status,
                "return_code": (
                    "" if point.get("return_code") is None else str(point["return_code"])
                ),
                "duration_sec": (
                    "" if point.get("duration_sec") is None else f"{float(point['duration_sec']):.3f}"
                ),
                "gpu": "" if point.get("gpu") is None else str(point["gpu"]),
                "error": str(point.get("error_tail", "")),
            }
        )
        if status == "completed":
            run_dir = Path(str(point.get("output_dir", "")))
            dataset_dir = find_dataset_dir(run_dir, dataset)
            if dataset_dir is None:
                raise FileNotFoundError(
                    f"completed point has no {dataset} results: {run_dir}"
                )
            else:
                tpot = read_tpot(dataset_dir, dataset)
                metrics = speculative_metrics(load_profiles(dataset_dir))
                row.update(
                    {
                        "tpot_ms_mean": tpot.get("tpot_ms_mean", ""),
                        "tpot_ms_p50": tpot.get("tpot_ms_p50", ""),
                        "tpot_ms_p90": tpot.get("tpot_ms_p90", ""),
                        "tpot_ms_p99": tpot.get("tpot_ms_p99", ""),
                        "rounds": str(int(metrics["rounds"] or 0)),
                        "drafted_mean": f"{float(metrics['drafted_mean'] or 0.0):.3f}",
                        "mal": f"{float(metrics['mal'] or 0.0):.3f}",
                        "token_acceptance": f"{float(metrics['token_acceptance'] or 0.0):.4f}",
                        "verify_hit_rate": _format_optional(
                            metrics["verify_hit_rate"], 4
                        ),
                        "cpu_routed_frac": _format_optional(
                            metrics["cpu_routed_frac"], 4
                        ),
                        "mb_per_token": _format_optional(metrics["mb_per_token"], 3),
                    }
                )
        elif status in {"pending", "running"} and not allow_incomplete:
            raise ValueError(
                f"point {point.get('label', '')!r} is incomplete ({status})"
            )
        rows.append(row)
    return rows


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--allow-incomplete", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_root = args.run.expanduser().resolve()
    manifest = run_root / "sensitivity.manifest.json"
    output = args.output or (run_root / "collected.csv")
    rows = collect_manifest_rows(
        manifest,
        allow_incomplete=bool(args.allow_incomplete),
    )
    write_csv(output, rows)
    print(f"[collect-sensitivity] wrote {output} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
