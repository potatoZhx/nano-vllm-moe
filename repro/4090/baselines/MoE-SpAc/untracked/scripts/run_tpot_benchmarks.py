#!/usr/bin/env python3
"""Run isolated TPOT benchmarks and merge their per-dataset summaries.

Each dataset is executed in a separate ``bench_speculative_tpot.py`` process.
Consequently, a crash, load error, timeout, or non-zero exit for one dataset
does not prevent the remaining datasets from running.

Arguments after ``--`` are forwarded to every benchmark process. For example:

    CUDA_VISIBLE_DEVICES=0 .venv/bin/python scripts/run_tpot_benchmarks.py \
        -- --taskset 0-31 --timeout 1800
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO


DEFAULT_DATASETS = ("mmlu_pro", "mt_bench", "humaneval")


def parse_args() -> argparse.Namespace:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description=(
            "Run bench_speculative_tpot.py once per dataset, keep each result "
            "separate, and merge all TPOT summaries into one CSV."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        choices=DEFAULT_DATASETS,
        help="Dataset to run. Repeat to select multiple datasets (default: all three).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Suite output directory (default: bench-results/tpot-suite-<timestamp>).",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=Path(sys.executable),
        help="Python executable used for each benchmark process.",
    )
    parser.add_argument(
        "--benchmark-script",
        type=Path,
        default=repo_root / "scripts" / "bench_speculative_tpot.py",
    )
    parser.add_argument(
        "benchmark_args",
        nargs=argparse.REMAINDER,
        help="Arguments after -- are forwarded to bench_speculative_tpot.py.",
    )
    args = parser.parse_args()
    if args.benchmark_args and args.benchmark_args[0] == "--":
        args.benchmark_args = args.benchmark_args[1:]
    return args


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields: list[str] = []
    for row in rows:
        for field in row:
            if field not in fields:
                fields.append(field)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def read_summary(path: Path, dataset: str) -> dict[str, Any]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        if row.get("dataset") == dataset:
            return dict(row)
    raise ValueError(f"no summary row for {dataset!r} in {path}")


def stream_process(command: list[str], log_file: TextIO, cwd: Path) -> int:
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=os.environ.copy(),
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
        log_file.write(line)
        log_file.flush()
    return process.wait()


def merge_row(
    dataset: str,
    dataset_dir: Path,
    returncode: int,
    started_at: str,
    finished_at: str,
    process_error: str | None,
) -> dict[str, Any]:
    summary_path = dataset_dir / "summary.csv"
    prefix: dict[str, Any] = {
        "dataset": dataset,
        "process_returncode": returncode,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "result_dir": str(dataset_dir.resolve()),
        "summary_csv": str(summary_path.resolve()),
    }

    if process_error is not None:
        return {
            **prefix,
            "status": "process_error",
            "error": process_error,
        }

    try:
        benchmark_row = read_summary(summary_path, dataset)
    except Exception as exc:
        return {
            **prefix,
            "status": "process_failed",
            "error": f"could not read benchmark summary: {exc}",
        }

    # Keep runner metadata authoritative if a child CSV ever gains fields with
    # the same names.
    return {**benchmark_row, **prefix}


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    datasets = args.dataset or list(DEFAULT_DATASETS)
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else repo_root / "bench-results" / f"tpot-suite-{timestamp}"
    )
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    benchmark_script = args.benchmark_script.resolve()
    # Preserve a virtual environment's Python symlink. Path.resolve() would
    # turn e.g. ``.venv/bin/python`` into ``/usr/bin/python`` and thereby lose
    # the virtual environment's site-packages.
    python = Path(os.path.abspath(args.python))
    suite_csv = output_dir / "tpot_summary.csv"
    rows: list[dict[str, Any]] = [
        {
            "dataset": dataset,
            "status": "pending",
            "result_dir": str((output_dir / dataset).resolve()),
        }
        for dataset in datasets
    ]
    write_csv(suite_csv, rows)
    write_json(
        output_dir / "suite_config.json",
        {
            "datasets": datasets,
            "python": str(python),
            "benchmark_script": str(benchmark_script),
            "benchmark_args": args.benchmark_args,
            "output_dir": str(output_dir),
            "started_at_utc": utc_now(),
            "environment": {
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
        },
    )

    print(f"Suite output: {output_dir}")
    print(f"Datasets: {', '.join(datasets)}")
    print(f"Merged CSV: {suite_csv}")

    completed_rows: list[dict[str, Any]] = []
    for index, dataset in enumerate(datasets, start=1):
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        command = [
            str(python),
            str(benchmark_script),
            "--dataset",
            dataset,
            "--limit",
            "-1",
            "--output-dir",
            str(dataset_dir),
            *args.benchmark_args,
        ]
        write_json(dataset_dir / "runner_command.json", command)
        started_at = utc_now()
        returncode = 127
        process_error: str | None = None

        print(f"\n=== [{index}/{len(datasets)}] {dataset} ===")
        print(f"Runner log: {dataset_dir / 'runner.log'}")
        try:
            with (dataset_dir / "runner.log").open("w", encoding="utf-8") as log:
                returncode = stream_process(command, log, repo_root)
        except Exception as exc:
            process_error = f"{type(exc).__name__}: {exc}"
            print(f"Runner error for {dataset}: {process_error}", file=sys.stderr)

        row = merge_row(
            dataset=dataset,
            dataset_dir=dataset_dir,
            returncode=returncode,
            started_at=started_at,
            finished_at=utc_now(),
            process_error=process_error,
        )
        completed_rows.append(row)
        remaining_rows = [
            {
                "dataset": remaining,
                "status": "pending",
                "result_dir": str((output_dir / remaining).resolve()),
            }
            for remaining in datasets[index:]
        ]
        write_csv(suite_csv, completed_rows + remaining_rows)
        print(
            f"Finished {dataset}: status={row.get('status')}, "
            f"returncode={returncode}"
        )

    write_json(
        output_dir / "suite_status.json",
        {
            "finished_at_utc": utc_now(),
            "results": completed_rows,
        },
    )
    failed = [
        row
        for row in completed_rows
        if row.get("status") not in {"ok", "dry_run"}
    ]
    print(f"\nAll datasets attempted. Merged CSV: {suite_csv}")
    if failed:
        print(
            "Datasets not fully successful: "
            + ", ".join(str(row["dataset"]) for row in failed)
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
