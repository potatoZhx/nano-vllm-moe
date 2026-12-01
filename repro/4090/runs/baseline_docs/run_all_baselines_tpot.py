#!/usr/bin/env python3
"""Run all three failure-isolated baseline suites and merge their TPOT CSVs."""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from run_baseline_tpot_suite_common import (
    BASELINES,
    DEFAULT_DATASETS,
    PROJECT_ROOT,
    SUMMARY_FIELDS,
    parse_datasets,
    read_csv,
    write_csv_atomic,
    write_json_atomic,
)


SCRIPT_DIR = Path(__file__).resolve().parent
WRAPPERS = {
    "hybrimoe": SCRIPT_DIR / "run_hybrimoe_tpot_suite.py",
    "mixtral_offloading": SCRIPT_DIR / "run_mixtral_offloading_tpot_suite.py",
    "moe_infinity": SCRIPT_DIR / "run_moe_infinity_tpot_suite.py",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def default_output_dir() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return PROJECT_ROOT / "benchmark_outputs" / f"all_baselines_tpot_{timestamp}"


def suite_command(args: argparse.Namespace, baseline: str, output_dir: Path) -> list[str]:
    config = BASELINES[baseline]
    command = [
        sys.executable,
        str(WRAPPERS[baseline]),
        "--output-dir",
        str(output_dir / baseline),
        "--datasets",
        ",".join(args.datasets),
        "--dataset-root",
        str(args.dataset_root),
        "--mmlu-split",
        args.mmlu_split,
        "--limit",
        str(args.limit),
        "--offset",
        str(args.offset),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--max-context-length",
        str(args.max_context_length),
        "--truncate-side",
        args.truncate_side,
        "--cpu-infer-threads",
        "16",
        "--cpu-affinity",
        config.cpu_affinity,
        "--cuda-visible-devices",
        config.cuda_visible_devices,
        "--seed",
        str(args.seed),
        "--temperature",
        str(args.temperature),
        "--top-k",
        str(args.top_k),
        "--top-p",
        str(args.top_p),
        "--sample" if args.sample else "--no-sample",
        "--chat-template" if args.chat_template else "--no-chat-template",
    ]
    if args.vary_seed:
        command.append("--vary-seed")
    if args.enable_thinking:
        command.append("--enable-thinking")
    if args.benchmark_dry_run:
        command.append("--benchmark-dry-run")
    return command


def merge_summaries(output_dir: Path, state: dict[str, Any]) -> None:
    rows: list[dict[str, Any]] = []
    known: set[tuple[str, str]] = set()
    for baseline in WRAPPERS:
        path = output_dir / baseline / "tpot_summary.csv"
        for row in read_csv(path):
            row["baseline"] = baseline
            rows.append(row)
            known.add((baseline, row.get("dataset", "")))
        if not path.is_file():
            baseline_state = state.get("baselines", {}).get(baseline, {})
            for dataset in state.get("datasets", DEFAULT_DATASETS):
                key = (baseline, dataset)
                if key in known:
                    continue
                rows.append(
                    {
                        "baseline": baseline,
                        "dataset": dataset,
                        "suite_status": baseline_state.get("status", "pending"),
                        "return_code": baseline_state.get("return_code", ""),
                        "log_path": baseline_state.get("log_path", ""),
                        "error": baseline_state.get("error", ""),
                    }
                )
    write_csv_atomic(output_dir / "all_baselines_tpot.csv", SUMMARY_FIELDS, rows)


def launch_suite(command: list[str], log_path: Path) -> tuple[subprocess.Popen[str] | None, Any, str | None]:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    handle = log_path.open("w", encoding="utf-8")
    handle.write(f"$ {shlex.join(command)}\n")
    handle.flush()
    try:
        process = subprocess.Popen(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            text=True,
        )
    except OSError as exc:
        handle.write(f"failed to start suite: {exc}\n")
        handle.close()
        return None, None, str(exc)
    return process, handle, None


def run(args: argparse.Namespace) -> int:
    output_dir = args.output_dir.expanduser().resolve()
    commands = {name: suite_command(args, name, output_dir) for name in WRAPPERS}
    if args.dry_run:
        for name, command in commands.items():
            print(f"[{name}] {shlex.join(command)}")
        return 0

    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "all_baselines_status.json"
    state: dict[str, Any] = {
        "schema_version": 1,
        "started_utc": utc_now(),
        "finished_utc": None,
        "status": "running",
        "parallel": not args.sequential,
        "datasets": list(args.datasets),
        "limit": args.limit,
        "max_new_tokens": args.max_new_tokens,
        "baselines": {},
    }
    write_json_atomic(status_path, state)
    merge_summaries(output_dir, state)

    active: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    def start(name: str) -> None:
        log_path = output_dir / "logs" / f"{name}_suite.log"
        command = commands[name]
        process, handle, error = launch_suite(command, log_path)
        record: dict[str, Any] = {
            "status": "running" if process is not None else "failed",
            "return_code": None if process is not None else 127,
            "started_utc": utc_now(),
            "finished_utc": None if process is not None else utc_now(),
            "command": command,
            "command_shell": shlex.join(command),
            "log_path": str(log_path),
            "output_dir": str(output_dir / name),
        }
        if error:
            record["error"] = error
            failures.append(name)
        state["baselines"][name] = record
        if process is not None:
            active[name] = {"process": process, "handle": handle, "started": time.monotonic()}
            print(
                f"launched {name}: pid={process.pid} gpu={BASELINES[name].cuda_visible_devices} "
                f"cpus={BASELINES[name].cpu_affinity}",
                flush=True,
            )
        write_json_atomic(status_path, state)
        merge_summaries(output_dir, state)

    if args.sequential:
        pending = list(WRAPPERS)
        if pending:
            start(pending.pop(0))
    else:
        pending = []
        for baseline in WRAPPERS:
            start(baseline)

    while active:
        completed_names: list[str] = []
        for name, process_record in active.items():
            process = process_record["process"]
            return_code = process.poll()
            if return_code is None:
                continue
            process_record["handle"].close()
            record = state["baselines"][name]
            record["return_code"] = return_code
            record["finished_utc"] = utc_now()
            record["elapsed_seconds"] = round(time.monotonic() - process_record["started"], 3)
            record["status"] = "completed" if return_code == 0 else "failed"
            if return_code != 0:
                record["error"] = f"suite exited with return code {return_code}"
                failures.append(name)
            completed_names.append(name)
            print(
                f"finished {name}: status={record['status']} return_code={return_code} "
                f"elapsed={record['elapsed_seconds']:.1f}s",
                flush=True,
            )
        for name in completed_names:
            del active[name]
        if args.sequential and not active and pending:
            start(pending.pop(0))
        write_json_atomic(status_path, state)
        merge_summaries(output_dir, state)
        if active:
            time.sleep(args.poll_seconds)

    state["finished_utc"] = utc_now()
    state["status"] = "failed" if failures else "completed"
    state["failed_baselines"] = sorted(set(failures))
    write_json_atomic(status_path, state)
    merge_summaries(output_dir, state)
    print(f"all_baselines_status={state['status']}")
    print(f"all_baselines_tpot_csv={output_dir / 'all_baselines_tpot.csv'}")
    print(f"all_baselines_status_json={status_path}")
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run HybriMoE, Mixtral-Offloading, and MoE-Infinity dataset TPOT suites."
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir())
    parser.add_argument("--datasets", type=parse_datasets, default=list(DEFAULT_DATASETS))
    parser.add_argument("--dataset-root", type=Path, default=Path("/data1/datasets"))
    parser.add_argument("--mmlu-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=16, help="Samples per dataset; use -1 for full datasets.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-context-length", type=int, default=4096)
    parser.add_argument("--truncate-side", choices=("left", "right"), default="left")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--vary-seed", action="store_true")
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--sequential", action="store_true", help="Run baselines one at a time instead of on GPUs 0/1/3 concurrently.")
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--benchmark-dry-run", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print suite commands without executing them.")
    return parser


def main() -> None:
    raise SystemExit(run(build_parser().parse_args()))


if __name__ == "__main__":
    main()

