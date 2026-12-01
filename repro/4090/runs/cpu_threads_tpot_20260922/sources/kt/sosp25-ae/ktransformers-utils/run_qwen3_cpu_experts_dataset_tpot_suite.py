#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

"""
Run the Qwen3 CPU-experts TPOT benchmark in one isolated process per dataset.

The suite keeps going when one dataset process fails. Each dataset gets its own
output directory and log. Dataset summaries and per-sample TPOT values are also
merged into CSV files at the suite output root.

Example:
  /home/linke/miniconda3/envs/ktransformers/bin/python \
    sosp25-ae/ktransformers-utils/run_qwen3_cpu_experts_dataset_tpot_suite.py
"""

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_WORKER = SCRIPT_DIR / "bench_qwen3_cpu_experts_dataset_tpot.py"
DEFAULT_DATASETS = ("mmlu_pro", "mt_bench", "humaneval")
BENCHMARK_MODEL_NAME = "Qwen3"
DEFAULT_MODEL_PATH = Path("/data1/models/Qwen3-30B-A3B")
DEFAULT_RULE_PATH = SCRIPT_DIR / "Qwen3Moe-serve-bf16-cpu-experts.yaml"
DEFAULT_OUTPUT_PREFIX = "ktransformers_qwen3_cpu_experts_tpot_suite"
DEFAULT_PROMPT_FORMAT = "chat"
SAMPLE_TPOT_FIELDS = (
    "dataset",
    "sample_id",
    "source_index",
    "ok",
    "prompt_tokens_before_truncation",
    "prompt_tokens",
    "prompt_truncated",
    "generated_tokens",
    "ttft_ms",
    "decode_tpot_ms",
    "decode_tpot_source",
    "decode_tpot_graph_replay_only_ms",
    "decode_tpot_including_capture_ms",
    "decode_tokens_per_second",
    "cuda_graph_used",
    "elapsed_s",
    "error",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def expand_datasets(values: list[str] | None) -> list[str]:
    if not values:
        return list(DEFAULT_DATASETS)

    selected: list[str] = []
    for value in values:
        for dataset in value.split(","):
            dataset = dataset.strip()
            if dataset not in DEFAULT_DATASETS:
                choices = ", ".join(DEFAULT_DATASETS)
                raise SystemExit(f"unknown dataset {dataset!r}; choices: {choices}")
            if dataset not in selected:
                selected.append(dataset)
    return selected


def write_csv(path: Path, rows: list[dict[str, Any]], preferred_fields: Iterable[str] = ()) -> None:
    fields = list(preferred_fields)
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)

    # Always materialize the file, even before the first successful dataset.
    with path.open("w", encoding="utf-8", newline="") as f:
        if not fields:
            return
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_dataset_summary(path: Path, dataset: str) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            if row.get("dataset") == dataset:
                return dict(row)
    return None


def read_sample_tpot(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []

    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                print(f"warning: ignoring invalid JSON at {path}:{line_number}: {exc}", file=sys.stderr)
                continue
            rows.append({field: record.get(field) for field in SAMPLE_TPOT_FIELDS})
    return rows


def tail_text(path: Path, max_lines: int = 20) -> str:
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(lines[-max_lines:])


def stream_process(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            log.write(line)
            log.flush()
        return process.wait()


def build_worker_command(
    args: argparse.Namespace,
    dataset: str,
    dataset_dir: Path,
    worker_extra_args: list[str],
) -> list[str]:
    command = [
        str(args.worker_python),
        str(args.worker_script),
        "--dataset",
        dataset,
        "--output-dir",
        str(dataset_dir),
        "--dataset-root",
        str(args.dataset_root),
        "--mmlu-split",
        args.mmlu_split,
        "--limit",
        str(args.limit),
        "--offset",
        str(args.offset),
        "--model-path",
        str(args.model_path),
        "--rule-path",
        str(args.rule_path),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--max-context-length",
        str(args.max_context_length),
        "--prompt-format",
        args.prompt_format,
        "--seed",
        str(args.seed),
        "--cpu-infer-threads",
        str(args.cpu_infer_threads),
        "--threads-env",
        str(args.threads_env),
        "--cpu-affinity",
        args.cpu_affinity,
        "--cuda-graph-capture-step",
        str(args.cuda_graph_capture_step),
    ]
    if args.dry_run:
        command.append("--dry-run")
    if args.no_sample:
        command.append("--no-sample")
    if args.disable_cuda_graph:
        command.append("--disable-cuda-graph")
    if args.empty_cache_between_samples:
        command.append("--empty-cache-between-samples")
    command.extend(worker_extra_args)
    return command


def refresh_aggregates(
    output_dir: Path,
    suite_rows: list[dict[str, Any]],
    datasets: list[str],
) -> None:
    summary_fields = (
        "dataset",
        "status",
        "process_status",
        "exit_code",
        "n_total",
        "n_ok",
        "n_failed",
        "generated_tokens_total",
        "decode_tpot_ms_mean",
        "decode_tpot_ms_median",
        "decode_tpot_ms_p90",
        "decode_tokens_per_second_mean",
        "decode_tpot_graph_replay_only_ms_mean",
        "decode_tpot_including_capture_ms_mean",
        "ttft_ms_mean",
        "ttft_ms_median",
        "elapsed_s",
        "started_at",
        "finished_at",
        "result_dir",
        "summary_path",
        "results_path",
        "log_path",
        "error",
    )
    write_csv(output_dir / "tpot_summary.csv", suite_rows, summary_fields)

    sample_rows: list[dict[str, Any]] = []
    for dataset in datasets:
        sample_rows.extend(read_sample_tpot(output_dir / dataset / "results.jsonl"))
    write_csv(output_dir / "tpot_samples.csv", sample_rows, SAMPLE_TPOT_FIELDS)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(
        description=(
            f"Run {BENCHMARK_MODEL_NAME} mmlu_pro, mt_bench, and humaneval TPOT benchmarks in independent "
            "processes, continue after failures, and aggregate their CSV results."
        )
    )
    parser.add_argument(
        "--dataset",
        action="append",
        help="Dataset to run; repeat or use a comma list. Default: mmlu_pro, mt_bench, humaneval.",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--worker-python", type=Path, default=Path(sys.executable))
    parser.add_argument("--worker-script", type=Path, default=DEFAULT_WORKER)
    parser.add_argument("--dataset-root", type=Path, default=Path("/data1/datasets"))
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument(
        "--rule-path",
        type=Path,
        default=DEFAULT_RULE_PATH,
    )
    parser.add_argument("--mmlu-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--limit", type=int, default=-1, help="Samples per dataset; -1 runs the full split.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-context-length", type=int, default=4096)
    parser.add_argument(
        "--prompt-format",
        choices=("chat", "raw"),
        default=DEFAULT_PROMPT_FORMAT,
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cpu-infer-threads", type=int, default=16)
    parser.add_argument("--threads-env", type=int, default=16)
    parser.add_argument("--cpu-affinity", default="0-31")
    parser.add_argument("--cuda-visible-devices", default="0")
    parser.add_argument("--cuda-graph-capture-step", type=int, default=2)
    parser.add_argument("--disable-cuda-graph", action="store_true")
    parser.add_argument("--empty-cache-between-samples", action="store_true")
    parser.add_argument("--no-sample", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args, worker_extra_args = parser.parse_known_args()
    return args, worker_extra_args


def validate_args(args: argparse.Namespace) -> None:
    if not args.worker_python.is_file():
        raise SystemExit(f"worker Python does not exist: {args.worker_python}")
    if not args.worker_script.is_file():
        raise SystemExit(f"worker script does not exist: {args.worker_script}")
    if args.limit < -1:
        raise SystemExit("--limit must be -1 or >= 0")
    if args.offset < 0:
        raise SystemExit("--offset must be >= 0")


def main() -> int:
    args, worker_extra_args = parse_args()
    validate_args(args)
    datasets = expand_datasets(args.dataset)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else REPO_ROOT / "benchmark_outputs" / f"{DEFAULT_OUTPUT_PREFIX}_{timestamp}"
    ).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise SystemExit(f"refusing to overwrite non-empty output directory: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    suite_config = {
        "datasets": datasets,
        "output_dir": str(output_dir),
        "worker_python": str(args.worker_python.resolve()),
        "worker_script": str(args.worker_script.resolve()),
        "dataset_root": str(args.dataset_root.resolve()),
        "model_path": str(args.model_path.resolve()),
        "rule_path": str(args.rule_path.resolve()),
        "mmlu_split": args.mmlu_split,
        "limit": args.limit,
        "offset": args.offset,
        "max_new_tokens": args.max_new_tokens,
        "max_context_length": args.max_context_length,
        "prompt_format": args.prompt_format,
        "seed": args.seed,
        "cpu_infer_threads": args.cpu_infer_threads,
        "threads_env": args.threads_env,
        "cpu_affinity": args.cpu_affinity,
        "cuda_visible_devices": args.cuda_visible_devices,
        "cuda_graph_capture_step": args.cuda_graph_capture_step,
        "disable_cuda_graph": args.disable_cuda_graph,
        "empty_cache_between_samples": args.empty_cache_between_samples,
        "no_sample": args.no_sample,
        "dry_run": args.dry_run,
        "worker_extra_args": worker_extra_args,
        "started_at": utc_now(),
    }
    config_path = output_dir / "suite_config.json"
    config_path.write_text(
        json.dumps(suite_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    suite_rows: list[dict[str, Any]] = []
    refresh_aggregates(output_dir, suite_rows, datasets)

    print(f"Suite output: {output_dir}")
    print(f"Datasets: {', '.join(datasets)}")
    if worker_extra_args:
        print(f"Extra worker arguments: {shlex.join(worker_extra_args)}")

    for index, dataset in enumerate(datasets, start=1):
        dataset_dir = output_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=False)
        log_path = dataset_dir / "benchmark.log"
        command = build_worker_command(args, dataset, dataset_dir, worker_extra_args)
        started_at = utc_now()
        start = time.perf_counter()

        print(f"\n=== [{index}/{len(datasets)}] {dataset} ===")
        print(f"Command: {shlex.join(command)}")
        process_error = ""
        try:
            exit_code = stream_process(command, log_path, env)
        except OSError as exc:
            exit_code = 127
            process_error = repr(exc)
            log_path.write_text(process_error + "\n", encoding="utf-8")
            print(f"Could not start {dataset}: {process_error}", file=sys.stderr)

        elapsed_s = time.perf_counter() - start
        summary_path = dataset_dir / "summary.csv"
        results_path = dataset_dir / "results.jsonl"
        try:
            child_summary = read_dataset_summary(summary_path, dataset)
        except (OSError, csv.Error) as exc:
            child_summary = None
            process_error = process_error or f"could not read child summary: {exc!r}"

        row: dict[str, Any] = dict(child_summary or {})
        if child_summary is None:
            row.update(
                {
                    "dataset": dataset,
                    "status": "process_failed",
                    "n_total": "",
                    "n_ok": "",
                    "n_failed": "",
                }
            )
            process_error = process_error or "worker did not produce a readable dataset summary"

        child_status = row.get("status")
        process_ok = exit_code == 0 and child_summary is not None and child_status not in {
            "failed",
            "load_error",
            "process_failed",
        }
        row.update(
            {
                "process_status": "ok" if process_ok else "failed",
                "exit_code": exit_code,
                "elapsed_s": f"{elapsed_s:.6f}",
                "started_at": started_at,
                "finished_at": utc_now(),
                "result_dir": str(dataset_dir),
                "summary_path": str(summary_path),
                "results_path": str(results_path),
                "log_path": str(log_path),
                "error": process_error,
            }
        )
        suite_rows.append(row)
        refresh_aggregates(output_dir, suite_rows, datasets)

        if process_ok:
            print(f"=== {dataset} finished successfully in {elapsed_s:.1f}s ===")
        else:
            print(
                f"=== {dataset} failed (exit_code={exit_code}) after {elapsed_s:.1f}s; "
                "continuing with the next dataset ===",
                file=sys.stderr,
            )
            log_tail = tail_text(log_path)
            if log_tail:
                print(f"Last log lines for {dataset}:\n{log_tail}", file=sys.stderr)

    suite_config["finished_at"] = utc_now()
    suite_config["all_processes_ok"] = all(row["process_status"] == "ok" for row in suite_rows)
    config_path.write_text(
        json.dumps(suite_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(f"\nTPOT summary: {output_dir / 'tpot_summary.csv'}")
    print(f"Per-sample TPOT: {output_dir / 'tpot_samples.csv'}")
    return 0 if suite_config["all_processes_ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
