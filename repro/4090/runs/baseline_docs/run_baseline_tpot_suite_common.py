#!/usr/bin/env python3
"""Failure-isolated dataset-suite runner shared by the three MoE baselines."""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_DIR = Path(__file__).resolve().parent
MMLU_CONVERTER = SCRIPT_DIR / "prepare_mmlu_pro_jsonl.py"
DEFAULT_MMLU_CONVERTER_PYTHON = PROJECT_ROOT / "miniconda3/envs/baseline_moe_infinity/bin/python"
DEFAULT_DATASETS = ("mmlu_pro", "mt_bench", "humaneval")
SUPPORTED_DATASETS = frozenset(DEFAULT_DATASETS)


@dataclass(frozen=True)
class BaselineConfig:
    name: str
    benchmark_script: Path
    python: Path
    cuda_visible_devices: str
    cpu_affinity: str


BASELINES = {
    "hybrimoe": BaselineConfig(
        name="hybrimoe",
        benchmark_script=SCRIPT_DIR / "bench_hybrimoe_tpot.py",
        python=PROJECT_ROOT / "miniconda3/envs/baseline_hybrimoe/bin/python",
        cuda_visible_devices="0",
        cpu_affinity="0-31",
    ),
    "mixtral_offloading": BaselineConfig(
        name="mixtral_offloading",
        benchmark_script=SCRIPT_DIR / "bench_mixtral_offloading_tpot.py",
        python=PROJECT_ROOT / "miniconda3/envs/baseline_mixtral_offloading/bin/python",
        cuda_visible_devices="1",
        cpu_affinity="32-63",
    ),
    "moe_infinity": BaselineConfig(
        name="moe_infinity",
        benchmark_script=SCRIPT_DIR / "bench_moe_infinity_tpot.py",
        python=PROJECT_ROOT / "miniconda3/envs/baseline_moe_infinity/bin/python",
        cuda_visible_devices="3",
        cpu_affinity="96-127",
    ),
}

SUMMARY_FIELDS = (
    "baseline",
    "dataset",
    "suite_status",
    "benchmark_status",
    "return_code",
    "elapsed_seconds",
    "n_total",
    "n_ok",
    "n_failed",
    "generated_tokens_total",
    "decode_tpot_ms_mean",
    "decode_tpot_ms_median",
    "decode_tpot_ms_p90",
    "decode_tpot_ms_p95",
    "decode_tpot_ms_p99",
    "decode_tokens_per_second_mean",
    "ttft_ms_mean",
    "wall_tpot_ms_mean",
    "tokens_per_second_mean",
    "result_dir",
    "log_path",
    "error",
)

RECORD_FIELDS = (
    "baseline",
    "dataset",
    "sample_id",
    "source_index",
    "ok",
    "prompt_tokens",
    "generated_tokens",
    "first_token_ms",
    "decode_tpot_ms",
    "decode_tokens_per_second",
    "wall_tpot_ms",
    "tokens_per_second",
    "tpot_basis",
    "error",
    "result_dir",
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_datasets(value: str) -> list[str]:
    datasets = [item.strip() for item in value.split(",") if item.strip()]
    if not datasets:
        raise argparse.ArgumentTypeError("--datasets must not be empty")
    unknown = sorted(set(datasets) - SUPPORTED_DATASETS)
    if unknown:
        raise argparse.ArgumentTypeError(f"unsupported datasets: {', '.join(unknown)}")
    if len(datasets) != len(set(datasets)):
        raise argparse.ArgumentTypeError("--datasets must not contain duplicates")
    return datasets


def write_json_atomic(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_csv_atomic(path: Path, fields: Iterable[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    return rows


def benchmark_command(
    config: BaselineConfig,
    args: argparse.Namespace,
    dataset: str,
    result_dir: Path,
    mmlu_jsonl: Path | None,
) -> list[str]:
    python = Path(args.python).expanduser() if args.python else config.python
    benchmark = Path(args.benchmark_script).expanduser() if args.benchmark_script else config.benchmark_script
    command = [
        "taskset",
        "--cpu-list",
        args.cpu_affinity,
        str(python),
        str(benchmark),
        "--dataset",
        dataset,
        "--dataset-root",
        str(args.dataset_root),
        "--mmlu-split",
        args.mmlu_split,
        "--limit",
        str(args.limit),
        "--offset",
        str(args.offset),
        "--output-dir",
        str(result_dir),
        "--cpu-infer-threads",
        str(args.cpu_infer_threads),
        "--cpu-affinity",
        args.cpu_affinity,
        "--cuda-visible-devices",
        args.cuda_visible_devices,
        "--max-context-length",
        str(args.max_context_length),
        "--max-new-tokens",
        str(args.max_new_tokens),
        "--truncate-side",
        args.truncate_side,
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
        command.append("--dry-run")
    if dataset == "mmlu_pro" and mmlu_jsonl is not None:
        command.extend(["--mmlu-jsonl", str(mmlu_jsonl)])
    command.extend(args.extra_benchmark_arg)
    return command


def mmlu_cache_path(args: argparse.Namespace, output_dir: Path) -> Path:
    if args.mmlu_jsonl:
        return Path(args.mmlu_jsonl).expanduser().resolve()
    return output_dir / "inputs" / f"mmlu_pro_{args.mmlu_split}.jsonl"


def prepare_mmlu_cache_command(args: argparse.Namespace, output_dir: Path) -> tuple[Path, list[str] | None]:
    target = mmlu_cache_path(args, output_dir)
    if target.is_file() and target.stat().st_size > 0:
        return target, None
    if args.mmlu_jsonl:
        return target, None
    source = Path(args.dataset_root).expanduser().resolve() / "mmlu_pro" / f"{args.mmlu_split}-00000-of-00001.parquet"
    converter_python = Path(args.mmlu_converter_python).expanduser().resolve()
    return target, [
        "taskset",
        "--cpu-list",
        args.cpu_affinity,
        str(converter_python),
        str(MMLU_CONVERTER),
        "--source",
        str(source),
        "--output",
        str(target),
    ]


def run_command(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        try:
            process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        except OSError as exc:
            message = f"failed to start benchmark: {exc}\n"
            log.write(message)
            print(message, end="", flush=True)
            return 127

        assert process.stdout is not None
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end="", flush=True)
        return process.wait()


def summary_for_dataset(result_dir: Path, dataset: str) -> dict[str, Any]:
    rows = read_csv(result_dir / "summary.csv")
    return next((row for row in rows if row.get("dataset") == dataset), {})


def refresh_aggregate(
    config: BaselineConfig,
    output_dir: Path,
    datasets: list[str],
    run_by_dataset: dict[str, dict[str, Any]],
) -> None:
    summaries: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []
    for dataset in datasets:
        run = run_by_dataset.get(dataset, {})
        result_dir = Path(run.get("result_dir", output_dir / "datasets" / dataset))
        benchmark_summary = summary_for_dataset(result_dir, dataset)
        summaries.append(
            {
                "baseline": config.name,
                "dataset": dataset,
                "suite_status": run.get("status", "pending"),
                "benchmark_status": benchmark_summary.get("status", ""),
                "return_code": run.get("return_code", ""),
                "elapsed_seconds": run.get("elapsed_seconds", ""),
                **benchmark_summary,
                "result_dir": str(result_dir),
                "log_path": run.get("log_path", str(output_dir / "logs" / f"{dataset}.log")),
                "error": run.get("error", benchmark_summary.get("error", "")),
            }
        )
        for row in read_jsonl(result_dir / "results.jsonl"):
            records.append({**row, "baseline": config.name, "result_dir": str(result_dir)})

    write_csv_atomic(output_dir / "tpot_summary.csv", SUMMARY_FIELDS, summaries)
    write_csv_atomic(output_dir / "tpot_records.csv", RECORD_FIELDS, records)


def validate_args(config: BaselineConfig, args: argparse.Namespace) -> None:
    python = Path(args.python).expanduser() if args.python else config.python
    benchmark = Path(args.benchmark_script).expanduser() if args.benchmark_script else config.benchmark_script
    if not python.is_file():
        raise SystemExit(f"Python executable does not exist: {python}")
    if not benchmark.is_file():
        raise SystemExit(f"Benchmark script does not exist: {benchmark}")
    if args.limit < -1:
        raise SystemExit("--limit must be -1 or >= 0")
    if args.offset < 0:
        raise SystemExit("--offset must be >= 0")
    if args.cpu_infer_threads <= 0:
        raise SystemExit("--cpu-infer-threads must be > 0")
    if "mmlu_pro" in args.datasets and not args.mmlu_jsonl:
        converter_python = Path(args.mmlu_converter_python).expanduser()
        if not converter_python.is_file():
            raise SystemExit(f"MMLU converter Python does not exist: {converter_python}")
        if not MMLU_CONVERTER.is_file():
            raise SystemExit(f"MMLU converter script does not exist: {MMLU_CONVERTER}")


def run_suite(config: BaselineConfig, args: argparse.Namespace) -> int:
    validate_args(config, args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    datasets = list(args.datasets)
    output_dir.mkdir(parents=True, exist_ok=True)
    status_path = output_dir / "suite_status.json"
    suite: dict[str, Any] = {
        "schema_version": 1,
        "baseline": config.name,
        "started_utc": utc_now(),
        "finished_utc": None,
        "status": "running",
        "datasets": datasets,
        "cuda_visible_devices": args.cuda_visible_devices,
        "cpu_affinity": args.cpu_affinity,
        "cpu_infer_threads": args.cpu_infer_threads,
        "runs": [],
    }
    run_by_dataset: dict[str, dict[str, Any]] = {}
    write_json_atomic(status_path, suite)
    refresh_aggregate(config, output_dir, datasets, run_by_dataset)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices
    env["PYTHONUNBUFFERED"] = "1"
    env["OMP_NUM_THREADS"] = str(args.cpu_infer_threads)
    env["MKL_NUM_THREADS"] = str(args.cpu_infer_threads)
    env["OPENBLAS_NUM_THREADS"] = str(args.cpu_infer_threads)

    for index, dataset in enumerate(datasets, start=1):
        result_dir = output_dir / "datasets" / dataset
        log_path = output_dir / "logs" / f"{dataset}.log"
        mmlu_jsonl: Path | None = None
        preparation_command: list[str] | None = None
        if dataset == "mmlu_pro":
            mmlu_jsonl, preparation_command = prepare_mmlu_cache_command(args, output_dir)
        command = benchmark_command(config, args, dataset, result_dir, mmlu_jsonl)
        record: dict[str, Any] = {
            "dataset": dataset,
            "status": "running",
            "return_code": None,
            "started_utc": utc_now(),
            "finished_utc": None,
            "elapsed_seconds": None,
            "command": command,
            "command_shell": shlex.join(command),
            "preparation_command": preparation_command,
            "result_dir": str(result_dir),
            "log_path": str(log_path),
        }
        suite["runs"].append(record)
        run_by_dataset[dataset] = record
        write_json_atomic(status_path, suite)
        refresh_aggregate(config, output_dir, datasets, run_by_dataset)
        print(
            f"[{config.name} {index}/{len(datasets)}] dataset={dataset} "
            f"CUDA_VISIBLE_DEVICES={args.cuda_visible_devices} cpus={args.cpu_affinity}",
            flush=True,
        )

        started = time.monotonic()
        if dataset == "mmlu_pro" and preparation_command is None and not mmlu_jsonl.is_file():
            return_code = 126
            record["status"] = "failed"
            record["return_code"] = return_code
            record["finished_utc"] = utc_now()
            record["elapsed_seconds"] = round(time.monotonic() - started, 3)
            record["error"] = f"MMLU-Pro JSONL does not exist: {mmlu_jsonl}"
            write_json_atomic(status_path, suite)
            refresh_aggregate(config, output_dir, datasets, run_by_dataset)
            print(f"[{config.name} {index}/{len(datasets)}] {record['error']}; continuing", flush=True)
            continue
        if preparation_command is not None:
            prepare_log = output_dir / "logs" / f"{dataset}_prepare.log"
            print(f"preparing MMLU-Pro JSONL cache: {mmlu_jsonl}", flush=True)
            prepare_code = run_command(preparation_command, prepare_log, env)
            if prepare_code != 0 or not mmlu_jsonl.is_file():
                return_code = prepare_code if prepare_code != 0 else 126
                record["status"] = "failed"
                record["return_code"] = return_code
                record["finished_utc"] = utc_now()
                record["elapsed_seconds"] = round(time.monotonic() - started, 3)
                record["error"] = f"MMLU-Pro JSONL preparation failed with return code {return_code}"
                record["preparation_log_path"] = str(prepare_log)
                write_json_atomic(status_path, suite)
                refresh_aggregate(config, output_dir, datasets, run_by_dataset)
                print(f"[{config.name} {index}/{len(datasets)}] {record['error']}; continuing", flush=True)
                continue
        return_code = run_command(command, log_path, env)
        record["elapsed_seconds"] = round(time.monotonic() - started, 3)
        record["return_code"] = return_code
        record["finished_utc"] = utc_now()
        benchmark_summary = summary_for_dataset(result_dir, dataset)
        benchmark_status = benchmark_summary.get("status")
        accepted_statuses = {"dry_run"} if args.benchmark_dry_run else {"ok"}
        if return_code == 0 and benchmark_status in accepted_statuses:
            record["status"] = "completed"
        else:
            record["status"] = "failed"
            if return_code != 0:
                record["error"] = f"benchmark exited with return code {return_code}"
            elif not benchmark_summary:
                record["error"] = "summary.csv is missing or has no dataset row"
            else:
                record["error"] = f"benchmark status is {benchmark_status!r}"
        write_json_atomic(status_path, suite)
        refresh_aggregate(config, output_dir, datasets, run_by_dataset)
        print(
            f"[{config.name} {index}/{len(datasets)}] dataset={dataset} "
            f"status={record['status']} return_code={return_code} "
            f"elapsed={record['elapsed_seconds']:.1f}s",
            flush=True,
        )

    failed = [run["dataset"] for run in suite["runs"] if run["status"] != "completed"]
    suite["finished_utc"] = utc_now()
    suite["status"] = "failed" if failed else "completed"
    suite["failed_datasets"] = failed
    write_json_atomic(status_path, suite)
    refresh_aggregate(config, output_dir, datasets, run_by_dataset)
    print(f"suite_status={suite['status']}", flush=True)
    print(f"tpot_summary_csv={output_dir / 'tpot_summary.csv'}", flush=True)
    print(f"tpot_records_csv={output_dir / 'tpot_records.csv'}", flush=True)
    return 1 if failed else 0


def default_output_dir(config: BaselineConfig) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return PROJECT_ROOT / "benchmark_outputs" / f"{config.name}_dataset_suite_{timestamp}"


def build_parser(config: BaselineConfig) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            f"Run {config.name} on mmlu_pro, mt_bench, and humaneval in "
            "failure-isolated subprocesses and aggregate TPOT CSV files."
        )
    )
    parser.add_argument("--output-dir", type=Path, default=default_output_dir(config))
    parser.add_argument("--datasets", type=parse_datasets, default=list(DEFAULT_DATASETS))
    parser.add_argument("--dataset-root", type=Path, default=Path("/data1/datasets"))
    parser.add_argument("--mmlu-split", choices=("validation", "test"), default="validation")
    parser.add_argument("--mmlu-jsonl", type=Path, default=None, help="Use an existing MMLU-Pro JSONL cache.")
    parser.add_argument(
        "--mmlu-converter-python",
        type=Path,
        default=DEFAULT_MMLU_CONVERTER_PYTHON,
        help="Python with pyarrow used only to create the MMLU-Pro JSONL cache.",
    )
    parser.add_argument("--limit", type=int, default=16, help="Samples per dataset; use -1 for the full dataset.")
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--max-context-length", type=int, default=4096)
    parser.add_argument("--truncate-side", choices=("left", "right"), default="left")
    parser.add_argument("--cpu-infer-threads", type=int, default=16)
    parser.add_argument("--cpu-affinity", default=config.cpu_affinity)
    parser.add_argument("--cuda-visible-devices", default=config.cuda_visible_devices)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--vary-seed", action="store_true")
    parser.add_argument("--sample", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--chat-template", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--enable-thinking", action="store_true")
    parser.add_argument("--benchmark-dry-run", action="store_true")
    parser.add_argument("--python", default="", help="Override the baseline Python executable.")
    parser.add_argument("--benchmark-script", default="", help="Override the benchmark entry point (useful for testing).")
    parser.add_argument(
        "--extra-benchmark-arg",
        action="append",
        default=[],
        help="Append one raw argument to every benchmark child command; may be repeated.",
    )
    return parser


def main_for(baseline: str) -> None:
    config = BASELINES[baseline]
    raise SystemExit(run_suite(config, build_parser(config).parse_args()))
