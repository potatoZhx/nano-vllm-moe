#!/usr/bin/env python3
"""Run the CACHED E5 cumulative A0--A5 ablation ladder.

Full runs detach by default and persist a log, PID and atomic status JSON.
Smoke runs stay in the foreground unless ``--detach`` is explicit.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
BENCHMARK = REPO / "scripts" / "bench_eval_workload_tpot.py"
GUARD = REPO / "scripts" / "exp_resource_guard.py"
DEFAULT_MODEL = Path("/data1/models/Qwen3-30B-A3B")
DEFAULT_SLOT_PROFILE = REPO / "artifacts" / "slot_profiles" / "unique_count_plot_summary_n1024.csv"
DEFAULT_REROUTE_ARTIFACT = (
    REPO / "results" / "reroute_impl_20260531"
    / "offline_profile_20260531_203257.safetensors"
)
DEFAULT_VERIFY_COST_ARTIFACT = (
    REPO / "results" / "transfer_v3_artifact_20260719" / "verify_cost_v3.json"
)
DEFAULT_PREDICTOR = REPO / "artifacts" / "acceptance_predictor" / "run_20260614_133025"
DEFAULT_MMLU_PRO = Path("/data1/datasets/mmlu_pro/validation-00000-of-00001.parquet")
RUNG_NAMES = (
    "A0_offload",
    "A1_draft",
    "A2_reroute",
    "A3_updater",
    "A4_adaptk",
    "A5_cached",
)


RUNG_FLAGS: dict[str, list[str]] = {
    "A0_offload": [
        "--optimized-config", "none",
        "--inference-mode", "heter",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "false",
        "--allocation-modes", "profile_weighted",
    ],
    "A1_draft": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "round_robin",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "false",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A2_reroute": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "false",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A3_updater": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "true",
        "--prefetch-runtime-kind", "predictive",
        "--verify-prefetch-max-per-boundary", "4",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A4_adaptk": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "tpot",
        "--draft-tpot-stop-rule", "transfer_aware_step",
        "--draft-tpot-min-steps", "6",
        "--draft-tpot-verify-model-mode", "active",
        "--draft-tpot-uncertainty-scale", "0.0",
        "--acceptance-predictor-enabled", "true",
        "--spec-enable-prefetch", "true",
        "--prefetch-runtime-kind", "predictive",
        "--verify-prefetch-max-per-boundary", "4",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A5_cached": [
        "--optimized-config", "k12_transfer_step",
        "--max-draft-tokens-values", "12",
        "--verify-prefetch-max-per-boundary", "4",
    ],
}


def csv_values(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def selected_rungs(args: argparse.Namespace) -> list[str]:
    selected = list(RUNG_NAMES) if not args.only else csv_values(args.only)
    unknown = [name for name in selected if name not in RUNG_FLAGS]
    if unknown:
        raise ValueError(f"unknown rungs {unknown}; choices: {list(RUNG_NAMES)}")
    if len(selected) != len(set(selected)):
        raise ValueError("--only must not contain duplicate rungs")
    return selected


def selected_datasets(args: argparse.Namespace) -> list[str]:
    datasets = csv_values(args.datasets)
    unknown = sorted(set(datasets) - {"mmlu_pro", "mt_bench", "humaneval"})
    if unknown or not datasets:
        raise ValueError(f"unsupported or empty dataset selection: {unknown}")
    return datasets


def output_root(args: argparse.Namespace) -> Path:
    if args.output_root:
        return Path(args.output_root).expanduser().resolve()
    name = "e1_e5_smoke" if args.smoke else "e1_e5"
    return (REPO / "results" / "cached" / name).resolve()


def validate_inputs(
    args: argparse.Namespace,
    rungs: list[str],
    datasets: list[str],
) -> list[str]:
    required: list[tuple[str, Path]] = [
        ("model", Path(args.model_path)),
        ("slot profile", Path(args.slot_profile_csv)),
        ("reroute artifact", Path(args.reroute_artifact)),
    ]
    if any(rung in {"A4_adaptk", "A5_cached"} for rung in rungs):
        required.extend(
            [
                ("verify-cost artifact", Path(args.verify_cost_artifact)),
                ("acceptance predictor", Path(args.acceptance_predictor_path)),
            ]
        )
    if "mmlu_pro" in datasets:
        required.append(("MMLU-Pro input", Path(args.mmlu_pro_path)))
    missing = [f"{label}: {path}" for label, path in required if not path.exists()]
    if missing and not args.dry_run:
        raise FileNotFoundError("missing CACHED inputs: " + "; ".join(missing))
    return missing


def prepare_mmlu_input(args: argparse.Namespace, root: Path) -> Path:
    """Reuse the mainline suite's tested parquet-to-JSONL preparation."""
    from scripts.run_eval_workload_tpot_suite import ensure_mmlu_jsonl

    supplied = Path(args.mmlu_pro_path).expanduser().resolve()
    converter_args = argparse.Namespace(
        mmlu_pro_path=(
            str(supplied) if supplied.suffix in {".jsonl", ".json"} else ""
        ),
        mmlu_pro_parquet=(
            "" if supplied.suffix in {".jsonl", ".json"} else str(supplied)
        ),
        mmlu_split="validation",
        mmlu_converter_python=str(args.mmlu_converter_python),
        suite_config="k12_transfer_step",
        python=str(args.python),
        cpu_list=str(args.cpus),
    )
    prepared, record = ensure_mmlu_jsonl(converter_args, root)
    print(
        f"[ladder] MMLU-Pro input {record['status']}: {prepared}",
        flush=True,
    )
    return prepared


def common_flags(args: argparse.Namespace) -> list[str]:
    return [
        "--engine-config", "cached",
        "--model-path", str(Path(args.model_path)),
        "--profile-artifact", str(Path(args.reroute_artifact)),
        "--cache-ratios", "0.3125",
        "--segment-sizes", "12",
        "--slot-buckets", "4",
        "--slot-max-bucket-ratio", "2.0",
        "--slot-profile-csv", str(Path(args.slot_profile_csv)),
        "--acceptance-predictor-path", str(Path(args.acceptance_predictor_path)),
        "--kt-num-threads", str(args.kt_num_threads),
        "--kt-direct-backend", "avx2_bf16",
        "--verify-cuda-graph-bucket-steps", "5,7,8,9,10,11,12,13",
        "--verify-prefetch-rank-multiplier", "1",
        "--decode-driver", "generate",
        "--reuse-engine-across-draft-lengths", "true",
        "--collect-profile", "true",
        "--engine-profile", "false",
        "--engine-profile-cuda-sync", "false",
        "--verify-cost-model-profile", "false",
        "--transfer-aware-profile", "false",
        "--save-profile-json", "true",
        "--save-token-ids", "true",
        "--save-text", "true",
        "--reset-seed-after-warmup", "true",
        "--reset-profile-before-request", "true",
        "--skip-existing", "false",
        "--fail-fast", "true",
        "--fail-on-output-validation-error", "true",
        "--repeats", "1",
        "--repeat-index-offset", "0",
        "--seed", str(args.seed),
    ]


def build_command(
    args: argparse.Namespace,
    *,
    rung: str,
    dataset: str,
    result_dir: Path,
    port: int,
) -> list[str]:
    command = [
        str(Path(args.python)),
        str(BENCHMARK),
        *common_flags(args),
        "--dataset", dataset,
        *RUNG_FLAGS[rung],
        "--num-samples", str(args.smoke_samples if args.smoke else 0),
        "--output-lens", str(args.smoke_output_tokens if args.smoke else 512),
        "--output-dir", str(result_dir),
        "--dist-port-base", str(port),
    ]
    if dataset == "mmlu_pro":
        command.extend(
            [
                "--mmlu-pro-path",
                str(
                    getattr(
                        args,
                        "_resolved_mmlu_pro_path",
                        Path(args.mmlu_pro_path),
                    )
                ),
            ]
        )
    if rung in {"A4_adaptk", "A5_cached"}:
        command.extend(
            [
                "--draft-tpot-verify-model-path",
                str(Path(args.verify_cost_artifact)),
            ]
        )
    return command


def guard_command(args: argparse.Namespace) -> list[str]:
    return [
        str(Path(args.python)),
        str(GUARD),
        "--gpu", str(args.gpu),
        "--cpus", str(args.cpus),
        "--min-cpu-count", str(args.kt_num_threads),
        "--sample-sec", str(args.guard_sample_sec),
    ]


def wait_for_resources(args: argparse.Namespace) -> int:
    deadline = time.monotonic() + float(args.wait_max_min) * 60.0
    first_attempt = True
    while True:
        completed = subprocess.run(
            guard_command(args),
            cwd=REPO,
            capture_output=True,
            text=True,
        )
        if completed.returncode == 0:
            for line in completed.stdout.splitlines():
                if line.startswith("[guard] SELECTED_GPU="):
                    print(completed.stdout, end="", flush=True)
                    return int(line.split("=", 1)[1])
            raise RuntimeError("resource guard succeeded without SELECTED_GPU")
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"resource guard did not find clean resources within {args.wait_max_min} min\n"
                f"{completed.stdout}{completed.stderr}"
            )
        if first_attempt:
            print("[ladder] resources busy; waiting without overlapping work", flush=True)
            first_attempt = False
        time.sleep(min(30.0, max(1.0, float(args.guard_poll_sec))))


def write_status(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def completed_case(result_dir: Path, dataset: str) -> bool:
    """Return true only for a parseable summary and nonempty saved profile."""
    summary = result_dir / "summary.csv"
    if not summary.is_file() or summary.stat().st_size <= 0:
        return False
    try:
        with summary.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
    except (OSError, csv.Error):
        return False
    if not any(str(row.get("dataset", "")).strip() == dataset for row in rows):
        return False
    return any(
        path.stat().st_size > 0
        for profile_dir in result_dir.glob("*_profiles")
        for path in profile_dir.glob("sample*.json")
    )


def launch_detached(args: argparse.Namespace, root: Path) -> int:
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "runner.log"
    pid_path = root / "runner.pid"
    status_path = root / "runner.status.json"
    effective_argv = list(getattr(args, "_effective_argv", sys.argv[1:]))
    child_argv = [argument for argument in effective_argv if argument != "--detach"]
    environment = dict(os.environ)
    environment["NANOVLLM_CACHED_DETACHED_CHILD"] = "1"
    with log_path.open("a", encoding="utf-8") as log_stream:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), *child_argv],
            cwd=REPO,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    pid_path.write_text(f"{process.pid}\n", encoding="utf-8")
    write_status(
        status_path,
        {
            "state": "launched",
            "pid": process.pid,
            "return_code": None,
            "log": str(log_path),
            "output_root": str(root),
        },
    )
    print(f"[ladder] detached pid={process.pid}")
    print(f"[ladder] log={log_path}")
    print(f"[ladder] status={status_path}")
    return 0


def run(args: argparse.Namespace) -> int:
    rungs = selected_rungs(args)
    datasets = selected_datasets(args)
    root = output_root(args)
    missing = validate_inputs(args, rungs, datasets)
    for item in missing:
        print(f"[ladder] dry-run missing input: {item}")

    detached_child = os.getenv("NANOVLLM_CACHED_DETACHED_CHILD") == "1"
    should_detach = bool(args.detach) or (
        not args.dry_run and not args.smoke and not args.foreground
    )
    if should_detach and not detached_child:
        return launch_detached(args, root)

    status_path = root / "runner.status.json"
    if not args.dry_run:
        write_status(
            status_path,
            {
                "state": "running",
                "pid": os.getpid(),
                "return_code": None,
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "rungs": rungs,
                "datasets": datasets,
                "output_root": str(root),
            },
        )

    port = int(args.dist_port_base)
    skipped_cases: list[str] = []
    try:
        if "mmlu_pro" in datasets and not args.dry_run:
            args._resolved_mmlu_pro_path = prepare_mmlu_input(args, root)
        for rung in rungs:
            for dataset in datasets:
                suffix = "" if dataset == "mmlu_pro" else f"_{dataset}"
                result_dir = root / f"{rung}{suffix}_r0"
                command = build_command(
                    args,
                    rung=rung,
                    dataset=dataset,
                    result_dir=result_dir,
                    port=port,
                )
                print(f"[ladder] {rung}/{dataset}: {shlex.join(command)}", flush=True)
                if args.dry_run:
                    port += 1
                    continue
                if args.resume and completed_case(result_dir, dataset):
                    skipped_cases.append(f"{rung}/{dataset}")
                    print(
                        f"[ladder] {rung}/{dataset}: resume keeps completed result",
                        flush=True,
                    )
                    port += 1
                    continue
                gpu = wait_for_resources(args)
                environment = dict(os.environ)
                environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
                wrapped = ["taskset", "--cpu-list", str(args.cpus), *command]
                started = time.monotonic()
                completed = subprocess.run(wrapped, cwd=REPO, env=environment)
                elapsed = time.monotonic() - started
                if completed.returncode != 0:
                    raise RuntimeError(
                        f"{rung}/{dataset} failed rc={completed.returncode} "
                        f"after {elapsed:.1f}s; inspect {result_dir}"
                    )
                print(
                    f"[ladder] {rung}/{dataset} completed on GPU {gpu} "
                    f"in {elapsed:.1f}s",
                    flush=True,
                )
                port += 1
    except Exception as error:
        if not args.dry_run:
            write_status(
                status_path,
                {
                    "state": "failed",
                    "pid": os.getpid(),
                    "return_code": 1,
                    "error": str(error),
                    "output_root": str(root),
                },
            )
        raise

    if not args.dry_run:
        write_status(
            status_path,
            {
                "state": "completed",
                "pid": os.getpid(),
                "return_code": 0,
                "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "rungs": rungs,
                "datasets": datasets,
                "resume_skipped_cases": skipped_cases,
                "output_root": str(root),
            },
        )
    print("[ladder] all selected cases completed", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default="")
    parser.add_argument("--datasets", default="mmlu_pro")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=1)
    parser.add_argument("--smoke-output-tokens", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep cases whose summary.csv already contains the requested dataset.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detach", action="store_true")
    mode.add_argument("--foreground", action="store_true")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--cpus", default="64-96")
    parser.add_argument("--kt-num-threads", type=int, default=16)
    parser.add_argument("--wait-max-min", type=float, default=240.0)
    parser.add_argument("--guard-sample-sec", type=float, default=2.0)
    parser.add_argument("--guard-poll-sec", type=float, default=30.0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--slot-profile-csv", default=str(DEFAULT_SLOT_PROFILE))
    parser.add_argument("--reroute-artifact", default=str(DEFAULT_REROUTE_ARTIFACT))
    parser.add_argument(
        "--verify-cost-artifact",
        default=str(DEFAULT_VERIFY_COST_ARTIFACT),
    )
    parser.add_argument(
        "--acceptance-predictor-path",
        default=str(DEFAULT_PREDICTOR),
    )
    parser.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO))
    parser.add_argument("--mmlu-converter-python", default="")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--dist-port-base", type=int, default=38110)
    return parser


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(effective_argv)
    args._effective_argv = effective_argv
    if args.smoke_samples < 1 or args.smoke_output_tokens < 1:
        raise SystemExit("smoke samples and output tokens must be positive")
    try:
        return run(args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"[ladder] FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
