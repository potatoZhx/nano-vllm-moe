#!/usr/bin/env python3
"""Run, resume, analyze, and plot the complete CACHED E1--E7 workflow.

Full runs detach by default. The driver delegates experiment semantics to the
stage-specific runners, records every phase in an atomic manifest, and resumes
only outputs that pass phase-specific validation.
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
from dataclasses import dataclass
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
SCRIPTS = REPO / "scripts"
BOUNDARY = REPO / "benchmarks" / "micro" / "bench_verify_boundary_overhead.py"
PHASE_ORDER = (
    "e1_e5",
    "a5_workloads",
    "e6_cache",
    "e6_k",
    "boundary",
    "analyze",
    "plot",
)

if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_ablation_ladder import (  # noqa: E402
    DEFAULT_MMLU_PRO,
    DEFAULT_MODEL,
    DEFAULT_PREDICTOR,
    DEFAULT_REROUTE_ARTIFACT,
    DEFAULT_SLOT_PROFILE,
    DEFAULT_VERIFY_COST_ARTIFACT,
    completed_case,
    write_status,
)


@dataclass(frozen=True)
class PhaseCommand:
    argv: list[str]
    cpu_only: bool = False
    guarded_gpu: bool = False


def csv_values(specification: str) -> list[str]:
    values = [item.strip() for item in specification.split(",") if item.strip()]
    if not values:
        raise ValueError("phase selection must not be empty")
    return values


def selected_phases(specification: str) -> list[str]:
    values = csv_values(specification)
    if values == ["all"]:
        return list(PHASE_ORDER)
    unknown = sorted(set(values) - set(PHASE_ORDER))
    if unknown or "all" in values:
        raise ValueError(f"invalid driver phases: {values}; choices={PHASE_ORDER}")
    if len(values) != len(set(values)):
        raise ValueError("driver phase selection must not contain duplicates")
    requested = set(values)
    return [phase for phase in PHASE_ORDER if phase in requested]


def driver_root(args: argparse.Namespace) -> Path:
    if args.output_root:
        return Path(args.output_root).expanduser().resolve()
    name = "driver_smoke" if args.smoke else "driver"
    return (REPO / "results" / "cached" / name).resolve()


def shared_experiment_flags(args: argparse.Namespace) -> list[str]:
    return [
        "--gpu", str(args.gpu),
        "--cpus", str(args.cpus),
        "--kt-num-threads", str(args.kt_num_threads),
        "--wait-max-min", str(args.wait_max_min),
        "--guard-sample-sec", str(args.guard_sample_sec),
        "--guard-poll-sec", str(args.guard_poll_sec),
        "--python", str(args.python),
        "--model-path", str(args.model_path),
        "--slot-profile-csv", str(args.slot_profile_csv),
        "--reroute-artifact", str(args.reroute_artifact),
        "--verify-cost-artifact", str(args.verify_cost_artifact),
        "--acceptance-predictor-path", str(args.acceptance_predictor_path),
        "--mmlu-pro-path", str(args.mmlu_pro_path),
        "--mmlu-converter-python", str(args.mmlu_converter_python),
        "--seed", str(args.seed),
    ]


def ladder_command(
    args: argparse.Namespace,
    root: Path,
    *,
    datasets: str,
    only: str,
    port: int,
) -> PhaseCommand:
    command = [
        str(args.python),
        str(SCRIPTS / "run_ablation_ladder.py"),
        *shared_experiment_flags(args),
        "--output-root", str(root / "runs" / "e1_e5"),
        "--datasets", datasets,
        "--only", only,
        "--dist-port-base", str(port),
        "--foreground",
    ]
    if args.smoke:
        command.extend(
            [
                "--smoke",
                "--smoke-samples", str(args.smoke_samples),
                "--smoke-output-tokens", str(args.smoke_output_tokens),
            ]
        )
    if args.resume:
        command.append("--resume")
    return PhaseCommand(command)


def sensitivity_command(
    args: argparse.Namespace,
    root: Path,
    axis: str,
    port: int,
) -> PhaseCommand:
    output = root / "runs" / f"e6_{axis}"
    command = [
        str(args.python),
        str(SCRIPTS / "run_sensitivity.py"),
        *shared_experiment_flags(args),
        "--axis", axis,
        "--output-root", str(output),
        "--dist-port-base", str(port),
        "--foreground",
    ]
    if args.smoke:
        values = args.smoke_cache_values if axis == "cache" else args.smoke_k_values
        command.extend(
            [
                "--smoke",
                "--values", str(values),
                "--smoke-samples", str(args.smoke_samples),
                "--smoke-output-tokens", str(args.smoke_output_tokens),
            ]
        )
        if axis == "k" and not args.smoke_dynamic_reference:
            command.append("--no-dynamic-reference")
    if args.resume:
        command.append("--resume")
    return PhaseCommand(command)


def dataset_map(root: Path, datasets: list[str]) -> str:
    paths = {
        "mmlu_pro": "A5_cached_r0",
        "mt_bench": "A5_cached_mt_bench_r0",
        "humaneval": "A5_cached_humaneval_r0",
    }
    run_root = root / "runs" / "e1_e5"
    return ",".join(f"{dataset}={run_root / paths[dataset]}" for dataset in datasets)


def analysis_datasets(args: argparse.Namespace) -> list[str]:
    return ["mmlu_pro"] if args.smoke else ["mt_bench", "humaneval", "mmlu_pro"]


def phase_commands(
    phase: str,
    args: argparse.Namespace,
    root: Path,
) -> list[PhaseCommand]:
    if phase == "e1_e5":
        only = "A0_offload,A5_cached" if args.smoke else ",".join(
            ("A0_offload", "A1_draft", "A2_reroute", "A3_updater", "A4_adaptk", "A5_cached")
        )
        return [
            ladder_command(
                args,
                root,
                datasets="mmlu_pro",
                only=only,
                port=int(args.dist_port_base),
            )
        ]
    if phase == "a5_workloads":
        return [
            ladder_command(
                args,
                root,
                datasets="mt_bench,humaneval",
                only="A5_cached",
                port=int(args.dist_port_base) + 100,
            )
        ]
    if phase == "e6_cache":
        return [sensitivity_command(args, root, "cache", int(args.dist_port_base) + 200)]
    if phase == "e6_k":
        return [sensitivity_command(args, root, "k", int(args.dist_port_base) + 300)]
    if phase == "boundary":
        command = [
            str(args.python),
            str(BOUNDARY),
            "--model-path", str(args.model_path),
            "--profile-artifact", str(args.reroute_artifact),
            "--output-dir", str(root / "runs" / "boundary"),
            "--allocation-mode", "profile_weighted",
            "--slot-buckets", "4",
            "--slot-max-bucket-ratio", "2.0",
            "--slot-profile-csv", str(args.slot_profile_csv),
            "--output-lens", str(args.smoke_output_tokens if args.smoke else 512),
            "--cache-ratios", "0.3125",
            "--prefetch-on-max-draft-tokens-values", "12",
            "--verify-off-max-draft-tokens-values", (
                str(args.smoke_boundary_off_k) if args.smoke else "8,10,12"
            ),
            "--segment-sizes", "12",
            "--repeats", "1",
            "--kt-num-threads", str(args.kt_num_threads),
            "--dist-port-base", str(int(args.dist_port_base) + 400),
            "--skip-existing", "true",
        ]
        return [PhaseCommand(command, guarded_gpu=True)]
    if phase == "analyze":
        datasets = analysis_datasets(args)
        run_root = root / "runs" / "e1_e5"
        analysis = root / "analysis"
        mapping = dataset_map(root, datasets)
        commands = [
            PhaseCommand(
                [
                    str(args.python), str(SCRIPTS / "collect_eval_runs.py"),
                    "--run", str(run_root),
                    "--output", str(analysis / "e1_e5_collected.csv"),
                    "--datasets", ",".join(datasets),
                    "--allow-missing",
                ],
                cpu_only=True,
            ),
            PhaseCommand(
                [
                    str(args.python), str(SCRIPTS / "analyze_mechanism_runs.py"),
                    "--run", str(run_root),
                    "--output", str(analysis / "mechanism"),
                    "--datasets", ",".join(datasets),
                    "--dataset-map", mapping,
                ],
                cpu_only=True,
            ),
        ]
        overhead = [
            str(args.python), str(SCRIPTS / "analyze_overhead.py"),
            "--run", str(run_root),
            "--output", str(analysis / "e7" / "e7_overhead.csv"),
            "--datasets", ",".join(datasets),
            "--dataset-map", mapping,
        ]
        boundary_summary = root / "runs" / "boundary" / "summary.json"
        if boundary_summary.is_file() or "boundary" in selected_phases(str(args.phases)):
            overhead.extend(["--boundary-summary", str(boundary_summary)])
        commands.append(PhaseCommand(overhead, cpu_only=True))
        return commands
    if phase == "plot":
        analysis = root / "analysis"
        e1_csv = (
            Path(args.e1_comparison_csv).expanduser().resolve()
            if args.e1_comparison_csv
            else analysis / "e1_comparison.csv"
        )
        return [
            PhaseCommand(
                [
                    str(args.plot_python), str(SCRIPTS / "plot_cached_results.py"),
                    "--mechanism-dir", str(analysis / "mechanism"),
                    "--e1-csv", str(e1_csv),
                    "--ablation-csv", str(analysis / "e1_e5_collected.csv"),
                    "--cache-csv", str(root / "runs" / "e6_cache" / "collected.csv"),
                    "--k-csv", str(root / "runs" / "e6_k" / "collected.csv"),
                    "--overhead-csv", str(analysis / "e7" / "e7_overhead.csv"),
                    "--boundary-csv", str(analysis / "e7" / "e7_boundary.csv"),
                    "--output-dir", str(root / "figures"),
                    "--only", "auto",
                    "--allow-missing",
                ],
                cpu_only=True,
            )
        ]
    raise ValueError(f"unsupported phase: {phase}")


def parseable_csv(path: Path, required: set[str]) -> bool:
    if not path.is_file() or path.stat().st_size <= 0:
        return False
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            return required.issubset(set(reader.fieldnames or [])) and next(reader, None) is not None
    except (OSError, csv.Error):
        return False


def phase_outputs_valid(phase: str, args: argparse.Namespace, root: Path) -> bool:
    runs = root / "runs"
    if phase == "e1_e5":
        required = ("A0_offload_r0", "A5_cached_r0") if args.smoke else tuple(
            f"{rung}_r0" for rung in ("A0_offload", "A1_draft", "A2_reroute", "A3_updater", "A4_adaptk", "A5_cached")
        )
        return all(completed_case(runs / "e1_e5" / item, "mmlu_pro") for item in required)
    if phase == "a5_workloads":
        return all(
            completed_case(runs / "e1_e5" / f"A5_cached_{dataset}_r0", dataset)
            for dataset in ("mt_bench", "humaneval")
        )
    if phase in {"e6_cache", "e6_k"}:
        return parseable_csv(runs / phase / "collected.csv", {"axis", "status", "tpot_ms_mean"})
    if phase == "boundary":
        path = runs / "boundary" / "summary.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return False
        return bool(payload.get("comparisons")) and not payload.get("failures")
    if phase == "analyze":
        return (
            parseable_csv(root / "analysis" / "e1_e5_collected.csv", {"label", "dataset", "tpot_ms_mean"})
            and (root / "analysis" / "mechanism" / "analysis_manifest.json").is_file()
            and (root / "analysis" / "e7" / "e7_analysis_manifest.json").is_file()
        )
    if phase == "plot":
        path = root / "figures" / "figure_manifest.json"
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError, OSError):
            return False
        records = payload.get("records", [])
        return bool(payload.get("plots_written")) and bool(records) and all(
            len(record.get("outputs", [])) == 2
            and all(
                Path(output["path"]).is_file()
                and Path(output["path"]).stat().st_size > 0
                for output in record.get("outputs", [])
            )
            for record in records
        )
    return False


def terminal_sensitivity_result(phase: str, root: Path) -> bool:
    if phase not in {"e6_cache", "e6_k"}:
        return False
    path = root / "runs" / phase / "sensitivity.manifest.json"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return False
    points = payload.get("points")
    if not isinstance(points, list) or not points:
        return False
    statuses = [str(point.get("status", "")) for point in points if isinstance(point, dict)]
    return (
        len(statuses) == len(points)
        and "completed" in statuses
        and all(status in {"completed", "oom", "failed"} for status in statuses)
        and parseable_csv(
            root / "runs" / phase / "collected.csv",
            {"axis", "status", "tpot_ms_mean"},
        )
    )


def guard_command(args: argparse.Namespace) -> list[str]:
    return [
        str(args.python), str(SCRIPTS / "exp_resource_guard.py"),
        "--gpu", str(args.gpu),
        "--cpus", str(args.cpus),
        "--min-cpu-count", str(args.kt_num_threads),
        "--sample-sec", str(args.guard_sample_sec),
    ]


def wait_for_resources(args: argparse.Namespace, log_stream) -> int:
    deadline = time.monotonic() + float(args.wait_max_min) * 60.0
    while True:
        completed = subprocess.run(
            guard_command(args), cwd=REPO, capture_output=True, text=True
        )
        log_stream.write(completed.stdout)
        log_stream.write(completed.stderr)
        log_stream.flush()
        if completed.returncode == 0:
            for line in completed.stdout.splitlines():
                if line.startswith("[guard] SELECTED_GPU="):
                    return int(line.split("=", 1)[1])
            raise RuntimeError("resource guard succeeded without SELECTED_GPU")
        if time.monotonic() >= deadline:
            raise RuntimeError("driver resource guard timed out")
        time.sleep(min(30.0, max(1.0, float(args.guard_poll_sec))))


def run_command(
    command: PhaseCommand,
    args: argparse.Namespace,
    log_stream,
) -> tuple[int, list[str], int | None]:
    argv = list(command.argv)
    environment = dict(os.environ)
    gpu: int | None = None
    if command.guarded_gpu:
        gpu = wait_for_resources(args, log_stream)
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        argv = ["taskset", "--cpu-list", str(args.cpus), *argv]
    elif command.cpu_only:
        environment["CUDA_VISIBLE_DEVICES"] = ""
        argv = ["taskset", "--cpu-list", str(args.analysis_cpus), *argv]
    log_stream.write(f"[driver] command: {shlex.join(argv)}\n")
    log_stream.flush()
    completed = subprocess.run(
        argv,
        cwd=REPO,
        env=environment,
        stdout=log_stream,
        stderr=subprocess.STDOUT,
    )
    return int(completed.returncode), argv, gpu


def new_manifest(args: argparse.Namespace, root: Path, phases: list[str]) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "output_root": str(root),
        "smoke": bool(args.smoke),
        "phases_requested": phases,
        "resources": {
            "gpu": str(args.gpu),
            "cpus": str(args.cpus),
            "analysis_cpus": str(args.analysis_cpus),
            "kt_num_threads": int(args.kt_num_threads),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "phases": {},
    }


def load_manifest(path: Path, args: argparse.Namespace, root: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"invalid driver manifest schema: {path}")
    if Path(str(payload.get("output_root", ""))).resolve() != root:
        raise ValueError("driver resume output root mismatch")
    if bool(payload.get("smoke")) != bool(args.smoke):
        raise ValueError("driver resume smoke/full mode mismatch")
    if not isinstance(payload.get("phases"), dict):
        raise ValueError("driver resume manifest has invalid phase records")
    payload["resumed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return payload


def launch_detached(args: argparse.Namespace, root: Path) -> int:
    root.mkdir(parents=True, exist_ok=True)
    log_path = root / "driver.log"
    effective = list(getattr(args, "_effective_argv", sys.argv[1:]))
    child = [argument for argument in effective if argument != "--detach"]
    environment = dict(os.environ)
    environment["NANOVLLM_CACHED_DRIVER_CHILD"] = "1"
    with log_path.open("a", encoding="utf-8") as stream:
        process = subprocess.Popen(
            [sys.executable, str(Path(__file__).resolve()), *child],
            cwd=REPO,
            env=environment,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (root / "driver.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    write_status(
        root / "driver.status.json",
        {
            "state": "launched",
            "pid": process.pid,
            "return_code": None,
            "log": str(log_path),
            "manifest": str(root / "driver.manifest.json"),
        },
    )
    print(f"[driver] detached pid={process.pid}")
    print(f"[driver] log={log_path}")
    print(f"[driver] status={root / 'driver.status.json'}")
    return 0


def run(args: argparse.Namespace) -> int:
    phases = selected_phases(str(args.phases))
    root = driver_root(args)
    manifest_path = root / "driver.manifest.json"
    detached_child = os.getenv("NANOVLLM_CACHED_DRIVER_CHILD") == "1"
    if args.dry_run:
        for phase in phases:
            print(f"[driver] phase={phase}")
            for command in phase_commands(phase, args, root):
                prefix = (
                    f"CUDA_VISIBLE_DEVICES=<guarded> taskset --cpu-list {args.cpus} "
                    if command.guarded_gpu
                    else f"CUDA_VISIBLE_DEVICES='' taskset --cpu-list {args.analysis_cpus} "
                    if command.cpu_only
                    else ""
                )
                print(f"[driver]   {prefix}{shlex.join(command.argv)}")
        print("[driver] dry-run completed without writing results or claiming resources")
        return 0

    if root.exists() and any(root.iterdir()) and not args.resume and not detached_child:
        raise ValueError(f"driver output already exists; use --resume or a new root: {root}")
    if args.resume and not manifest_path.is_file():
        raise ValueError(f"--resume requires an existing driver manifest: {manifest_path}")
    should_detach = bool(args.detach) or (not args.smoke and not args.foreground)
    if should_detach and not detached_child:
        return launch_detached(args, root)

    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    if args.resume:
        manifest = load_manifest(manifest_path, args, root)
    else:
        manifest = new_manifest(args, root, phases)
    write_status(manifest_path, manifest)
    status_path = root / "driver.status.json"
    write_status(
        status_path,
        {
            "state": "running",
            "pid": os.getpid(),
            "return_code": None,
            "phases": phases,
            "manifest": str(manifest_path),
        },
    )
    try:
        for phase in phases:
            existing = manifest["phases"].get(phase, {})
            if (
                args.resume
                and existing.get("status") in {"completed", "completed_with_failures"}
                and phase_outputs_valid(phase, args, root)
            ):
                print(f"[driver] {phase}: resume keeps validated outputs", flush=True)
                continue
            commands = phase_commands(phase, args, root)
            log_path = root / "logs" / f"{phase}.log"
            record = {
                "status": "running",
                "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "log": str(log_path),
                "commands": [command.argv for command in commands],
            }
            manifest["phases"][phase] = record
            write_status(manifest_path, manifest)
            print(f"[driver] {phase}: started log={log_path}", flush=True)
            started = time.monotonic()
            completed_with_failures = False
            with log_path.open("w", encoding="utf-8") as log_stream:
                for command in commands:
                    return_code, actual_argv, gpu = run_command(command, args, log_stream)
                    record.setdefault("executions", []).append(
                        {"argv": actual_argv, "gpu": gpu, "return_code": return_code}
                    )
                    write_status(manifest_path, manifest)
                    if return_code != 0:
                        if terminal_sensitivity_result(phase, root):
                            completed_with_failures = True
                            continue
                        raise RuntimeError(f"phase {phase} command failed rc={return_code}")
            if not phase_outputs_valid(phase, args, root):
                raise RuntimeError(f"phase {phase} completed but output validation failed")
            record.update(
                {
                    "status": (
                        "completed_with_failures"
                        if completed_with_failures
                        else "completed"
                    ),
                    "duration_sec": time.monotonic() - started,
                    "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                }
            )
            write_status(manifest_path, manifest)
            print(f"[driver] {phase}: {record['status']}", flush=True)
    except Exception as error:
        if "phase" in locals():
            record = manifest["phases"].setdefault(phase, {})
            record.update({"status": "failed", "error": str(error)})
        write_status(manifest_path, manifest)
        write_status(
            status_path,
            {
                "state": "failed",
                "pid": os.getpid(),
                "return_code": 1,
                "error": str(error),
                "manifest": str(manifest_path),
            },
        )
        raise
    has_recorded_failures = any(
        record.get("status") == "completed_with_failures"
        for record in manifest["phases"].values()
    )
    write_status(
        status_path,
        {
            "state": (
                "completed_with_failures" if has_recorded_failures else "completed"
            ),
            "pid": os.getpid(),
            "return_code": 0,
            "phases": phases,
            "manifest": str(manifest_path),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
    )
    print(f"[driver] completed phases={','.join(phases)} output={root}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phases", default="all")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=1)
    parser.add_argument("--smoke-output-tokens", type=int, default=8)
    parser.add_argument("--smoke-cache-values", default="0.1875")
    parser.add_argument("--smoke-k-values", default="4")
    parser.add_argument(
        "--smoke-dynamic-reference",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--smoke-boundary-off-k", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detach", action="store_true")
    mode.add_argument("--foreground", action="store_true")
    parser.add_argument("--gpu", default="auto")
    parser.add_argument("--cpus", default="64-96")
    parser.add_argument("--analysis-cpus", default="0-31")
    parser.add_argument("--kt-num-threads", type=int, default=16)
    parser.add_argument("--wait-max-min", type=float, default=240.0)
    parser.add_argument("--guard-sample-sec", type=float, default=2.0)
    parser.add_argument("--guard-poll-sec", type=float, default=30.0)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--plot-python", default=sys.executable)
    parser.add_argument(
        "--e1-comparison-csv",
        default="",
        help="Optional normalized dataset,method,tpot_ms_mean baseline table.",
    )
    parser.add_argument("--model-path", default=str(DEFAULT_MODEL))
    parser.add_argument("--slot-profile-csv", default=str(DEFAULT_SLOT_PROFILE))
    parser.add_argument("--reroute-artifact", default=str(DEFAULT_REROUTE_ARTIFACT))
    parser.add_argument("--verify-cost-artifact", default=str(DEFAULT_VERIFY_COST_ARTIFACT))
    parser.add_argument("--acceptance-predictor-path", default=str(DEFAULT_PREDICTOR))
    parser.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO))
    parser.add_argument("--mmlu-converter-python", default="")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--dist-port-base", type=int, default=38510)
    return parser


def main(argv: list[str] | None = None) -> int:
    effective = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(effective)
    args._effective_argv = effective
    try:
        if args.smoke_samples < 1 or args.smoke_output_tokens < 1:
            raise ValueError("smoke sample/output limits must be positive")
        if args.dist_port_base < 1 or args.dist_port_base + 500 > 65535:
            raise ValueError("--dist-port-base does not leave the required phase range")
        return run(args)
    except (FileNotFoundError, RuntimeError, ValueError, json.JSONDecodeError) as error:
        print(f"[driver] FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
