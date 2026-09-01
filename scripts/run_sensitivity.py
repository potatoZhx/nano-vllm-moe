#!/usr/bin/env python3
"""Run the CACHED E6 cache-capacity and draft-length sensitivity sweeps.

Full sweeps detach by default. Every point independently passes the clean
resource guard and is recorded in an atomic manifest, including OOM/failure
points. The fixed-K curve and its same-resource dynamic A5 reference can
therefore be collected even when an earlier point is unsupported by the GPU.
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
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


REPO = Path(__file__).resolve().parents[1]
SCRIPTS = Path(__file__).resolve().parent
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from run_ablation_ladder import (  # noqa: E402
    DEFAULT_MMLU_PRO,
    DEFAULT_MODEL,
    DEFAULT_PREDICTOR,
    DEFAULT_REROUTE_ARTIFACT,
    DEFAULT_SLOT_PROFILE,
    DEFAULT_VERIFY_COST_ARTIFACT,
    prepare_mmlu_input,
    wait_for_resources,
    write_status,
)


BENCHMARK = REPO / "scripts" / "bench_eval_workload_tpot.py"
CACHE_VALUES = ("0.125", "0.1875", "0.25", "0.3125", "0.375", "0.4375")
K_VALUES = ("2", "4", "6", "8", "10", "12")
OOM_MARKERS = (
    "cuda out of memory",
    "torch.outofmemoryerror",
    "outofmemoryerror",
    "cublas_status_alloc_failed",
    "cuda_error_out_of_memory",
)


@dataclass(frozen=True)
class SensitivityPoint:
    label: str
    kind: str
    value: str


def csv_values(specification: str) -> list[str]:
    return [item.strip() for item in specification.split(",") if item.strip()]


def normalized_values(axis: str, specification: str) -> list[str]:
    raw = csv_values(specification) if specification else list(
        CACHE_VALUES if axis == "cache" else K_VALUES
    )
    if not raw:
        raise ValueError("sensitivity values must not be empty")
    values: list[str] = []
    for item in raw:
        if axis == "cache":
            try:
                number = float(item)
            except ValueError as error:
                raise ValueError(f"invalid cache ratio: {item}") from error
            if not 0.0 < number < 1.0:
                raise ValueError(f"cache ratio must be between 0 and 1: {item}")
            value = format(number, ".12g")
        else:
            try:
                number = int(item)
            except ValueError as error:
                raise ValueError(f"draft K must be a positive integer: {item}") from error
            if number <= 0 or str(number) != item.lstrip("+"):
                raise ValueError(f"draft K must be a positive integer: {item}")
            value = str(number)
        if value in values:
            raise ValueError(f"duplicate sensitivity value: {value}")
        values.append(value)
    return values


def point_plan(args: argparse.Namespace) -> list[SensitivityPoint]:
    points: list[SensitivityPoint] = []
    for value in normalized_values(str(args.axis), str(args.values)):
        label = (
            f"ratio{value.replace('.', 'p')}"
            if args.axis == "cache"
            else f"k{value}"
        )
        points.append(SensitivityPoint(label=label, kind="fixed", value=value))
    if args.axis == "k" and bool(args.dynamic_reference):
        points.append(SensitivityPoint(label="dynamic", kind="dynamic", value="dynamic"))
    return points


def output_root(args: argparse.Namespace) -> Path:
    if args.output_root:
        return Path(args.output_root).expanduser().resolve()
    suffix = f"_{args.run_tag}" if args.run_tag else ""
    if args.smoke:
        suffix += "_smoke"
    return (REPO / "results" / "cached" / f"e6_{args.axis}{suffix}").resolve()


def validate_inputs(args: argparse.Namespace, points: list[SensitivityPoint]) -> list[str]:
    required = [
        ("model", Path(args.model_path)),
        ("slot profile", Path(args.slot_profile_csv)),
        ("reroute artifact", Path(args.reroute_artifact)),
        ("acceptance predictor", Path(args.acceptance_predictor_path)),
    ]
    if any(point.kind == "dynamic" for point in points):
        required.append(("verify-cost artifact", Path(args.verify_cost_artifact)))
    if args.dataset == "mmlu_pro":
        required.append(("MMLU-Pro input", Path(args.mmlu_pro_path)))
    missing = [f"{label}: {path}" for label, path in required if not path.exists()]
    if missing and not args.dry_run:
        raise FileNotFoundError("missing CACHED E6 inputs: " + "; ".join(missing))
    return missing


def common_flags(args: argparse.Namespace) -> list[str]:
    return [
        "--engine-config", "cached",
        "--model-path", str(Path(args.model_path)),
        "--profile-artifact", str(Path(args.reroute_artifact)),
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
        "--allocation-modes", "profile_weighted",
        "--spec-enable-prefetch", "true",
        "--prefetch-runtime-kind", "predictive",
        "--verify-prefetch-max-per-boundary", "4",
    ]


def point_flags(args: argparse.Namespace, point: SensitivityPoint) -> list[str]:
    if point.kind == "dynamic":
        return [
            "--optimized-config", "k12_transfer_step",
            "--inference-mode", "spec",
            "--cache-ratios", "0.3125",
            "--max-draft-tokens-values", "12",
            "--draft-tpot-verify-model-path", str(Path(args.verify_cost_artifact)),
        ]
    cache_ratio = point.value if args.axis == "cache" else "0.3125"
    draft_k = point.value if args.axis == "k" else "12"
    return [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "true",
        "--cache-ratios", cache_ratio,
        "--max-draft-tokens-values", draft_k,
    ]


def build_command(
    args: argparse.Namespace,
    point: SensitivityPoint,
    *,
    result_dir: Path,
    port: int,
) -> list[str]:
    command = [
        str(Path(args.python)),
        str(BENCHMARK),
        *common_flags(args),
        "--dataset", str(args.dataset),
        *point_flags(args, point),
        "--num-samples", str(args.smoke_samples if args.smoke else args.num_samples),
        "--output-lens", str(
            args.smoke_output_tokens if args.smoke else args.output_tokens
        ),
        "--output-dir", str(result_dir),
        "--dist-port-base", str(port),
    ]
    if args.dataset == "mmlu_pro":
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
    return command


def classify_failure(log_text: str) -> str:
    lowered = log_text.lower()
    return "oom" if any(marker in lowered for marker in OOM_MARKERS) else "failed"


def log_tail(path: Path, *, lines: int = 40, max_chars: int = 8000) -> str:
    if not path.is_file():
        return ""
    tail = "\n".join(path.read_text(errors="replace").splitlines()[-lines:])
    return tail[-max_chars:]


def write_manifest(path: Path, payload: dict[str, Any]) -> None:
    write_status(path, payload)


def load_resume_manifest(
    path: Path,
    args: argparse.Namespace,
    root: Path,
    points: list[SensitivityPoint],
) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError(f"invalid E6 resume manifest schema: {path}")
    if payload.get("axis") != str(args.axis) or payload.get("dataset") != str(
        args.dataset
    ):
        raise ValueError("E6 resume axis/dataset does not match the existing manifest")
    if Path(str(payload.get("output_root", ""))).resolve() != root:
        raise ValueError("E6 resume output root does not match the existing manifest")
    records = payload.get("points")
    expected = [asdict(point) for point in points]
    if not isinstance(records, list) or [
        {key: record.get(key) for key in ("label", "kind", "value")}
        for record in records
        if isinstance(record, dict)
    ] != expected:
        raise ValueError("E6 resume point plan does not match the existing manifest")
    payload["resumed_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return payload


def completed_point(record: dict[str, Any], dataset: str) -> bool:
    if record.get("status") != "completed":
        return False
    from collect_eval_runs import find_dataset_dir, read_tpot

    run_dir = Path(str(record.get("output_dir", "")))
    dataset_dir = find_dataset_dir(run_dir, dataset)
    if dataset_dir is None:
        return False
    try:
        summary_row = read_tpot(dataset_dir, dataset)
    except (FileNotFoundError, ValueError, OSError, csv.Error):
        return False
    if str(summary_row.get("dataset", "")).strip() != dataset:
        return False
    return any(
        path.stat().st_size > 0
        for profile_dir in dataset_dir.glob("*_profiles")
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
    environment["NANOVLLM_E6_DETACHED_CHILD"] = "1"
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
    print(f"[sens] detached pid={process.pid}")
    print(f"[sens] log={log_path}")
    print(f"[sens] status={status_path}")
    return 0


def initial_manifest(
    args: argparse.Namespace,
    root: Path,
    points: list[SensitivityPoint],
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "axis": str(args.axis),
        "dataset": str(args.dataset),
        "engine_config": "cached",
        "smoke": bool(args.smoke),
        "seed": int(args.seed),
        "output_root": str(root),
        "resources": {
            "gpu_request": str(args.gpu),
            "cpus": str(args.cpus),
            "kt_num_threads": int(args.kt_num_threads),
            "dist_port_base": int(args.dist_port_base),
        },
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "points": [
            {
                **asdict(point),
                "status": "pending",
                "return_code": None,
                "output_dir": str(root / f"{point.label}_r0"),
                "log": str(root / "logs" / f"{point.label}.log"),
            }
            for point in points
        ],
    }


def collect_results(root: Path, *, allow_incomplete: bool) -> Path:
    from collect_sensitivity import collect_manifest_rows, write_csv

    manifest_path = root / "sensitivity.manifest.json"
    rows = collect_manifest_rows(manifest_path, allow_incomplete=allow_incomplete)
    output = root / "collected.csv"
    write_csv(output, rows)
    print(f"[sens] collected={output} rows={len(rows)}", flush=True)
    return output


def run(args: argparse.Namespace) -> int:
    points = point_plan(args)
    root = output_root(args)
    manifest_path = root / "sensitivity.manifest.json"
    missing = validate_inputs(args, points)
    for item in missing:
        print(f"[sens] dry-run missing input: {item}")

    detached_child = os.getenv("NANOVLLM_E6_DETACHED_CHILD") == "1"
    should_detach = bool(args.detach) or (
        not args.dry_run and not args.smoke and not args.foreground
    )
    if args.resume and not args.dry_run and not manifest_path.is_file():
        raise ValueError(
            f"--resume requires an existing sensitivity manifest: {manifest_path}"
        )
    if should_detach and not detached_child:
        return launch_detached(args, root)

    if args.dry_run:
        for index, point in enumerate(points):
            result_dir = root / f"{point.label}_r0"
            command = build_command(
                args,
                point,
                result_dir=result_dir,
                port=int(args.dist_port_base) + index,
            )
            print(f"[sens] {point.label}: {shlex.join(command)}")
        print("[sens] dry-run completed without claiming resources")
        return 0

    root.mkdir(parents=True, exist_ok=True)
    (root / "logs").mkdir(exist_ok=True)
    status_path = root / "runner.status.json"
    if args.resume:
        manifest = load_resume_manifest(manifest_path, args, root, points)
    else:
        manifest = initial_manifest(args, root, points)
    write_manifest(manifest_path, manifest)
    write_status(
        status_path,
        {
            "state": "running",
            "pid": os.getpid(),
            "return_code": None,
            "axis": str(args.axis),
            "output_root": str(root),
        },
    )

    try:
        completed_gpus = {
            int(record["gpu"])
            for record in manifest["points"]
            if completed_point(record, str(args.dataset))
            and record.get("gpu") is not None
        }
        if len(completed_gpus) > 1 and str(args.gpu).lower() == "auto":
            raise ValueError(
                "E6 resume manifest has completed points from multiple GPUs; "
                "select --gpu explicitly"
            )
        selected_sweep_gpu: int | None = (
            next(iter(completed_gpus)) if completed_gpus else None
        )
        if args.dataset == "mmlu_pro":
            args._resolved_mmlu_pro_path = prepare_mmlu_input(args, root)

        for index, point in enumerate(points):
            record = manifest["points"][index]
            result_dir = Path(record["output_dir"])
            point_log = Path(record["log"])
            command = build_command(
                args,
                point,
                result_dir=result_dir,
                port=int(args.dist_port_base) + index,
            )
            print(f"[sens] {point.label}: {shlex.join(command)}", flush=True)
            if args.resume and completed_point(record, str(args.dataset)):
                print(
                    f"[sens] {point.label}: resume keeps completed result",
                    flush=True,
                )
                continue
            requested_gpu = args.gpu
            if selected_sweep_gpu is not None and str(requested_gpu).lower() == "auto":
                args.gpu = str(selected_sweep_gpu)
            try:
                gpu = wait_for_resources(args)
            finally:
                args.gpu = requested_gpu
            if selected_sweep_gpu is None:
                selected_sweep_gpu = gpu
            record.update(
                {
                    "status": "running",
                    "gpu": gpu,
                    "command": command,
                    "started_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    ),
                }
            )
            record.pop("error_tail", None)
            write_manifest(manifest_path, manifest)

            environment = dict(os.environ)
            environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
            wrapped = ["taskset", "--cpu-list", str(args.cpus), *command]
            started = time.monotonic()
            with point_log.open("w", encoding="utf-8") as log_stream:
                completed = subprocess.run(
                    wrapped,
                    cwd=REPO,
                    env=environment,
                    stdout=log_stream,
                    stderr=subprocess.STDOUT,
                )
            duration = time.monotonic() - started
            record.update(
                {
                    "return_code": int(completed.returncode),
                    "duration_sec": duration,
                    "finished_at": time.strftime(
                        "%Y-%m-%dT%H:%M:%SZ", time.gmtime()
                    ),
                }
            )
            if completed.returncode == 0:
                record["status"] = "completed"
                print(
                    f"[sens] {point.label} completed on GPU {gpu} "
                    f"in {duration:.1f}s",
                    flush=True,
                )
            else:
                tail = log_tail(point_log)
                record["status"] = classify_failure(tail)
                record["error_tail"] = tail
                print(
                    f"[sens] {point.label} {record['status']} "
                    f"rc={completed.returncode} after {duration:.1f}s",
                    flush=True,
                )
            write_manifest(manifest_path, manifest)
            if completed.returncode != 0 and args.stop_on_failure:
                break

        collect_results(root, allow_incomplete=True)
    except Exception as error:
        write_status(
            status_path,
            {
                "state": "failed",
                "pid": os.getpid(),
                "return_code": 1,
                "error": str(error),
                "axis": str(args.axis),
                "output_root": str(root),
            },
        )
        raise

    failures = [
        record
        for record in manifest["points"]
        if record["status"] in {"oom", "failed", "pending", "running"}
    ]
    return_code = 1 if failures else 0
    write_status(
        status_path,
        {
            "state": "completed_with_failures" if failures else "completed",
            "pid": os.getpid(),
            "return_code": return_code,
            "axis": str(args.axis),
            "completed_points": len(points) - len(failures),
            "failed_points": len(failures),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "output_root": str(root),
        },
    )
    print(
        f"[sens] sweep finished: {len(points) - len(failures)}/{len(points)} "
        f"points completed",
        flush=True,
    )
    return return_code


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=["cache", "k"], required=True)
    parser.add_argument("--values", default="")
    parser.add_argument(
        "--dynamic-reference",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include the same-resource A5 dynamic reference on the K axis.",
    )
    parser.add_argument(
        "--with-dynamic",
        dest="dynamic_reference",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Compatibility alias for --dynamic-reference.",
    )
    parser.add_argument("--dataset", choices=["mmlu_pro", "mt_bench", "humaneval"], default="mmlu_pro")
    parser.add_argument("--num-samples", type=int, default=0)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-samples", type=int, default=1)
    parser.add_argument("--smoke-output-tokens", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Keep validated completed points and retry all other manifest points.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--detach", action="store_true")
    mode.add_argument("--foreground", action="store_true")
    parser.add_argument("--stop-on-failure", action="store_true")
    parser.add_argument("--output-root", default="")
    parser.add_argument("--run-tag", default="")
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
    parser.add_argument("--verify-cost-artifact", default=str(DEFAULT_VERIFY_COST_ARTIFACT))
    parser.add_argument("--acceptance-predictor-path", default=str(DEFAULT_PREDICTOR))
    parser.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO))
    parser.add_argument("--mmlu-converter-python", default="")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--dist-port-base", type=int, default=38310)
    return parser


def main(argv: list[str] | None = None) -> int:
    effective_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(effective_argv)
    args._effective_argv = effective_argv
    if (
        args.num_samples < 0
        or args.output_tokens < 1
        or args.smoke_samples < 1
        or args.smoke_output_tokens < 1
    ):
        raise SystemExit("sample counts and output-token limits are invalid")
    try:
        point_count = len(point_plan(args))
        if args.dist_port_base < 1 or args.dist_port_base + point_count > 65535:
            raise ValueError(
                "--dist-port-base does not leave a valid port for every point"
            )
        return run(args)
    except (FileNotFoundError, RuntimeError, ValueError) as error:
        print(f"[sens] FAILED: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
