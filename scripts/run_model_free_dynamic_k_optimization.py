#!/usr/bin/env python3
"""Run reproducible fixed-K vs training-free dynamic-K experiments.

Qwen uses the 24x512 MMLU-Pro gate from ``docs/unified_mainline_plan.md``.
DeepSeek keeps its one-request, 64-token per-layer gate and can additionally
run a multi-request MMLU-Pro robustness gate without outer taskset, because
CPUInfer owns the NUMA affinity.  Screen phases enable engine traces so K
decisions and analytic signals can be inspected.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from typing import Any


REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
BENCHMARK = REPO / "scripts" / "bench_eval_workload_tpot.py"
GUARD = REPO / "scripts" / "exp_resource_guard.py"
DEFAULT_PYTHON = Path("/home/linke/miniconda3/envs/nano_moe_refactor/bin/python")
DEFAULT_MMLU_PRO = (
    REPO
    / "results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl"
)
MODEL_SPECS = {
    "qwen": {
        "model": Path("/data1/models/Qwen3-30B-A3B"),
        "gpu": "2",
        "cpus": "64-96",
        "cases": {
            "fixed_k6": "k6_decode",
            "model_free": "k9_model_free_boundary",
        },
        "historical_tpot_ms": 26.959701,
        "gate_dataset": "mmlu_pro",
        "gate_samples": 24,
        "gate_tokens": 512,
        "gate_cache_ratio": 0.3125,
    },
    "deepseek": {
        "model": Path("/data1/models/DeepSeek-V2-Lite"),
        "gpu": "0",
        "cpus": f"0-{max(0, (os.cpu_count() or 1) - 1)}",
        "cases": {
            "fixed_k4": "deepseek_v2_lite_fixed_k4",
            "model_free": "deepseek_v2_lite_model_free_k6",
        },
        "historical_tpot_ms": 22.119,
        "gate_dataset": "per_layer_slots",
        "gate_samples": 1,
        "gate_tokens": 64,
        "gate_cache_ratio": 0.65625,
    },
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _summary(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    summaries = payload.get("summaries") or []
    if len(summaries) != 1:
        raise ValueError(f"expected one benchmark summary in {path}")
    return summaries[0]


def _benchmark_command(
    args: argparse.Namespace,
    *,
    case: str,
    output_dir: Path,
    case_index: int,
) -> list[str]:
    screen = args.phase == "screen"
    model_family = str(getattr(args, "model_family", "qwen"))
    spec = MODEL_SPECS[model_family]
    prefix = (
        ["taskset", "--cpu-list", str(args.cpus)]
        if model_family == "qwen"
        else []
    )
    command = prefix + [
        str(Path(args.python)),
        str(BENCHMARK),
        "--model-path",
        str(Path(args.model_path)),
        "--engine-config",
        "auto",
        "--optimized-config",
        spec["cases"][case],
    ]
    if model_family == "qwen":
        command.extend(
            [
                "--dataset",
                "mmlu_pro",
                "--request-mode",
                "dataset",
                "--mmlu-pro-path",
                str(Path(args.mmlu_pro_path)),
                "--num-samples",
                "4" if screen else "24",
                "--output-lens",
                "128" if screen else "512",
            ]
        )
    elif str(getattr(args, "deepseek_workload", "per_layer_slots")) == "mmlu_pro":
        command.extend(
            [
                "--dataset",
                "mmlu_pro",
                "--request-mode",
                "dataset",
                "--mmlu-pro-path",
                str(Path(args.mmlu_pro_path)),
                "--num-samples",
                str(int(getattr(args, "deepseek_dataset_samples", 8))),
                "--sample-offset",
                str(int(getattr(args, "deepseek_dataset_offset", 0))),
                "--output-lens",
                "64",
                "--max-input-tokens",
                "448",
                "--max-num-batched-tokens",
                "512",
                "--max-model-len",
                "512",
            ]
        )
    else:
        command.extend(
            [
                "--request-mode",
                "per_layer_slots",
                "--num-samples",
                "1",
                "--output-lens",
                "64",
                "--max-num-batched-tokens",
                "512",
                "--max-model-len",
                "512",
            ]
        )
    command.extend([
        "--decode-driver",
        "generate",
        "--collect-profile",
        "true" if (screen or model_family == "deepseek") else "false",
        "--engine-profile",
        "true" if screen else "false",
        "--engine-profile-cuda-sync",
        "false",
        "--save-profile-json",
        "true" if (screen or model_family == "deepseek") else "false",
        "--save-token-ids",
        "true",
        "--save-text",
        "true",
        "--reset-seed-after-warmup",
        "true",
    ])
    if float(getattr(args, "cache_ratio", 0.0)) > 0.0:
        command.extend(["--cache-ratios", str(float(args.cache_ratio))])
    if model_family == "deepseek":
        command.extend(["--reset-profile-before-request", "true"])
    command.extend([
        "--fail-fast",
        "true",
        "--fail-on-output-validation-error",
        "true",
        "--skip-existing",
        "false",
        "--seed",
        str(args.seed),
        "--dist-port-base",
        str(int(args.dist_port_base) + case_index * 10),
        "--output-dir",
        str(output_dir),
    ])
    return command


def _run_streaming(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return int(process.wait())


def _comparison(
    case_summaries: dict[str, tuple[Path, dict[str, Any]]],
    baseline_summary: Path | None,
    model_family: str = "qwen",
) -> dict[str, Any]:
    spec = MODEL_SPECS[model_family]
    historical_tpot_ms = float(spec["historical_tpot_ms"])
    hard_gate_tpot_ms = historical_tpot_ms * 1.02
    baseline_path = baseline_summary
    baseline = None
    fixed_case = next(
        (name for name in spec["cases"] if name.startswith("fixed_k")), None
    )
    if fixed_case in case_summaries:
        baseline_path, baseline = case_summaries[fixed_case]
    elif baseline_path is not None:
        baseline = _summary(baseline_path)

    rows: list[dict[str, Any]] = []
    for case, (path, summary) in case_summaries.items():
        tpot = float(summary["tpot_ms_mean"])
        row = {
            "case": case,
            "summary_path": str(path),
            "ok_count": int(summary["ok_count"]),
            "sample_count": int(summary["sample_count"]),
            "tpot_ms_mean": tpot,
            "historical_gate_comparable": bool(
                summary.get("dataset") == spec["gate_dataset"]
                and int(summary.get("sample_count", 0)) == spec["gate_samples"]
                and int(summary.get("max_output_tokens", 0)) == spec["gate_tokens"]
                and int(summary.get("batch_size", 0)) == 1
                and abs(
                    float(summary.get("cache_ratio", -1.0))
                    - float(spec["gate_cache_ratio"])
                )
                <= 1e-9
            ),
        }
        row["passes_historical_2pct_gate"] = (
            tpot <= hard_gate_tpot_ms
            if row["historical_gate_comparable"]
            else None
        )
        if baseline is not None:
            comparable_fields = (
                "dataset",
                "sample_count",
                "max_output_tokens",
                "batch_size",
                "cache_ratio",
            )
            mismatches = [
                field
                for field in comparable_fields
                if baseline.get(field) != summary.get(field)
            ]
            row["baseline_comparable"] = not mismatches
            if mismatches:
                row["baseline_mismatch_fields"] = mismatches
            else:
                baseline_tpot = float(baseline["tpot_ms_mean"])
                row["passes_fixed_baseline"] = tpot <= baseline_tpot
                row["baseline_case"] = fixed_case
                row["delta_vs_fixed_ms"] = tpot - baseline_tpot
                row["delta_vs_fixed_pct"] = (
                    (tpot / baseline_tpot - 1.0) * 100.0
                )
        rows.append(row)
    return {
        "created_at": _utc_now(),
        "model_family": model_family,
        "historical_mainline_tpot_ms": historical_tpot_ms,
        "hard_gate_tpot_ms": hard_gate_tpot_ms,
        "baseline_summary_path": str(baseline_path) if baseline_path else None,
        "rows": rows,
    }


def _launch_detached(args: argparse.Namespace, root: Path) -> int:
    child = [value for value in sys.argv if value != "--detach"]
    log_path = root / "runner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["NANOVLLM_MODEL_FREE_RUNNER_CHILD"] = "1"
    with log_path.open("ab") as log:
        process = subprocess.Popen(
            [sys.executable, *child],
            cwd=REPO,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    (root / "runner.pid").write_text(f"{process.pid}\n", encoding="utf-8")
    _atomic_json(
        root / "runner.status.json",
        {"state": "launched", "pid": process.pid, "updated_at": _utc_now()},
    )
    print(f"detached pid={process.pid} log={log_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-family", choices=sorted(MODEL_SPECS), default="qwen"
    )
    parser.add_argument("--phase", choices=["screen", "gate"], default="screen")
    parser.add_argument("--cases", default="")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--baseline-summary", default="")
    parser.add_argument("--model-path", default="")
    parser.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO))
    parser.add_argument(
        "--deepseek-workload",
        choices=("per_layer_slots", "mmlu_pro"),
        default="per_layer_slots",
        help=(
            "DeepSeek validation workload. per_layer_slots preserves the "
            "historical one-request gate; mmlu_pro adds a paired multi-request "
            "robustness gate."
        ),
    )
    parser.add_argument(
        "--deepseek-dataset-samples",
        type=int,
        default=8,
        help="Number of MMLU-Pro requests in the DeepSeek robustness gate.",
    )
    parser.add_argument(
        "--deepseek-dataset-offset",
        type=int,
        default=0,
        help="First MMLU-Pro request used by the DeepSeek robustness gate.",
    )
    parser.add_argument(
        "--cache-ratio",
        type=float,
        default=0.0,
        help=(
            "Optional expert-cache ratio override shared by fixed and "
            "dynamic cases; 0 keeps each preset value."
        ),
    )
    parser.add_argument("--python", default=str(DEFAULT_PYTHON))
    parser.add_argument("--gpu", default="")
    parser.add_argument("--cpus", default="")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--dist-port-base", type=int, default=42600)
    parser.add_argument("--skip-resource-guard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--detach", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_spec = MODEL_SPECS[args.model_family]
    args.model_path = args.model_path or str(model_spec["model"])
    args.gpu = args.gpu or str(model_spec["gpu"])
    args.cpus = args.cpus or str(model_spec["cpus"])
    root = Path(args.output_root).expanduser().resolve()
    cases = _csv(args.cases) if args.cases else list(model_spec["cases"])
    unknown = sorted(set(cases) - set(model_spec["cases"]))
    if unknown or not cases or len(cases) != len(set(cases)):
        raise ValueError(
            f"invalid --cases: {cases}; choices={list(model_spec['cases'])}"
        )
    required = [Path(args.python), Path(args.model_path)]
    if args.model_family == "qwen" or args.deepseek_workload == "mmlu_pro":
        required.append(Path(args.mmlu_pro_path))
    if args.deepseek_dataset_samples <= 0:
        raise ValueError("--deepseek-dataset-samples must be positive")
    if args.deepseek_dataset_offset < 0:
        raise ValueError("--deepseek-dataset-offset must be non-negative")
    if args.cache_ratio != 0.0 and not (0.0 < args.cache_ratio <= 1.0):
        raise ValueError("--cache-ratio must be 0 or in (0, 1]")
    if args.baseline_summary:
        required.append(Path(args.baseline_summary).expanduser())
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing experiment inputs: " + ", ".join(missing))

    if (
        args.detach
        and os.getenv("NANOVLLM_MODEL_FREE_RUNNER_CHILD") != "1"
    ):
        return _launch_detached(args, root)

    status_path = root / "runner.status.json"
    root.mkdir(parents=True, exist_ok=True)
    _atomic_json(
        status_path,
        {
            "state": "running",
            "pid": os.getpid(),
            "model_family": args.model_family,
            "phase": args.phase,
            "cases": cases,
            "started_at": _utc_now(),
        },
    )
    if args.dry_run:
        commands: dict[str, list[str]] = {}
        for index, case in enumerate(cases):
            case_dir = root / case
            command = _benchmark_command(
                args, case=case, output_dir=case_dir, case_index=index
            )
            commands[case] = command
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "command.txt").write_text(
                shlex.join(command) + "\n", encoding="utf-8"
            )
        _atomic_json(root / "commands.json", commands)
        _atomic_json(
            status_path,
            {"state": "dry_run_complete", "updated_at": _utc_now()},
        )
        print(json.dumps(commands, indent=2, sort_keys=True))
        return 0
    if not args.skip_resource_guard:
        guard_command = [
            str(Path(args.python)),
            str(GUARD),
            "--gpu",
            str(args.gpu),
            "--cpus",
            str(args.cpus),
            "--min-cpu-count",
            "32",
        ]
        guard = subprocess.run(guard_command, cwd=REPO, text=True)
        if guard.returncode != 0:
            _atomic_json(
                status_path,
                {"state": "resource_guard_failed", "updated_at": _utc_now()},
            )
            return int(guard.returncode)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    commands: dict[str, list[str]] = {}
    case_summaries: dict[str, tuple[Path, dict[str, Any]]] = {}
    for index, case in enumerate(cases):
        case_dir = root / case
        command = _benchmark_command(
            args, case=case, output_dir=case_dir, case_index=index
        )
        commands[case] = command
        (case_dir / "command.txt").parent.mkdir(parents=True, exist_ok=True)
        (case_dir / "command.txt").write_text(
            shlex.join(command) + "\n", encoding="utf-8"
        )
        _atomic_json(root / "commands.json", commands)
        _atomic_json(
            status_path,
            {
                "state": "running",
                "pid": os.getpid(),
                "model_family": args.model_family,
                "phase": args.phase,
                "case": case,
                "case_index": index,
                "updated_at": _utc_now(),
            },
        )
        returncode = _run_streaming(command, case_dir / "run.log", env)
        if returncode != 0:
            _atomic_json(
                status_path,
                {
                    "state": "failed",
                    "case": case,
                    "returncode": returncode,
                    "updated_at": _utc_now(),
                },
            )
            return returncode
        summary_path = case_dir / "summary.json"
        case_summaries[case] = (summary_path, _summary(summary_path))
        if args.phase == "screen" and case == "model_free":
            from scripts.analyze_model_free_dynamic_k import (
                analyze_profile_files,
            )

            profile_files = sorted(case_dir.glob("*_profiles/*.json"))
            _atomic_json(
                case_dir / "model_free_analysis.json",
                analyze_profile_files(profile_files),
            )

    baseline_path = (
        Path(args.baseline_summary).expanduser().resolve()
        if args.baseline_summary
        else None
    )
    comparison = _comparison(
        case_summaries, baseline_path, model_family=args.model_family
    )
    _atomic_json(root / "comparison.json", comparison)
    gate_failed = bool(
        args.phase == "gate"
        and any(
            row["case"] == "model_free"
            and (
                row["passes_historical_2pct_gate"] is False
                or row.get("passes_fixed_baseline") is False
            )
            for row in comparison["rows"]
        )
    )
    _atomic_json(
        status_path,
        {
            "state": "gate_failed" if gate_failed else "complete",
            "pid": os.getpid(),
            "model_family": args.model_family,
            "phase": args.phase,
            "comparison": str(root / "comparison.json"),
            "updated_at": _utc_now(),
        },
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 2 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
