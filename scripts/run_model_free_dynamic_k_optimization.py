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
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import platform
import shlex
import statistics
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
            "model_free_route_cost": {
                "optimized_config": "k9_model_free_boundary",
                "draft_tpot_model_free_route_cost_mode": "active",
            },
            "model_free_joint": {
                "optimized_config": "k9_model_free_boundary",
                "draft_tpot_model_free_route_cost_mode": "active",
                "draft_tpot_model_free_route_cost_feature": "joint_work",
                "acceptance_model_free_expert_policy": "depth_safe_hedge",
            },
            "fixed_k1": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 1,
                "verify_cuda_graph_bucket_steps": "2",
            },
            "fixed_k2": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 2,
                "verify_cuda_graph_bucket_steps": "3",
            },
            "fixed_k3": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 3,
                "verify_cuda_graph_bucket_steps": "4",
            },
            "fixed_k4": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 4,
                "verify_cuda_graph_bucket_steps": "5",
            },
            "fixed_k5": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 5,
                "verify_cuda_graph_bucket_steps": "6",
            },
            "fixed_k7": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 7,
                "verify_cuda_graph_bucket_steps": "8",
            },
            "fixed_k8": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 8,
                "verify_cuda_graph_bucket_steps": "9",
            },
            "fixed_k9": {
                "optimized_config": "k6_decode",
                "max_draft_tokens": 9,
                "verify_cuda_graph_bucket_steps": "10",
            },
        },
        "default_cases": ("fixed_k6", "model_free"),
        "historical_tpot_ms": 26.959701,
        "num_experts": 128,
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
            "model_free": "deepseek_v2_lite_model_free_k9",
            "model_free_route_cost": {
                "optimized_config": "deepseek_v2_lite_model_free_k9",
                "draft_tpot_model_free_route_cost_mode": "active",
            },
            "model_free_joint": {
                "optimized_config": "deepseek_v2_lite_model_free_k9",
                "draft_tpot_model_free_route_cost_mode": "active",
                "draft_tpot_model_free_route_cost_feature": "joint_work",
                "acceptance_model_free_expert_policy": "depth_safe_hedge",
            },
            "fixed_k1": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 1,
                "verify_cuda_graph_bucket_steps": "2",
            },
            "fixed_k2": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 2,
                "verify_cuda_graph_bucket_steps": "3",
            },
            "fixed_k3": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 3,
                "verify_cuda_graph_bucket_steps": "4",
            },
            "fixed_k5": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 5,
                "verify_cuda_graph_bucket_steps": "6",
            },
            "fixed_k6": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 6,
                "verify_cuda_graph_bucket_steps": "7",
            },
            "fixed_k7": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 7,
                "verify_cuda_graph_bucket_steps": "8",
            },
            "fixed_k8": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 8,
                "verify_cuda_graph_bucket_steps": "9",
            },
            "fixed_k9": {
                "optimized_config": "deepseek_v2_lite_fixed_k4",
                "max_draft_tokens": 9,
                "verify_cuda_graph_bucket_steps": "10",
            },
        },
        "default_cases": ("fixed_k4", "model_free"),
        "historical_tpot_ms": 22.119,
        "num_experts": 64,
        "gate_dataset": "per_layer_slots",
        "gate_samples": 1,
        "gate_tokens": 64,
        "gate_cache_ratio": 0.65625,
    },
}
PERFORMANCE_FALLBACK_PCT = 5.0
MAX_DIST_PORT = 65535
CONTROLLER_OPTION_CLI = {
    "acceptance_model_free_online_prior_alpha": (
        "--acceptance-model-free-online-prior-alpha"
    ),
    "acceptance_model_free_online_prior_weight": (
        "--acceptance-model-free-online-prior-weight"
    ),
    "acceptance_model_free_signal_interval": (
        "--acceptance-model-free-signal-interval"
    ),
    "acceptance_model_free_expert_policy": (
        "--acceptance-model-free-expert-policy"
    ),
    "draft_tpot_model_free_route_cost_mode": (
        "--draft-tpot-model-free-route-cost-mode"
    ),
    "draft_tpot_model_free_route_cost_feature": (
        "--draft-tpot-model-free-route-cost-feature"
    ),
}
COMPARABLE_SUMMARY_FIELDS = (
    "dataset",
    "sample_count",
    "max_output_tokens",
    "batch_size",
    "cache_ratio",
)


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


def _geometric_mean(values: list[float]) -> float:
    if not values or any(value <= 0.0 for value in values):
        raise ValueError("geometric mean requires positive values")
    return math.exp(statistics.fmean(math.log(value) for value in values))


def _execution_schedule(
    cases: list[str], paired_repeats: int
) -> list[tuple[int, str]]:
    """Alternate case order so each policy sees both sides of time drift."""
    schedule: list[tuple[int, str]] = []
    for repeat_index in range(paired_repeats):
        ordered_cases = cases if repeat_index % 2 == 0 else list(reversed(cases))
        schedule.extend((repeat_index, case) for case in ordered_cases)
    return schedule


def _validate_dist_port_range(base: int, execution_count: int) -> None:
    """Reject an experiment whose deterministic per-case ports exceed TCP."""
    if base <= 0:
        raise ValueError("--dist-port-base must be positive")
    last = base + max(0, execution_count - 1) * 10
    if last > MAX_DIST_PORT:
        raise ValueError(
            "experiment dist-port range exceeds 65535: "
            f"base={base}, executions={execution_count}, last={last}"
        )


def _output_tokens(
    args: argparse.Namespace, model_family: str, *, screen: bool
) -> int:
    override = int(getattr(args, f"{model_family}_output_tokens", 0))
    if override > 0:
        return override
    if model_family == "qwen":
        return 128 if screen else 512
    return 64


def _command_output(command: list[str]) -> tuple[str, str | None]:
    try:
        completed = subprocess.run(
            command,
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return "", f"{type(exc).__name__}: {exc}"
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        return "", f"exit {completed.returncode}: {detail}"
    return completed.stdout.strip(), None


def _format_cpu_set(cpus: list[int]) -> str:
    if not cpus:
        return ""
    ranges: list[str] = []
    start = previous = cpus[0]
    for cpu in cpus[1:]:
        if cpu == previous + 1:
            previous = cpu
            continue
        ranges.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = cpu
    ranges.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(ranges)


def _optional_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip() if path.is_file() else None
    except OSError:
        return None


def _environment_manifest(args: argparse.Namespace) -> dict[str, Any]:
    """Capture enough provenance to audit cross-device/server comparisons.

    Hardware discovery is deliberately best effort: an unavailable ``nvidia-smi``
    must not turn a valid benchmark into a failed benchmark.
    """

    gpu_output, gpu_error = _command_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,name,pci.bus_id,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    gpu_rows: list[dict[str, str]] = []
    for row in csv.reader(gpu_output.splitlines()):
        if len(row) != 6:
            continue
        values = [value.strip() for value in row]
        gpu_rows.append(
            dict(
                zip(
                    (
                        "index",
                        "uuid",
                        "name",
                        "pci_bus_id",
                        "memory_total_mib",
                        "driver_version",
                    ),
                    values,
                    strict=True,
                )
            )
        )
    selector = str(args.gpu)
    selected_gpu = next(
        (
            row
            for row in gpu_rows
            if selector in {row["index"], row["uuid"]}
        ),
        None,
    )
    if gpu_error is None and selected_gpu is None:
        gpu_error = f"selector {selector!r} did not match an enumerated GPU"

    try:
        allowed_cpus = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        allowed_cpus = list(range(os.cpu_count() or 0))
    git_revision, git_error = _command_output(["git", "rev-parse", "HEAD"])
    git_status, status_error = _command_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    )

    return {
        "captured_at": _utc_now(),
        "experiment": {
            "model_family": str(args.model_family),
            "phase": str(args.phase),
            "gpu_selector": selector,
            "requested_cpu_list": str(args.cpus),
            "cache_ratio_override": float(args.cache_ratio),
            "qwen_dataset_samples_override": int(
                getattr(args, "qwen_dataset_samples", 0)
            ),
            "qwen_dataset_offset": int(
                getattr(args, "qwen_dataset_offset", 0)
            ),
            "qwen_output_tokens_override": int(
                getattr(args, "qwen_output_tokens", 0)
            ),
            "deepseek_output_tokens_override": int(
                getattr(args, "deepseek_output_tokens", 0)
            ),
            "warmup_verify_buckets": bool(
                getattr(args, "warmup_verify_buckets", False)
            ),
            "paired_repeats": int(getattr(args, "paired_repeats", 1)),
        },
        "host": {
            "hostname": platform.node(),
            "platform": platform.platform(),
            "logical_cpu_count": os.cpu_count(),
            "runner_allowed_cpu_list": _format_cpu_set(allowed_cpus),
            "numa_nodes_online": _optional_text(
                Path("/sys/devices/system/node/online")
            ),
        },
        "gpu": {
            "selected": selected_gpu,
            "query_error": gpu_error,
        },
        "repository": {
            "revision": git_revision or None,
            "revision_error": git_error,
            "tracked_worktree_dirty": bool(git_status),
            "status_error": status_error,
        },
    }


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
    case_spec = spec["cases"][case]
    if isinstance(case_spec, str):
        optimized_config = case_spec
        case_overrides: dict[str, Any] = {}
    else:
        case_overrides = dict(case_spec)
        optimized_config = str(case_overrides.pop("optimized_config"))
    calibration_values = (
        getattr(args, "controller_calibration_values", {})
        if case.startswith("model_free")
        else {}
    )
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
        optimized_config,
    ]
    if "max_draft_tokens" in case_overrides:
        command.extend(
            [
                "--max-draft-tokens-values",
                str(int(case_overrides["max_draft_tokens"])),
            ]
        )
    if "verify_cuda_graph_bucket_steps" in case_overrides:
        command.extend(
            [
                "--verify-cuda-graph-bucket-steps",
                str(case_overrides["verify_cuda_graph_bucket_steps"]),
            ]
        )
    if (
        "draft_tpot_model_free_route_cost_mode" in case_overrides
        and "draft_tpot_model_free_route_cost_mode" not in calibration_values
    ):
        command.extend(
            [
                "--draft-tpot-model-free-route-cost-mode",
                str(case_overrides["draft_tpot_model_free_route_cost_mode"]),
            ]
        )
    if (
        "draft_tpot_model_free_route_cost_feature" in case_overrides
        and "draft_tpot_model_free_route_cost_feature" not in calibration_values
    ):
        command.extend(
            [
                "--draft-tpot-model-free-route-cost-feature",
                str(case_overrides["draft_tpot_model_free_route_cost_feature"]),
            ]
        )
    if (
        "acceptance_model_free_expert_policy" in case_overrides
        and "acceptance_model_free_expert_policy" not in calibration_values
    ):
        command.extend(
            [
                "--acceptance-model-free-expert-policy",
                str(case_overrides["acceptance_model_free_expert_policy"]),
            ]
        )
    if case.startswith("model_free"):
        for name, value in calibration_values.items():
            command.extend([CONTROLLER_OPTION_CLI[name], str(value)])
    if model_family == "qwen":
        output_tokens = _output_tokens(args, model_family, screen=screen)
        qwen_samples = int(getattr(args, "qwen_dataset_samples", 0))
        if qwen_samples <= 0:
            qwen_samples = 4 if screen else 24
        command.extend(
            [
                "--dataset",
                "mmlu_pro",
                "--request-mode",
                "dataset",
                "--mmlu-pro-path",
                str(Path(args.mmlu_pro_path)),
                "--num-samples",
                str(qwen_samples),
                "--output-lens",
                str(output_tokens),
            ]
        )
        qwen_offset = int(getattr(args, "qwen_dataset_offset", 0))
        if qwen_offset > 0:
            command.extend(["--sample-offset", str(qwen_offset)])
    elif str(getattr(args, "deepseek_workload", "per_layer_slots")) == "mmlu_pro":
        output_tokens = _output_tokens(args, model_family, screen=screen)
        token_budget = max(512, 448 + output_tokens)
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
                str(output_tokens),
                "--max-input-tokens",
                "448",
                "--max-num-batched-tokens",
                str(token_budget),
                "--max-model-len",
                str(token_budget),
            ]
        )
    else:
        output_tokens = _output_tokens(args, model_family, screen=screen)
        token_budget = max(512, 448 + output_tokens)
        command.extend(
            [
                "--request-mode",
                "per_layer_slots",
                "--num-samples",
                "1",
                "--output-lens",
                str(output_tokens),
                "--max-num-batched-tokens",
                str(token_budget),
                "--max-model-len",
                str(token_budget),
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
    if bool(getattr(args, "warmup_verify_buckets", False)):
        command.extend(["--warmup-verify-buckets", "true"])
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
    fallback_factor = 1.0 + PERFORMANCE_FALLBACK_PCT / 100.0
    baseline_path = baseline_summary
    baseline = None
    fixed_case = next(
        (
            name
            for name in spec["default_cases"]
            if name.startswith("fixed_k") and name in case_summaries
        ),
        None,
    )
    if fixed_case is None:
        fixed_case = next(
            (
                name
                for name in case_summaries
                if name.startswith("fixed_k")
            ),
            None,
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
        requested_cache_ratio = float(summary.get("cache_ratio", 0.0))
        num_experts = int(spec["num_experts"])
        rounded_slots = int(round(num_experts * requested_cache_ratio))
        row["requested_cache_ratio"] = requested_cache_ratio
        row["rounded_slots_per_layer"] = rounded_slots
        row["rounded_cache_ratio"] = rounded_slots / float(num_experts)
        row["passes_historical_2pct_gate"] = (
            tpot <= hard_gate_tpot_ms
            if row["historical_gate_comparable"]
            else None
        )
        row["passes_historical_tolerance"] = (
            tpot <= historical_tpot_ms * fallback_factor
            if row["historical_gate_comparable"]
            else None
        )
        if baseline is not None:
            mismatches = [
                field
                for field in COMPARABLE_SUMMARY_FIELDS
                if baseline.get(field) != summary.get(field)
            ]
            row["baseline_comparable"] = not mismatches
            if mismatches:
                row["baseline_mismatch_fields"] = mismatches
            else:
                baseline_tpot = float(baseline["tpot_ms_mean"])
                row["passes_fixed_baseline"] = tpot <= baseline_tpot
                row["passes_fixed_baseline_5pct"] = (
                    tpot <= baseline_tpot * fallback_factor
                )
                row["baseline_case"] = fixed_case
                row["delta_vs_fixed_ms"] = tpot - baseline_tpot
                row["delta_vs_fixed_pct"] = (
                    (tpot / baseline_tpot - 1.0) * 100.0
                )
        comparable_fixed = []
        for fixed_name, (_fixed_path, fixed_summary) in case_summaries.items():
            if not fixed_name.startswith("fixed_k"):
                continue
            if all(
                fixed_summary.get(field) == summary.get(field)
                for field in COMPARABLE_SUMMARY_FIELDS
            ):
                comparable_fixed.append(
                    (fixed_name, float(fixed_summary["tpot_ms_mean"]))
                )
        if comparable_fixed:
            oracle_case, oracle_tpot = min(
                comparable_fixed, key=lambda item: item[1]
            )
            row["fixed_oracle_case"] = oracle_case
            row["fixed_oracle_tpot_ms"] = oracle_tpot
            row["delta_vs_fixed_oracle_ms"] = tpot - oracle_tpot
            row["delta_vs_fixed_oracle_pct"] = (
                (tpot / oracle_tpot - 1.0) * 100.0
            )
            row["passes_fixed_oracle_2pct"] = tpot <= oracle_tpot * 1.02
            row["passes_fixed_oracle_5pct"] = (
                tpot <= oracle_tpot * fallback_factor
            )
        rows.append(row)
    return {
        "created_at": _utc_now(),
        "model_family": model_family,
        "historical_mainline_tpot_ms": historical_tpot_ms,
        "hard_gate_tpot_ms": hard_gate_tpot_ms,
        "performance_fallback_pct": PERFORMANCE_FALLBACK_PCT,
        "baseline_summary_path": str(baseline_path) if baseline_path else None,
        "rows": rows,
    }


def _repeat_row(
    comparison: dict[str, Any], case: str
) -> dict[str, Any] | None:
    return next(
        (row for row in comparison["rows"] if row["case"] == case),
        None,
    )


def _paired_comparison(
    repeated_case_summaries: list[
        dict[str, tuple[Path, dict[str, Any]]]
    ],
    *,
    baseline_summary: Path | None,
    model_family: str,
    execution_order: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate interleaved repeats with drift-resistant paired ratios."""
    if not repeated_case_summaries:
        raise ValueError("paired comparison requires at least one repeat")
    per_repeat = [
        _comparison(
            case_summaries,
            baseline_summary,
            model_family=model_family,
        )
        for case_summaries in repeated_case_summaries
    ]
    cases = list(repeated_case_summaries[0])
    for repeat_index, summaries in enumerate(repeated_case_summaries):
        if set(summaries) != set(cases):
            raise ValueError(
                f"repeat {repeat_index} has different cases: {list(summaries)}"
            )

    aggregate_summaries: dict[str, tuple[Path, dict[str, Any]]] = {}
    for case in cases:
        paths = [summaries[case][0] for summaries in repeated_case_summaries]
        summaries = [
            repeated[case][1] for repeated in repeated_case_summaries
        ]
        reference = summaries[0]
        for repeat_index, summary in enumerate(summaries[1:], start=1):
            mismatches = [
                field
                for field in COMPARABLE_SUMMARY_FIELDS
                if summary.get(field) != reference.get(field)
            ]
            if mismatches:
                raise ValueError(
                    f"repeat {repeat_index} case {case} mismatches "
                    f"{mismatches}"
                )
        aggregate = dict(reference)
        aggregate["tpot_ms_mean"] = _geometric_mean(
            [float(summary["tpot_ms_mean"]) for summary in summaries]
        )
        aggregate["ok_count"] = sum(
            int(summary["ok_count"]) for summary in summaries
        )
        aggregate_summaries[case] = (paths[0], aggregate)

    result = _comparison(
        aggregate_summaries,
        baseline_summary,
        model_family=model_family,
    )
    result["comparison_mode"] = "interleaved_paired_repeats"
    result["paired_repeat_count"] = len(repeated_case_summaries)
    result["execution_order"] = execution_order
    result["per_repeat"] = per_repeat

    fallback_factor = 1.0 + PERFORMANCE_FALLBACK_PCT / 100.0
    for row in result["rows"]:
        case = str(row["case"])
        repeat_rows = [
            _repeat_row(comparison, case) for comparison in per_repeat
        ]
        if any(repeat_row is None for repeat_row in repeat_rows):
            continue
        typed_repeat_rows = [
            repeat_row
            for repeat_row in repeat_rows
            if repeat_row is not None
        ]
        tpot_values = [
            float(repeat_row["tpot_ms_mean"])
            for repeat_row in typed_repeat_rows
        ]
        row["tpot_ms_repeat_values"] = tpot_values
        row["tpot_ms_repeat_median"] = statistics.median(tpot_values)
        row["tpot_ms_repeat_min"] = min(tpot_values)
        row["tpot_ms_repeat_max"] = max(tpot_values)
        row["total_ok_count"] = int(row["ok_count"])
        row["ok_count"] = int(typed_repeat_rows[0]["ok_count"])

        for suffix, field in (
            ("fixed_baseline", "delta_vs_fixed_pct"),
            ("fixed_oracle", "delta_vs_fixed_oracle_pct"),
        ):
            deltas = [
                float(repeat_row[field])
                for repeat_row in typed_repeat_rows
                if field in repeat_row
            ]
            if len(deltas) != len(typed_repeat_rows):
                continue
            ratios = [1.0 + delta / 100.0 for delta in deltas]
            paired_ratio = _geometric_mean(ratios)
            row[f"paired_delta_vs_{suffix}_pct_values"] = deltas
            row[f"paired_delta_vs_{suffix}_pct_geomean"] = (
                paired_ratio - 1.0
            ) * 100.0
            row[f"paired_delta_vs_{suffix}_pct_median"] = (
                statistics.median(deltas)
            )
            row[f"paired_delta_vs_{suffix}_pct_worst"] = max(deltas)
            row[f"paired_{suffix}_pass_count"] = sum(
                ratio <= fallback_factor for ratio in ratios
            )
            row[f"passes_{suffix}_5pct"] = paired_ratio <= fallback_factor
        oracle_cases = [
            str(repeat_row["fixed_oracle_case"])
            for repeat_row in typed_repeat_rows
            if "fixed_oracle_case" in repeat_row
        ]
        if oracle_cases:
            row["fixed_oracle_cases_by_repeat"] = oracle_cases
    return result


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
    parser.add_argument(
        "--controller-calibration",
        default="",
        help=(
            "Optional JSON emitted by calibrate_model_free_dynamic_k.py; "
            "its model/cache identity is validated and its recommended "
            "values are applied only to model-free cases."
        ),
    )
    parser.add_argument("--model-path", default="")
    parser.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO))
    parser.add_argument(
        "--qwen-dataset-samples",
        type=int,
        default=0,
        help=(
            "Optional Qwen MMLU-Pro request-count override; 0 keeps the "
            "4-request screen or 24-request formal gate contract."
        ),
    )
    parser.add_argument(
        "--qwen-dataset-offset",
        type=int,
        default=0,
        help="First MMLU-Pro request used by an overridden Qwen workload.",
    )
    parser.add_argument(
        "--qwen-output-tokens",
        type=int,
        default=0,
        help=(
            "Optional Qwen output-length override shared by every paired "
            "case; 0 keeps 128-token screen or 512-token gate behavior."
        ),
    )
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
        "--deepseek-output-tokens",
        type=int,
        default=0,
        help=(
            "Optional DeepSeek output-length override shared by every "
            "paired case; 0 keeps the 64-token contract."
        ),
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
    parser.add_argument(
        "--paired-repeats",
        type=int,
        default=1,
        help=(
            "Run every selected case N times, reversing case order on odd "
            "repeats, and gate on the geometric mean of within-repeat ratios."
        ),
    )
    parser.add_argument(
        "--warmup-verify-buckets",
        action="store_true",
        help=(
            "Opt in to three real speculative warmup requests per verify "
            "bucket: one shape warmup plus two cost-prior observations."
        ),
    )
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
    cases = (
        _csv(args.cases)
        if args.cases
        else list(model_spec["default_cases"])
    )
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
    if args.qwen_dataset_samples < 0:
        raise ValueError("--qwen-dataset-samples must be non-negative")
    if args.qwen_dataset_offset < 0:
        raise ValueError("--qwen-dataset-offset must be non-negative")
    if args.qwen_output_tokens < 0:
        raise ValueError("--qwen-output-tokens must be non-negative")
    if args.deepseek_output_tokens < 0:
        raise ValueError("--deepseek-output-tokens must be non-negative")
    if args.cache_ratio != 0.0 and not (0.0 < args.cache_ratio <= 1.0):
        raise ValueError("--cache-ratio must be 0 or in (0, 1]")
    if args.paired_repeats <= 0:
        raise ValueError("--paired-repeats must be positive")
    if args.paired_repeats > 1 and (
        not any(case.startswith("model_free") for case in cases)
        or not any(case.startswith("fixed_k") for case in cases)
    ):
        raise ValueError(
            "--paired-repeats > 1 requires a model_free case and at least one fixed_k case"
        )
    if args.baseline_summary:
        required.append(Path(args.baseline_summary).expanduser())
    if args.controller_calibration:
        required.append(Path(args.controller_calibration).expanduser())
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing experiment inputs: " + ", ".join(missing))

    args.controller_calibration_values = {}
    if args.controller_calibration:
        calibration_path = Path(args.controller_calibration).expanduser().resolve()
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        if calibration.get("model_family") != args.model_family:
            raise ValueError(
                "controller calibration model_family does not match run: "
                f"{calibration.get('model_family')!r} != {args.model_family!r}"
            )
        expected_ratio = float(
            args.cache_ratio or model_spec["gate_cache_ratio"]
        )
        if not math.isclose(
            float(calibration.get("cache_ratio", -1.0)),
            expected_ratio,
            rel_tol=0.0,
            abs_tol=1e-8,
        ):
            raise ValueError(
                "controller calibration cache_ratio does not match run: "
                f"{calibration.get('cache_ratio')!r} != {expected_ratio!r}"
            )
        recommended = calibration.get("recommended", {})
        unknown_options = sorted(set(recommended) - set(CONTROLLER_OPTION_CLI))
        if unknown_options:
            raise ValueError(
                "controller calibration contains unsupported options: "
                + ", ".join(unknown_options)
            )
        args.controller_calibration_values = dict(recommended)

    execution_schedule = _execution_schedule(cases, args.paired_repeats)
    _validate_dist_port_range(args.dist_port_base, len(execution_schedule))
    if (
        args.detach
        and os.getenv("NANOVLLM_MODEL_FREE_RUNNER_CHILD") != "1"
    ):
        return _launch_detached(args, root)

    status_path = root / "runner.status.json"
    root.mkdir(parents=True, exist_ok=True)
    environment_path = root / "environment.json"
    _atomic_json(environment_path, _environment_manifest(args))
    _atomic_json(
        status_path,
        {
            "state": "running",
            "pid": os.getpid(),
            "model_family": args.model_family,
            "phase": args.phase,
            "cases": cases,
            "paired_repeats": args.paired_repeats,
            "environment": str(environment_path),
            "started_at": _utc_now(),
        },
    )
    if args.dry_run:
        commands: dict[str, list[str]] = {}
        dry_execution_order: list[dict[str, Any]] = []
        for execution_index, (repeat_index, case) in enumerate(
            execution_schedule
        ):
            run_name = (
                case
                if args.paired_repeats == 1
                else f"repeat_{repeat_index:02d}/{case}"
            )
            case_dir = root / run_name
            command = _benchmark_command(
                args,
                case=case,
                output_dir=case_dir,
                case_index=execution_index,
            )
            commands[run_name] = command
            dry_execution_order.append(
                {
                    "execution_index": execution_index,
                    "repeat_index": repeat_index,
                    "case": case,
                    "run_name": run_name,
                }
            )
            case_dir.mkdir(parents=True, exist_ok=True)
            (case_dir / "command.txt").write_text(
                shlex.join(command) + "\n", encoding="utf-8"
            )
        _atomic_json(root / "commands.json", commands)
        _atomic_json(root / "execution_order.json", dry_execution_order)
        _atomic_json(
            status_path,
            {
                "state": "dry_run_complete",
                "environment": str(environment_path),
                "updated_at": _utc_now(),
            },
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
                {
                    "state": "resource_guard_failed",
                    "environment": str(environment_path),
                    "updated_at": _utc_now(),
                },
            )
            return int(guard.returncode)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    commands: dict[str, list[str]] = {}
    repeated_case_summaries: list[
        dict[str, tuple[Path, dict[str, Any]]]
    ] = [dict() for _ in range(args.paired_repeats)]
    execution_order: list[dict[str, Any]] = []
    for execution_index, (repeat_index, case) in enumerate(
        execution_schedule
    ):
        run_name = (
            case
            if args.paired_repeats == 1
            else f"repeat_{repeat_index:02d}/{case}"
        )
        case_dir = root / run_name
        command = _benchmark_command(
            args,
            case=case,
            output_dir=case_dir,
            case_index=execution_index,
        )
        commands[run_name] = command
        execution_order.append(
            {
                "execution_index": execution_index,
                "repeat_index": repeat_index,
                "case": case,
                "run_name": run_name,
            }
        )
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
                "repeat_index": repeat_index,
                "execution_index": execution_index,
                "environment": str(environment_path),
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
                    "environment": str(environment_path),
                    "updated_at": _utc_now(),
                },
            )
            return returncode
        summary_path = case_dir / "summary.json"
        repeated_case_summaries[repeat_index][case] = (
            summary_path,
            _summary(summary_path),
        )
        if args.phase == "screen" and case.startswith("model_free"):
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
    if args.paired_repeats > 1:
        comparison = _paired_comparison(
            repeated_case_summaries,
            baseline_summary=baseline_path,
            model_family=args.model_family,
            execution_order=execution_order,
        )
    else:
        comparison = _comparison(
            repeated_case_summaries[0],
            baseline_path,
            model_family=args.model_family,
        )
    comparison["environment_path"] = str(environment_path)
    comparison["controller_calibration_path"] = (
        str(Path(args.controller_calibration).expanduser().resolve())
        if args.controller_calibration
        else None
    )
    _atomic_json(root / "comparison.json", comparison)
    gate_failed = bool(
        args.phase == "gate"
        and any(
            str(row["case"]).startswith("model_free")
            and (
                row["passes_historical_tolerance"] is False
                or (
                    row.get("passes_fixed_oracle_5pct") is False
                    if "passes_fixed_oracle_5pct" in row
                    else row.get("passes_fixed_baseline_5pct") is False
                )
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
            "environment": str(environment_path),
            "updated_at": _utc_now(),
        },
    )
    print(json.dumps(comparison, indent=2, sort_keys=True))
    return 2 if gate_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
