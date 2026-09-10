#!/usr/bin/env python3
"""Run one continuous-K dynamic policy against an automatic fixed-K oracle.

Every model/capacity cell uses the selected dynamic case and sweeps the
model's complete executable integer fixed-K space.  Interleaved repeats are
delegated to ``run_model_free_dynamic_k_optimization.py``; this driver adds the
cross-capacity/model manifest, component-accuracy aggregation, and a single 5%
oracle gate.  Optional calibration artifacts are generated separately from
observable-prefix pilots and are validated by the child runner per cell.
"""

from __future__ import annotations

import argparse
from collections import Counter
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

from scripts.run_model_free_dynamic_k_optimization import (  # noqa: E402
    DEFAULT_MMLU_PRO,
    DEFAULT_PYTHON,
    MODEL_SPECS,
    MAX_DIST_PORT,
    PERFORMANCE_FALLBACK_PCT,
    _atomic_json,
    _command_output,
    _utc_now,
)


RUNNER = REPO / "scripts" / "run_model_free_dynamic_k_optimization.py"


def _csv(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def _ratio_csv(value: str) -> list[float]:
    ratios = [float(item) for item in _csv(value)]
    if not ratios or any(not 0.0 < ratio <= 1.0 for ratio in ratios):
        raise ValueError("--cache-ratios must contain values in (0, 1]")
    if len(ratios) != len(set(ratios)):
        raise ValueError("--cache-ratios must not contain duplicates")
    return ratios


def _fixed_cases(model_family: str) -> list[str]:
    return sorted(
        (
            name
            for name in MODEL_SPECS[model_family]["cases"]
            if name.startswith("fixed_k")
        ),
        key=lambda name: int(name.removeprefix("fixed_k")),
    )


def _ratio_identity(model_family: str, requested_ratio: float) -> dict[str, Any]:
    num_experts = int(MODEL_SPECS[model_family]["num_experts"])
    slots = int(round(num_experts * requested_ratio))
    rounded_ratio = slots / float(num_experts)
    label = (
        f"slots_{slots:03d}_ratio_{rounded_ratio:.6f}"
        .replace(".", "p")
    )
    return {
        "requested_ratio": requested_ratio,
        "rounded_slots_per_layer": slots,
        "rounded_ratio": rounded_ratio,
        "label": label,
    }


def _ratios_for_model(
    ratios: list[float] | dict[str, list[float]], model_family: str
) -> list[float]:
    return ratios[model_family] if isinstance(ratios, dict) else ratios


def _validate_unique_capacities(
    model_families: list[str],
    ratios: list[float] | dict[str, list[float]],
) -> None:
    for model_family in model_families:
        identities = [
            _ratio_identity(model_family, ratio)
            for ratio in _ratios_for_model(ratios, model_family)
        ]
        slots = [item["rounded_slots_per_layer"] for item in identities]
        if 0 in slots:
            raise ValueError(
                f"cache ratio rounds to zero slots for {model_family}"
            )
        if len(slots) != len(set(slots)):
            raise ValueError(
                f"cache ratios map to duplicate slot capacities for "
                f"{model_family}: {slots}"
            )


def _validate_dist_port_range(
    *,
    base: int,
    model_families: list[str],
    ratios: list[float] | dict[str, list[float]],
    paired_repeats: int,
) -> None:
    """Validate every deterministic cell/case port before launching work."""
    if base <= 0:
        raise ValueError("--dist-port-base must be positive")
    last = base
    cell_index = 0
    for model_family in model_families:
        execution_count = (
            len(_fixed_cases(model_family)) + 1
        ) * paired_repeats
        for _ratio in _ratios_for_model(ratios, model_family):
            last = max(
                last,
                base
                + cell_index * 1000
                + max(0, execution_count - 1) * 10,
            )
            cell_index += 1
    if last > MAX_DIST_PORT:
        raise ValueError(
            "matrix dist-port range exceeds 65535: "
            f"base={base}, cells={cell_index}, last={last}"
        )


def _model_value(args: argparse.Namespace, model_family: str, field: str) -> str:
    value = str(getattr(args, f"{model_family}_{field}"))
    if value:
        return value
    spec_field = "model" if field == "model_path" else field
    return str(MODEL_SPECS[model_family][spec_field])


def _workload(args: argparse.Namespace, model_family: str) -> str:
    if model_family == "qwen":
        return "mmlu_pro"
    return str(args.deepseek_workload)


def _cell_command(
    args: argparse.Namespace,
    *,
    model_family: str,
    cache_ratio: float,
    output_root: Path,
    cell_index: int,
) -> list[str]:
    dynamic_case = str(getattr(args, "dynamic_case", "model_free_joint"))
    cases = [*_fixed_cases(model_family), dynamic_case]
    command = [
        str(Path(args.python)),
        str(RUNNER),
        "--model-family",
        model_family,
        "--phase",
        "screen",
        "--cases",
        ",".join(cases),
        "--paired-repeats",
        str(args.paired_repeats),
        "--cache-ratio",
        str(cache_ratio),
        "--model-path",
        _model_value(args, model_family, "model_path"),
        "--mmlu-pro-path",
        str(Path(args.mmlu_pro_path)),
        "--gpu",
        _model_value(args, model_family, "gpu"),
        "--cpus",
        _model_value(args, model_family, "cpus"),
        "--seed",
        str(args.seed),
        "--dist-port-base",
        str(args.dist_port_base + cell_index * 1000),
        "--output-root",
        str(output_root),
    ]
    if model_family == "qwen":
        command.extend(
            [
                "--qwen-dataset-samples",
                str(args.qwen_dataset_samples),
                "--qwen-dataset-offset",
                str(args.qwen_dataset_offset),
            ]
        )
        if args.qwen_output_tokens > 0:
            command.extend(
                ["--qwen-output-tokens", str(args.qwen_output_tokens)]
            )
    else:
        command.extend(["--deepseek-workload", _workload(args, model_family)])
        if args.deepseek_workload == "mmlu_pro":
            command.extend(
                [
                    "--deepseek-dataset-samples",
                    str(args.deepseek_dataset_samples),
                    "--deepseek-dataset-offset",
                    str(args.deepseek_dataset_offset),
                ]
            )
        if args.deepseek_output_tokens > 0:
            command.extend(
                [
                    "--deepseek-output-tokens",
                    str(args.deepseek_output_tokens),
                ]
            )
    if args.warmup_verify_buckets:
        command.append("--warmup-verify-buckets")
    if args.skip_resource_guard:
        command.append("--skip-resource-guard")
    calibration_root = str(
        getattr(args, "controller_calibration_root", "") or ""
    )
    if calibration_root:
        identity = _ratio_identity(model_family, cache_ratio)
        calibration_path = (
            Path(calibration_root).expanduser().resolve()
            / model_family
            / str(identity["label"])
            / "controller_calibration.json"
        )
        command.extend(
            ["--controller-calibration", str(calibration_path)]
        )
    return command


def _weighted_metrics(
    payloads: list[dict[str, Any]], fields: tuple[str, ...]
) -> dict[str, Any]:
    count = sum(int(payload.get("count", 0)) for payload in payloads)
    result: dict[str, Any] = {"count": count}
    if count <= 0:
        return result
    for field in fields:
        samples = [
            (float(payload[field]), int(payload.get("count", 0)))
            for payload in payloads
            if payload.get(field) is not None
        ]
        sample_count = sum(weight for _value, weight in samples)
        if sample_count:
            result[field] = sum(
                value * weight for value, weight in samples
            ) / sample_count
    return result


def _aggregate_component_accuracy(
    analysis_paths: list[Path],
) -> dict[str, Any] | None:
    if not analysis_paths:
        return None
    payloads = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in analysis_paths
    ]
    histogram: Counter[int] = Counter()
    target_histogram: Counter[int] = Counter()
    for payload in payloads:
        histogram.update(
            {
                int(key): int(value)
                for key, value in payload.get("draft_k_histogram", {}).items()
            }
        )
        target_histogram.update(
            {
                int(key): int(value)
                for key, value in payload.get(
                    "lookahead_target_histogram", {}
                ).items()
            }
        )

    acceptance = [
        payload["acceptance_predictor_accuracy"] for payload in payloads
    ]
    acceptance_experts = [
        payload.get("acceptance_expert_accuracy", {}) for payload in payloads
    ]
    acceptance_online = [
        expert["online"] for expert in acceptance_experts if "online" in expert
    ]
    acceptance_logits = [
        expert["logits"] for expert in acceptance_experts if "logits" in expert
    ]
    acceptance_base = [
        expert["base"] for expert in acceptance_experts if "base" in expert
    ]
    acceptance_route = [
        expert["route"] for expert in acceptance_experts if "route" in expert
    ]
    acceptance_actions = [
        expert["active_action"]
        for expert in acceptance_experts
        if "active_action" in expert
    ]
    acceptance_logits_actions = [
        expert["logits_active_action"]
        for expert in acceptance_experts
        if "logits_active_action" in expert
    ]
    verify_warm = [
        payload["cost_model_accuracy"]["verify_warm"]
        for payload in payloads
    ]
    route_shadow = [
        payload["cost_model_accuracy"]["route_conditioned_shadow"]
        for payload in payloads
    ]
    route_base = [shadow["base"] for shadow in route_shadow]
    route_conditioned = [
        shadow["route_conditioned"] for shadow in route_shadow
    ]
    active_actions = [shadow["active_action"] for shadow in route_shadow]
    base_metrics = _weighted_metrics(
        route_base, ("bias", "mae", "mape", "rmse")
    )
    route_metrics = _weighted_metrics(
        route_conditioned, ("bias", "mae", "mape", "rmse")
    )
    if base_metrics.get("mae", 0.0) > 0.0 and "mae" in route_metrics:
        route_metrics["mae_improvement_pct"] = (
            1.0 - route_metrics["mae"] / base_metrics["mae"]
        ) * 100.0
    action_totals = {
        field: sum(int(action.get(field, 0)) for action in active_actions)
        for field in (
            "decision_count",
            "signal_count",
            "accuracy_gate_pass_count",
        )
    }
    decisions = action_totals["decision_count"]
    action_totals["signal_rate"] = (
        action_totals["signal_count"] / decisions if decisions else 0.0
    )
    action_totals["gate_pass_rate"] = (
        action_totals["accuracy_gate_pass_count"] / decisions
        if decisions
        else 0.0
    )
    acceptance_action_totals = {
        field: sum(int(action.get(field, 0)) for action in acceptance_actions)
        for field in ("signal_count", "accuracy_gate_pass_count")
    }
    acceptance_signals = acceptance_action_totals["signal_count"]
    acceptance_action_totals["gate_pass_rate"] = (
        acceptance_action_totals["accuracy_gate_pass_count"]
        / acceptance_signals
        if acceptance_signals
        else 0.0
    )
    acceptance_logits_action_totals = {
        field: sum(
            int(action.get(field, 0))
            for action in acceptance_logits_actions
        )
        for field in ("signal_count", "accuracy_gate_pass_count")
    }
    acceptance_logits_signals = acceptance_logits_action_totals["signal_count"]
    acceptance_logits_action_totals["gate_pass_rate"] = (
        acceptance_logits_action_totals["accuracy_gate_pass_count"]
        / acceptance_logits_signals
        if acceptance_logits_signals
        else 0.0
    )
    acceptance_fields = (
        "prediction_mean",
        "outcome_mean",
        "bias",
        "mae",
        "brier_score",
        "expected_calibration_error",
    )
    return {
        "analysis_paths": [str(path) for path in analysis_paths],
        "draft_k_histogram": {
            str(key): histogram[key] for key in sorted(histogram)
        },
        "chosen_positive_k_values": sorted(
            key for key, count in histogram.items() if key > 0 and count > 0
        ),
        "lookahead_target_histogram": {
            str(key): target_histogram[key]
            for key in sorted(target_histogram)
        },
        "acceptance": _weighted_metrics(
            acceptance,
            acceptance_fields,
        ),
        "acceptance_online": _weighted_metrics(
            acceptance_online,
            acceptance_fields,
        ),
        "acceptance_logits": _weighted_metrics(
            acceptance_logits,
            acceptance_fields,
        ),
        "acceptance_base": _weighted_metrics(
            acceptance_base,
            acceptance_fields,
        ),
        "acceptance_route": _weighted_metrics(
            acceptance_route,
            acceptance_fields,
        ),
        "acceptance_logits_active_action": acceptance_logits_action_totals,
        "acceptance_route_active_action": acceptance_action_totals,
        "verify_warm": _weighted_metrics(
            verify_warm,
            ("prediction_mean", "outcome_mean", "bias", "mae", "mape", "rmse"),
        ),
        "route_base": base_metrics,
        "route_conditioned": route_metrics,
        "route_active_action": action_totals,
    }


def _dynamic_row(comparison: dict[str, Any]) -> dict[str, Any]:
    rows = [
        row
        for row in comparison.get("rows", [])
        if str(row.get("case", "")).startswith("model_free")
    ]
    if len(rows) != 1:
        raise ValueError("matrix cell requires exactly one model_free row")
    return rows[0]


def _cell_summary(
    *,
    model_family: str,
    workload: str,
    ratio: dict[str, Any],
    output_root: Path,
) -> dict[str, Any]:
    comparison_path = output_root / "comparison.json"
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    row = _dynamic_row(comparison)
    analysis_paths = sorted(
        output_root.glob(
            "repeat_*/model_free*/model_free_analysis.json"
        )
    )
    if not analysis_paths:
        analysis_paths = sorted(
            output_root.glob("model_free*/model_free_analysis.json")
        )
    return {
        "model_family": model_family,
        "workload": workload,
        **ratio,
        "output_root": str(output_root),
        "comparison_path": str(comparison_path),
        "fixed_k_candidates": _fixed_cases(model_family),
        "fixed_oracle_case": row.get("fixed_oracle_case"),
        "fixed_oracle_cases_by_repeat": row.get(
            "fixed_oracle_cases_by_repeat", []
        ),
        "fixed_oracle_tpot_ms": row.get("fixed_oracle_tpot_ms"),
        "dynamic_tpot_ms": row.get("tpot_ms_mean"),
        "paired_delta_vs_fixed_oracle_pct_geomean": row.get(
            "paired_delta_vs_fixed_oracle_pct_geomean",
            row.get("delta_vs_fixed_oracle_pct"),
        ),
        "paired_delta_vs_fixed_oracle_pct_values": row.get(
            "paired_delta_vs_fixed_oracle_pct_values",
            [row.get("delta_vs_fixed_oracle_pct")],
        ),
        "paired_delta_vs_fixed_oracle_pct_worst": row.get(
            "paired_delta_vs_fixed_oracle_pct_worst",
            row.get("delta_vs_fixed_oracle_pct"),
        ),
        "paired_fixed_oracle_pass_count": row.get(
            "paired_fixed_oracle_pass_count",
            int(row.get("passes_fixed_oracle_5pct") is True),
        ),
        "passes_fixed_oracle_5pct": row.get(
            "passes_fixed_oracle_5pct"
        ) is True,
        "component_accuracy": _aggregate_component_accuracy(analysis_paths),
    }


def _run_streaming(command: list[str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO,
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


def _matrix_manifest(args: argparse.Namespace) -> dict[str, Any]:
    revision, revision_error = _command_output(["git", "rev-parse", "HEAD"])
    status, status_error = _command_output(
        ["git", "status", "--porcelain", "--untracked-files=no"]
    )
    return {
        "created_at": _utc_now(),
        "repository": {
            "revision": revision or None,
            "revision_error": revision_error,
            "tracked_worktree_dirty": bool(status),
            "status_error": status_error,
        },
        "algorithm_case": str(args.dynamic_case),
        "model_families": args.model_families,
        "workloads": {
            model_family: _workload(args, model_family)
            for model_family in args.model_families
        },
        "cache_ratios": args.cache_ratios,
        "cache_ratios_by_model": args.cache_ratios_by_model,
        "includes_model_default_max_ratio": bool(
            args.include_model_default_max_ratio
        ),
        "paired_repeats": args.paired_repeats,
        "performance_fallback_pct": PERFORMANCE_FALLBACK_PCT,
        "warmup_verify_buckets": args.warmup_verify_buckets,
        "workload_output_tokens": {
            "qwen": args.qwen_output_tokens or 128,
            "deepseek": args.deepseek_output_tokens or 64,
        },
        "fixed_oracle_search": "complete_continuous_integer_space",
        "controller_calibration_root": (
            str(Path(args.controller_calibration_root).expanduser().resolve())
            if args.controller_calibration_root
            else None
        ),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--model-families", default="qwen,deepseek")
    parser.add_argument("--cache-ratios", default="0.10,0.20,0.30")
    parser.add_argument(
        "--include-model-default-max-ratio",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Append each model's production default/maximum cache ratio "
            "(Qwen 0.3125, DeepSeek 0.65625) to its matrix."
        ),
    )
    parser.add_argument(
        "--dynamic-case",
        choices=("model_free", "model_free_joint"),
        default="model_free_joint",
    )
    parser.add_argument(
        "--controller-calibration-root",
        default="",
        help=(
            "Optional output root from calibrate_model_free_dynamic_k_matrix.py; "
            "each model/rounded-capacity artifact is identity-validated and "
            "applied only to the dynamic case."
        ),
    )
    parser.add_argument(
        "--paired-repeats",
        type=int,
        default=1,
        help=(
            "Number of complete case sweeps per cell. The default runs only "
            "the forward order; values above one retain alternating order for "
            "explicit variance audits."
        ),
    )
    parser.add_argument("--qwen-dataset-samples", type=int, default=8)
    parser.add_argument("--qwen-dataset-offset", type=int, default=0)
    parser.add_argument("--qwen-output-tokens", type=int, default=0)
    parser.add_argument("--deepseek-dataset-samples", type=int, default=16)
    parser.add_argument("--deepseek-dataset-offset", type=int, default=0)
    parser.add_argument("--deepseek-output-tokens", type=int, default=0)
    parser.add_argument(
        "--deepseek-workload",
        choices=("mmlu_pro", "per_layer_slots"),
        default="mmlu_pro",
        help=(
            "DeepSeek workload evaluated at every requested cache ratio. "
            "per_layer_slots reproduces the historical one-request/64-token "
            "approximately 20 ms contract."
        ),
    )
    parser.add_argument("--python", default=str(DEFAULT_PYTHON))
    parser.add_argument("--mmlu-pro-path", default=str(DEFAULT_MMLU_PRO))
    parser.add_argument("--qwen-model-path", default="")
    parser.add_argument("--deepseek-model-path", default="")
    parser.add_argument("--qwen-gpu", default="")
    parser.add_argument("--deepseek-gpu", default="")
    parser.add_argument("--qwen-cpus", default="")
    parser.add_argument("--deepseek-cpus", default="")
    parser.add_argument("--seed", type=int, default=20260719)
    parser.add_argument("--dist-port-base", type=int, default=44000)
    parser.add_argument(
        "--warmup-verify-buckets",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--skip-resource-guard", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.model_families = _csv(args.model_families)
    args.cache_ratios = _ratio_csv(args.cache_ratios)
    unknown = sorted(set(args.model_families) - set(MODEL_SPECS))
    if unknown or not args.model_families:
        raise ValueError(
            f"invalid --model-families: {args.model_families}; "
            f"choices={sorted(MODEL_SPECS)}"
        )
    if len(args.model_families) != len(set(args.model_families)):
        raise ValueError("--model-families must not contain duplicates")
    if args.paired_repeats <= 0:
        raise ValueError("--paired-repeats must be positive")
    if args.qwen_dataset_samples <= 0 or args.deepseek_dataset_samples <= 0:
        raise ValueError("dataset sample counts must be positive")
    if args.qwen_dataset_offset < 0 or args.deepseek_dataset_offset < 0:
        raise ValueError("dataset offsets must be non-negative")
    if args.qwen_output_tokens < 0 or args.deepseek_output_tokens < 0:
        raise ValueError("output token overrides must be non-negative")
    args.cache_ratios_by_model = {}
    for model_family in args.model_families:
        values = list(args.cache_ratios)
        default_ratio = float(MODEL_SPECS[model_family]["gate_cache_ratio"])
        if args.include_model_default_max_ratio and default_ratio not in values:
            values.append(default_ratio)
        args.cache_ratios_by_model[model_family] = values
    _validate_unique_capacities(
        args.model_families, args.cache_ratios_by_model
    )
    _validate_dist_port_range(
        base=args.dist_port_base,
        model_families=args.model_families,
        ratios=args.cache_ratios_by_model,
        paired_repeats=args.paired_repeats,
    )

    required = [Path(args.python)]
    if "qwen" in args.model_families or (
        "deepseek" in args.model_families
        and args.deepseek_workload == "mmlu_pro"
    ):
        required.append(Path(args.mmlu_pro_path))
    for model_family in args.model_families:
        required.append(Path(_model_value(args, model_family, "model_path")))
        if args.controller_calibration_root:
            for ratio in args.cache_ratios_by_model[model_family]:
                identity = _ratio_identity(model_family, ratio)
                required.append(
                    Path(args.controller_calibration_root).expanduser()
                    / model_family
                    / str(identity["label"])
                    / "controller_calibration.json"
                )
    missing = [str(path) for path in required if not path.exists()]
    if missing:
        raise FileNotFoundError("missing matrix inputs: " + ", ".join(missing))

    root = Path(args.output_root).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = _matrix_manifest(args)
    _atomic_json(root / "environment.json", manifest)
    commands: dict[str, list[str]] = {}
    cells: list[tuple[str, dict[str, Any], Path, list[str]]] = []
    cell_index = 0
    for model_family in args.model_families:
        for requested_ratio in args.cache_ratios_by_model[model_family]:
            ratio = _ratio_identity(model_family, requested_ratio)
            cell_root = root / model_family / str(ratio["label"])
            command = _cell_command(
                args,
                model_family=model_family,
                cache_ratio=requested_ratio,
                output_root=cell_root,
                cell_index=cell_index,
            )
            cell_key = f"{model_family}/{ratio['label']}"
            commands[cell_key] = command
            cells.append((model_family, ratio, cell_root, command))
            cell_index += 1
    _atomic_json(root / "commands.json", commands)
    _atomic_json(
        root / "runner.status.json",
        {
            "state": "dry_run_complete" if args.dry_run else "running",
            "cell_count": len(cells),
            "updated_at": _utc_now(),
        },
    )
    if args.dry_run:
        for key, command in commands.items():
            print(f"[{key}] {shlex.join(command)}")
        return 0

    summaries: list[dict[str, Any]] = []
    for index, (model_family, ratio, cell_root, command) in enumerate(cells):
        _atomic_json(
            root / "runner.status.json",
            {
                "state": "running",
                "cell_index": index,
                "cell_count": len(cells),
                "model_family": model_family,
                "workload": _workload(args, model_family),
                "ratio": ratio,
                "updated_at": _utc_now(),
            },
        )
        returncode = _run_streaming(command, cell_root / "matrix_runner.log")
        if returncode != 0:
            _atomic_json(
                root / "runner.status.json",
                {
                    "state": "failed",
                    "cell_index": index,
                    "model_family": model_family,
                    "workload": _workload(args, model_family),
                    "ratio": ratio,
                    "returncode": returncode,
                    "updated_at": _utc_now(),
                },
            )
            return returncode
        summaries.append(
            _cell_summary(
                model_family=model_family,
                workload=_workload(args, model_family),
                ratio=ratio,
                output_root=cell_root,
            )
        )
        _atomic_json(
            root / "matrix_summary.partial.json",
            {**manifest, "cells": summaries},
        )

    failing_cells = [
        f"{cell['model_family']}/{cell['label']}"
        for cell in summaries
        if not cell["passes_fixed_oracle_5pct"]
    ]
    result = {
        **manifest,
        "completed_at": _utc_now(),
        "cells": summaries,
        "all_cells_pass_fixed_oracle_5pct": not failing_cells,
        "failing_cells": failing_cells,
    }
    _atomic_json(root / "matrix_summary.json", result)
    _atomic_json(
        root / "runner.status.json",
        {
            "state": "complete" if not failing_cells else "gate_failed",
            "summary": str(root / "matrix_summary.json"),
            "updated_at": _utc_now(),
        },
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0 if not failing_cells else 2


if __name__ == "__main__":
    raise SystemExit(main())
