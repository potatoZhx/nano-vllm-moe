#!/usr/bin/env python3
"""Calibrate model-free dynamic-K priors from short benchmark profiles.

This is empirical-Bayes calibration, not predictor training: it consumes only
the observable accepted prefix from completed verify calls, fits no model
weights, and emits two scalar request-local prior parameters.  Cost and
acceptance route experts remain online learners at runtime.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
from typing import Iterable


MODEL_TYPES = {
    "qwen": "qwen3_moe",
    "deepseek": "deepseek_v2",
}


def _profile_paths(inputs: Iterable[Path]) -> list[Path]:
    paths: set[Path] = set()
    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            paths.add(path.resolve())
        elif path.is_dir():
            paths.update(item.resolve() for item in path.rglob("sample*.json"))
        else:
            raise ValueError(f"profile input does not exist: {path}")
    if not paths:
        raise ValueError("no sample profile JSON files found")
    return sorted(paths)


def _rounds(profile: dict) -> list[tuple[int, int]]:
    rows: list[tuple[int, int]] = []
    for trace in profile.get("spec_step_traces", []):
        drafted = max(0, int(trace.get("draft_steps_actual", 0)))
        if drafted <= 0:
            continue
        for sequence in trace.get("sequences", []):
            accepted = min(
                drafted,
                max(0, int(sequence.get("accepted_draft_tokens", 0))),
            )
            rows.append((drafted, accepted))
    return rows


def _counts(rounds: Iterable[tuple[int, int]]) -> tuple[int, int]:
    successes = 0
    trials = 0
    for drafted, accepted in rounds:
        successes += accepted
        trials += accepted + int(accepted < drafted)
    return successes, trials


def _prequential_brier(
    rounds: Iterable[tuple[int, int]],
    *,
    max_depth: int,
    prior_alpha: float,
    prior_weight: float,
) -> tuple[float, int]:
    size = max(1, int(max_depth)) + 1
    prior_alpha = min(1.0, max(0.0, float(prior_alpha)))
    prior_weight = max(0.0, float(prior_weight))
    prior_success = prior_alpha * prior_weight
    success = [prior_success] * size
    trials = [prior_weight] * size
    global_success = prior_success
    global_trials = prior_weight
    squared_error = 0.0
    count = 0

    def prediction(depth: int) -> float:
        index = min(max(1, int(depth)), size - 1)
        local_observations = max(0.0, trials[index] - prior_weight)
        if global_trials <= 0.0:
            return prior_alpha
        global_alpha = global_success / global_trials
        if local_observations <= 0.0:
            return min(1.0, max(0.0, global_alpha))
        local_success = max(0.0, success[index] - prior_success)
        return min(
            1.0,
            max(
                0.0,
                (prior_weight * global_alpha + local_success)
                / max(1e-8, prior_weight + local_observations),
            ),
        )

    for drafted, accepted in rounds:
        last_observed = min(
            max_depth,
            accepted + int(accepted < drafted),
        )
        for depth in range(1, last_observed + 1):
            outcome = float(depth <= accepted)
            squared_error += (prediction(depth) - outcome) ** 2
            count += 1
        for depth in range(1, accepted + 1):
            success[depth] += 1.0
            trials[depth] += 1.0
            global_success += 1.0
            global_trials += 1.0
        if accepted < drafted and accepted + 1 < size:
            trials[accepted + 1] += 1.0
            global_trials += 1.0
    return squared_error, count


def calibrate(
    paths: Iterable[Path],
    *,
    model_family: str,
    prior_weight_candidates: Iterable[float],
) -> dict:
    files = _profile_paths(paths)
    if len(files) < 2:
        raise ValueError(
            "request-leave-one-out calibration requires at least two "
            "request profiles"
        )
    profiles = [json.loads(path.read_text(encoding="utf-8")) for path in files]
    request_rounds = [_rounds(profile) for profile in profiles]
    if any(not rows for rows in request_rounds):
        empty = [str(path) for path, rows in zip(files, request_rounds) if not rows]
        raise ValueError(f"profiles contain no observable draft rounds: {empty}")

    protocols = [
        profile.get("verify_cost_measurement", {}).get("protocol", {})
        for profile in profiles
    ]
    cache_ratios = {
        round(float(protocol["cache_ratio"]), 8)
        for protocol in protocols
        if "cache_ratio" in protocol
    }
    if len(cache_ratios) != 1:
        raise ValueError(
            "calibration inputs must use exactly one cache ratio; "
            f"found {sorted(cache_ratios)}"
        )
    max_depths = {
        int(protocol["max_draft_tokens"])
        for protocol in protocols
        if "max_draft_tokens" in protocol
    }
    if len(max_depths) != 1:
        raise ValueError(
            "calibration inputs must use exactly one max_draft_tokens; "
            f"found {sorted(max_depths)}"
        )
    max_depth = next(iter(max_depths))

    pooled_success, pooled_trials = _counts(
        row for rows in request_rounds for row in rows
    )
    if pooled_trials <= 0:
        raise ValueError("calibration inputs contain no observable acceptance trials")
    # Jeffreys shrinkage avoids exact zero/one priors on tiny pilot sets.
    final_alpha = (pooled_success + 0.5) / (pooled_trials + 1.0)
    candidates = sorted(
        {max(0.0, float(value)) for value in prior_weight_candidates}
    )
    if not candidates:
        raise ValueError("prior_weight_candidates must not be empty")

    scores: dict[str, dict[str, float | int]] = {}
    for weight in candidates:
        total_loss = 0.0
        total_count = 0
        for held_out, rows in enumerate(request_rounds):
            train_rounds = [
                row
                for index, other in enumerate(request_rounds)
                if index != held_out
                for row in other
            ]
            train_success, train_trials = _counts(train_rounds)
            alpha = (
                (train_success + 0.5) / (train_trials + 1.0)
                if train_trials > 0
                else final_alpha
            )
            loss, count = _prequential_brier(
                rows,
                max_depth=max_depth,
                prior_alpha=alpha,
                prior_weight=weight,
            )
            total_loss += loss
            total_count += count
        scores[f"{weight:g}"] = {
            "brier_score": total_loss / max(1, total_count),
            "observable_trial_count": total_count,
        }
    selected_weight = min(
        candidates,
        key=lambda value: (
            float(scores[f"{value:g}"]["brier_score"]),
            value,
        ),
    )
    positive_draft_lengths = [
        drafted for rows in request_rounds for drafted, _ in rows if drafted > 0
    ]
    signal_interval = max(1, int(math.ceil(math.sqrt(max_depth))))
    return {
        "schema_version": 1,
        "method": "request_leave_one_out_empirical_bayes",
        "training_free": True,
        "model_family": model_family,
        "model_type": MODEL_TYPES[model_family],
        "cache_ratio": next(iter(cache_ratios)),
        "max_draft_tokens": max_depth,
        "request_count": len(files),
        "round_count": sum(len(rows) for rows in request_rounds),
        "observable_success_count": pooled_success,
        "observable_trial_count": pooled_trials,
        "median_realized_draft_length": statistics.median(
            positive_draft_lengths
        ),
        "candidate_scores": scores,
        "recommended": {
            "acceptance_model_free_online_prior_alpha": final_alpha,
            "acceptance_model_free_online_prior_weight": selected_weight,
            "acceptance_model_free_signal_interval": signal_interval,
            "acceptance_model_free_expert_policy": "depth_safe_hedge",
            "draft_tpot_model_free_route_cost_mode": "active",
            "draft_tpot_model_free_route_cost_feature": "joint_work",
        },
        "profile_paths": [str(path) for path in files],
    }


def _toml(report: dict, name: str) -> str:
    values = report["recommended"]
    lines = [
        "[profile]",
        f'name = "{name}"',
        'kind = "experiment"',
        'base = "auto"',
        f'model_types = ["{report["model_type"]}"]',
        "",
        "# Generated by calibrate_model_free_dynamic_k.py from observable",
        "# accepted prefixes only; no predictor checkpoint is trained or loaded.",
        "[values]",
    ]
    for key, value in values.items():
        if isinstance(value, str):
            encoded = json.dumps(value)
        elif isinstance(value, bool):
            encoded = str(value).lower()
        else:
            encoded = f"{value:.12g}" if isinstance(value, float) else str(value)
        lines.append(f"{key} = {encoded}")
    return "\n".join(lines) + "\n"


def _parse_candidates(value: str) -> list[float]:
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--model-family", required=True, choices=sorted(MODEL_TYPES))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--output-toml", type=Path)
    parser.add_argument("--profile-name", default="model_free_dynamic_k_calibrated")
    parser.add_argument(
        "--prior-weight-candidates",
        default="1,2,4,8,16,32",
        help="comma-separated empirical-Bayes prior weights",
    )
    args = parser.parse_args()
    report = calibrate(
        args.profiles,
        model_family=args.model_family,
        prior_weight_candidates=_parse_candidates(args.prior_weight_candidates),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if args.output_toml is not None:
        args.output_toml.parent.mkdir(parents=True, exist_ok=True)
        args.output_toml.write_text(
            _toml(report, args.profile_name), encoding="utf-8"
        )
    print(args.output)


if __name__ == "__main__":
    main()
