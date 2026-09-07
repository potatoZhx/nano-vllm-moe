#!/usr/bin/env python3
"""Aggregate model-free dynamic-K decisions and calibration from profile JSON."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics
from typing import Any, Iterable


def _mean(values: list[float]) -> float | None:
    return float(statistics.mean(values)) if values else None


def analyze_profile_files(paths: Iterable[Path]) -> dict[str, Any]:
    files = sorted(Path(path) for path in paths)
    k_histogram: Counter[int] = Counter()
    predicted: list[float] = []
    entropy: list[float] = []
    entropy_factor: list[float] = []
    overlap: list[float] = []
    route_factor: list[float] = []
    online_alpha: list[float] = []
    observed_predictions: list[float] = []
    observed_outcomes: list[float] = []
    global_alpha: list[float] = []
    global_observations: list[float] = []
    draft_cost_error: list[float] = []
    verify_cost_error: list[float] = []
    decisions: list[dict[str, float]] = []
    for path in files:
        profile = json.loads(path.read_text(encoding="utf-8"))
        if "spec_model_free_global_alpha" in profile:
            global_alpha.append(float(profile["spec_model_free_global_alpha"]))
        if "spec_model_free_global_observation_count" in profile:
            global_observations.append(
                float(profile["spec_model_free_global_observation_count"])
            )
        if "spec_draft_tpot_draft_error_ema" in profile:
            draft_cost_error.append(
                float(profile["spec_draft_tpot_draft_error_ema"])
            )
        if "spec_draft_tpot_verify_error_ema" in profile:
            verify_cost_error.append(
                float(profile["spec_draft_tpot_verify_error_ema"])
            )
        for trace in profile.get("spec_step_traces", []):
            draft_k = int(trace.get("draft_steps_actual", 0))
            k_histogram[draft_k] += 1
            for sequence in trace.get("sequences", []):
                step_predictions = [
                    float(value)
                    for value in sequence.get("predicted_alpha", [])
                ]
                predicted.extend(step_predictions)
                prediction_steps = [
                    int(value)
                    for value in sequence.get("predicted_alpha_steps", [])
                ]
                if len(prediction_steps) != len(step_predictions):
                    prediction_steps = list(
                        range(1, len(step_predictions) + 1)
                    )
                entropy.extend(
                    float(value)
                    for value in sequence.get(
                        "model_free_entropy_lower_bound", []
                    )
                )
                entropy_factor.extend(
                    float(value)
                    for value in sequence.get("model_free_entropy_factor", [])
                )
                overlap.extend(
                    float(value)
                    for value in sequence.get("model_free_route_overlap", [])
                )
                route_factor.extend(
                    float(value)
                    for value in sequence.get("model_free_route_factor", [])
                )
                online_alpha.extend(
                    float(value)
                    for value in sequence.get("model_free_online_alpha", [])
                )
                accepted = int(sequence.get("accepted_draft_tokens", 0))
                for prediction, step in zip(
                    step_predictions, prediction_steps, strict=True
                ):
                    if step <= accepted:
                        outcome = 1.0
                    elif step == accepted + 1 and accepted < draft_k:
                        outcome = 0.0
                    else:
                        continue
                    observed_predictions.append(prediction)
                    observed_outcomes.append(outcome)
            for cost in trace.get("draft_tpot_costs", []):
                if "lookahead_draft_len" not in cost:
                    continue
                decisions.append(
                    {
                        key: float(cost[key])
                        for key in (
                            "lookahead_draft_len",
                            "lookahead_horizon",
                            "forecast_alpha_mean",
                            "forecast_alpha_lower_mean",
                            "lookahead_tpot_ms",
                            "lookahead_tpot_nominal_ms",
                            "draft_cost_uncertainty_ms",
                            "lookahead_verify_uncertainty_ms",
                            "cost_cold_start",
                            "stop_decision",
                        )
                        if key in cost
                    }
                )

    observed_mean = _mean(observed_outcomes)
    observed_prediction_mean = _mean(observed_predictions)
    return {
        "profile_file_count": len(files),
        "profile_files": [str(path) for path in files],
        "round_count": int(sum(k_histogram.values())),
        "draft_k_histogram": {
            str(key): int(value) for key, value in sorted(k_histogram.items())
        },
        "boundary_decision_count": len(decisions),
        "boundary_continue_count": sum(
            int(row.get("stop_decision", 0.0) == 0.0) for row in decisions
        ),
        "boundary_stop_count": sum(
            int(row.get("stop_decision", 0.0) == 1.0) for row in decisions
        ),
        "predicted_alpha_mean": _mean(predicted),
        "entropy_lower_bound_mean": _mean(entropy),
        "entropy_factor_mean": _mean(entropy_factor),
        "route_overlap_mean": _mean(overlap),
        "route_factor_mean": _mean(route_factor),
        "online_alpha_mean": _mean(online_alpha),
        "global_alpha_mean": _mean(global_alpha),
        "global_observation_count_mean": _mean(global_observations),
        "draft_cost_error_ema_mean_ms": _mean(draft_cost_error),
        "verify_cost_error_ema_mean_ms": _mean(verify_cost_error),
        "forecast_alpha_lower_mean": _mean(
            [
                row["forecast_alpha_lower_mean"]
                for row in decisions
                if "forecast_alpha_lower_mean" in row
            ]
        ),
        "lookahead_risk_penalty_mean_ms": _mean(
            [
                row["lookahead_tpot_ms"]
                - row["lookahead_tpot_nominal_ms"]
                for row in decisions
                if "lookahead_tpot_ms" in row
                and "lookahead_tpot_nominal_ms" in row
            ]
        ),
        "cost_cold_start_decision_count": sum(
            int(row.get("cost_cold_start", 0.0) == 1.0)
            for row in decisions
        ),
        "observed_acceptance_trial_count": len(observed_outcomes),
        "observed_acceptance_mean": observed_mean,
        "observed_prediction_mean": observed_prediction_mean,
        "observed_prediction_minus_outcome": (
            observed_prediction_mean - observed_mean
            if observed_prediction_mean is not None and observed_mean is not None
            else None
        ),
        "decisions": decisions,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile_dir")
    parser.add_argument("--output", default="")
    args = parser.parse_args(argv)
    root = Path(args.profile_dir).expanduser().resolve()
    paths = sorted(root.glob("*_profiles/*.json"))
    if not paths:
        paths = sorted(root.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"no profile JSON found under {root}")
    payload = analyze_profile_files(paths)
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
        print(output)
    else:
        print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
