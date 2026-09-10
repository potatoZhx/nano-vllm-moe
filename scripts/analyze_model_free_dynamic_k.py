#!/usr/bin/env python3
"""Aggregate model-free dynamic-K decisions and calibration from profile JSON."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
from typing import Any, Iterable


def _mean(values: list[float]) -> float | None:
    return float(statistics.mean(values)) if values else None


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right):
        raise ValueError("correlation inputs must have equal length")
    if len(left) < 2:
        return None
    left_mean = statistics.fmean(left)
    right_mean = statistics.fmean(right)
    left_ss = sum((value - left_mean) ** 2 for value in left)
    right_ss = sum((value - right_mean) ** 2 for value in right)
    if left_ss <= 0.0 or right_ss <= 0.0:
        return None
    covariance = sum(
        (left_value - left_mean) * (right_value - right_mean)
        for left_value, right_value in zip(left, right, strict=True)
    )
    return float(covariance / math.sqrt(left_ss * right_ss))


def _center_by_group(
    values: list[float], groups: list[int]
) -> list[float]:
    if len(values) != len(groups):
        raise ValueError("group-centering inputs must have equal length")
    grouped: dict[int, list[float]] = {}
    for value, group in zip(values, groups, strict=True):
        grouped.setdefault(int(group), []).append(float(value))
    means = {
        group: statistics.fmean(rows) for group, rows in grouped.items()
    }
    return [
        float(value) - means[int(group)]
        for value, group in zip(values, groups, strict=True)
    ]


def _prediction_metrics(
    predictions: list[float], outcomes: list[float]
) -> dict[str, float | int | None]:
    pairs = list(zip(predictions, outcomes, strict=True))
    errors = [prediction - outcome for prediction, outcome in pairs]
    absolute = [abs(error) for error in errors]
    squared = [error * error for error in errors]
    relative = [
        abs(error) / abs(outcome)
        for error, outcome in zip(errors, outcomes, strict=True)
        if abs(outcome) > 1e-8
    ]
    return {
        "count": len(pairs),
        "prediction_mean": _mean(predictions),
        "outcome_mean": _mean(outcomes),
        "bias": _mean(errors),
        "mae": _mean(absolute),
        "rmse": (
            statistics.fmean(squared) ** 0.5 if squared else None
        ),
        "mape": _mean(relative),
    }


def _acceptance_calibration(
    predictions: list[float], outcomes: list[float], bins: int = 10
) -> dict[str, Any]:
    metrics = _prediction_metrics(predictions, outcomes)
    calibration_bins: list[dict[str, float | int]] = []
    weighted_gap = 0.0
    for bin_index in range(bins):
        lower = bin_index / float(bins)
        upper = (bin_index + 1) / float(bins)
        selected = [
            (prediction, outcome)
            for prediction, outcome in zip(
                predictions, outcomes, strict=True
            )
            if lower <= prediction < upper
            or (bin_index == bins - 1 and prediction == upper)
        ]
        if not selected:
            continue
        predicted_mean = statistics.fmean(row[0] for row in selected)
        outcome_mean = statistics.fmean(row[1] for row in selected)
        gap = predicted_mean - outcome_mean
        weighted_gap += len(selected) * abs(gap)
        calibration_bins.append(
            {
                "lower": lower,
                "upper": upper,
                "count": len(selected),
                "prediction_mean": predicted_mean,
                "outcome_mean": outcome_mean,
                "bias": gap,
            }
        )
    metrics["brier_score"] = metrics.pop("rmse", None)
    if metrics["brier_score"] is not None:
        metrics["brier_score"] = float(metrics["brier_score"]) ** 2
    metrics.pop("mape", None)
    metrics["expected_calibration_error"] = (
        weighted_gap / len(predictions) if predictions else None
    )
    metrics["bins"] = calibration_bins
    return metrics


def _route_proxy_accuracy(
    predictions: list[float],
    outcomes: list[float],
    verify_cost_ms: list[float],
    verify_tokens: list[int],
) -> dict[str, Any]:
    centered_predictions = _center_by_group(predictions, verify_tokens)
    centered_outcomes = _center_by_group(outcomes, verify_tokens)
    centered_cost = _center_by_group(verify_cost_ms, verify_tokens)
    return {
        "cpu_route_ratio": _prediction_metrics(predictions, outcomes),
        "predicted_vs_actual_pearson": _pearson(predictions, outcomes),
        "predicted_vs_verify_cost_pearson": _pearson(
            predictions, verify_cost_ms
        ),
        "actual_cpu_ratio_vs_verify_cost_pearson": _pearson(
            outcomes, verify_cost_ms
        ),
        "bucket_centered_predicted_vs_actual_pearson": _pearson(
            centered_predictions, centered_outcomes
        ),
        "bucket_centered_predicted_vs_verify_cost_pearson": _pearson(
            centered_predictions, centered_cost
        ),
        "bucket_centered_actual_cpu_ratio_vs_verify_cost_pearson": _pearson(
            centered_outcomes, centered_cost
        ),
    }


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
    observed_depths: list[int] = []
    observed_acceptance_online_predictions: list[float] = []
    observed_acceptance_logits_predictions: list[float] = []
    observed_acceptance_logits_outcomes: list[float] = []
    observed_acceptance_base_predictions: list[float] = []
    observed_acceptance_route_predictions: list[float] = []
    observed_acceptance_expert_outcomes: list[float] = []
    acceptance_route_signal_count = 0
    acceptance_route_gate_pass_count = 0
    acceptance_logits_signal_count = 0
    acceptance_logits_gate_pass_count = 0
    draft_cost_predictions: list[float] = []
    draft_cost_outcomes: list[float] = []
    warm_draft_cost_predictions: list[float] = []
    warm_draft_cost_outcomes: list[float] = []
    verify_cost_predictions: list[float] = []
    verify_cost_outcomes: list[float] = []
    warm_verify_cost_predictions: list[float] = []
    warm_verify_cost_outcomes: list[float] = []
    route_cost_base_predictions: list[float] = []
    route_cost_shadow_predictions: list[float] = []
    route_cost_shadow_outcomes: list[float] = []
    route_cost_shadow_corrections: list[float] = []
    route_cost_features: list[float] = []
    route_cost_feature_modes: Counter[str] = Counter()
    route_cost_slopes: list[float] = []
    route_cost_snapshot_values: dict[str, list[float]] = {
        "cpu_ratio": [],
        "weighted_cpu_ratio": [],
        "unique_miss_ratio": [],
        "reroute_overlap": [],
        "signal_age": [],
        "reroute_age": [],
    }
    route_cost_ensemble_predictions: dict[str, list[float]] = {}
    route_cost_ensemble_weights: dict[str, list[float]] = {}
    route_cost_shadow_gate_before_count = 0
    route_cost_shadow_gate_after_count = 0
    route_cost_action_decisions = 0
    route_cost_action_signals = 0
    route_cost_action_gate_passes = 0
    route_cost_active_corrections: list[float] = []
    route_cost_active_lookahead_corrections: list[float] = []
    verify_cost_by_tokens: dict[int, tuple[list[float], list[float]]] = {}
    observed_verify_cost_buckets: Counter[int] = Counter()
    global_alpha: list[float] = []
    global_observations: list[float] = []
    draft_cost_error: list[float] = []
    verify_cost_error: list[float] = []
    draft_cost_prediction_bias: list[float] = []
    verify_cost_prediction_bias: list[float] = []
    draft_cost_underprediction_error: list[float] = []
    verify_cost_underprediction_error: list[float] = []
    cpu_route_ratio: list[float] = []
    cpu_weight_mass_ratio: list[float] = []
    realized_cpu_experts: list[float] = []
    pre_transfer_cache_miss: list[float] = []
    prefetch_completion_ratio: list[float] = []
    prefetch_late_ratio: list[float] = []
    prefetch_consumed_per_submit: list[float] = []
    route_cpu_ratio_predictions: list[float] = []
    route_cpu_ratio_outcomes: list[float] = []
    route_verify_cost_ms: list[float] = []
    route_verify_tokens: list[int] = []
    aligned_weighted_route_predictions: list[float] = []
    aligned_count_route_predictions: list[float] = []
    aligned_unique_route_predictions: list[float] = []
    aligned_route_outcomes: list[float] = []
    aligned_route_verify_cost_ms: list[float] = []
    aligned_route_verify_tokens: list[int] = []
    aligned_route_signal_ages: list[float] = []
    runtime_route_available_rounds = 0
    runtime_route_aligned_rounds = 0
    decisions: list[dict[str, float]] = []
    for path in files:
        profile = json.loads(path.read_text(encoding="utf-8"))
        verify_records = {
            int(record.get("call_index", index)): record
            for index, record in enumerate(
                profile.get("model_verify_call_records", [])
            )
        }
        latest_predicted_cpu_ratio: float | None = None
        for key, target in (
            ("model_cpu_route_ratio", cpu_route_ratio),
            ("model_cpu_weight_mass_ratio", cpu_weight_mass_ratio),
            ("model_realized_cpu_expert_count", realized_cpu_experts),
            ("model_pre_transfer_cache_miss", pre_transfer_cache_miss),
        ):
            if key in profile:
                target.append(float(profile[key]))
        prefetch_submit_count = float(
            profile.get("model_prefetch_submit_count", 0.0)
        )
        if prefetch_submit_count > 0.0:
            prefetch_completion_ratio.append(
                float(profile.get("model_prefetch_completed_count", 0.0))
                / prefetch_submit_count
            )
            prefetch_late_ratio.append(
                float(profile.get("model_prefetch_late_count", 0.0))
                / prefetch_submit_count
            )
            prefetch_consumed_per_submit.append(
                float(profile.get("model_prefetch_consumed_count", 0.0))
                / prefetch_submit_count
            )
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
        if "spec_draft_tpot_draft_prediction_bias_ema" in profile:
            draft_cost_prediction_bias.append(
                float(profile["spec_draft_tpot_draft_prediction_bias_ema"])
            )
        if "spec_draft_tpot_verify_prediction_bias_ema" in profile:
            verify_cost_prediction_bias.append(
                float(profile["spec_draft_tpot_verify_prediction_bias_ema"])
            )
        if "spec_draft_tpot_draft_underprediction_error_ema" in profile:
            draft_cost_underprediction_error.append(
                float(
                    profile[
                        "spec_draft_tpot_draft_underprediction_error_ema"
                    ]
                )
            )
        if "spec_draft_tpot_verify_underprediction_error_ema" in profile:
            verify_cost_underprediction_error.append(
                float(
                    profile[
                        "spec_draft_tpot_verify_underprediction_error_ema"
                    ]
                )
            )
        for verify_tokens, count in profile.get(
            "spec_draft_tpot_verify_observation_count_by_len", {}
        ).items():
            observed_verify_cost_buckets[int(verify_tokens)] += int(count)
        for trace_index, trace in enumerate(
            profile.get("spec_step_traces", [])
        ):
            draft_k = int(trace.get("draft_steps_actual", 0))
            k_histogram[draft_k] += 1
            trace_route_overlaps: list[float] = []
            trace_runtime_route_samples: dict[
                int, tuple[float, float, float, float, float]
            ] = {}
            trace_runtime_observation_steps: set[int] = set()
            for sequence_index, sequence in enumerate(
                trace.get("sequences", [])
            ):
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
                sequence_overlaps = [
                    float(value)
                    for value in sequence.get("model_free_route_overlap", [])
                ]
                overlap.extend(sequence_overlaps)
                trace_route_overlaps.extend(sequence_overlaps)
                route_factor.extend(
                    float(value)
                    for value in sequence.get("model_free_route_factor", [])
                )
                online_alpha.extend(
                    float(value)
                    for value in sequence.get("model_free_online_alpha", [])
                )
                acceptance_base_predictions = [
                    float(value)
                    for value in sequence.get(
                        "model_free_acceptance_base_alpha", []
                    )
                ]
                acceptance_route_predictions = [
                    float(value)
                    for value in sequence.get(
                        "model_free_acceptance_route_alpha", []
                    )
                ]
                acceptance_route_gates = [
                    bool(value)
                    for value in sequence.get(
                        "model_free_acceptance_route_accuracy_gate", []
                    )
                ]
                acceptance_route_signals = [
                    bool(value)
                    for value in sequence.get(
                        "model_free_acceptance_route_signal", []
                    )
                ]
                acceptance_online_predictions = [
                    float(value)
                    for value in sequence.get(
                        "model_free_acceptance_online_alpha",
                        sequence.get("model_free_online_alpha", []),
                    )
                ]
                acceptance_logits_predictions = [
                    float(value)
                    for value in sequence.get(
                        "model_free_acceptance_logits_alpha",
                        acceptance_base_predictions,
                    )
                ]
                acceptance_logits_gates = [
                    bool(value)
                    for value in sequence.get(
                        "model_free_acceptance_logits_accuracy_gate", []
                    )
                ]
                for signal_index, signal in enumerate(
                    acceptance_route_signals
                ):
                    if not signal:
                        continue
                    acceptance_route_signal_count += 1
                    if (
                        signal_index < len(acceptance_route_gates)
                        and acceptance_route_gates[signal_index]
                    ):
                        acceptance_route_gate_pass_count += 1
                    if (
                        signal_index < len(acceptance_online_predictions)
                        and signal_index < len(acceptance_logits_predictions)
                        and signal_index < len(acceptance_logits_gates)
                    ):
                        acceptance_logits_signal_count += 1
                        if acceptance_logits_gates[signal_index]:
                            acceptance_logits_gate_pass_count += 1
                if sequence_index == 0:
                    weighted_route = [
                        float(value)
                        for value in sequence.get(
                            "model_free_runtime_route_weighted_cpu_ratio", []
                        )
                    ]
                    count_route = [
                        float(value)
                        for value in sequence.get(
                            "model_free_runtime_route_cpu_ratio", []
                        )
                    ]
                    unique_route = [
                        float(value)
                        for value in sequence.get(
                            "model_free_runtime_route_unique_miss_ratio", []
                        )
                    ]
                    unique_count = [
                        float(value)
                        for value in sequence.get(
                            "model_free_runtime_route_unique_miss_count", []
                        )
                    ]
                    signal_steps = [
                        int(value)
                        for value in sequence.get(
                            "model_free_runtime_route_signal_step", []
                        )
                    ]
                    observation_steps = [
                        int(value)
                        for value in sequence.get(
                            "model_free_runtime_route_observation_step", []
                        )
                    ]
                    sample_count = min(
                        len(weighted_route),
                        len(count_route),
                        len(unique_route),
                        len(unique_count),
                        len(signal_steps),
                        len(observation_steps),
                    )
                    trace_runtime_observation_steps.update(
                        step
                        for step in observation_steps[:sample_count]
                        if step >= 0
                    )
                    for sample_index in range(sample_count):
                        signal_step = signal_steps[sample_index]
                        observation_step = observation_steps[sample_index]
                        if signal_step < 0 or observation_step < signal_step:
                            continue
                        trace_runtime_route_samples[signal_step] = (
                            weighted_route[sample_index],
                            count_route[sample_index],
                            unique_route[sample_index],
                            unique_count[sample_index],
                            float(observation_step - signal_step),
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
                    observed_depths.append(step)
                    prediction_index = step - 1
                    if (
                        prediction_index < len(acceptance_online_predictions)
                        and prediction_index
                        < len(acceptance_logits_predictions)
                        and prediction_index < len(acceptance_base_predictions)
                        and prediction_index
                        < len(acceptance_route_predictions)
                        and prediction_index < len(acceptance_route_signals)
                        and acceptance_route_signals[prediction_index]
                    ):
                        observed_acceptance_online_predictions.append(
                            acceptance_online_predictions[prediction_index]
                        )
                        observed_acceptance_logits_predictions.append(
                            acceptance_logits_predictions[prediction_index]
                        )
                        observed_acceptance_logits_outcomes.append(outcome)
                    if (
                        prediction_index < len(acceptance_base_predictions)
                        and prediction_index
                        < len(acceptance_route_predictions)
                        and prediction_index < len(acceptance_route_signals)
                        and acceptance_route_signals[prediction_index]
                    ):
                        observed_acceptance_base_predictions.append(
                            acceptance_base_predictions[prediction_index]
                        )
                        observed_acceptance_route_predictions.append(
                            acceptance_route_predictions[prediction_index]
                        )
                        observed_acceptance_expert_outcomes.append(outcome)
            if trace_route_overlaps:
                latest_predicted_cpu_ratio = min(
                    1.0,
                    max(0.0, 1.0 - statistics.fmean(trace_route_overlaps)),
                )
            if trace_runtime_route_samples:
                runtime_route_available_rounds += 1
                latest_predicted_cpu_ratio = statistics.fmean(
                    sample[0]
                    for sample in trace_runtime_route_samples.values()
                )
            aligned_route_samples = [
                sample
                for signal_step, sample in trace_runtime_route_samples.items()
                if signal_step in trace_runtime_observation_steps
            ]
            if aligned_route_samples:
                runtime_route_aligned_rounds += 1
                aligned_weighted_prediction = statistics.fmean(
                    sample[0] for sample in aligned_route_samples
                )
                aligned_count_prediction = statistics.fmean(
                    sample[1] for sample in aligned_route_samples
                )
                aligned_unique_prediction = statistics.fmean(
                    sample[2] for sample in aligned_route_samples
                )
                aligned_route_signal_ages.extend(
                    sample[4] for sample in aligned_route_samples
                )
            else:
                aligned_weighted_prediction = None
                aligned_count_prediction = None
                aligned_unique_prediction = None
            verify_record = verify_records.get(
                int(trace.get("verify_call_index", trace_index))
            )
            if (
                latest_predicted_cpu_ratio is not None
                and verify_record is not None
            ):
                execution_routes = float(
                    verify_record.get(
                        "metadata_execution_cpu_routes_sum", 0.0
                    )
                    or 0.0
                )
                execution_total = float(
                    verify_record.get(
                        "metadata_execution_active_routes_sum", 0.0
                    )
                    or 0.0
                )
                active_routes = float(
                    verify_record.get(
                        "metadata_pre_transfer_active_count_sum", 0.0
                    )
                    or 0.0
                )
                cpu_routes = float(
                    verify_record.get("metadata_cpu_routes_sum", 0.0)
                    or 0.0
                )
                actual_cpu_ratio = None
                if execution_total > 0.0:
                    actual_cpu_ratio = execution_routes / execution_total
                elif active_routes > 0.0:
                    actual_cpu_ratio = cpu_routes / active_routes
                elif bool(verify_record.get("metadata_available", False)):
                    actual_cpu_ratio = float(
                        verify_record.get(
                            "metadata_cpu_route_miss_ratio", 0.0
                        )
                        or 0.0
                    )
                if actual_cpu_ratio is not None:
                    bounded_actual_cpu_ratio = min(
                        1.0, max(0.0, actual_cpu_ratio)
                    )
                    verify_cost_ms = float(
                        trace.get(
                            "verify_accept_ready_ms",
                            verify_record.get("total_ms", 0.0),
                        )
                    )
                    verify_tokens = int(
                        trace.get(
                            "verify_token_count",
                            verify_record.get("token_count", 0),
                        )
                    )
                    route_cpu_ratio_predictions.append(
                        latest_predicted_cpu_ratio
                    )
                    route_cpu_ratio_outcomes.append(bounded_actual_cpu_ratio)
                    route_verify_cost_ms.append(verify_cost_ms)
                    route_verify_tokens.append(verify_tokens)
                    if aligned_count_prediction is not None:
                        aligned_weighted_route_predictions.append(
                            float(aligned_weighted_prediction)
                        )
                        aligned_count_route_predictions.append(
                            float(aligned_count_prediction)
                        )
                        aligned_unique_route_predictions.append(
                            float(aligned_unique_prediction)
                        )
                        aligned_route_outcomes.append(
                            bounded_actual_cpu_ratio
                        )
                        aligned_route_verify_cost_ms.append(verify_cost_ms)
                        aligned_route_verify_tokens.append(verify_tokens)
            actual_draft_costs = [
                float(value) for value in trace.get("draft_call_ms", [])
            ]
            predicted_draft_costs = [
                float(value)
                for value in trace.get("draft_cost_prediction_ms", [])
            ]
            draft_observation_counts = [
                int(value)
                for value in trace.get(
                    "draft_cost_prediction_observation_count", []
                )
            ]
            for index, (prediction, outcome) in enumerate(
                zip(predicted_draft_costs, actual_draft_costs)
            ):
                draft_cost_predictions.append(prediction)
                draft_cost_outcomes.append(outcome)
                if (
                    index < len(draft_observation_counts)
                    and draft_observation_counts[index] > 0
                ):
                    warm_draft_cost_predictions.append(prediction)
                    warm_draft_cost_outcomes.append(outcome)
            if (
                "verify_history_cost_prediction_ms" in trace
                and "verify_accept_ready_ms" in trace
            ):
                prediction = float(
                    trace["verify_history_cost_prediction_ms"]
                )
                outcome = float(trace["verify_accept_ready_ms"])
                verify_tokens = int(trace.get("verify_token_count", 0))
                verify_cost_predictions.append(prediction)
                verify_cost_outcomes.append(outcome)
                bucket_predictions, bucket_outcomes = verify_cost_by_tokens.setdefault(
                    verify_tokens, ([], [])
                )
                bucket_predictions.append(prediction)
                bucket_outcomes.append(outcome)
                if int(
                    trace.get("verify_history_cost_observation_count", 0)
                ) > 0:
                    warm_verify_cost_predictions.append(prediction)
                    warm_verify_cost_outcomes.append(outcome)
            if (
                "model_free_route_cost_shadow_prediction_ms" in trace
                and "verify_accept_ready_ms" in trace
            ):
                route_cost_base_predictions.append(
                    float(trace["model_free_route_cost_base_prediction_ms"])
                )
                route_cost_shadow_predictions.append(
                    float(trace["model_free_route_cost_shadow_prediction_ms"])
                )
                route_cost_shadow_outcomes.append(
                    float(trace["verify_accept_ready_ms"])
                )
                route_cost_shadow_corrections.append(
                    float(
                        trace[
                            "model_free_route_cost_shadow_correction_ms"
                        ]
                    )
                )
                if "model_free_route_cost_feature" in trace:
                    route_cost_features.append(
                        float(trace["model_free_route_cost_feature"])
                    )
                if "model_free_route_cost_feature_mode" in trace:
                    route_cost_feature_modes[
                        str(trace["model_free_route_cost_feature_mode"])
                    ] += 1
                if "model_free_route_cost_slope_ms_per_feature" in trace:
                    route_cost_slopes.append(
                        float(
                            trace[
                                "model_free_route_cost_slope_ms_per_feature"
                            ]
                        )
                    )
                snapshot = trace.get("model_free_route_cost_snapshot", {})
                if isinstance(snapshot, dict):
                    for name, values in route_cost_snapshot_values.items():
                        if name in snapshot:
                            values.append(float(snapshot[name]))
                expert_predictions = trace.get(
                    "model_free_route_cost_ensemble_predictions_ms", {}
                )
                if isinstance(expert_predictions, dict):
                    for name, value in expert_predictions.items():
                        route_cost_ensemble_predictions.setdefault(
                            str(name), []
                        ).append(float(value))
                expert_weights = trace.get(
                    "model_free_route_cost_ensemble_weights", {}
                )
                if isinstance(expert_weights, dict):
                    for name, value in expert_weights.items():
                        route_cost_ensemble_weights.setdefault(
                            str(name), []
                        ).append(float(value))
                route_cost_shadow_gate_before_count += int(
                    bool(
                        trace.get(
                            "model_free_route_cost_accuracy_gate_before_outcome",
                            False,
                        )
                    )
                )
                route_cost_shadow_gate_after_count += int(
                    bool(
                        trace.get(
                            "model_free_route_cost_accuracy_gate_after_outcome",
                            False,
                        )
                    )
                )
            for cost in trace.get("draft_tpot_costs", []):
                if "lookahead_draft_len" not in cost:
                    continue
                if bool(cost.get("route_cost_action_enabled", 0.0)) or (
                    "route_cost_action_enabled" not in cost
                    and "route_cost_signal_available" in cost
                ):
                    route_cost_action_decisions += 1
                    route_cost_action_signals += int(
                        bool(cost["route_cost_signal_available"])
                    )
                    route_cost_action_gate_passes += int(
                        bool(cost.get("route_cost_accuracy_gate", 0.0))
                    )
                    route_cost_active_corrections.append(
                        float(
                            cost.get(
                                "route_cost_active_correction_ms", 0.0
                            )
                        )
                    )
                    route_cost_active_lookahead_corrections.append(
                        float(
                            cost.get(
                                "route_cost_lookahead_active_correction_ms",
                                cost.get(
                                    "route_cost_active_correction_ms", 0.0
                                ),
                            )
                        )
                    )
                decisions.append(
                    {
                        key: float(cost[key])
                        for key in (
                            "lookahead_draft_len",
                            "lookahead_horizon",
                            "lookahead_global_candidate_count",
                            "lookahead_global_nominal_tpot_ms",
                            "forecast_alpha_mean",
                            "forecast_alpha_lower_mean",
                            "forecast_alpha_action_mean",
                            "forecast_optimism_bias",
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
    acceptance_by_depth = {}
    for depth in sorted(set(observed_depths)):
        depth_pairs = [
            (prediction, outcome)
            for prediction, outcome, row_depth in zip(
                observed_predictions,
                observed_outcomes,
                observed_depths,
                strict=True,
            )
            if row_depth == depth
        ]
        acceptance_by_depth[str(depth)] = _acceptance_calibration(
            [row[0] for row in depth_pairs],
            [row[1] for row in depth_pairs],
        )
    cost_model_accuracy = {
        "draft_all": _prediction_metrics(
            draft_cost_predictions, draft_cost_outcomes
        ),
        "draft_warm": _prediction_metrics(
            warm_draft_cost_predictions, warm_draft_cost_outcomes
        ),
        "verify_all": _prediction_metrics(
            verify_cost_predictions, verify_cost_outcomes
        ),
        "verify_warm": _prediction_metrics(
            warm_verify_cost_predictions, warm_verify_cost_outcomes
        ),
        "route_conditioned_shadow": {
            "feature_mode_counts": {
                key: int(value)
                for key, value in sorted(route_cost_feature_modes.items())
            },
            "feature_mean": _mean(route_cost_features),
            "slope_ms_per_feature_mean": _mean(route_cost_slopes),
            "base": _prediction_metrics(
                route_cost_base_predictions, route_cost_shadow_outcomes
            ),
            "route_conditioned": _prediction_metrics(
                route_cost_shadow_predictions, route_cost_shadow_outcomes
            ),
            "correction_mean_ms": _mean(route_cost_shadow_corrections),
            "correction_abs_mean_ms": _mean(
                [abs(value) for value in route_cost_shadow_corrections]
            ),
            "paired_fallback": {
                "gate_before_count": route_cost_shadow_gate_before_count,
                "gate_after_count": route_cost_shadow_gate_after_count,
                "observation_count": len(route_cost_shadow_outcomes),
                "gate_before_rate": (
                    route_cost_shadow_gate_before_count
                    / len(route_cost_shadow_outcomes)
                    if route_cost_shadow_outcomes
                    else None
                ),
                "gate_after_rate": (
                    route_cost_shadow_gate_after_count
                    / len(route_cost_shadow_outcomes)
                    if route_cost_shadow_outcomes
                    else None
                ),
            },
            "joint_signal_mean": {
                name: _mean(values)
                for name, values in route_cost_snapshot_values.items()
            },
            "ensemble_expert_accuracy": {
                name: {
                    **_prediction_metrics(
                        values[: len(route_cost_shadow_outcomes)],
                        route_cost_shadow_outcomes[: len(values)],
                    ),
                    "weight_mean": _mean(
                        route_cost_ensemble_weights.get(name, [])
                    ),
                }
                for name, values in sorted(
                    route_cost_ensemble_predictions.items()
                )
            },
            "active_action": {
                "decision_count": route_cost_action_decisions,
                "signal_count": route_cost_action_signals,
                "accuracy_gate_pass_count": route_cost_action_gate_passes,
                "applied_correction_mean_ms": _mean(
                    route_cost_active_corrections
                ),
                "applied_correction_abs_mean_ms": _mean(
                    [abs(value) for value in route_cost_active_corrections]
                ),
                "applied_lookahead_correction_mean_ms": _mean(
                    route_cost_active_lookahead_corrections
                ),
                "applied_lookahead_correction_abs_mean_ms": _mean(
                    [
                        abs(value)
                        for value in route_cost_active_lookahead_corrections
                    ]
                ),
            },
        },
        "verify_by_token_count": {
            str(verify_tokens): _prediction_metrics(predictions, outcomes)
            for verify_tokens, (predictions, outcomes) in sorted(
                verify_cost_by_tokens.items()
            )
        },
        "observed_verify_bucket_counts": {
            str(key): int(value)
            for key, value in sorted(observed_verify_cost_buckets.items())
        },
    }
    acceptance_accuracy = _acceptance_calibration(
        observed_predictions, observed_outcomes
    )
    acceptance_accuracy["by_depth"] = acceptance_by_depth
    acceptance_online_accuracy = _acceptance_calibration(
        observed_acceptance_online_predictions,
        observed_acceptance_logits_outcomes,
    )
    acceptance_logits_accuracy = _acceptance_calibration(
        observed_acceptance_logits_predictions,
        observed_acceptance_logits_outcomes,
    )
    acceptance_base_accuracy = _acceptance_calibration(
        observed_acceptance_base_predictions,
        observed_acceptance_expert_outcomes,
    )
    acceptance_route_accuracy = _acceptance_calibration(
        observed_acceptance_route_predictions,
        observed_acceptance_expert_outcomes,
    )
    acceptance_route_action = {
        "signal_count": int(acceptance_route_signal_count),
        "accuracy_gate_pass_count": int(
            acceptance_route_gate_pass_count
        ),
        "gate_pass_rate": (
            acceptance_route_gate_pass_count / acceptance_route_signal_count
            if acceptance_route_signal_count
            else 0.0
        ),
    }
    acceptance_logits_action = {
        "signal_count": int(acceptance_logits_signal_count),
        "accuracy_gate_pass_count": int(
            acceptance_logits_gate_pass_count
        ),
        "gate_pass_rate": (
            acceptance_logits_gate_pass_count / acceptance_logits_signal_count
            if acceptance_logits_signal_count
            else 0.0
        ),
    }
    centered_predicted_cpu_ratio = _center_by_group(
        route_cpu_ratio_predictions, route_verify_tokens
    )
    centered_actual_cpu_ratio = _center_by_group(
        route_cpu_ratio_outcomes, route_verify_tokens
    )
    centered_verify_cost = _center_by_group(
        route_verify_cost_ms, route_verify_tokens
    )
    route_workload_accuracy = {
        "cpu_route_ratio": _prediction_metrics(
            route_cpu_ratio_predictions, route_cpu_ratio_outcomes
        ),
        "gpu_route_ratio": _prediction_metrics(
            [1.0 - value for value in route_cpu_ratio_predictions],
            [1.0 - value for value in route_cpu_ratio_outcomes],
        ),
        "predicted_vs_actual_pearson": _pearson(
            route_cpu_ratio_predictions, route_cpu_ratio_outcomes
        ),
        "predicted_cpu_ratio_vs_verify_cost_pearson": _pearson(
            route_cpu_ratio_predictions, route_verify_cost_ms
        ),
        "actual_cpu_ratio_vs_verify_cost_pearson": _pearson(
            route_cpu_ratio_outcomes, route_verify_cost_ms
        ),
        "bucket_centered_predicted_vs_actual_pearson": _pearson(
            centered_predicted_cpu_ratio, centered_actual_cpu_ratio
        ),
        "bucket_centered_predicted_cpu_ratio_vs_verify_cost_pearson": (
            _pearson(centered_predicted_cpu_ratio, centered_verify_cost)
        ),
        "bucket_centered_actual_cpu_ratio_vs_verify_cost_pearson": (
            _pearson(centered_actual_cpu_ratio, centered_verify_cost)
        ),
        "by_verify_token_count": {
            str(token_count): _prediction_metrics(
                [
                    prediction
                    for prediction, group in zip(
                        route_cpu_ratio_predictions,
                        route_verify_tokens,
                        strict=True,
                    )
                    if group == token_count
                ],
                [
                    outcome
                    for outcome, group in zip(
                        route_cpu_ratio_outcomes,
                        route_verify_tokens,
                        strict=True,
                    )
                    if group == token_count
                ],
            )
            for token_count in sorted(set(route_verify_tokens))
        },
        "runtime_signal_alignment": {
            "available_round_count": int(runtime_route_available_rounds),
            "aligned_round_count": int(runtime_route_aligned_rounds),
            "available_round_ratio": (
                runtime_route_available_rounds / sum(k_histogram.values())
                if k_histogram
                else 0.0
            ),
            "aligned_round_ratio": (
                runtime_route_aligned_rounds / sum(k_histogram.values())
                if k_histogram
                else 0.0
            ),
            "aligned_signal_count": len(aligned_route_signal_ages),
            "signal_age_steps_mean": _mean(aligned_route_signal_ages),
            "signal_age_steps_max": (
                max(aligned_route_signal_ages)
                if aligned_route_signal_ages
                else None
            ),
        },
        "aligned_proxies": {
            "weighted_route_mass": _route_proxy_accuracy(
                aligned_weighted_route_predictions,
                aligned_route_outcomes,
                aligned_route_verify_cost_ms,
                aligned_route_verify_tokens,
            ),
            "activation_route_count": _route_proxy_accuracy(
                aligned_count_route_predictions,
                aligned_route_outcomes,
                aligned_route_verify_cost_ms,
                aligned_route_verify_tokens,
            ),
            "unique_expert_ratio": _route_proxy_accuracy(
                aligned_unique_route_predictions,
                aligned_route_outcomes,
                aligned_route_verify_cost_ms,
                aligned_route_verify_tokens,
            ),
        },
    }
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
        "global_lookahead_decision_count": sum(
            int(row.get("lookahead_global_candidate_count", 1.0) > 1.0)
            for row in decisions
        ),
        "local_hump_crossing_count": sum(
            int(
                row.get("lookahead_horizon", 1.0) > 1.0
                and row.get("stop_decision", 0.0) == 0.0
            )
            for row in decisions
        ),
        "lookahead_target_histogram": {
            str(int(target)): sum(
                int(row.get("lookahead_draft_len") == target)
                for row in decisions
            )
            for target in sorted(
                {
                    row["lookahead_draft_len"]
                    for row in decisions
                    if "lookahead_draft_len" in row
                }
            )
        },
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
        "draft_cost_prediction_bias_ema_mean_ms": _mean(
            draft_cost_prediction_bias
        ),
        "verify_cost_prediction_bias_ema_mean_ms": _mean(
            verify_cost_prediction_bias
        ),
        "draft_cost_underprediction_error_ema_mean_ms": _mean(
            draft_cost_underprediction_error
        ),
        "verify_cost_underprediction_error_ema_mean_ms": _mean(
            verify_cost_underprediction_error
        ),
        "cpu_route_ratio_mean": _mean(cpu_route_ratio),
        "cpu_weight_mass_ratio_mean": _mean(cpu_weight_mass_ratio),
        "realized_cpu_expert_count_mean": _mean(realized_cpu_experts),
        "pre_transfer_cache_miss_mean": _mean(pre_transfer_cache_miss),
        "prefetch_completion_ratio_mean": _mean(prefetch_completion_ratio),
        "prefetch_late_ratio_mean": _mean(prefetch_late_ratio),
        "prefetch_consumed_per_submit_mean": _mean(
            prefetch_consumed_per_submit
        ),
        "forecast_alpha_lower_mean": _mean(
            [
                row["forecast_alpha_lower_mean"]
                for row in decisions
                if "forecast_alpha_lower_mean" in row
            ]
        ),
        "forecast_alpha_action_mean": _mean(
            [
                row["forecast_alpha_action_mean"]
                for row in decisions
                if "forecast_alpha_action_mean" in row
            ]
        ),
        "forecast_optimism_bias_mean": _mean(
            [
                row["forecast_optimism_bias"]
                for row in decisions
                if "forecast_optimism_bias" in row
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
        "acceptance_predictor_accuracy": acceptance_accuracy,
        "acceptance_expert_accuracy": {
            "online": acceptance_online_accuracy,
            "logits": acceptance_logits_accuracy,
            "logits_active_action": acceptance_logits_action,
            "base": acceptance_base_accuracy,
            "route": acceptance_route_accuracy,
            "active_action": acceptance_route_action,
        },
        "cost_model_accuracy": cost_model_accuracy,
        "route_workload_accuracy": route_workload_accuracy,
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
