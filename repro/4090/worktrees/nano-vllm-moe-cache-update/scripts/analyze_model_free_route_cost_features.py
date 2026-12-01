#!/usr/bin/env python3
"""Strictly replay training-free route-cost features from saved profiles.

The replay resets its online state for every request, predicts before observing
that request's next verify outcome, and only consumes the causally aligned
route proxy already emitted by the runtime.  It compares the legacy CPU route
ratio with ``ratio * verify_token_count`` without fitting offline parameters.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
import statistics
from typing import Any, Iterable


@dataclass
class _OnlineRouteCost:
    feature_mode: str
    prior_weight: float = 8.0
    count: int = 0
    feature_mean: float = 0.0
    residual_mean: float = 0.0
    feature_m2: float = 0.0
    residual_m2: float = 0.0
    covariance: float = 0.0
    loss_count: int = 0
    base_abs_error_sum: float = 0.0
    shadow_abs_error_sum: float = 0.0

    def feature(self, proxy: float, verify_tokens: int) -> float:
        proxy = min(1.0, max(0.0, float(proxy)))
        if self.feature_mode == "token_work":
            return proxy * float(max(1, int(verify_tokens)))
        return proxy

    def slope(self) -> float:
        if self.count < 2 or self.feature_m2 <= 1e-12:
            return 0.0
        raw = max(0.0, self.covariance / self.feature_m2)
        return raw * self.count / max(
            1.0, self.count + max(0.0, self.prior_weight)
        )

    def shadow(
        self,
        proxy: float,
        base_prediction_ms: float,
        verify_tokens: int,
    ) -> tuple[float, float]:
        feature = self.feature(proxy, verify_tokens)
        route_correction = self.slope() * (
            feature - self.feature_mean
        )
        intercept = self.residual_mean * self.count / max(
            1.0, self.count + max(0.0, self.prior_weight)
        )
        correction = intercept + route_correction
        if self.count >= 2:
            residual_std = (
                max(0.0, self.residual_m2) / float(self.count - 1)
            ) ** 0.5
            correction = min(
                residual_std, max(-residual_std, correction)
            )
        prediction = max(0.0, float(base_prediction_ms) + correction)
        return prediction, correction

    def gate(self) -> bool:
        return bool(
            self.loss_count > 0
            and self.shadow_abs_error_sum <= self.base_abs_error_sum
        )

    def observe(
        self,
        proxy: float,
        base_prediction_ms: float,
        outcome_ms: float,
        verify_tokens: int,
    ) -> dict[str, float | bool]:
        shadow_prediction, correction = self.shadow(
            proxy, base_prediction_ms, verify_tokens
        )
        gate = self.gate()
        active_prediction = (
            shadow_prediction if gate else float(base_prediction_ms)
        )
        self.loss_count += 1
        self.base_abs_error_sum += abs(
            float(base_prediction_ms) - float(outcome_ms)
        )
        self.shadow_abs_error_sum += abs(
            shadow_prediction - float(outcome_ms)
        )

        feature = self.feature(proxy, verify_tokens)
        residual = float(outcome_ms) - float(base_prediction_ms)
        new_count = self.count + 1
        feature_delta = feature - self.feature_mean
        residual_delta = residual - self.residual_mean
        self.feature_mean += feature_delta / new_count
        self.residual_mean += residual_delta / new_count
        self.feature_m2 += feature_delta * (feature - self.feature_mean)
        self.residual_m2 += residual_delta * (
            residual - self.residual_mean
        )
        self.covariance += feature_delta * (
            residual - self.residual_mean
        )
        self.count = new_count
        return {
            "shadow_prediction_ms": shadow_prediction,
            "active_prediction_ms": active_prediction,
            "correction_ms": correction,
            "gate": gate,
        }


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _prediction_metrics(
    predictions: list[float], outcomes: list[float]
) -> dict[str, float | int | None]:
    errors = [
        prediction - outcome
        for prediction, outcome in zip(predictions, outcomes, strict=True)
    ]
    return {
        "count": len(errors),
        "bias_ms": _mean(errors),
        "mae_ms": _mean([abs(value) for value in errors]),
    }


def _improvement_pct(
    baseline: float | None, candidate: float | None
) -> float | None:
    if baseline is None or candidate is None or baseline <= 0.0:
        return None
    return 100.0 * (baseline - candidate) / baseline


def discover_profile_files(paths: Iterable[Path]) -> list[Path]:
    files: set[Path] = set()
    for raw_path in paths:
        path = Path(raw_path)
        if path.is_file():
            files.add(path)
            continue
        if not path.is_dir():
            raise FileNotFoundError(path)
        files.update(path.rglob("sample*.json"))
    return sorted(files)


def _replay_decisions(
    trace: dict[str, Any],
    models: dict[str, _OnlineRouteCost],
    counters: dict[str, dict[str, int]],
) -> None:
    costs = trace.get("draft_tpot_costs", [])
    tpot_series = trace.get("draft_tpot", [])
    actual_draft_len = int(trace.get("draft_steps_actual", 0))
    actual_verify_tokens = int(trace.get("verify_token_count", 0))
    batch_size = max(
        1,
        actual_verify_tokens // max(1, actual_draft_len + 1),
    )
    for index, cost in enumerate(costs):
        if index >= len(tpot_series):
            break
        if not bool(cost.get("route_cost_signal_available", 0.0)):
            continue
        proxy = float(cost.get("route_cost_proxy", 0.0))
        current_base = float(cost["verify_base_ms"])
        lookahead_base = float(cost["lookahead_verify_base_ms"])
        draft_ms = float(cost["draft_ms"])
        old_current_verify = float(cost["verify_ms"])
        old_current_tpot = float(tpot_series[index])
        old_lookahead_verify = float(cost["lookahead_verify_ms"])
        old_lookahead_tpot = float(cost["lookahead_tpot_ms"])
        candidate_len = index + 1
        lookahead_len = int(cost["lookahead_draft_len"])
        horizon = int(cost["lookahead_horizon"])
        if old_current_tpot <= 0.0 or old_lookahead_tpot <= 0.0:
            continue
        current_expected = (
            draft_ms + old_current_verify
        ) / old_current_tpot
        per_step_draft_ms = draft_ms / max(1, candidate_len)
        old_lookahead_numerator = (
            draft_ms
            + horizon
            * (
                per_step_draft_ms
                + float(cost.get("draft_cost_uncertainty_ms", 0.0))
            )
            + old_lookahead_verify
            + float(cost.get("lookahead_verify_uncertainty_ms", 0.0))
        )
        lookahead_expected = (
            old_lookahead_numerator / old_lookahead_tpot
        )
        if current_expected <= 0.0 or lookahead_expected <= 0.0:
            continue
        old_stop = bool(cost.get("stop_signal", 0.0))
        for mode, model in models.items():
            current_correction = 0.0
            lookahead_correction = 0.0
            if model.gate():
                _, current_correction = model.shadow(
                    proxy,
                    current_base,
                    (candidate_len + 1) * batch_size,
                )
                _, lookahead_correction = model.shadow(
                    proxy,
                    lookahead_base,
                    (lookahead_len + 1) * batch_size,
                )
            new_current_tpot = (
                draft_ms + current_base + current_correction
            ) / current_expected
            new_lookahead_numerator = (
                draft_ms
                + horizon
                * (
                    per_step_draft_ms
                    + float(
                        cost.get("draft_cost_uncertainty_ms", 0.0)
                    )
                )
                + lookahead_base
                + lookahead_correction
                + float(
                    cost.get("lookahead_verify_uncertainty_ms", 0.0)
                )
            )
            new_lookahead_tpot = (
                new_lookahead_numerator / lookahead_expected
            )
            new_stop = bool(
                bool(cost.get("cost_cold_start", 0.0))
                or new_lookahead_tpot
                + float(cost.get("continue_min_improve_ms", 0.0))
                > new_current_tpot
            )
            row = counters[mode]
            row["evaluated"] += 1
            row["stop"] += int(new_stop)
            row["flip_vs_logged"] += int(new_stop != old_stop)
            row["earlier_stop_vs_logged"] += int(new_stop and not old_stop)
            row["later_stop_vs_logged"] += int(old_stop and not new_stop)


def analyze_profile_files(
    paths: Iterable[Path], *, prior_weight: float = 8.0
) -> dict[str, Any]:
    files = discover_profile_files(paths)
    predictions: dict[str, dict[str, list[float]]] = {
        mode: {
            "base": [],
            "shadow": [],
            "active": [],
            "outcome": [],
            "correction": [],
            "gate": [],
        }
        for mode in ("ratio", "token_work")
    }
    decision_counts = {
        mode: {
            "evaluated": 0,
            "stop": 0,
            "flip_vs_logged": 0,
            "earlier_stop_vs_logged": 0,
            "later_stop_vs_logged": 0,
        }
        for mode in ("ratio", "token_work")
    }
    trace_count = 0
    for path in files:
        profile = json.loads(path.read_text())
        models = {
            mode: _OnlineRouteCost(mode, prior_weight=prior_weight)
            for mode in ("ratio", "token_work")
        }
        for trace in profile.get("spec_step_traces", []):
            trace_count += 1
            _replay_decisions(trace, models, decision_counts)
            required = (
                "model_free_route_cost_proxy",
                "model_free_route_cost_base_prediction_ms",
                "verify_accept_ready_ms",
                "verify_token_count",
            )
            if any(key not in trace for key in required):
                continue
            proxy = float(trace["model_free_route_cost_proxy"])
            base = float(
                trace["model_free_route_cost_base_prediction_ms"]
            )
            outcome = float(trace["verify_accept_ready_ms"])
            verify_tokens = int(trace["verify_token_count"])
            for mode, model in models.items():
                observed = model.observe(
                    proxy, base, outcome, verify_tokens
                )
                rows = predictions[mode]
                rows["base"].append(base)
                rows["shadow"].append(
                    float(observed["shadow_prediction_ms"])
                )
                rows["active"].append(
                    float(observed["active_prediction_ms"])
                )
                rows["outcome"].append(outcome)
                rows["correction"].append(
                    float(observed["correction_ms"])
                )
                rows["gate"].append(float(bool(observed["gate"])))

    features: dict[str, Any] = {}
    for mode, rows in predictions.items():
        base_metrics = _prediction_metrics(rows["base"], rows["outcome"])
        shadow_metrics = _prediction_metrics(
            rows["shadow"], rows["outcome"]
        )
        active_metrics = _prediction_metrics(
            rows["active"], rows["outcome"]
        )
        features[mode] = {
            "base": base_metrics,
            "shadow": shadow_metrics,
            "active": active_metrics,
            "shadow_mae_improvement_pct": _improvement_pct(
                base_metrics["mae_ms"], shadow_metrics["mae_ms"]
            ),
            "active_mae_improvement_pct": _improvement_pct(
                base_metrics["mae_ms"], active_metrics["mae_ms"]
            ),
            "correction_mean_ms": _mean(rows["correction"]),
            "active_gate_pass_count": int(sum(rows["gate"])),
            "active_gate_pass_rate": _mean(rows["gate"]),
            "logged_target_decision_replay": decision_counts[mode],
        }
    ratio_active = features["ratio"]["active"]["mae_ms"]
    work_active = features["token_work"]["active"]["mae_ms"]
    return {
        "method": "strict_request_local_prequential_replay",
        "decision_replay_scope": (
            "approximate: re-scores only each logged lookahead target"
        ),
        "prior_weight": float(prior_weight),
        "profile_file_count": len(files),
        "trace_count": trace_count,
        "aligned_event_count": len(predictions["ratio"]["outcome"]),
        "features": features,
        "token_work_active_mae_delta_vs_ratio_pct": (
            None
            if ratio_active is None or ratio_active <= 0.0
            else 100.0 * (work_active - ratio_active) / ratio_active
        ),
    }


def _parse_group(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("group must be LABEL=PATH")
    label, raw_path = value.split("=", 1)
    if not label or not raw_path:
        raise argparse.ArgumentTypeError("group must be LABEL=PATH")
    return label, Path(raw_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--group",
        action="append",
        type=_parse_group,
        required=True,
        metavar="LABEL=PATH",
        help="Repeat a label to aggregate multiple result roots.",
    )
    parser.add_argument("--prior-weight", type=float, default=8.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    grouped: dict[str, list[Path]] = {}
    for label, path in args.group:
        grouped.setdefault(label, []).append(path)
    result = {
        "groups": {
            label: analyze_profile_files(
                paths, prior_weight=args.prior_weight
            )
            for label, paths in grouped.items()
        }
    }
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered)
    print(rendered, end="")


if __name__ == "__main__":
    main()
