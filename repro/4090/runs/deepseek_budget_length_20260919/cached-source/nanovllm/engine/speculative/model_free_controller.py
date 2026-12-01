"""Small training-free online learners used by dynamic speculative decoding.

The learners in this module deliberately keep only request-local sufficient
statistics.  They never load a checkpoint and they update strictly after a
verify outcome is known, so every prediction reported by the controller is
prequential (made before observing its target).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping


_ACCEPTANCE_EXPERTS = ("online", "logits", "route")
_COST_EXPERTS = (
    "base",
    "cpu_route_work",
    "weighted_cpu_work",
    "unique_miss_work",
    "reroute_gap_work",
)


@dataclass
class _PairedLossMoments:
    """Online moments of candidate loss minus fallback loss."""

    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def observe(self, value: float) -> None:
        value = float(value)
        self.count += 1
        delta = value - self.mean
        self.mean += delta / float(self.count)
        self.m2 += delta * (value - self.mean)

    def standard_error(self) -> float:
        if self.count < 2:
            return math.inf
        variance = max(0.0, self.m2 / float(self.count - 1))
        return math.sqrt(variance / float(self.count))

    def safe(self) -> bool:
        """Use the candidate only when one-SE paired regret is non-positive."""

        return bool(
            self.count >= 2
            and self.mean + self.standard_error() <= 0.0
        )


def _softmax_losses(
    losses: Mapping[str, float],
    *,
    evidence: float,
) -> dict[str, float]:
    """Parameter-free Hedge weights from bounded average losses.

    The horizon-dependent learning rate is the standard Hoeffding choice for
    bounded losses.  Subtracting the best score keeps the exponentials stable.
    """

    if not losses:
        return {}
    if len(losses) == 1:
        return {next(iter(losses)): 1.0}
    evidence = max(1.0, float(evidence))
    eta = math.sqrt(8.0 * math.log(float(len(losses))) / evidence)
    scaled = {
        name: -eta * evidence * max(0.0, float(loss))
        for name, loss in losses.items()
    }
    anchor = max(scaled.values())
    raw = {name: math.exp(value - anchor) for name, value in scaled.items()}
    total = sum(raw.values())
    if total <= 0.0:
        equal = 1.0 / float(len(raw))
        return {name: equal for name in raw}
    return {name: value / total for name, value in raw.items()}


class DepthAcceptanceMixer:
    """Per-depth sleeping-expert mixture scored with prequential Brier loss.

    In safe-fallback mode, logits and route are paired against the online
    acceptance estimate.  They sleep until their already-observed Brier loss
    is no worse under a one-standard-error rule.  This gives short requests a
    hardware-independent cold-start path without discarding either signal.
    """

    def __init__(
        self,
        max_depth: int,
        *,
        hierarchy_weight: float,
        safe_fallback: bool = False,
    ) -> None:
        self.max_depth = max(1, int(max_depth))
        self.hierarchy_weight = max(0.0, float(hierarchy_weight))
        self.safe_fallback = bool(safe_fallback)
        self.reset()

    def reset(self) -> None:
        size = self.max_depth + 1
        self._loss = {
            name: [0.0] * size for name in _ACCEPTANCE_EXPERTS
        }
        self._count = {
            name: [0] * size for name in _ACCEPTANCE_EXPERTS
        }
        self._global_loss = {name: 0.0 for name in _ACCEPTANCE_EXPERTS}
        self._global_count = {name: 0 for name in _ACCEPTANCE_EXPERTS}
        self._paired = {
            name: [_PairedLossMoments() for _ in range(size)]
            for name in _ACCEPTANCE_EXPERTS
            if name != "online"
        }
        self._global_paired = {
            name: _PairedLossMoments()
            for name in _ACCEPTANCE_EXPERTS
            if name != "online"
        }
        self._last_weights = {
            depth: {name: 0.0 for name in _ACCEPTANCE_EXPERTS}
            for depth in range(1, size)
        }

    def _index(self, depth: int) -> int:
        return min(self.max_depth, max(1, int(depth)))

    def observe(
        self,
        depth: int,
        outcome: float,
        predictions: Mapping[str, float],
    ) -> None:
        index = self._index(depth)
        target = min(1.0, max(0.0, float(outcome)))
        losses: dict[str, float] = {}
        for name, raw_prediction in predictions.items():
            if name not in self._loss:
                continue
            prediction = min(1.0, max(0.0, float(raw_prediction)))
            loss = (prediction - target) ** 2
            losses[name] = loss
            self._loss[name][index] += loss
            self._count[name][index] += 1
            self._global_loss[name] += loss
            self._global_count[name] += 1
        if "online" in losses:
            fallback_loss = losses["online"]
            for name in _ACCEPTANCE_EXPERTS:
                if name == "online" or name not in losses:
                    continue
                regret = losses[name] - fallback_loss
                self._paired[name][index].observe(regret)
                self._global_paired[name].observe(regret)

    def _expert_is_safe(self, name: str, index: int) -> bool:
        if name == "online" or not self.safe_fallback:
            return True
        local = self._paired[name][index]
        if local.count >= 2:
            return local.safe()
        return self._global_paired[name].safe()

    def weights(
        self,
        depth: int,
        available: tuple[str, ...] | list[str],
    ) -> dict[str, float]:
        index = self._index(depth)
        names = tuple(
            name
            for name in available
            if name in self._loss and self._expert_is_safe(name, index)
        )
        if not names and "online" in available:
            names = ("online",)
        if not names:
            return {}
        means: dict[str, float] = {}
        evidences = []
        for name in names:
            local_count = int(self._count[name][index])
            global_count = int(self._global_count[name])
            global_mean = (
                self._global_loss[name] / global_count
                if global_count > 0
                else 0.25
            )
            shrink = min(self.hierarchy_weight, float(global_count))
            denominator = float(local_count) + shrink
            means[name] = (
                (self._loss[name][index] + shrink * global_mean) / denominator
                if denominator > 0.0
                else 0.25
            )
            evidences.append(denominator)
        weights = _softmax_losses(
            means,
            evidence=max(1.0, max(evidences, default=0.0)),
        )
        self._last_weights[index] = {
            name: float(weights.get(name, 0.0))
            for name in _ACCEPTANCE_EXPERTS
        }
        return weights

    def predict(
        self,
        depth: int,
        predictions: Mapping[str, float],
    ) -> tuple[float, dict[str, float]]:
        available = [
            name for name in _ACCEPTANCE_EXPERTS if name in predictions
        ]
        weights = self.weights(depth, available)
        if not weights:
            return 0.0, {}
        prediction = sum(
            weights[name]
            * min(1.0, max(0.0, float(predictions[name])))
            for name in weights
        )
        return min(1.0, max(0.0, prediction)), weights

    def profile(self) -> dict[str, object]:
        brier_by_depth = {}
        count_by_depth = {}
        for depth in range(1, self.max_depth + 1):
            brier_by_depth[str(depth)] = {
                name: (
                    self._loss[name][depth] / self._count[name][depth]
                    if self._count[name][depth] > 0
                    else 0.0
                )
                for name in _ACCEPTANCE_EXPERTS
            }
            count_by_depth[str(depth)] = {
                name: int(self._count[name][depth])
                for name in _ACCEPTANCE_EXPERTS
            }
        return {
            "policy": (
                "depth_safe_hedge" if self.safe_fallback else "depth_hedge"
            ),
            "brier_by_depth": brier_by_depth,
            "count_by_depth": count_by_depth,
            "last_weights_by_depth": {
                str(depth): dict(weights)
                for depth, weights in self._last_weights.items()
            },
            "global_brier": {
                name: (
                    self._global_loss[name] / self._global_count[name]
                    if self._global_count[name] > 0
                    else 0.0
                )
                for name in _ACCEPTANCE_EXPERTS
            },
            "global_count": dict(self._global_count),
            "paired_fallback": {
                "global": {
                    name: {
                        "count": int(stats.count),
                        "mean_regret": float(stats.mean),
                        "standard_error": (
                            float(stats.standard_error())
                            if stats.count >= 2
                            else None
                        ),
                        "safe": bool(stats.safe()),
                    }
                    for name, stats in self._global_paired.items()
                },
                "by_depth": {
                    str(depth): {
                        name: {
                            "count": int(self._paired[name][depth].count),
                            "mean_regret": float(
                                self._paired[name][depth].mean
                            ),
                            "standard_error": (
                                float(self._paired[name][depth].standard_error())
                                if self._paired[name][depth].count >= 2
                                else None
                            ),
                            "safe": bool(
                                self._paired[name][depth].safe()
                            ),
                        }
                        for name in self._paired
                    }
                    for depth in range(1, self.max_depth + 1)
                },
            },
        }


@dataclass
class _LinearMoments:
    count: int = 0
    mean_x: float = 0.0
    mean_y: float = 0.0
    m2_x: float = 0.0
    m2_y: float = 0.0
    covariance: float = 0.0

    def observe(self, x: float, y: float) -> None:
        x = float(x)
        y = float(y)
        old_count = self.count
        self.count += 1
        dx = x - self.mean_x
        dy = y - self.mean_y
        self.mean_x += dx / self.count
        self.mean_y += dy / self.count
        self.m2_x += dx * (x - self.mean_x)
        self.m2_y += dy * (y - self.mean_y)
        self.covariance += dx * (y - self.mean_y)
        assert self.count == old_count + 1

    def slope(self) -> float:
        if self.count < 2 or self.m2_x <= 1e-12:
            return 0.0
        # More predicted CPU/miss/reroute work must not make verify cheaper.
        return max(0.0, self.covariance / self.m2_x)

    def residual_std(self) -> float:
        if self.count < 2:
            return 0.0
        return math.sqrt(max(0.0, self.m2_y / float(self.count - 1)))


@dataclass
class _CostLosses:
    absolute_ms: dict[str, float] = field(
        default_factory=lambda: {name: 0.0 for name in _COST_EXPERTS}
    )
    relative: dict[str, float] = field(
        default_factory=lambda: {name: 0.0 for name in _COST_EXPERTS}
    )
    count: dict[str, int] = field(
        default_factory=lambda: {name: 0 for name in _COST_EXPERTS}
    )

    def observe(self, predictions: Mapping[str, float], outcome: float) -> None:
        scale = max(
            1e-6,
            abs(float(outcome)),
            max((abs(float(value)) for value in predictions.values()), default=0.0),
        )
        for name, prediction in predictions.items():
            if name not in self.relative:
                continue
            error_ms = abs(float(prediction) - float(outcome))
            self.absolute_ms[name] += error_ms
            # Hedge assumes a bounded loss.  A relative, clipped absolute
            # error makes its weights portable across GPUs whose verify
            # latency can differ by an order of magnitude.
            self.relative[name] += min(1.0, error_ms / scale)
            self.count[name] += 1


class BucketRouteCostEnsemble:
    """Per-verify-bucket route/reroute cost ensemble with global shrinkage."""

    feature_names = _COST_EXPERTS[1:]

    def __init__(self, *, hierarchy_weight: float) -> None:
        self.hierarchy_weight = max(0.0, float(hierarchy_weight))
        self.reset()

    def reset(self) -> None:
        self._global = {name: _LinearMoments() for name in self.feature_names}
        self._by_bucket: dict[int, dict[str, _LinearMoments]] = {}
        self._global_losses = _CostLosses()
        self._losses_by_bucket: dict[int, _CostLosses] = {}
        self._last_weights: dict[int, dict[str, float]] = {}
        self._paired = _PairedLossMoments()
        self._paired_by_bucket: dict[int, _PairedLossMoments] = {}

    @property
    def observation_count(self) -> int:
        return int(self._global_losses.count["base"])

    def _bucket_moments(self, bucket: int) -> dict[str, _LinearMoments]:
        bucket = max(1, int(bucket))
        return self._by_bucket.setdefault(
            bucket,
            {name: _LinearMoments() for name in self.feature_names},
        )

    def _feature_values(
        self,
        snapshot: Mapping[str, float],
        verify_tokens: int,
    ) -> dict[str, float]:
        tokens = float(max(1, int(verify_tokens)))
        age = max(0.0, float(snapshot.get("signal_age", 0.0)))
        reroute_freshness = 1.0 / math.sqrt(1.0 + age)
        return {
            "cpu_route_work": min(
                1.0, max(0.0, float(snapshot.get("cpu_ratio", 0.0)))
            )
            * tokens,
            "weighted_cpu_work": min(
                1.0,
                max(0.0, float(snapshot.get("weighted_cpu_ratio", 0.0))),
            )
            * tokens,
            "unique_miss_work": min(
                1.0,
                max(0.0, float(snapshot.get("unique_miss_ratio", 0.0))),
            )
            * tokens,
            "reroute_gap_work": min(
                1.0,
                max(0.0, 1.0 - float(snapshot.get("reroute_overlap", 1.0))),
            )
            * tokens
            * reroute_freshness,
        }

    def _correction(
        self,
        name: str,
        x: float,
        bucket: int,
    ) -> tuple[float, int]:
        global_stats = self._global[name]
        local_stats = self._by_bucket.get(int(bucket), {}).get(name)
        if global_stats.count <= 0:
            return 0.0, 0
        global_value = global_stats.mean_y + global_stats.slope() * (
            float(x) - global_stats.mean_x
        )
        value = global_value
        count = global_stats.count
        if local_stats is not None and local_stats.count > 0:
            local_value = local_stats.mean_y + local_stats.slope() * (
                float(x) - local_stats.mean_x
            )
            local_weight = local_stats.count / max(
                1.0, local_stats.count + self.hierarchy_weight
            )
            value = (
                (1.0 - local_weight) * global_value
                + local_weight * local_value
            )
            count = local_stats.count
        limit = max(global_stats.residual_std(), abs(global_stats.mean_y))
        if limit > 0.0:
            value = min(limit, max(-limit, value))
        return float(value), int(count)

    def predictions(
        self,
        *,
        base_ms: float,
        verify_tokens: int,
        snapshot: Mapping[str, float],
    ) -> tuple[dict[str, float], dict[str, float]]:
        bucket = max(1, int(verify_tokens))
        base_ms = max(0.0, float(base_ms))
        features = self._feature_values(snapshot, bucket)
        predictions = {"base": base_ms}
        for name, value in features.items():
            correction, _ = self._correction(name, value, bucket)
            predictions[name] = max(0.0, base_ms + correction)
        return predictions, features

    def _weights(
        self,
        bucket: int,
        predictions: Mapping[str, float],
    ) -> dict[str, float]:
        local = self._losses_by_bucket.get(int(bucket))
        means = {}
        evidence = 0.0
        for name in predictions:
            global_count = self._global_losses.count[name]
            global_mean = (
                self._global_losses.relative[name] / global_count
                if global_count > 0
                else 0.0
            )
            local_count = local.count[name] if local is not None else 0
            local_sum = local.relative[name] if local is not None else 0.0
            shrink = min(self.hierarchy_weight, float(global_count))
            denominator = local_count + shrink
            means[name] = (
                (local_sum + shrink * global_mean) / denominator
                if denominator > 0.0
                else 0.0
            )
            evidence = max(evidence, denominator)
        weights = _softmax_losses(means, evidence=max(1.0, evidence))
        self._last_weights[int(bucket)] = dict(weights)
        return weights

    def predict(
        self,
        *,
        base_ms: float,
        verify_tokens: int,
        snapshot: Mapping[str, float],
    ) -> dict[str, object]:
        predictions, features = self.predictions(
            base_ms=base_ms,
            verify_tokens=verify_tokens,
            snapshot=snapshot,
        )
        weights = self._weights(verify_tokens, predictions)
        prediction = sum(
            weights[name] * predictions[name] for name in predictions
        )
        return {
            "prediction_ms": max(0.0, float(prediction)),
            "predictions_ms": predictions,
            "features": features,
            "weights": weights,
            "verify_tokens": max(1, int(verify_tokens)),
            "accuracy_gate": self.accuracy_gate(verify_tokens),
        }

    def accuracy_gate(self, verify_tokens: int) -> bool:
        """Scale-free action gate against the unconditioned cost fallback.

        Prefer bucket-local paired evidence once it contains at least two
        prequential outcomes.  Otherwise use request-local global evidence.
        The one-standard-error rule has no latency- or hardware-specific
        threshold and prevents a noisy route model from changing K.
        """

        local = self._paired_by_bucket.get(max(1, int(verify_tokens)))
        if local is not None and local.count >= 2:
            return local.safe()
        return self._paired.safe()

    def observe(
        self,
        *,
        base_ms: float,
        verify_tokens: int,
        snapshot: Mapping[str, float],
        outcome_ms: float,
    ) -> dict[str, object]:
        # Score every expert before updating any sufficient statistic.
        result = self.predict(
            base_ms=base_ms,
            verify_tokens=verify_tokens,
            snapshot=snapshot,
        )
        predictions = result["predictions_ms"]
        assert isinstance(predictions, dict)
        bucket = max(1, int(verify_tokens))
        outcome_ms = max(0.0, float(outcome_ms))
        base_prediction = max(0.0, float(base_ms))
        candidate_prediction = max(
            0.0, float(result["prediction_ms"])
        )
        scale = max(1e-6, outcome_ms, base_prediction, candidate_prediction)
        paired_regret = min(
            1.0, abs(candidate_prediction - outcome_ms) / scale
        ) - min(1.0, abs(base_prediction - outcome_ms) / scale)
        self._paired.observe(paired_regret)
        self._paired_by_bucket.setdefault(
            bucket, _PairedLossMoments()
        ).observe(paired_regret)
        self._global_losses.observe(predictions, outcome_ms)
        self._losses_by_bucket.setdefault(bucket, _CostLosses()).observe(
            predictions, outcome_ms
        )
        residual = outcome_ms - max(0.0, float(base_ms))
        features = result["features"]
        assert isinstance(features, dict)
        local = self._bucket_moments(bucket)
        for name, value in features.items():
            self._global[name].observe(float(value), residual)
            local[name].observe(float(value), residual)
        return result

    def profile(self) -> dict[str, object]:
        return {
            "policy": "bucket_route_ensemble",
            "global_mae_ms": {
                name: (
                    self._global_losses.absolute_ms[name]
                    / self._global_losses.count[name]
                    if self._global_losses.count[name] > 0
                    else 0.0
                )
                for name in _COST_EXPERTS
            },
            "global_relative_mae": {
                name: (
                    self._global_losses.relative[name]
                    / self._global_losses.count[name]
                    if self._global_losses.count[name] > 0
                    else 0.0
                )
                for name in _COST_EXPERTS
            },
            "global_count": dict(self._global_losses.count),
            "last_weights_by_bucket": {
                str(bucket): dict(weights)
                for bucket, weights in self._last_weights.items()
            },
            "observation_count_by_bucket": {
                str(bucket): max(losses.count.values(), default=0)
                for bucket, losses in self._losses_by_bucket.items()
            },
            "paired_fallback": {
                "count": int(self._paired.count),
                "mean_relative_regret": float(self._paired.mean),
                "standard_error": (
                    float(self._paired.standard_error())
                    if self._paired.count >= 2
                    else None
                ),
                "accuracy_gate": bool(self._paired.safe()),
                "by_bucket": {
                    str(bucket): {
                        "count": int(stats.count),
                        "mean_relative_regret": float(stats.mean),
                        "standard_error": (
                            float(stats.standard_error())
                            if stats.count >= 2
                            else None
                        ),
                        "accuracy_gate": bool(stats.safe()),
                    }
                    for bucket, stats in sorted(
                        self._paired_by_bucket.items()
                    )
                },
            },
        }
