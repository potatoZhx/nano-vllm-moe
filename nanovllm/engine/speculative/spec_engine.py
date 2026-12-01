from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import os
from time import perf_counter

import torch

from nanovllm.engine.sequence import SequenceStatus
from nanovllm.engine.speculative.acceptance import create_acceptance_strategy


from nanovllm.engine.speculative.tpot_tracker import (
    TpotTrackerMixin,
    expected_tpot_ms,  # re-exported for backward compatibility
    expected_output_tokens,
)
from nanovllm.engine.speculative.model_free_controller import (
    BucketRouteCostEnsemble,
    DepthAcceptanceMixer,
)


_MODEL_FREE_ONE_SIDED_95_Z = 1.6448536269514722


class SpeculativeEngine(TpotTrackerMixin):
    """Minimal Phase 2 speculative entry point.

    This baseline keeps decode semantics aligned with the existing model runner
    while the full Draft-Verify-Accept loop is integrated in subsequent steps.
    """

    def __init__(self, model_runner, scheduler, config):
        self.model_runner = model_runner
        self.scheduler = scheduler
        self.config = config
        self.max_draft_tokens = getattr(config, "max_draft_tokens", 5)
        strategy_name = getattr(config, "acceptance_strategy", "greedy")
        self.acceptance_strategy_name = str(strategy_name).strip().lower()
        threshold = getattr(config, "acceptance_threshold", 0.7)
        self.acceptance_strategy = create_acceptance_strategy(
            strategy_name, threshold=threshold,
            pinned_readback=getattr(config, "cuda_readback_mode", "pageable") == "pinned",
        )
        self.draft_alpha_stop_threshold = float(getattr(config, "draft_alpha_stop_threshold", -1.0))
        self.draft_stop_policy = str(getattr(config, "draft_stop_policy", "none")).strip().lower()
        self.draft_tpot_td_ms = float(getattr(config, "draft_tpot_td_ms", 19.0))
        self.draft_tpot_tv_ms = float(getattr(config, "draft_tpot_tv_ms", 80.0))
        self.draft_tpot_cost_model = str(getattr(config, "draft_tpot_cost_model", "static")).strip().lower()
        self.draft_tpot_history_alpha = float(getattr(config, "draft_tpot_history_alpha", 0.2))
        self.draft_tpot_model_free_forecast_window = max(
            1,
            int(getattr(config, "draft_tpot_model_free_forecast_window", 3)),
        )
        self.acceptance_model_free_source = str(
            getattr(config, "acceptance_model_free_source", "analytic")
        ).strip().lower()
        self.acceptance_model_free_signal_interval = max(
            1,
            int(
                getattr(config, "acceptance_model_free_signal_interval", 1)
            ),
        )
        self.acceptance_model_free_online_prior_alpha = float(
            getattr(config, "acceptance_model_free_online_prior_alpha", 0.9)
        )
        self.acceptance_model_free_online_prior_weight = float(
            getattr(config, "acceptance_model_free_online_prior_weight", 8.0)
        )
        self.acceptance_model_free_expert_policy = str(
            getattr(
                config,
                "acceptance_model_free_expert_policy",
                "global_gate",
            )
        ).strip().lower()
        self.draft_tpot_min_steps = int(getattr(config, "draft_tpot_min_steps", 0))
        self.draft_tpot_stop_margin = float(getattr(config, "draft_tpot_stop_margin", 0.0))
        self.draft_tpot_continue_min_improve_ms = float(
            getattr(config, "draft_tpot_continue_min_improve_ms", 0.0)
        )
        self.draft_tpot_stop_patience = max(
            1, int(getattr(config, "draft_tpot_stop_patience", 1))
        )
        self.draft_tpot_lookahead_cache_credit_ms_per_step = float(
            getattr(
                config,
                "draft_tpot_lookahead_cache_credit_ms_per_step",
                0.0,
            )
        )
        self.draft_tpot_short_verify_penalty_ms = float(
            getattr(config, "draft_tpot_short_verify_penalty_ms", 0.0)
        )
        self.draft_tpot_verify_cost_floor_ms = float(
            getattr(config, "draft_tpot_verify_cost_floor_ms", 0.0)
        )
        self.draft_tpot_alpha_error_p90 = float(
            getattr(config, "draft_tpot_alpha_error_p90", 0.05)
        )
        self.draft_tpot_draft_error_p90_ms = float(
            getattr(config, "draft_tpot_draft_error_p90_ms", 1.0)
        )
        self.draft_tpot_uncertainty_scale = float(
            getattr(config, "draft_tpot_uncertainty_scale", 1.0)
        )
        self.draft_tpot_stop_rule = str(getattr(config, "draft_tpot_stop_rule", "first_increase")).strip().lower()
        self.draft_tpot_model_free_route_cost_mode = str(
            getattr(
                config,
                "draft_tpot_model_free_route_cost_mode",
                "shadow",
            )
        ).strip().lower()
        self.draft_tpot_model_free_route_cost_feature = str(
            getattr(
                config,
                "draft_tpot_model_free_route_cost_feature",
                "ratio",
            )
        ).strip().lower()
        self.draft_tpot_verify_model_mode = str(
            getattr(config, "draft_tpot_verify_model_mode", "off")
        ).strip().lower()
        self._verify_cost_sampling_validated = bool(
            getattr(
                config,
                "draft_tpot_verify_model_sampling_validated",
                False,
            )
        )
        self._alpha_calibration = None
        alpha_calibration_path = str(
            getattr(config, "draft_tpot_alpha_calibration_path", "") or ""
        )
        if alpha_calibration_path:
            from nanovllm.engine.speculative.acceptance_calibration import (
                AcceptanceAlphaCalibration,
            )

            self._alpha_calibration = AcceptanceAlphaCalibration.load(
                alpha_calibration_path,
                acceptance_predictor_path=str(config.acceptance_predictor_path),
            )
            self._alpha_calibration.validate_acceptance_strategy(
                self.acceptance_strategy_name
            )
        self.profile_enabled = getattr(config, "spec_profile", False)
        self._profile = defaultdict(float)
        self._draft_steps_per_step: list[int] = []
        self._step_traces: list[dict] = []
        self._reset_tpot_cost_history()
        self._reset_tpot_system_cost_history()
        self._model_free_request_ids: tuple[int, ...] | None = None
        self._model_free_request_first_prefetch_step: int | None = None
        self._model_free_latest_reroute_overlap = 1.0
        self._model_free_latest_reroute_step = -1
        self._model_free_acceptance_mixer = DepthAcceptanceMixer(
            self.max_draft_tokens,
            hierarchy_weight=self.acceptance_model_free_online_prior_weight,
            safe_fallback=(
                self.acceptance_model_free_expert_policy
                == "depth_safe_hedge"
            ),
        )
        self._model_free_route_cost_ensemble = BucketRouteCostEnsemble(
            hierarchy_weight=self.acceptance_model_free_online_prior_weight,
        )
        self._reset_model_free_online_history()
        self.perfect_match_trace_enabled = os.getenv(
            "NANOVLLM_DRAFT_PERFECT_MATCH_TRACE", "0"
        ).strip().lower() in {"1", "true", "yes", "y", "on"}

    def _reset_tpot_cost_history(self) -> None:
        self._tpot_draft_ms_ema: float | None = None
        self._tpot_draft_error_ema: float | None = None
        self._tpot_draft_prediction_bias_ema: float | None = None
        self._tpot_draft_underprediction_error_ema: float | None = None
        self._tpot_draft_observation_count = 0
        self._tpot_verify_ms_ema: float | None = None
        self._tpot_verify_error_ema: float | None = None
        self._tpot_verify_prediction_bias_ema: float | None = None
        self._tpot_verify_underprediction_error_ema: float | None = None
        self._tpot_verify_observation_count = 0
        self._tpot_verify_ms_by_len: dict[int, float] = {}
        self._tpot_verify_error_by_len: dict[int, float] = {}
        self._tpot_verify_prediction_bias_by_len: dict[int, float] = {}
        self._tpot_verify_underprediction_error_by_len: dict[int, float] = {}
        self._tpot_verify_observation_count_by_len: dict[int, int] = {}
        self._model_free_route_cost_count = 0
        self._model_free_route_cost_feature_mean = 0.0
        self._model_free_route_cost_proxy_mean = 0.0
        self._model_free_route_cost_verify_tokens_mean = 0.0
        self._model_free_route_cost_residual_mean = 0.0
        self._model_free_route_cost_feature_m2 = 0.0
        self._model_free_route_cost_residual_m2 = 0.0
        self._model_free_route_cost_covariance = 0.0
        self._model_free_route_cost_loss_count = 0
        self._model_free_route_cost_base_abs_error_sum = 0.0
        self._model_free_route_cost_shadow_abs_error_sum = 0.0
        if hasattr(self, "_model_free_route_cost_ensemble"):
            self._model_free_route_cost_ensemble.reset()
        for name, value in getattr(self, "_warmup_route_cost_prior", {}).items():
            setattr(self, name, deepcopy(value))

    def freeze_warmup_cost_prior(self):
        """Keep hardware cost priors across requests, never acceptance outcomes."""
        from statistics import median
        samples = getattr(self, "_tpot_system_draft_samples", [])
        self._tpot_system_draft_ms = (float(median(samples[1:] or samples)) if samples
                                     else float(self._tpot_draft_ms_ema or self.draft_tpot_td_ms))
        self.draft_tpot_td_ms = self._tpot_system_draft_ms
        self.config.draft_tpot_td_ms = self.draft_tpot_td_ms
        if self._tpot_system_verify_ms_by_len:
            self.draft_tpot_tv_ms = self._tpot_system_verify_ms_by_len[max(self._tpot_system_verify_ms_by_len)]
            self.config.draft_tpot_tv_ms = self.draft_tpot_tv_ms
        self._warmup_route_cost_prior = {
            name: deepcopy(value) for name, value in self.__dict__.items()
            if name.startswith("_model_free_route_cost_")}

    def _model_free_route_cost_slope(self) -> float:
        """Return a request-local, prior-shrunk monotone feature-cost slope."""
        count = int(self._model_free_route_cost_count)
        if count < 2 or self._model_free_route_cost_feature_m2 <= 1e-12:
            return 0.0
        raw_slope = max(
            0.0,
            self._model_free_route_cost_covariance
            / self._model_free_route_cost_feature_m2,
        )
        prior_weight = max(
            0.0, float(self.acceptance_model_free_online_prior_weight)
        )
        return raw_slope * count / max(1.0, count + prior_weight)

    def _model_free_route_cost_feature_value(
        self,
        proxy: float,
        verify_tokens: int,
    ) -> float:
        """Map a predicted CPU ratio to the configured verify-work feature."""
        proxy = min(1.0, max(0.0, float(proxy)))
        if self.draft_tpot_model_free_route_cost_feature == "token_work":
            return proxy * float(max(1, int(verify_tokens)))
        return proxy

    def _model_free_route_cost_shadow(
        self,
        proxy: float,
        base_prediction_ms: float,
        verify_tokens: int = 1,
    ) -> dict[str, float | int | str]:
        """Build a prequential route-conditioned cost prediction.

        It is fitted online within the current request and uses the same prior
        weight as acceptance, so there is no model, cache-ratio, or
        server-specific coefficient. Active mode consumes it only while the
        separate prequential accuracy gate prefers it to the base model.
        """
        proxy = min(1.0, max(0.0, float(proxy)))
        feature = self._model_free_route_cost_feature_value(
            proxy,
            verify_tokens,
        )
        slope = self._model_free_route_cost_slope()
        route_correction = slope * (
            feature - self._model_free_route_cost_feature_mean
        )
        count = int(self._model_free_route_cost_count)
        prior_weight = max(
            0.0, float(self.acceptance_model_free_online_prior_weight)
        )
        intercept_correction = (
            self._model_free_route_cost_residual_mean
            * count
            / max(1.0, count + prior_weight)
        )
        correction = intercept_correction + route_correction
        if count >= 2:
            residual_std = (
                max(0.0, self._model_free_route_cost_residual_m2)
                / float(count - 1)
            ) ** 0.5
            correction = min(
                residual_std, max(-residual_std, correction)
            )
        return {
            "proxy": proxy,
            "feature": float(feature),
            "feature_mode": self.draft_tpot_model_free_route_cost_feature,
            "verify_tokens": int(max(1, int(verify_tokens))),
            "base_prediction_ms": float(base_prediction_ms),
            "correction_ms": float(correction),
            "intercept_correction_ms": float(intercept_correction),
            "route_correction_ms": float(route_correction),
            "prediction_ms": max(
                0.0, float(base_prediction_ms) + correction
            ),
            "slope_ms_per_feature": float(slope),
            # Preserve the legacy derivative name, but keep its units honest
            # when the fitted feature is ratio * verify_tokens.
            "slope_ms_per_ratio": float(
                slope * max(1, int(verify_tokens))
                if self.draft_tpot_model_free_route_cost_feature
                == "token_work"
                else slope
            ),
            "observation_count": count,
        }

    def _record_model_free_route_cost(
        self,
        proxy: float,
        residual_ms: float,
        verify_tokens: int = 1,
    ) -> None:
        proxy = min(1.0, max(0.0, float(proxy)))
        verify_tokens = max(1, int(verify_tokens))
        feature = self._model_free_route_cost_feature_value(
            proxy,
            verify_tokens,
        )
        residual_ms = float(residual_ms)
        old_count = int(self._model_free_route_cost_count)
        new_count = old_count + 1
        feature_delta = feature - self._model_free_route_cost_feature_mean
        residual_delta = (
            residual_ms - self._model_free_route_cost_residual_mean
        )
        self._model_free_route_cost_feature_mean += (
            feature_delta / new_count
        )
        self._model_free_route_cost_proxy_mean += (
            proxy - self._model_free_route_cost_proxy_mean
        ) / new_count
        self._model_free_route_cost_verify_tokens_mean += (
            verify_tokens - self._model_free_route_cost_verify_tokens_mean
        ) / new_count
        self._model_free_route_cost_residual_mean += (
            residual_delta / new_count
        )
        self._model_free_route_cost_feature_m2 += feature_delta * (
            feature - self._model_free_route_cost_feature_mean
        )
        self._model_free_route_cost_residual_m2 += residual_delta * (
            residual_ms - self._model_free_route_cost_residual_mean
        )
        self._model_free_route_cost_covariance += feature_delta * (
            residual_ms - self._model_free_route_cost_residual_mean
        )
        self._model_free_route_cost_count = new_count

    def _record_model_free_route_cost_accuracy(
        self,
        *,
        base_prediction_ms: float,
        shadow_prediction_ms: float,
        outcome_ms: float,
    ) -> None:
        """Record strictly pre-update losses for the two online cost experts."""
        outcome_ms = float(outcome_ms)
        self._model_free_route_cost_loss_count += 1
        self._model_free_route_cost_base_abs_error_sum += abs(
            float(base_prediction_ms) - outcome_ms
        )
        self._model_free_route_cost_shadow_abs_error_sum += abs(
            float(shadow_prediction_ms) - outcome_ms
        )

    def _model_free_route_cost_accuracy_gate(self) -> bool:
        """Follow the lower-loss verify-cost expert without a tuned threshold."""
        return bool(
            self._model_free_route_cost_loss_count > 0
            and self._model_free_route_cost_shadow_abs_error_sum
            <= self._model_free_route_cost_base_abs_error_sum
        )

    def _model_free_route_cost_prediction(
        self,
        *,
        snapshot: dict[str, float],
        base_prediction_ms: float,
        verify_tokens: int,
    ) -> dict[str, object]:
        """Predict verify cost from route and effective-reroute signals."""

        if self.draft_tpot_model_free_route_cost_feature != "joint_work":
            result = self._model_free_route_cost_shadow(
                snapshot["cpu_ratio"],
                base_prediction_ms,
                verify_tokens=verify_tokens,
            )
            result["snapshot"] = dict(snapshot)
            return result
        ensemble = self._model_free_route_cost_ensemble.predict(
            base_ms=base_prediction_ms,
            verify_tokens=verify_tokens,
            snapshot=snapshot,
        )
        prediction_ms = float(ensemble["prediction_ms"])
        features = ensemble["features"]
        weights = ensemble["weights"]
        assert isinstance(features, dict)
        assert isinstance(weights, dict)
        return {
            "proxy": float(snapshot["cpu_ratio"]),
            "feature": float(features.get("cpu_route_work", 0.0)),
            "feature_mode": "joint_work",
            "verify_tokens": int(max(1, int(verify_tokens))),
            "base_prediction_ms": float(base_prediction_ms),
            "correction_ms": prediction_ms - float(base_prediction_ms),
            "intercept_correction_ms": 0.0,
            "route_correction_ms": prediction_ms - float(base_prediction_ms),
            "prediction_ms": prediction_ms,
            "slope_ms_per_feature": 0.0,
            "slope_ms_per_ratio": 0.0,
            "observation_count": int(
                self._model_free_route_cost_ensemble.observation_count
            ),
            "snapshot": dict(snapshot),
            "ensemble_features": dict(features),
            "ensemble_weights": dict(weights),
            "ensemble_predictions_ms": dict(ensemble["predictions_ms"]),
            "accuracy_gate": bool(ensemble["accuracy_gate"]),
        }

    def _record_model_free_joint_route_cost(
        self,
        *,
        snapshot: dict[str, float],
        base_prediction_ms: float,
        verify_tokens: int,
        outcome_ms: float,
        preupdate_prediction_ms: float,
    ) -> None:
        self._record_model_free_route_cost_accuracy(
            base_prediction_ms=base_prediction_ms,
            shadow_prediction_ms=preupdate_prediction_ms,
            outcome_ms=outcome_ms,
        )
        self._model_free_route_cost_ensemble.observe(
            base_ms=base_prediction_ms,
            verify_tokens=verify_tokens,
            snapshot=snapshot,
            outcome_ms=outcome_ms,
        )

    @staticmethod
    def _model_free_aligned_route_cost_proxy(
        seqs,
        cpu_ratio_map,
        signal_step_map,
        observation_step_map,
    ) -> float | None:
        """Return only route observations whose producer step is complete.

        Runtime-cache route metadata is delivered asynchronously.  Matching
        its signal step to an observed prefetch step prevents a stale or
        future route from affecting the current receding-horizon decision.
        """
        aligned_by_step: dict[tuple[int, int], float] = {}
        for seq in seqs:
            seq_id = seq.seq_id
            observation_steps = set(observation_step_map.get(seq_id, []))
            aligned_by_step.update(
                {
                    (int(seq_id), int(signal_step)): float(proxy)
                    for proxy, signal_step in zip(
                        cpu_ratio_map.get(seq_id, []),
                        signal_step_map.get(seq_id, []),
                        strict=True,
                    )
                    if int(signal_step) >= 0
                    and int(signal_step) in observation_steps
                }
            )
        if not aligned_by_step:
            return None
        return sum(aligned_by_step.values()) / len(aligned_by_step)

    def _model_free_note_prefetch_step(self, observation_step: int | None) -> None:
        if observation_step is None or int(observation_step) < 0:
            return
        value = int(observation_step)
        if self._model_free_request_first_prefetch_step is None:
            self._model_free_request_first_prefetch_step = value

    def _model_free_route_signal_is_causal(
        self,
        signal_step: int | None,
        observation_step: int | None,
    ) -> bool:
        """Accept completed route metadata produced by this request.

        Runtime metadata normally arrives one or more speculative rounds after
        its producer.  Exact same-round alignment discarded most valid signals.
        The monotonically increasing prefetch id plus the request's first id is
        enough to reject previous-request state while retaining causal reuse.
        """

        if signal_step is None or observation_step is None:
            return False
        signal = int(signal_step)
        observed = int(observation_step)
        first = self._model_free_request_first_prefetch_step
        return bool(
            first is not None
            and signal >= int(first)
            and signal <= observed
        )

    def _model_free_causal_route_snapshot(
        self,
        seqs,
        *,
        weighted_cpu_ratio_map,
        cpu_ratio_map,
        unique_miss_ratio_map,
        unique_miss_count_map,
        signal_step_map,
        observation_step_map,
    ) -> dict[str, float] | None:
        """Return the latest request-local route plus reroute feature vector."""

        rows = []
        for seq in seqs:
            seq_id = seq.seq_id
            candidates = []
            for weighted, cpu, unique_ratio, unique_count, signal, observed in zip(
                weighted_cpu_ratio_map.get(seq_id, []),
                cpu_ratio_map.get(seq_id, []),
                unique_miss_ratio_map.get(seq_id, []),
                unique_miss_count_map.get(seq_id, []),
                signal_step_map.get(seq_id, []),
                observation_step_map.get(seq_id, []),
                strict=True,
            ):
                if self._model_free_route_signal_is_causal(signal, observed):
                    candidates.append(
                        (
                            int(signal),
                            int(observed),
                            float(weighted),
                            float(cpu),
                            float(unique_ratio),
                            float(unique_count),
                        )
                    )
            if candidates:
                rows.append(max(candidates, key=lambda row: row[0]))
        first = self._model_free_request_first_prefetch_step
        if (
            not rows
            or first is None
            or self._model_free_latest_reroute_step < int(first)
        ):
            return None
        return {
            "weighted_cpu_ratio": sum(row[2] for row in rows) / len(rows),
            "cpu_ratio": sum(row[3] for row in rows) / len(rows),
            "unique_miss_ratio": sum(row[4] for row in rows) / len(rows),
            "unique_miss_count": sum(row[5] for row in rows) / len(rows),
            "reroute_overlap": min(
                1.0, max(0.0, self._model_free_latest_reroute_overlap)
            ),
            "signal_age": sum(max(0, row[1] - row[0]) for row in rows)
            / len(rows),
            "reroute_age": max(
                0.0,
                float(max(row[1] for row in rows) - self._model_free_latest_reroute_step),
            ),
        }

    def _reset_tpot_system_cost_history(self) -> None:
        """Reset explicit untimed per-bucket verify calibration."""
        self._tpot_system_cost_warmup_active = False
        self._tpot_system_draft_samples = []
        self._tpot_system_cost_warmup_target: int | None = None
        self._tpot_system_verify_seen_by_len: dict[int, int] = {}
        self._tpot_system_verify_ms_by_len: dict[int, float] = {}
        self._tpot_system_verify_error_by_len: dict[int, float] = {}
        self._tpot_system_verify_prediction_bias_by_len: dict[int, float] = {}
        self._tpot_system_verify_underprediction_error_by_len: dict[
            int, float
        ] = {}
        self._tpot_system_verify_observation_count_by_len: dict[int, int] = {}

    def begin_verify_cost_warmup(self) -> None:
        """Collect a fresh system-local cost table during untimed requests."""
        self._reset_tpot_system_cost_history()
        self._tpot_system_cost_warmup_active = True

    def arm_verify_cost_warmup_bucket(self, verify_tokens: int) -> None:
        """Collect at most one observation from the next targeted request.

        A short warmup generation can contain a full speculative round followed
        by one or more tail rounds.  Only the requested full verify shape belongs
        in that bucket's system prior; accepting tail shapes here made the prior
        depend on warmup acceptance luck rather than on the configured graph
        bucket.
        """
        if not self._tpot_system_cost_warmup_active:
            raise RuntimeError("verify-cost warmup is not active")
        self._tpot_system_cost_warmup_target = max(1, int(verify_tokens))

    def end_verify_cost_warmup(self) -> None:
        self._tpot_system_cost_warmup_active = False
        self._tpot_system_cost_warmup_target = None

    def _reset_model_free_online_history(self) -> None:
        size = max(1, int(self.max_draft_tokens)) + 1
        prior_weight = max(
            0.0, float(self.acceptance_model_free_online_prior_weight)
        )
        prior_success = (
            min(
                1.0,
                max(0.0, self.acceptance_model_free_online_prior_alpha),
            )
            * prior_weight
        )
        self._model_free_online_success = [prior_success] * size
        self._model_free_online_trials = [prior_weight] * size
        self._model_free_global_success = prior_success
        self._model_free_global_trials = prior_weight
        self._model_free_entropy_sum = [0.0] * size
        self._model_free_entropy_count = [0] * size
        self._model_free_prediction_error_sum = 0.0
        self._model_free_prediction_error_count = 0
        self._model_free_acceptance_online_abs_error_sum = 0.0
        self._model_free_acceptance_logits_abs_error_sum = 0.0
        self._model_free_acceptance_online_brier_sum = 0.0
        self._model_free_acceptance_logits_brier_sum = 0.0
        self._model_free_acceptance_logits_loss_count = 0
        self._model_free_acceptance_logits_signal_count = 0
        self._model_free_acceptance_logits_gate_pass_count = 0
        self._model_free_acceptance_base_abs_error_sum = 0.0
        self._model_free_acceptance_route_abs_error_sum = 0.0
        self._model_free_acceptance_route_loss_count = 0
        self._model_free_acceptance_route_signal_count = 0
        self._model_free_acceptance_route_gate_pass_count = 0
        self._model_free_boundary_count = 0
        self._model_free_latest_signal_guard = 1.0
        if hasattr(self, "_model_free_acceptance_mixer"):
            self._model_free_acceptance_mixer.reset()
        self._model_free_request_first_prefetch_step = None
        self._model_free_latest_reroute_overlap = 1.0
        self._model_free_latest_reroute_step = -1

    def _prepare_model_free_request(self, seqs) -> None:
        """Keep all online controller learning request-local.

        The model-free controller is currently validated for batch size one,
        but storing a tuple makes the state boundary explicit if that changes.
        Resetting cost and semantic histories together prevents warmup or an
        unrelated prompt from steering the next request. Profile collection is
        deliberately independent from this lifecycle.
        """

        request_ids = tuple(sorted(int(seq.seq_id) for seq in seqs))
        if (
            self._model_free_request_ids is not None
            and request_ids != self._model_free_request_ids
        ):
            if not self._tpot_system_cost_warmup_active:
                self._reset_tpot_cost_history()
            self._reset_model_free_online_history()
        self._model_free_request_ids = request_ids

    def _model_free_online_alpha(self, depth: int) -> float:
        index = min(
            max(1, int(depth)), len(self._model_free_online_trials) - 1
        )
        local_trials = float(self._model_free_online_trials[index])
        prior_weight = max(
            0.0, float(self.acceptance_model_free_online_prior_weight)
        )
        local_observations = max(0.0, local_trials - prior_weight)
        global_trials = float(self._model_free_global_trials)
        if global_trials <= 0.0:
            return min(
                1.0,
                max(0.0, self.acceptance_model_free_online_prior_alpha),
            )
        global_alpha = self._model_free_global_success / global_trials
        if local_observations <= 0.0:
            return min(1.0, max(0.0, global_alpha))
        prior_success = (
            min(
                1.0,
                max(0.0, self.acceptance_model_free_online_prior_alpha),
            )
            * prior_weight
        )
        local_success = max(
            0.0, self._model_free_online_success[index] - prior_success
        )
        return min(
            1.0,
            max(
                0.0,
                (
                    prior_weight * global_alpha + local_success
                )
                / max(1e-8, prior_weight + local_observations),
            ),
        )

    def _model_free_online_alpha_lower(self, depth: int) -> float:
        """One-sided 95% lower confidence bound for a conditional alpha."""
        index = min(
            max(1, int(depth)), len(self._model_free_online_trials) - 1
        )
        alpha = self._model_free_online_alpha(index)
        prior_weight = max(
            0.0, float(self.acceptance_model_free_online_prior_weight)
        )
        local_observations = max(
            0.0,
            float(self._model_free_online_trials[index]) - prior_weight,
        )
        evidence = (
            prior_weight + local_observations
            if local_observations > 0.0
            else float(self._model_free_global_trials)
        )
        standard_error = (
            max(0.0, alpha * (1.0 - alpha) / max(1.0, evidence + 1.0))
            ** 0.5
        )
        return min(
            1.0,
            max(0.0, alpha - _MODEL_FREE_ONE_SIDED_95_Z * standard_error),
        )

    def _record_model_free_online_acceptance(
        self,
        drafted: int,
        accepted: int,
        predictions: list[float] | None = None,
    ) -> None:
        drafted = min(max(0, int(drafted)), self.max_draft_tokens)
        accepted = min(max(0, int(accepted)), drafted)
        for depth in range(1, accepted + 1):
            self._model_free_online_success[depth] += 1.0
            self._model_free_online_trials[depth] += 1.0
            self._model_free_global_success += 1.0
            self._model_free_global_trials += 1.0
        if accepted < drafted:
            # Later depths were not observed after the first rejection and are
            # therefore censored rather than incorrectly counted as failures.
            self._model_free_online_trials[accepted + 1] += 1.0
            self._model_free_global_trials += 1.0
        if predictions:
            last_observed = min(
                drafted,
                accepted + (1 if accepted < drafted else 0),
                len(predictions),
            )
            for index in range(last_observed):
                outcome = 1.0 if index < accepted else 0.0
                prediction = min(
                    1.0, max(0.0, float(predictions[index]))
                )
                self._model_free_prediction_error_sum += prediction - outcome
                self._model_free_prediction_error_count += 1

    def _record_model_free_acceptance_route_accuracy(
        self,
        *,
        drafted: int,
        accepted: int,
        base_predictions: list[float] | None,
        route_predictions: list[float] | None,
        signal_mask: list[bool] | None = None,
    ) -> None:
        """Record causal observable-prefix losses for acceptance experts."""
        if not base_predictions or not route_predictions:
            return
        drafted = min(max(0, int(drafted)), self.max_draft_tokens)
        accepted = min(max(0, int(accepted)), drafted)
        last_observed = min(
            drafted,
            accepted + (1 if accepted < drafted else 0),
            len(base_predictions),
            len(route_predictions),
        )
        for index in range(last_observed):
            if signal_mask is not None and (
                index >= len(signal_mask) or not bool(signal_mask[index])
            ):
                continue
            outcome = 1.0 if index < accepted else 0.0
            base = min(1.0, max(0.0, float(base_predictions[index])))
            route = min(1.0, max(0.0, float(route_predictions[index])))
            self._model_free_acceptance_base_abs_error_sum += abs(
                base - outcome
            )
            self._model_free_acceptance_route_abs_error_sum += abs(
                route - outcome
            )
            self._model_free_acceptance_route_loss_count += 1

    def _record_model_free_acceptance_logits_accuracy(
        self,
        *,
        drafted: int,
        accepted: int,
        online_predictions: list[float] | None,
        logits_predictions: list[float] | None,
        signal_mask: list[bool] | None = None,
    ) -> None:
        """Record causal losses for online-only and logits acceptance experts."""
        if not online_predictions or not logits_predictions:
            return
        drafted = min(max(0, int(drafted)), self.max_draft_tokens)
        accepted = min(max(0, int(accepted)), drafted)
        last_observed = min(
            drafted,
            accepted + (1 if accepted < drafted else 0),
            len(online_predictions),
            len(logits_predictions),
        )
        for index in range(last_observed):
            if signal_mask is not None and (
                index >= len(signal_mask) or not bool(signal_mask[index])
            ):
                continue
            outcome = 1.0 if index < accepted else 0.0
            online = min(
                1.0, max(0.0, float(online_predictions[index]))
            )
            logits = min(
                1.0, max(0.0, float(logits_predictions[index]))
            )
            self._model_free_acceptance_online_abs_error_sum += abs(
                online - outcome
            )
            self._model_free_acceptance_logits_abs_error_sum += abs(
                logits - outcome
            )
            self._model_free_acceptance_online_brier_sum += (
                online - outcome
            ) ** 2
            self._model_free_acceptance_logits_brier_sum += (
                logits - outcome
            ) ** 2
            self._model_free_acceptance_logits_loss_count += 1

    def _record_model_free_acceptance_expert_accuracy(
        self,
        *,
        drafted: int,
        accepted: int,
        online_predictions: list[float] | None,
        logits_predictions: list[float] | None,
        logits_signal_mask: list[bool] | None,
        route_predictions: list[float] | None,
        route_signal_mask: list[bool] | None,
    ) -> None:
        """Score aligned sleeping experts after the verify target is known.

        Alignment is required by ``depth_safe_hedge``: route and logits are
        admitted using paired Brier regret against the exact online forecast
        made for the same token depth, never by unrelated aggregate samples.
        """

        if self.acceptance_model_free_expert_policy not in {
            "depth_hedge",
            "depth_safe_hedge",
        }:
            return
        if not online_predictions:
            return
        drafted = min(max(0, int(drafted)), self.max_draft_tokens)
        accepted = min(max(0, int(accepted)), drafted)
        last_observed = min(
            drafted,
            accepted + (1 if accepted < drafted else 0),
            len(online_predictions),
        )
        for index in range(last_observed):
            outcome = 1.0 if index < accepted else 0.0
            predictions = {
                "online": min(
                    1.0,
                    max(0.0, float(online_predictions[index])),
                )
            }
            if (
                logits_predictions is not None
                and index < len(logits_predictions)
                and (
                    logits_signal_mask is None
                    or (
                        index < len(logits_signal_mask)
                        and bool(logits_signal_mask[index])
                    )
                )
            ):
                predictions["logits"] = min(
                    1.0,
                    max(0.0, float(logits_predictions[index])),
                )
            if (
                route_predictions is not None
                and index < len(route_predictions)
                and (
                    route_signal_mask is None
                    or (
                        index < len(route_signal_mask)
                        and bool(route_signal_mask[index])
                    )
                )
            ):
                predictions["route"] = min(
                    1.0,
                    max(0.0, float(route_predictions[index])),
                )
            self._model_free_acceptance_mixer.observe(
                index + 1,
                outcome,
                predictions,
            )

    def _model_free_acceptance_logits_accuracy_gate(self) -> bool:
        """Use logits iff its prequential Brier score is no worse.

        Brier loss is a proper scoring rule for the acceptance probabilities
        consumed by expected-TPOT, unlike absolute loss's preference for
        extreme binary forecasts.  The comparison remains threshold-free and
        uses only completed verify outcomes from the current request.
        """
        return bool(
            self._model_free_acceptance_logits_loss_count == 0
            or self._model_free_acceptance_logits_brier_sum
            <= self._model_free_acceptance_online_brier_sum
        )

    def _model_free_acceptance_route_accuracy_gate(self) -> bool:
        """Use route acceptance evidence iff its prequential MAE is no worse.

        With no observed outcome, retain the conservative route expert.  The
        first decision therefore matches the prior policy, while every later
        switch is driven only by this request's already verified tokens.
        """
        return bool(
            self._model_free_acceptance_route_loss_count == 0
            or self._model_free_acceptance_route_abs_error_sum
            <= self._model_free_acceptance_base_abs_error_sum
        )

    def _model_free_online_optimism_bias(self) -> float:
        """Prior-shrunk positive predictor bias within the current request.

        The first observable rejection may have an error close to one.  Using
        that single residual without shrinkage can collapse every later action
        in the request to K=1.  Reusing the online acceptance prior's effective
        weight makes the correction causal and sample-adaptive while avoiding
        a separate model- or GPU-specific constant.
        """
        if self._model_free_prediction_error_count <= 0:
            return 0.0
        prior_weight = max(
            0.0, float(self.acceptance_model_free_online_prior_weight)
        )
        return max(
            0.0,
            self._model_free_prediction_error_sum
            / float(self._model_free_prediction_error_count + prior_weight),
        )

    def _model_free_entropy_factor(self, depth: int, score: float) -> float:
        """Normalize entropy confidence against causal same-depth history."""
        index = min(
            max(1, int(depth)), len(self._model_free_entropy_count) - 1
        )
        score = min(1.0, max(0.0, float(score)))
        count = int(self._model_free_entropy_count[index])
        if count <= 0:
            return 1.0
        reference = self._model_free_entropy_sum[index] / float(count)
        if reference <= 1e-8:
            return 1.0
        relative = min(1.0, max(0.0, score / reference))
        # A single high-entropy token is noisy evidence, especially for
        # DeepSeek's broad sampling distribution. Shrink the relative score
        # halfway toward the neutral factor while retaining a conservative
        # discount for sustained or route-correlated anomalies.
        return 0.5 * (1.0 + relative)

    def _record_model_free_entropy(self, depth: int, score: float) -> None:
        index = min(
            max(1, int(depth)), len(self._model_free_entropy_count) - 1
        )
        self._model_free_entropy_sum[index] += min(
            1.0, max(0.0, float(score))
        )
        self._model_free_entropy_count[index] += 1

    def get_profile(self, reset: bool = False) -> dict:
        out = {k: (int(v) if k.endswith("_count") else float(v)) for k, v in self._profile.items()}
        # Keep a canonical phase2_post field so benchmark/report layers don't have
        # to infer draft-stage latency from internal counters.
        if "draft_ms" not in out:
            out["draft_ms"] = float(out.get("draft_loop_ms", 0.0))

        draft_calls = float(out.get("run_draft_calls", 0.0))
        if draft_calls > 0:
            out["draft_forward_ms"] = float(out.get("run_draft_infer_ms_total", 0.0) / draft_calls)

        verify_calls = float(out.get("run_verify_calls", 0.0))
        if verify_calls > 0:
            out["verify_forward_ms"] = float(out.get("run_verify_infer_ms_total", 0.0) / verify_calls)

        if self._tpot_draft_ms_ema is not None:
            out["draft_tpot_draft_ms_ema"] = float(self._tpot_draft_ms_ema)
        out["draft_tpot_draft_observation_count"] = int(
            self._tpot_draft_observation_count
        )
        if hasattr(self, "_tpot_system_draft_ms"):
            out["draft_tpot_system_draft_ms"] = self._tpot_system_draft_ms
        out["draft_tpot_draft_error_ema"] = float(
            self._tpot_draft_error_ema or 0.0
        )
        out["draft_tpot_draft_prediction_bias_ema"] = float(
            self._tpot_draft_prediction_bias_ema or 0.0
        )
        out["draft_tpot_draft_underprediction_error_ema"] = float(
            self._tpot_draft_underprediction_error_ema or 0.0
        )
        if self._tpot_verify_ms_ema is not None:
            out["draft_tpot_verify_ms_ema"] = float(self._tpot_verify_ms_ema)
        out["draft_tpot_verify_observation_count"] = int(
            self._tpot_verify_observation_count
        )
        out["draft_tpot_verify_error_ema"] = float(
            self._tpot_verify_error_ema or 0.0
        )
        out["draft_tpot_verify_prediction_bias_ema"] = float(
            self._tpot_verify_prediction_bias_ema or 0.0
        )
        out["draft_tpot_verify_underprediction_error_ema"] = float(
            self._tpot_verify_underprediction_error_ema or 0.0
        )
        out["model_free_route_cost_observation_count"] = int(
            self._model_free_route_cost_count
        )
        out["model_free_route_cost_proxy_mean"] = float(
            self._model_free_route_cost_proxy_mean
        )
        out["model_free_route_cost_feature"] = (
            self.draft_tpot_model_free_route_cost_feature
        )
        out["model_free_route_cost_feature_mean"] = float(
            self._model_free_route_cost_feature_mean
        )
        out["model_free_route_cost_residual_mean_ms"] = float(
            self._model_free_route_cost_residual_mean
        )
        out["model_free_route_cost_slope_ms_per_ratio"] = float(
            self._model_free_route_cost_slope()
            * (
                max(1.0, self._model_free_route_cost_verify_tokens_mean)
                if self.draft_tpot_model_free_route_cost_feature
                == "token_work"
                else 1.0
            )
        )
        out["model_free_route_cost_slope_ms_per_feature"] = float(
            self._model_free_route_cost_slope()
        )
        out["model_free_route_cost_loss_count"] = int(
            self._model_free_route_cost_loss_count
        )
        out["model_free_route_cost_base_mae_ms"] = (
            self._model_free_route_cost_base_abs_error_sum
            / self._model_free_route_cost_loss_count
            if self._model_free_route_cost_loss_count
            else 0.0
        )
        out["model_free_route_cost_shadow_mae_ms"] = (
            self._model_free_route_cost_shadow_abs_error_sum
            / self._model_free_route_cost_loss_count
            if self._model_free_route_cost_loss_count
            else 0.0
        )
        out["model_free_route_cost_accuracy_gate"] = bool(
            self._model_free_route_cost_accuracy_gate()
        )
        out["model_free_online_alpha_by_depth"] = {
            depth: self._model_free_online_alpha(depth)
            for depth in range(1, len(self._model_free_online_trials))
        }
        out["model_free_online_observations_by_depth"] = {
            depth: float(
                self._model_free_online_trials[depth]
                - self.acceptance_model_free_online_prior_weight
            )
            for depth in range(1, len(self._model_free_online_trials))
        }
        out["model_free_online_alpha_lower_by_depth"] = {
            depth: self._model_free_online_alpha_lower(depth)
            for depth in range(1, len(self._model_free_online_trials))
        }
        out["model_free_global_alpha"] = (
            float(self._model_free_global_success)
            / max(1e-8, float(self._model_free_global_trials))
        )
        out["model_free_global_observation_count"] = max(
            0.0,
            float(self._model_free_global_trials)
            - float(self.acceptance_model_free_online_prior_weight),
        )
        out["model_free_entropy_reference_by_depth"] = {
            depth: (
                self._model_free_entropy_sum[depth]
                / float(self._model_free_entropy_count[depth])
                if self._model_free_entropy_count[depth] > 0
                else None
            )
            for depth in range(1, len(self._model_free_entropy_count))
        }
        out["model_free_entropy_observations_by_depth"] = {
            depth: int(self._model_free_entropy_count[depth])
            for depth in range(1, len(self._model_free_entropy_count))
        }
        out["model_free_boundary_count"] = int(
            self._model_free_boundary_count
        )
        out["model_free_latest_signal_guard"] = float(
            self._model_free_latest_signal_guard
        )
        out["model_free_prediction_bias"] = float(
            self._model_free_prediction_error_sum
            / max(1, self._model_free_prediction_error_count)
        )
        out["model_free_prediction_error_count"] = int(
            self._model_free_prediction_error_count
        )
        out["model_free_acceptance_logits_loss_count"] = int(
            self._model_free_acceptance_logits_loss_count
        )
        out["model_free_acceptance_online_mae"] = (
            self._model_free_acceptance_online_abs_error_sum
            / self._model_free_acceptance_logits_loss_count
            if self._model_free_acceptance_logits_loss_count
            else 0.0
        )
        out["model_free_acceptance_logits_mae"] = (
            self._model_free_acceptance_logits_abs_error_sum
            / self._model_free_acceptance_logits_loss_count
            if self._model_free_acceptance_logits_loss_count
            else 0.0
        )
        out["model_free_acceptance_online_brier_score"] = (
            self._model_free_acceptance_online_brier_sum
            / self._model_free_acceptance_logits_loss_count
            if self._model_free_acceptance_logits_loss_count
            else 0.0
        )
        out["model_free_acceptance_logits_brier_score"] = (
            self._model_free_acceptance_logits_brier_sum
            / self._model_free_acceptance_logits_loss_count
            if self._model_free_acceptance_logits_loss_count
            else 0.0
        )
        out["model_free_acceptance_logits_gate_loss"] = "brier"
        out["model_free_acceptance_logits_accuracy_gate"] = bool(
            self._model_free_acceptance_logits_accuracy_gate()
        )
        out["model_free_acceptance_logits_signal_count"] = int(
            self._model_free_acceptance_logits_signal_count
        )
        out["model_free_acceptance_logits_gate_pass_count"] = int(
            self._model_free_acceptance_logits_gate_pass_count
        )
        out["model_free_acceptance_route_loss_count"] = int(
            self._model_free_acceptance_route_loss_count
        )
        out["model_free_acceptance_base_mae"] = (
            self._model_free_acceptance_base_abs_error_sum
            / self._model_free_acceptance_route_loss_count
            if self._model_free_acceptance_route_loss_count
            else 0.0
        )
        out["model_free_acceptance_route_mae"] = (
            self._model_free_acceptance_route_abs_error_sum
            / self._model_free_acceptance_route_loss_count
            if self._model_free_acceptance_route_loss_count
            else 0.0
        )
        out["model_free_acceptance_route_accuracy_gate"] = bool(
            self._model_free_acceptance_route_accuracy_gate()
        )
        out["model_free_acceptance_route_signal_count"] = int(
            self._model_free_acceptance_route_signal_count
        )
        out["model_free_acceptance_route_gate_pass_count"] = int(
            self._model_free_acceptance_route_gate_pass_count
        )
        out["model_free_acceptance_expert_policy"] = (
            self.acceptance_model_free_expert_policy
        )
        out["model_free_acceptance_expert_mixer"] = (
            self._model_free_acceptance_mixer.profile()
        )
        out["model_free_route_cost_ensemble"] = (
            self._model_free_route_cost_ensemble.profile()
        )
        out["model_free_request_first_prefetch_step"] = (
            self._model_free_request_first_prefetch_step
        )
        out["model_free_latest_reroute_overlap"] = float(
            self._model_free_latest_reroute_overlap
        )
        out["model_free_latest_reroute_step"] = int(
            self._model_free_latest_reroute_step
        )
        out["model_free_optimism_bias"] = float(
            self._model_free_online_optimism_bias()
        )
        out["draft_tpot_verify_ms_by_len"] = dict(self._tpot_verify_ms_by_len)
        out["draft_tpot_verify_observation_count_by_len"] = dict(
            self._tpot_verify_observation_count_by_len
        )
        out["draft_tpot_system_verify_ms_by_len"] = dict(
            self._tpot_system_verify_ms_by_len
        )
        out["draft_tpot_system_verify_error_by_len"] = dict(
            self._tpot_system_verify_error_by_len
        )
        out["draft_tpot_system_verify_prediction_bias_by_len"] = dict(
            self._tpot_system_verify_prediction_bias_by_len
        )
        out["draft_tpot_system_verify_underprediction_error_by_len"] = dict(
            self._tpot_system_verify_underprediction_error_by_len
        )
        out["draft_tpot_system_verify_observation_count_by_len"] = dict(
            self._tpot_system_verify_observation_count_by_len
        )
        out["draft_steps_per_step"] = list(self._draft_steps_per_step)
        out["step_traces"] = deepcopy(self._step_traces)
        if reset:
            self._profile.clear()
            self._draft_steps_per_step.clear()
            self._step_traces.clear()
        return out

    def speculative_step(self, seqs):
        if not seqs:
            return []
        if self.draft_tpot_stop_rule in {
            "model_free_boundary",
            "transfer_aware_step",
        } and len(seqs) != 1:
            raise ValueError(
                f"{self.draft_tpot_stop_rule} is validated only for batch size 1"
            )

        has_sampling = any(getattr(seq, "temperature", 1.0) > 1e-10 for seq in seqs)
        expected_verify_temperature = getattr(
            self.config,
            "draft_tpot_verify_model_temperature",
            None,
        )
        if (
            has_sampling
            and self._verify_cost_sampling_validated
            and expected_verify_temperature is not None
            and any(
                abs(float(getattr(seq, "temperature", 1.0)) - float(expected_verify_temperature))
                > 1e-6
                for seq in seqs
            )
        ):
            raise ValueError(
                "active verify cost model sampling temperature does not match "
                f"calibration temperature {float(expected_verify_temperature)}"
            )
        use_predicted_verify_cost = bool(
            not has_sampling or self._verify_cost_sampling_validated
        )
        use_sampling_accept = self.acceptance_strategy_name in {
            "standard_sampling",
            "sampling",
            "spec_sampling",
        }
        if has_sampling and not use_sampling_accept:
            return self.model_runner.call("run", seqs, False)
        return_logits = bool(has_sampling and use_sampling_accept)
        use_online_only = bool(
            self.draft_tpot_stop_rule == "model_free_boundary"
            and self.acceptance_model_free_source == "online_history"
        )
        use_online_feedback = bool(
            self.draft_tpot_stop_rule == "model_free_boundary"
            and self.acceptance_model_free_source
            in {"online_history", "hybrid", "online_guarded"}
        )
        use_svip_entropy = bool(
            self.draft_tpot_stop_rule == "model_free_boundary"
            and self.acceptance_model_free_source == "svip_entropy"
        )
        if use_online_feedback or use_svip_entropy:
            # Entropy-only acceptance has no outcome-derived posterior, but its
            # asynchronous route signal still needs the same request boundary
            # so metadata from a previous prompt cannot affect this one.
            self._prepare_model_free_request(seqs)

        step_t0 = perf_counter()
        self._profile["spec_step_count"] += 1
        step_index = int(self._profile["spec_step_count"])

        draft_steps = self._budget_draft_steps(seqs)
        self._profile["draft_steps_total"] += draft_steps
        self._draft_steps_per_step.append(int(draft_steps))

        step_trace = {
            "step_index": step_index,
            "draft_steps": int(draft_steps),
            "seq_count": len(seqs),
            "sequences": [],
        }
        for seq in seqs:
            max_tokens = getattr(seq, "max_tokens", None)
            completion_before = seq.num_tokens - seq.num_prompt_tokens
            remaining_before = (max_tokens - completion_before) if max_tokens is not None else None
            step_trace["sequences"].append({
                "seq_id": int(seq.seq_id),
                "completion_before": int(completion_before),
                "max_tokens": int(max_tokens) if max_tokens is not None else None,
                "remaining_before": int(remaining_before) if remaining_before is not None else None,
                "drafted_tokens": 0,
                "verify_trace_len": 0,
                "accepted_draft_tokens": 0,
                "committed_draft_tokens": 0,
                "emitted_bonus_tokens": 0,
                "emitted_tokens": 0,
                "eos_terminated": False,
                "next_token": None,
            })

        start_draft_t0 = perf_counter()
        self._profile["draft_entry_ms"] += (
            start_draft_t0 - step_t0
        ) * 1000.0
        for seq in seqs:
            seq.start_draft()
            self.scheduler.start_draft_kv(seq)
        self._profile["start_draft_ms"] += (
            perf_counter() - start_draft_t0
        ) * 1000.0
        post_start_draft_t0 = perf_counter()

        # ================= Phase A: draft loop (dynamic TPOT stop policy) =================
        # Runs run_draft per step, records alphas/costs, and dispatches the
        # configured stop rule (transfer_aware_step on the mainline) to decide
        # whether to continue drafting.
        draft_tokens_map = {seq.seq_id: [] for seq in seqs}
        draft_logits_map = {seq.seq_id: [] for seq in seqs}
        draft_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_online_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_logits_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_logits_gate_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_logits_signal_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_base_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_route_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_route_gate_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_route_signal_map = {seq.seq_id: [] for seq in seqs}
        draft_acceptance_expert_weights_map = {
            seq.seq_id: [] for seq in seqs
        }
        draft_calibrated_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_entropy_lower_bound_map = {seq.seq_id: [] for seq in seqs}
        draft_svip_entropy_map = {seq.seq_id: [] for seq in seqs}
        draft_svip_base_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_route_risk_map = {seq.seq_id: [] for seq in seqs}
        draft_route_kl_map = {seq.seq_id: [] for seq in seqs}
        draft_dynamic_c_map = {seq.seq_id: [] for seq in seqs}
        draft_entropy_factor_map = {seq.seq_id: [] for seq in seqs}
        draft_route_overlap_map = {seq.seq_id: [] for seq in seqs}
        draft_route_factor_map = {seq.seq_id: [] for seq in seqs}
        draft_runtime_route_weighted_cpu_ratio_map = {
            seq.seq_id: [] for seq in seqs
        }
        draft_runtime_route_cpu_ratio_map = {seq.seq_id: [] for seq in seqs}
        draft_runtime_route_unique_miss_ratio_map = {
            seq.seq_id: [] for seq in seqs
        }
        draft_runtime_route_unique_miss_count_map = {
            seq.seq_id: [] for seq in seqs
        }
        draft_runtime_route_signal_step_map = {
            seq.seq_id: [] for seq in seqs
        }
        draft_runtime_route_observation_step_map = {
            seq.seq_id: [] for seq in seqs
        }
        draft_online_alpha_map = {seq.seq_id: [] for seq in seqs}
        draft_prefetch_state = None
        draft_steps_actual = 0

        # TPOT-policy running state (cost-aware dynamic draft length).
        tpot_alpha_history: list[list[float]] = []   # per-step per-seq alpha
        verify_cost_prediction_series: list[dict[str, object]] = []
        initial_verify_cost = None
        tpot_bucket_boundaries = (
            self._tpot_bucket_boundaries(
                num_seqs=len(seqs),
                draft_steps=draft_steps,
            )
            if self.draft_tpot_stop_rule in {
                "bucket_lookahead",
                "model_free_boundary",
            }
            else []
        )
        track_verify_cost = (
            bool(getattr(self.config, "transfer_aware_profile", False))
            or self.draft_tpot_verify_model_mode == "shadow"
            or (
                self.draft_tpot_verify_model_mode == "active"
                and self.draft_stop_policy == "tpot"
            )
        )
        if track_verify_cost:
            initial_verify_cost = self.model_runner.call(
                "start_verify_cost_round",
                len(seqs),
                self.draft_tpot_stop_rule
                not in {"bucket_lookahead", "transfer_aware_step"},
            )
        initial_verify_prediction_ms = None
        if isinstance(initial_verify_cost, dict):
            initial_row = {
                key: value
                for key, value in initial_verify_cost.items()
                if key.startswith("verify_cost_")
            }
            initial_row["verify_cost_candidate_len"] = 0
            verify_cost_prediction_series.append(initial_row)
            if use_predicted_verify_cost:
                initial_verify_prediction_ms = float(
                    initial_verify_cost["verify_cost_prediction_ms"]
                )
        # T(0): no draft, just the guaranteed verify token (one per seq).
        tpot_prev = self._expected_tpot_ms_for_len(
            [],
            len(seqs),
            0,
            initial_verify_prediction_ms,
        )
        # A minimum draft length makes shorter points infeasible. Do not retain
        # an unreachable T(0..min-1) as the comparison baseline.
        tpot_best = tpot_prev if self.draft_tpot_min_steps <= 0 else None
        tpot_series: list[float] = []
        tpot_cost_series: list[dict[str, float]] = []
        tpot_stop_streak = 0
        draft_call_ms_series: list[float] = []
        draft_cost_prediction_ms_series: list[float] = []
        draft_cost_prediction_observation_count_series: list[int] = []

        draft_loop_t0 = perf_counter()
        self._profile["draft_initial_policy_ms"] += (
            draft_loop_t0 - post_start_draft_t0
        ) * 1000.0
        for step_idx in range(draft_steps):
            infer_t0 = perf_counter()
            candidate_len = step_idx + 1
            lookahead_candidate_len = None
            if (
                self.draft_tpot_stop_rule in {
                    "bucket_lookahead",
                    "model_free_boundary",
                }
                and candidate_len >= max(0, self.draft_tpot_min_steps)
                and candidate_len in tpot_bucket_boundaries
            ):
                lookahead_candidate_len = next(
                    (
                        boundary
                        for boundary in tpot_bucket_boundaries
                        if boundary > candidate_len
                    ),
                    None,
                )
            boundary_prediction_needed = bool(
                self.draft_tpot_stop_rule == "bucket_lookahead"
                and lookahead_candidate_len is not None
            )
            transfer_step_prediction_needed = bool(
                self.draft_tpot_stop_rule == "transfer_aware_step"
                and self._transfer_aware_may_decide(candidate_len, draft_steps)
            )
            if self.draft_tpot_stop_rule == "transfer_aware_step":
                # Same one-step hot path in shadow and active: predict only
                # inside [min_steps, Kmax).  Lengths below min_steps and Kmax
                # itself never stop.
                predict_verify_cost = bool(
                    track_verify_cost and transfer_step_prediction_needed
                )
            else:
                predict_verify_cost = (
                    self.draft_tpot_verify_model_mode == "shadow"
                    or (
                        track_verify_cost
                        and (
                            boundary_prediction_needed
                            if self.draft_tpot_stop_rule == "bucket_lookahead"
                            else (
                                candidate_len >= max(1, self.draft_tpot_min_steps)
                                and candidate_len < draft_steps
                            )
                        )
                    )
                )
            lookahead_verify_tokens = (
                (int(lookahead_candidate_len) + 1) * len(seqs)
                if boundary_prediction_needed
                else None
            )
            collect_acceptance = True
            if self.draft_tpot_stop_rule == "model_free_boundary":
                # Online-history mode consumes only previous verify outcomes.
                # SVIP computes entropy after every proposed token. Analytic
                # mode collects through the decision boundary. Hybrid mode
                # collects only its forecast window, using online depth history
                # for earlier steps. Other modes skip tail work after the last
                # decision boundary.
                if use_svip_entropy:
                    collect_acceptance = True
                elif len(tpot_bucket_boundaries) < 2 or use_online_only:
                    collect_acceptance = False
                else:
                    is_decision_boundary = bool(
                        candidate_len >= max(0, self.draft_tpot_min_steps)
                        and candidate_len in tpot_bucket_boundaries[:-1]
                    )
                    decision_boundary = tpot_bucket_boundaries[-2]
                    collect_start = 1
                    if self.acceptance_model_free_source == "hybrid":
                        collect_start = max(
                            1,
                            decision_boundary
                            - self.draft_tpot_model_free_forecast_window
                            + 1,
                        )
                        collect_acceptance = bool(
                            collect_start <= candidate_len <= decision_boundary
                        )
                    elif self.acceptance_model_free_source == "online_guarded":
                        # Earlier drafted tokens cannot be undone. Use the
                        # online depth posterior for them and sample current
                        # logits/route evidence sparsely across every feasible
                        # graph-boundary action, including lower-K capacity
                        # adaptations.
                        collect_acceptance = False
                        if is_decision_boundary:
                            collect_acceptance = bool(
                                self._model_free_boundary_count
                                % self.acceptance_model_free_signal_interval
                                == 0
                            )
                            self._model_free_boundary_count += 1
                    else:
                        collect_acceptance = bool(
                            collect_start <= candidate_len <= decision_boundary
                        )
            draft_cost_prediction_ms = self._tpot_draft_cost_ms()
            draft_cost_prediction_ms_series.append(
                float(draft_cost_prediction_ms)
            )
            draft_cost_prediction_observation_count_series.append(
                int(self._tpot_draft_observation_count)
            )
            draft_result = self.model_runner.call(
                "run_draft",
                seqs,
                return_logits,
                track_verify_cost,
                predict_verify_cost,
                lookahead_verify_tokens,
                draft_cost_prediction_ms,
                collect_acceptance,
            )
            draft_call_ms = (perf_counter() - infer_t0) * 1000.0
            draft_call_ms_series.append(float(draft_call_ms))
            self._profile["run_draft_infer_ms_total"] += draft_call_ms
            self._record_tpot_draft_cost(draft_call_ms)
            draft_logits = None
            step_alpha = None
            calibrated_step_alpha = None
            entropy_lower_bound = None
            svip_entropy = None
            svip_base_alpha = None
            route_risk = None
            route_kl = None
            dynamic_c = None
            entropy_factor = None
            route_overlap = None
            route_factor = None
            runtime_route_weighted_cpu_ratio = None
            runtime_route_cpu_ratio = None
            runtime_route_factor = None
            runtime_route_unique_miss_ratio = None
            runtime_route_unique_miss_count = None
            runtime_route_signal_step = None
            runtime_route_observation_step = None
            online_alpha_values = None
            acceptance_online_alpha_values = None
            acceptance_logits_alpha_values = None
            acceptance_logits_gate_values = None
            acceptance_logits_signal_values = None
            acceptance_base_alpha_values = None
            acceptance_route_alpha_values = None
            acceptance_route_gate_values = None
            acceptance_route_signal_values = None
            acceptance_expert_weight_values = None
            verify_cost_prediction_ms = None
            if isinstance(draft_result, tuple):
                token_ids = draft_result[0]
                if len(draft_result) > 1 and isinstance(draft_result[1], dict):
                    draft_prefetch_state = draft_result[1]
                    step_alpha = draft_prefetch_state.get("acceptance_alpha")
                    if step_alpha is not None:
                        calibrated_step_alpha = [
                            self._calibrate_tpot_alpha(value) for value in step_alpha
                        ]
                    entropy_lower_bound = draft_prefetch_state.get(
                        "acceptance_model_free_entropy_lower_bound"
                    )
                    svip_entropy = draft_prefetch_state.get(
                        "acceptance_model_free_entropy"
                    )
                    svip_base_alpha = draft_prefetch_state.get(
                        "acceptance_model_free_svip_base_alpha"
                    )
                    route_risk = draft_prefetch_state.get(
                        "acceptance_model_free_route_risk"
                    )
                    route_kl = draft_prefetch_state.get(
                        "acceptance_model_free_route_kl"
                    )
                    dynamic_c = draft_prefetch_state.get(
                        "acceptance_model_free_dynamic_c"
                    )
                    route_overlap = draft_prefetch_state.get(
                        "acceptance_model_free_route_overlap"
                    )
                    route_factor = draft_prefetch_state.get(
                        "acceptance_model_free_route_factor"
                    )
                    runtime_route_overlap = draft_prefetch_state.get(
                        "model_free_runtime_route_overlap"
                    )
                    if runtime_route_overlap is not None:
                        runtime_route_weighted_cpu_ratio = min(
                            1.0,
                            max(0.0, 1.0 - float(runtime_route_overlap)),
                        )
                    runtime_route_cpu_ratio = draft_prefetch_state.get(
                        "model_free_runtime_route_cpu_ratio"
                    )
                    runtime_route_factor = draft_prefetch_state.get(
                        "model_free_runtime_route_factor"
                    )
                    runtime_route_unique_miss_ratio = draft_prefetch_state.get(
                        "model_free_runtime_route_unique_miss_ratio"
                    )
                    runtime_route_unique_miss_count = draft_prefetch_state.get(
                        "model_free_runtime_route_unique_miss_count"
                    )
                    runtime_route_signal_step = draft_prefetch_state.get(
                        "model_free_runtime_route_signal_step"
                    )
                    runtime_route_observation_step = draft_prefetch_state.get(
                        "prefetch_step_id"
                    )
                    self._model_free_note_prefetch_step(
                        runtime_route_observation_step
                    )
                    raw_prediction = draft_prefetch_state.get(
                        "verify_cost_prediction_ms"
                    )
                    if raw_prediction is not None:
                        verify_cost_prediction_ms = float(raw_prediction)
                        prediction_row = {
                            key: value
                            for key, value in draft_prefetch_state.items()
                            if key.startswith("verify_cost_")
                        }
                        prediction_row["verify_cost_candidate_len"] = step_idx + 1
                        verify_cost_prediction_series.append(prediction_row)
                elif len(draft_result) > 1 and isinstance(draft_result[1], torch.Tensor):
                    draft_logits = draft_result[1]
                if len(draft_result) > 2 and isinstance(draft_result[2], torch.Tensor):
                    draft_logits = draft_result[2]
            else:
                token_ids = draft_result

            if use_online_feedback and not collect_acceptance:
                online_alpha = self._model_free_online_alpha(candidate_len)
                signal_guard = 1.0
                if (
                    self.acceptance_model_free_source == "online_guarded"
                    and len(tpot_bucket_boundaries) >= 2
                    and candidate_len >= max(0, self.draft_tpot_min_steps)
                    and candidate_len in tpot_bucket_boundaries[:-1]
                ):
                    signal_guard = self._model_free_latest_signal_guard
                step_alpha = [online_alpha * signal_guard for _ in seqs]
                calibrated_step_alpha = list(step_alpha)
                online_alpha_values = [online_alpha for _ in seqs]
                acceptance_online_alpha_values = list(online_alpha_values)
                acceptance_logits_alpha_values = list(step_alpha)
                acceptance_logits_gate_values = [
                    self._model_free_acceptance_logits_accuracy_gate()
                    for _ in seqs
                ]
                # No fresh route/logit sample exists at this depth. Recording
                # equal shadow predictions keeps this outcome neutral for the
                # two-expert accuracy comparison.
                acceptance_base_alpha_values = list(step_alpha)
                acceptance_route_alpha_values = list(step_alpha)
                acceptance_route_gate_values = [
                    self._model_free_acceptance_route_accuracy_gate()
                    for _ in seqs
                ]
                acceptance_route_signal_values = [False for _ in seqs]
                acceptance_logits_signal_values = [False for _ in seqs]
                acceptance_expert_weight_values = [
                    {"online": 1.0, "logits": 0.0, "route": 0.0}
                    for _ in seqs
                ]
            elif use_svip_entropy:
                # SVIP estimates acceptance directly from the current draft
                # distribution as clamp(1 - sqrt(c * H(q)), 0, 1). Preserve
                # the existing route/reroute confidence as an independent,
                # causal guard, without consulting accepted-prefix history.
                entropy_values = list(
                    svip_base_alpha or entropy_lower_bound or []
                )
                reroute_values = list(route_factor or [])
                guarded_alpha = []
                base_alpha_values = []
                route_alpha_values = []
                route_signal_values = []
                combined_route_factors = []
                route_source = str(
                    getattr(
                        self.config,
                        "acceptance_model_free_route_source",
                        "overlap",
                    )
                ).strip().lower()
                route_enabled = bool(
                    getattr(
                        self.config,
                        "acceptance_model_free_route_discount",
                        True,
                    )
                )
                cache_route_is_causal = self._model_free_route_signal_is_causal(
                    runtime_route_signal_step,
                    runtime_route_observation_step,
                )
                for row_idx in range(len(seqs)):
                    entropy_alpha = (
                        min(1.0, max(0.0, float(entropy_values[row_idx])))
                        if row_idx < len(entropy_values)
                        else 1.0
                    )
                    reroute_guard = 1.0
                    cache_guard = 1.0
                    route_signal = False
                    if route_enabled and route_source == "runtime_cache":
                        route_signal = bool(
                            runtime_route_factor is not None
                            and cache_route_is_causal
                        )
                        if route_signal:
                            cache_guard = min(
                                1.0,
                                max(0.0, float(runtime_route_factor)),
                            )
                    elif route_enabled and row_idx < len(reroute_values):
                        route_signal = True
                        reroute_guard = min(
                            1.0,
                            max(0.0, float(reroute_values[row_idx])),
                        )
                    # Match the retained online_guarded composition. The square
                    # root avoids charging two correlated route signals at full
                    # strength when both are available.
                    route_guard = max(
                        0.0,
                        min(1.0, reroute_guard * cache_guard),
                    ) ** 0.5
                    route_alpha = min(
                        1.0,
                        max(0.0, entropy_alpha * route_guard),
                    )
                    guarded_alpha.append(route_alpha)
                    base_alpha_values.append(entropy_alpha)
                    route_alpha_values.append(route_alpha)
                    route_signal_values.append(route_signal)
                    combined_route_factors.append(route_guard)
                    if row_idx < len(reroute_values):
                        # Keep the independent route-conditioned verify-cost
                        # learner live. Its reroute feature remains separate
                        # from the runtime-cache signal used above.
                        self._model_free_latest_reroute_overlap = min(
                            1.0,
                            max(0.0, float(reroute_values[row_idx])),
                        )
                        self._model_free_latest_reroute_step = int(
                            runtime_route_observation_step
                            if runtime_route_observation_step is not None
                            else -1
                        )
                step_alpha = guarded_alpha
                calibrated_step_alpha = list(guarded_alpha)
                acceptance_base_alpha_values = base_alpha_values
                acceptance_route_alpha_values = route_alpha_values
                acceptance_route_signal_values = route_signal_values
                route_factor = combined_route_factors
            elif self.acceptance_model_free_source == "online_guarded":
                entropy_values = list(entropy_lower_bound or [])
                route_values = list(route_factor or [])
                guarded_alpha = []
                base_alpha_values = []
                route_alpha_values = []
                route_gate_values = []
                entropy_factor = []
                online_alpha_values = []
                acceptance_online_alpha_values = []
                acceptance_logits_alpha_values = []
                acceptance_logits_gate_values = []
                acceptance_logits_signal_values = []
                acceptance_expert_weight_values = []
                cache_route_is_causal = self._model_free_route_signal_is_causal(
                    runtime_route_signal_step,
                    runtime_route_observation_step,
                )
                for row_idx in range(len(seqs)):
                    online_alpha = self._model_free_online_alpha(candidate_len)
                    entropy_score = (
                        float(entropy_values[row_idx])
                        if row_idx < len(entropy_values)
                        else 1.0
                    )
                    entropy_guard = self._model_free_entropy_factor(
                        candidate_len, entropy_score
                    )
                    reroute_guard = (
                        float(route_values[row_idx])
                        if row_idx < len(route_values)
                        else 1.0
                    )
                    cache_guard = (
                        float(runtime_route_factor)
                        if runtime_route_factor is not None
                        and cache_route_is_causal
                        else 1.0
                    )
                    base_alpha = min(
                        1.0,
                        max(0.0, online_alpha * entropy_guard),
                    )
                    logits_alpha = base_alpha
                    use_logits = (
                        self._model_free_acceptance_logits_accuracy_gate()
                    )
                    if self.acceptance_model_free_expert_policy in {
                        "depth_hedge",
                        "depth_safe_hedge",
                    }:
                        # Geometric composition makes both original-vs-
                        # effective reroute fidelity and target-route cache
                        # residency active without charging either anomaly at
                        # full strength before the online mixer has evidence.
                        route_guard = max(
                            0.0,
                            min(1.0, reroute_guard * cache_guard),
                        ) ** 0.5
                        route_signal = bool(
                            row_idx < len(route_values)
                            and cache_route_is_causal
                        )
                        route_alpha = min(
                            1.0,
                            max(0.0, logits_alpha * route_guard),
                        )
                        expert_predictions = {
                            "online": online_alpha,
                            "logits": logits_alpha,
                        }
                        if route_signal:
                            expert_predictions["route"] = route_alpha
                        mixed_alpha, expert_weights = (
                            self._model_free_acceptance_mixer.predict(
                                candidate_len,
                                expert_predictions,
                            )
                        )
                        base_alpha = logits_alpha
                        use_logits = bool(
                            expert_weights.get("logits", 0.0)
                            >= expert_weights.get("online", 0.0)
                        )
                        use_route = bool(
                            route_signal
                            and expert_weights.get("route", 0.0)
                            >= max(
                                expert_weights.get("online", 0.0),
                                expert_weights.get("logits", 0.0),
                            )
                        )
                        guarded_alpha.append(mixed_alpha)
                    else:
                        # Reproduction path: retain the former single route
                        # gate semantics.  The new joint policy below is the
                        # path that requires both route and reroute evidence.
                        route_guard = (
                            cache_guard
                            if cache_route_is_causal
                            and runtime_route_factor is not None
                            else reroute_guard
                        )
                        route_signal = bool(row_idx < len(route_values))
                        base_alpha = (
                            logits_alpha if use_logits else online_alpha
                        )
                        route_alpha = min(
                            1.0,
                            max(0.0, base_alpha * route_guard),
                        )
                        use_route = bool(
                            route_signal
                            and self._model_free_acceptance_route_accuracy_gate()
                        )
                        expert_weights = {
                            "online": float(not use_logits),
                            "logits": float(use_logits and not use_route),
                            "route": float(use_route),
                        }
                        guarded_alpha.append(
                            route_alpha if use_route else base_alpha
                        )
                    base_alpha_values.append(base_alpha)
                    route_alpha_values.append(route_alpha)
                    route_gate_values.append(use_route)
                    self._model_free_acceptance_logits_signal_count += 1
                    self._model_free_acceptance_logits_gate_pass_count += int(
                        use_logits
                    )
                    self._model_free_acceptance_route_signal_count += int(
                        route_signal
                    )
                    self._model_free_acceptance_route_gate_pass_count += int(
                        route_signal and use_route
                    )
                    entropy_factor.append(entropy_guard)
                    online_alpha_values.append(online_alpha)
                    acceptance_online_alpha_values.append(online_alpha)
                    acceptance_logits_alpha_values.append(logits_alpha)
                    acceptance_logits_gate_values.append(use_logits)
                    acceptance_logits_signal_values.append(True)
                    acceptance_expert_weight_values.append(expert_weights)
                    self._record_model_free_entropy(
                        candidate_len, entropy_score
                    )
                    if row_idx < len(route_values):
                        self._model_free_latest_reroute_overlap = min(
                            1.0,
                            max(0.0, float(route_values[row_idx])),
                        )
                        self._model_free_latest_reroute_step = int(
                            runtime_route_observation_step
                            if runtime_route_observation_step is not None
                            else -1
                        )
                if guarded_alpha:
                    guarded_factors = [
                        guarded / max(1e-8, online)
                        for guarded, online in zip(
                            guarded_alpha,
                            online_alpha_values,
                            strict=True,
                        )
                    ]
                    self._model_free_latest_signal_guard = min(
                        1.0, max(0.0, min(guarded_factors))
                    )
                step_alpha = guarded_alpha
                calibrated_step_alpha = list(guarded_alpha)
                acceptance_base_alpha_values = base_alpha_values
                acceptance_route_alpha_values = route_alpha_values
                acceptance_route_gate_values = route_gate_values
                acceptance_route_signal_values = [
                    bool(
                        row_idx < len(route_values)
                        and (
                            self.acceptance_model_free_expert_policy
                            not in {"depth_hedge", "depth_safe_hedge"}
                            or cache_route_is_causal
                        )
                    )
                    for row_idx in range(len(seqs))
                ]

            for row_idx, (seq, token_id) in enumerate(zip(seqs, token_ids)):
                seq.append_draft_token(token_id)
                draft_tokens_map[seq.seq_id].append(token_id)
                if draft_logits is not None:
                    draft_logits_map[seq.seq_id].append(draft_logits[row_idx])
                if step_alpha is not None and row_idx < len(step_alpha):
                    draft_alpha_map[seq.seq_id].append(float(step_alpha[row_idx]))
                if (
                    acceptance_online_alpha_values is not None
                    and row_idx < len(acceptance_online_alpha_values)
                ):
                    draft_acceptance_online_alpha_map[seq.seq_id].append(
                        float(acceptance_online_alpha_values[row_idx])
                    )
                if (
                    acceptance_logits_alpha_values is not None
                    and row_idx < len(acceptance_logits_alpha_values)
                ):
                    draft_acceptance_logits_alpha_map[seq.seq_id].append(
                        float(acceptance_logits_alpha_values[row_idx])
                    )
                if (
                    acceptance_logits_gate_values is not None
                    and row_idx < len(acceptance_logits_gate_values)
                ):
                    draft_acceptance_logits_gate_map[seq.seq_id].append(
                        bool(acceptance_logits_gate_values[row_idx])
                    )
                if (
                    acceptance_logits_signal_values is not None
                    and row_idx < len(acceptance_logits_signal_values)
                ):
                    draft_acceptance_logits_signal_map[seq.seq_id].append(
                        bool(acceptance_logits_signal_values[row_idx])
                    )
                if (
                    acceptance_base_alpha_values is not None
                    and row_idx < len(acceptance_base_alpha_values)
                ):
                    draft_acceptance_base_alpha_map[seq.seq_id].append(
                        float(acceptance_base_alpha_values[row_idx])
                    )
                if (
                    acceptance_route_alpha_values is not None
                    and row_idx < len(acceptance_route_alpha_values)
                ):
                    draft_acceptance_route_alpha_map[seq.seq_id].append(
                        float(acceptance_route_alpha_values[row_idx])
                    )
                if (
                    acceptance_route_gate_values is not None
                    and row_idx < len(acceptance_route_gate_values)
                ):
                    draft_acceptance_route_gate_map[seq.seq_id].append(
                        bool(acceptance_route_gate_values[row_idx])
                    )
                if (
                    acceptance_route_signal_values is not None
                    and row_idx < len(acceptance_route_signal_values)
                ):
                    draft_acceptance_route_signal_map[seq.seq_id].append(
                        bool(acceptance_route_signal_values[row_idx])
                    )
                if (
                    acceptance_expert_weight_values is not None
                    and row_idx < len(acceptance_expert_weight_values)
                ):
                    draft_acceptance_expert_weights_map[seq.seq_id].append(
                        dict(acceptance_expert_weight_values[row_idx])
                    )
                if (
                    calibrated_step_alpha is not None
                    and row_idx < len(calibrated_step_alpha)
                ):
                    draft_calibrated_alpha_map[seq.seq_id].append(
                        float(calibrated_step_alpha[row_idx])
                    )
                if (
                    entropy_lower_bound is not None
                    and row_idx < len(entropy_lower_bound)
                ):
                    draft_entropy_lower_bound_map[seq.seq_id].append(
                        float(entropy_lower_bound[row_idx])
                    )
                if svip_entropy is not None and row_idx < len(svip_entropy):
                    draft_svip_entropy_map[seq.seq_id].append(
                        float(svip_entropy[row_idx])
                    )
                if (
                    svip_base_alpha is not None
                    and row_idx < len(svip_base_alpha)
                ):
                    draft_svip_base_alpha_map[seq.seq_id].append(
                        float(svip_base_alpha[row_idx])
                    )
                if route_risk is not None and row_idx < len(route_risk):
                    draft_route_risk_map[seq.seq_id].append(
                        float(route_risk[row_idx])
                    )
                if route_kl is not None and row_idx < len(route_kl):
                    draft_route_kl_map[seq.seq_id].append(
                        float(route_kl[row_idx])
                    )
                if dynamic_c is not None and row_idx < len(dynamic_c):
                    draft_dynamic_c_map[seq.seq_id].append(
                        float(dynamic_c[row_idx])
                    )
                if entropy_factor is not None and row_idx < len(entropy_factor):
                    draft_entropy_factor_map[seq.seq_id].append(
                        float(entropy_factor[row_idx])
                    )
                if route_overlap is not None and row_idx < len(route_overlap):
                    draft_route_overlap_map[seq.seq_id].append(
                        float(route_overlap[row_idx])
                    )
                if route_factor is not None and row_idx < len(route_factor):
                    draft_route_factor_map[seq.seq_id].append(
                        float(route_factor[row_idx])
                    )
                if runtime_route_cpu_ratio is not None:
                    draft_runtime_route_weighted_cpu_ratio_map[
                        seq.seq_id
                    ].append(float(runtime_route_weighted_cpu_ratio or 0.0))
                    draft_runtime_route_cpu_ratio_map[seq.seq_id].append(
                        float(runtime_route_cpu_ratio)
                    )
                    draft_runtime_route_unique_miss_ratio_map[
                        seq.seq_id
                    ].append(float(runtime_route_unique_miss_ratio or 0.0))
                    draft_runtime_route_unique_miss_count_map[
                        seq.seq_id
                    ].append(float(runtime_route_unique_miss_count or 0.0))
                    draft_runtime_route_signal_step_map[seq.seq_id].append(
                        int(
                            runtime_route_signal_step
                            if runtime_route_signal_step is not None
                            else -1
                        )
                    )
                    draft_runtime_route_observation_step_map[
                        seq.seq_id
                    ].append(
                        int(
                            runtime_route_observation_step
                            if runtime_route_observation_step is not None
                            else -1
                        )
                    )
                if (
                    online_alpha_values is not None
                    and row_idx < len(online_alpha_values)
                ):
                    draft_online_alpha_map[seq.seq_id].append(
                        float(online_alpha_values[row_idx])
                    )
            draft_steps_actual = step_idx + 1

            # Dynamic draft-length stop policy. No-op when alpha is unavailable
            # (predictor off) or doesn't cover the whole batch.
            stop = False
            if step_alpha is not None and len(step_alpha) == len(seqs):
                if (self.draft_stop_policy == "alpha_threshold"
                        and self.draft_alpha_stop_threshold >= 0):
                    if all(a < self.draft_alpha_stop_threshold for a in step_alpha):
                        self._profile["draft_alpha_early_stop_count"] += 1
                        stop = True
                elif self.draft_stop_policy == "tpot":
                    tpot_alpha_history.append(
                        [float(a) for a in (calibrated_step_alpha or step_alpha)]
                    )
                    candidate_len = len(tpot_alpha_history)
                    can_stop = candidate_len >= max(0, self.draft_tpot_min_steps)
                    if self.draft_tpot_stop_rule == "transfer_aware_step":
                        prediction_state = (
                            draft_prefetch_state
                            if isinstance(draft_prefetch_state, dict)
                            else {}
                        )
                        next_verify_ms = prediction_state.get(
                            "verify_cost_lookahead_prediction_ms"
                        )
                        current_error_ms = prediction_state.get(
                            "verify_cost_error_p90_ms"
                        )
                        next_error_ms = prediction_state.get(
                            "verify_cost_lookahead_error_p90_ms"
                        )
                        state_complete = bool(
                            prediction_state.get(
                                "verify_cost_state_complete", False
                            )
                        )
                        prediction_complete = bool(
                            can_stop
                            and self._transfer_aware_may_decide(
                                candidate_len, draft_steps
                            )
                            and verify_cost_prediction_ms is not None
                            and next_verify_ms is not None
                            and current_error_ms is not None
                            and next_error_ms is not None
                            and state_complete
                            and use_predicted_verify_cost
                        )
                        boundary_can_stop = bool(
                            prediction_complete
                            and self.draft_tpot_verify_model_mode == "active"
                        )
                        should_stop = False
                        raw_should_stop = False
                        cost_row: dict[str, float] = {
                            "draft_ms": float(sum(draft_call_ms_series)),
                            "next_draft_ms": float(self._tpot_draft_cost_ms()),
                            "prediction_complete": float(prediction_complete),
                            "decision_enabled": float(
                                self.draft_tpot_verify_model_mode == "active"
                            ),
                        }
                        if prediction_complete:
                            uncertainty = max(
                                0.0, self.draft_tpot_uncertainty_scale
                            )
                            alpha_error = (
                                uncertainty * self.draft_tpot_alpha_error_p90
                            )
                            current_low_alpha = [
                                [
                                    max(0.0, float(value) - alpha_error)
                                    for value in row
                                ]
                                for row in tpot_alpha_history
                            ]
                            next_high_alpha = [
                                [
                                    min(1.0, float(value) + alpha_error)
                                    for value in row
                                ]
                                for row in tpot_alpha_history
                            ]
                            forecast = [
                                min(
                                    1.0,
                                    float(value) + alpha_error,
                                )
                                for value in tpot_alpha_history[-1]
                            ]
                            next_high_alpha.append(forecast)
                            current_denom = expected_output_tokens(
                                tpot_alpha_history, len(seqs)
                            )
                            current_low_denom = expected_output_tokens(
                                current_low_alpha, len(seqs)
                            )
                            next_high_denom = expected_output_tokens(
                                next_high_alpha, len(seqs)
                            )
                            cumulative_draft_ms = float(
                                sum(draft_call_ms_series)
                            )
                            next_draft_ms = float(self._tpot_draft_cost_ms())
                            draft_error_ms = (
                                uncertainty
                                * self.draft_tpot_draft_error_p90_ms
                            )
                            current_verify = float(
                                verify_cost_prediction_ms
                            )
                            next_verify = float(next_verify_ms)
                            current_verify_error = (
                                uncertainty * float(current_error_ms)
                            )
                            next_verify_error = (
                                uncertainty * float(next_error_ms)
                            )
                            tpot_now = (
                                cumulative_draft_ms + current_verify
                            ) / max(1e-8, current_denom)
                            tpot_next = (
                                cumulative_draft_ms
                                + next_draft_ms
                                + next_verify
                            ) / max(
                                1e-8,
                                expected_output_tokens(
                                    tpot_alpha_history
                                    + [list(tpot_alpha_history[-1])],
                                    len(seqs),
                                ),
                            )
                            current_high = (
                                cumulative_draft_ms
                                + current_verify
                                + current_verify_error
                            ) / max(1e-8, current_low_denom)
                            next_low = (
                                cumulative_draft_ms
                                + max(1e-6, next_draft_ms - draft_error_ms)
                                + max(
                                    1e-6,
                                    next_verify - next_verify_error,
                                )
                            ) / max(1e-8, next_high_denom)
                            threshold = current_high * (
                                1.0 + self.draft_tpot_stop_margin
                            )
                            raw_should_stop = bool(
                                next_low + self.draft_tpot_continue_min_improve_ms
                                > threshold
                            )
                            should_stop = bool(
                                raw_should_stop
                                and self.draft_tpot_verify_model_mode == "active"
                            )
                            tpot_series.append(float(tpot_now))
                            cost_row.update(
                                {
                                    "verify_ms": current_verify,
                                    "verify_error_p90_ms": float(
                                        current_error_ms
                                    ),
                                    "lookahead_tpot_ms": float(tpot_next),
                                    "lookahead_verify_ms": next_verify,
                                    "lookahead_verify_error_p90_ms": float(
                                        next_error_ms
                                    ),
                                    "lookahead_draft_len": float(
                                        candidate_len + 1
                                    ),
                                    "lookahead_horizon": 1.0,
                                    "current_conservative_tpot_ms": float(
                                        current_high
                                    ),
                                    "lookahead_optimistic_tpot_ms": float(
                                        next_low
                                    ),
                                    "continue_min_improve_ms": float(
                                        self.draft_tpot_continue_min_improve_ms
                                    ),
                                    "uncertainty_scale": float(uncertainty),
                                }
                            )
                        elif (
                            can_stop
                            and self._transfer_aware_may_decide(
                                candidate_len, draft_steps
                            )
                            and self.draft_tpot_verify_model_mode == "active"
                        ):
                            # Prediction uncertainty/state gaps are fail-open:
                            # gather the next route and retry at the next boundary.
                            self._profile[
                                "draft_transfer_aware_fail_open_count"
                            ] += 1
                        tpot_stop_streak = int(
                            boundary_can_stop and raw_should_stop
                        )
                        cost_row.update(
                            {
                                "stop_signal": float(raw_should_stop),
                                "stop_streak": float(tpot_stop_streak),
                                "stop_patience": 1.0,
                                "stop_decision": float(
                                    boundary_can_stop and should_stop
                                ),
                            }
                        )
                        tpot_cost_series.append(cost_row)
                        can_stop = boundary_can_stop
                    else:
                        tpot_now = self._expected_tpot_ms_for_len(
                            tpot_alpha_history,
                            len(seqs),
                            candidate_len,
                            verify_cost_prediction_ms
                            if use_predicted_verify_cost
                            else None,
                        )
                        tpot_series.append(tpot_now)
                        tpot_cost_series.append({
                            "draft_ms": float(self._tpot_draft_cost_ms()),
                            "verify_ms": float(
                                self._tpot_verify_cost_ms(
                                    candidate_len,
                                    verify_cost_prediction_ms
                                    if use_predicted_verify_cost
                                    else None,
                                )
                            ),
                        })
                    if self.draft_tpot_stop_rule == "transfer_aware_step":
                        # The complete one-step decision, including uncertainty,
                        # was evaluated above.  Do not fall through to a legacy
                        # static/history rule.
                        pass
                    elif self.draft_tpot_stop_rule == "model_free_boundary":
                        boundary_can_stop = bool(
                            can_stop
                            and candidate_len in tpot_bucket_boundaries
                            and lookahead_candidate_len is not None
                        )
                        should_stop = False
                        if boundary_can_stop:
                            horizon = int(lookahead_candidate_len) - candidate_len
                            future_targets = [int(lookahead_candidate_len)]
                            route_cost_action = None
                            route_cost_proxy = None
                            route_cost_snapshot = None
                            route_cost_accuracy_gate = False
                            route_cost_active_correction_ms = 0.0
                            if (
                                self.draft_tpot_model_free_route_cost_mode
                                == "active"
                            ):
                                if (
                                    self.draft_tpot_model_free_route_cost_feature
                                    == "joint_work"
                                ):
                                    route_cost_snapshot = (
                                        self._model_free_causal_route_snapshot(
                                            seqs,
                                            weighted_cpu_ratio_map=draft_runtime_route_weighted_cpu_ratio_map,
                                            cpu_ratio_map=draft_runtime_route_cpu_ratio_map,
                                            unique_miss_ratio_map=draft_runtime_route_unique_miss_ratio_map,
                                            unique_miss_count_map=draft_runtime_route_unique_miss_count_map,
                                            signal_step_map=draft_runtime_route_signal_step_map,
                                            observation_step_map=draft_runtime_route_observation_step_map,
                                        )
                                    )
                                else:
                                    route_cost_proxy = (
                                        self._model_free_aligned_route_cost_proxy(
                                            seqs,
                                            draft_runtime_route_cpu_ratio_map,
                                            draft_runtime_route_signal_step_map,
                                            draft_runtime_route_observation_step_map,
                                        )
                                    )
                                    if route_cost_proxy is not None:
                                        route_cost_snapshot = {
                                            "cpu_ratio": route_cost_proxy,
                                            "weighted_cpu_ratio": route_cost_proxy,
                                            "unique_miss_ratio": 0.0,
                                            "unique_miss_count": 0.0,
                                            "reroute_overlap": 1.0,
                                            "signal_age": 0.0,
                                        }
                                if route_cost_snapshot is not None:
                                    route_cost_proxy = float(
                                        route_cost_snapshot["cpu_ratio"]
                                    )
                                    route_cost_action = (
                                        self._model_free_route_cost_prediction(
                                            snapshot=route_cost_snapshot,
                                            base_prediction_ms=self._tpot_verify_cost_ms(
                                                candidate_len
                                            ),
                                            verify_tokens=(
                                                candidate_len + 1
                                            ) * len(seqs),
                                        )
                                    )
                                    route_cost_accuracy_gate = bool(
                                        route_cost_action.get(
                                            "accuracy_gate",
                                            self._model_free_route_cost_accuracy_gate(),
                                        )
                                    )
                                    route_cost_action["accuracy_gate"] = int(
                                        route_cost_accuracy_gate
                                    )
                                    if route_cost_accuracy_gate:
                                        route_cost_active_correction_ms = float(
                                            route_cost_action[
                                                "correction_ms"
                                            ]
                                        )

                            def route_conditioned_verify_ms(
                                draft_len: int,
                            ) -> float:
                                base_prediction_ms = self._tpot_verify_cost_ms(
                                    draft_len
                                )
                                if (
                                    route_cost_snapshot is None
                                    or not route_cost_accuracy_gate
                                ):
                                    return base_prediction_ms
                                prediction = self._model_free_route_cost_prediction(
                                    snapshot=route_cost_snapshot,
                                    base_prediction_ms=base_prediction_ms,
                                    verify_tokens=(draft_len + 1) * len(seqs),
                                )
                                if not bool(
                                    prediction.get(
                                        "accuracy_gate",
                                        route_cost_accuracy_gate,
                                    )
                                ):
                                    return base_prediction_ms
                                return max(
                                    0.0, float(prediction["prediction_ms"])
                                )

                            window = tpot_alpha_history[
                                -self.draft_tpot_model_free_forecast_window :
                            ]
                            if use_online_only:
                                future_alpha = [
                                    [
                                        self._model_free_online_alpha(depth)
                                        for _ in seqs
                                    ]
                                    for depth in range(
                                        candidate_len + 1,
                                        int(lookahead_candidate_len) + 1,
                                    )
                                ]
                                forecast_values = [
                                    float(value)
                                    for row in future_alpha
                                    for value in row
                                ]
                                forecast_window = 0
                            elif (
                                self.acceptance_model_free_source
                                == "svip_entropy"
                            ):
                                # Preserve the global bucket search used by the
                                # deployed Dynamic-K planner. Verify graph costs
                                # are non-monotone, so testing only the adjacent
                                # bucket can stop before a cheaper farther shape.
                                # SVIP has no outcome-history forecast; hold the
                                # latest entropy/route estimate constant and
                                # re-plan after the next drafted token.
                                forecast = [
                                    min(float(row[seq_idx]) for row in window)
                                    for seq_idx in range(len(seqs))
                                ]
                                future_targets = [
                                    int(boundary)
                                    for boundary in tpot_bucket_boundaries
                                    if int(boundary) > candidate_len
                                ]
                                per_step_cost = self._tpot_draft_cost_ms()
                                target_scores = []
                                for target_len in future_targets:
                                    target_future = [
                                        list(forecast)
                                        for _ in range(
                                            int(target_len) - candidate_len
                                        )
                                    ]
                                    target_scores.append(
                                        (
                                            (
                                                float(target_len)
                                                * per_step_cost
                                                + route_conditioned_verify_ms(
                                                    target_len
                                                )
                                            )
                                            / max(
                                                1e-8,
                                                expected_output_tokens(
                                                    tpot_alpha_history
                                                    + target_future,
                                                    len(seqs),
                                                ),
                                            ),
                                            target_len,
                                            target_future,
                                        )
                                    )
                                (
                                    global_nominal_tpot,
                                    lookahead_candidate_len,
                                    future_alpha,
                                ) = min(target_scores, key=lambda row: row[0])
                                horizon = (
                                    int(lookahead_candidate_len) - candidate_len
                                )
                                forecast_values = [
                                    float(value)
                                    for row in future_alpha
                                    for value in row
                                ]
                                forecast_window = len(window)
                            elif (
                                self.acceptance_model_free_source
                                == "online_guarded"
                            ):
                                recent_guard = []
                                window_start_depth = (
                                    candidate_len - len(window) + 1
                                )
                                for seq_idx in range(len(seqs)):
                                    ratios = []
                                    for offset, row in enumerate(window):
                                        depth = window_start_depth + offset
                                        baseline = self._model_free_online_alpha(
                                            depth
                                        )
                                        ratios.append(
                                            float(row[seq_idx])
                                            / max(1e-8, baseline)
                                        )
                                    recent_guard.append(
                                        min(1.0, max(0.0, min(ratios)))
                                    )

                                def guarded_future(
                                    target_len: int,
                                    *,
                                    immediate_lower_bound: bool,
                                ) -> list[list[float]]:
                                    """Receding-horizon acceptance projection.

                                    The current logits/route observation is
                                    evidence for the next unknown position, not
                                    for every future position.  Longer positions
                                    use their causal online posterior and will be
                                    re-planned after the next graph boundary.
                                    """
                                    rows = []
                                    for offset, depth in enumerate(
                                        range(
                                            candidate_len + 1,
                                            int(target_len) + 1,
                                        )
                                    ):
                                        use_lower = bool(
                                            immediate_lower_bound and offset == 0
                                        )
                                        base = (
                                            self._model_free_online_alpha_lower(
                                                depth
                                            )
                                            if use_lower
                                            else self._model_free_online_alpha(
                                                depth
                                            )
                                        )
                                        rows.append(
                                            [
                                                base
                                                * (
                                                    recent_guard[seq_idx]
                                                    if offset == 0
                                                    else 1.0
                                                )
                                                for seq_idx in range(len(seqs))
                                            ]
                                        )
                                    return rows

                                # Verify graph costs are not monotone: an
                                # adjacent bucket can be slower even when a
                                # farther bucket amortizes draft/CPU work best.
                                # Search every feasible future graph shape so
                                # dynamic K does not get trapped at that local
                                # hump.  The controller still advances only one
                                # boundary and replans with fresh signals.
                                future_targets = [
                                    int(boundary)
                                    for boundary in tpot_bucket_boundaries
                                    if int(boundary) > candidate_len
                                ]
                                per_step_cost = self._tpot_draft_cost_ms()
                                target_scores = []
                                for target_len in future_targets:
                                    target_future = guarded_future(
                                        target_len,
                                        immediate_lower_bound=False,
                                    )
                                    target_scores.append(
                                        (
                                            (
                                                float(target_len)
                                                * per_step_cost
                                                + route_conditioned_verify_ms(
                                                    target_len
                                                )
                                            )
                                            / max(
                                                1e-8,
                                                expected_output_tokens(
                                                    tpot_alpha_history
                                                    + target_future,
                                                    len(seqs),
                                                ),
                                            ),
                                            target_len,
                                            target_future,
                                        )
                                    )
                                (
                                    global_nominal_tpot,
                                    lookahead_candidate_len,
                                    future_alpha,
                                ) = min(target_scores, key=lambda row: row[0])
                                horizon = (
                                    int(lookahead_candidate_len) - candidate_len
                                )
                                future_alpha_lower = guarded_future(
                                    int(lookahead_candidate_len),
                                    immediate_lower_bound=True,
                                )
                                optimism_bias = (
                                    self._model_free_online_optimism_bias()
                                )
                                future_alpha_action = [
                                    [
                                        max(0.0, float(value) - optimism_bias)
                                        for value in row
                                    ]
                                    for row in future_alpha
                                ]
                                forecast_values = [
                                    float(value)
                                    for row in future_alpha
                                    for value in row
                                ]
                                forecast_window = len(window)
                            else:
                                forecast = [
                                    min(float(row[seq_idx]) for row in window)
                                    for seq_idx in range(len(seqs))
                                ]
                                future_alpha = [
                                    list(forecast) for _ in range(horizon)
                                ]
                                forecast_values = list(forecast)
                                forecast_window = len(window)
                            projected_alpha = tpot_alpha_history + future_alpha
                            decision_alpha = projected_alpha
                            if (
                                self.acceptance_model_free_source
                                == "online_guarded"
                            ):
                                decision_alpha = (
                                    tpot_alpha_history + future_alpha_action
                                )
                            per_step_draft_ms = self._tpot_draft_cost_ms()
                            draft_uncertainty_ms = 0.0
                            verify_uncertainty_ms = 0.0
                            if self.acceptance_model_free_source in {
                                "online_guarded",
                                "svip_entropy",
                            }:
                                draft_uncertainty_ms = (
                                    self._tpot_draft_cost_uncertainty_ms()
                                )
                                verify_uncertainty_ms = (
                                    self._tpot_verify_cost_uncertainty_ms(
                                        int(lookahead_candidate_len)
                                    )
                                )
                            cumulative_draft_ms = (
                                float(candidate_len) * per_step_draft_ms
                            )
                            current_verify_base_ms = self._tpot_verify_cost_ms(
                                candidate_len
                            )
                            lookahead_verify_base_ms = self._tpot_verify_cost_ms(
                                int(lookahead_candidate_len)
                            )
                            current_verify_ms = route_conditioned_verify_ms(
                                candidate_len
                            )
                            lookahead_verify_ms = route_conditioned_verify_ms(
                                int(lookahead_candidate_len)
                            )
                            lookahead_route_prediction = None
                            if route_cost_snapshot is not None:
                                lookahead_route_prediction = (
                                    self._model_free_route_cost_prediction(
                                        snapshot=route_cost_snapshot,
                                        base_prediction_ms=lookahead_verify_base_ms,
                                        verify_tokens=(
                                            int(lookahead_candidate_len) + 1
                                        )
                                        * len(seqs),
                                    )
                                )
                            tpot_now = (
                                cumulative_draft_ms + current_verify_ms
                            ) / max(
                                1e-8,
                                expected_output_tokens(
                                    tpot_alpha_history, len(seqs)
                                ),
                            )
                            tpot_next = (
                                cumulative_draft_ms
                                + float(horizon)
                                * (per_step_draft_ms + draft_uncertainty_ms)
                                + lookahead_verify_ms
                                + verify_uncertainty_ms
                            ) / max(
                                1e-8,
                                expected_output_tokens(
                                    decision_alpha, len(seqs)
                                ),
                            )
                            nominal_tpot_next = (
                                cumulative_draft_ms
                                + float(horizon) * per_step_draft_ms
                                + lookahead_verify_ms
                            ) / max(
                                1e-8,
                                expected_output_tokens(
                                    projected_alpha, len(seqs)
                                ),
                            )
                            threshold = tpot_now * (
                                1.0 + self.draft_tpot_stop_margin
                            )
                            cost_cold_start = bool(
                                self.acceptance_model_free_source
                                in {"online_guarded", "svip_entropy"}
                                and self._tpot_verify_observation_count <= 0
                                and not (
                                    self._tpot_has_verify_cost_for_draft_len(
                                        candidate_len
                                    )
                                    and self._tpot_has_verify_cost_for_draft_len(
                                        int(lookahead_candidate_len)
                                    )
                                )
                            )
                            should_stop = bool(
                                cost_cold_start
                                or (
                                    tpot_next
                                    + self.draft_tpot_continue_min_improve_ms
                                    > threshold
                                )
                            )
                            tpot_series[-1] = float(tpot_now)
                            tpot_cost_series[-1].update(
                                {
                                    "draft_ms": cumulative_draft_ms,
                                    "verify_ms": float(current_verify_ms),
                                    "lookahead_tpot_ms": float(tpot_next),
                                    "lookahead_tpot_nominal_ms": float(
                                        nominal_tpot_next
                                    ),
                                    "lookahead_verify_ms": float(
                                        lookahead_verify_ms
                                    ),
                                    "verify_base_ms": float(
                                        current_verify_base_ms
                                    ),
                                    "lookahead_verify_base_ms": float(
                                        lookahead_verify_base_ms
                                    ),
                                    "route_cost_signal_available": float(
                                        route_cost_action is not None
                                    ),
                                    "route_cost_action_enabled": float(
                                        self.draft_tpot_model_free_route_cost_mode
                                        == "active"
                                    ),
                                    "route_cost_accuracy_gate": float(
                                        route_cost_action is not None
                                        and bool(
                                            route_cost_action.get(
                                                "accuracy_gate", 0
                                            )
                                        )
                                    ),
                                    "route_cost_active_correction_ms": float(
                                        route_cost_active_correction_ms
                                    ),
                                    "route_cost_lookahead_active_correction_ms": float(
                                        lookahead_verify_ms
                                        - lookahead_verify_base_ms
                                    ),
                                    "route_cost_proxy": float(
                                        route_cost_action["proxy"]
                                        if route_cost_action is not None
                                        else 0.0
                                    ),
                                    "route_cost_feature": float(
                                        route_cost_action["feature"]
                                        if route_cost_action is not None
                                        else 0.0
                                    ),
                                    "route_cost_lookahead_feature": float(
                                        lookahead_route_prediction["feature"]
                                        if lookahead_route_prediction is not None
                                        else 0.0
                                    ),
                                    "route_cost_lookahead_accuracy_gate": float(
                                        bool(
                                            lookahead_route_prediction.get(
                                                "accuracy_gate", False
                                            )
                                        )
                                        if lookahead_route_prediction is not None
                                        else False
                                    ),
                                    "route_cost_observation_count": float(
                                        route_cost_action[
                                            "observation_count"
                                        ]
                                        if route_cost_action is not None
                                        else self._model_free_route_cost_count
                                    ),
                                    "route_cost_loss_count": float(
                                        self._model_free_route_cost_loss_count
                                    ),
                                    "lookahead_draft_len": float(
                                        lookahead_candidate_len
                                    ),
                                    "lookahead_horizon": float(horizon),
                                    "lookahead_global_candidate_count": float(
                                        len(future_targets)
                                    ),
                                    "lookahead_global_nominal_tpot_ms": float(
                                        global_nominal_tpot
                                        if self.acceptance_model_free_source
                                        in {"online_guarded", "svip_entropy"}
                                        else nominal_tpot_next
                                    ),
                                    "forecast_alpha_min": float(
                                        min(forecast_values)
                                    ),
                                    "forecast_alpha_mean": float(
                                        sum(forecast_values)
                                        / len(forecast_values)
                                    ),
                                    "forecast_alpha_lower_mean": float(
                                        sum(
                                            float(value)
                                            for row in (
                                                future_alpha_lower
                                                if self.acceptance_model_free_source
                                                == "online_guarded"
                                                else future_alpha
                                            )
                                            for value in row
                                        )
                                        / len(forecast_values)
                                    ),
                                    "forecast_alpha_action_mean": float(
                                        sum(
                                            float(value)
                                            for row in (
                                                future_alpha_action
                                                if self.acceptance_model_free_source
                                                == "online_guarded"
                                                else future_alpha
                                            )
                                            for value in row
                                        )
                                        / len(forecast_values)
                                    ),
                                    "forecast_optimism_bias": float(
                                        optimism_bias
                                        if self.acceptance_model_free_source
                                        == "online_guarded"
                                        else 0.0
                                    ),
                                    "draft_cost_uncertainty_ms": float(
                                        draft_uncertainty_ms
                                    ),
                                    "lookahead_verify_uncertainty_ms": float(
                                        verify_uncertainty_ms
                                    ),
                                    "cost_cold_start": float(cost_cold_start),
                                    "forecast_window": float(forecast_window),
                                    "continue_min_improve_ms": float(
                                        self.draft_tpot_continue_min_improve_ms
                                    ),
                                }
                            )
                        can_stop = boundary_can_stop
                    elif self.draft_tpot_stop_rule == "bucket_lookahead":
                        lookahead_verify_ms = (
                            draft_prefetch_state.get(
                                "verify_cost_lookahead_prediction_ms"
                            )
                            if isinstance(draft_prefetch_state, dict)
                            else None
                        )
                        boundary_can_stop = bool(
                            can_stop
                            and lookahead_candidate_len is not None
                            and lookahead_verify_ms is not None
                            and use_predicted_verify_cost
                        )
                        should_stop = False
                        if boundary_can_stop:
                            projection_row = [
                                float(value)
                                for value in (
                                    calibrated_step_alpha or step_alpha
                                )
                            ]
                            projection_horizon = (
                                int(lookahead_candidate_len) - candidate_len
                            )
                            projected_alpha = tpot_alpha_history + [
                                list(projection_row)
                                for _ in range(projection_horizon)
                            ]
                            raw_lookahead_verify_ms = float(lookahead_verify_ms)
                            cache_credit_ms = min(
                                max(0.0, raw_lookahead_verify_ms - 1e-6),
                                self.draft_tpot_lookahead_cache_credit_ms_per_step
                                * float(projection_horizon),
                            )
                            adjusted_lookahead_verify_ms = max(
                                1e-6,
                                raw_lookahead_verify_ms - cache_credit_ms,
                            )
                            tpot_next = self._expected_tpot_ms_for_len(
                                projected_alpha,
                                len(seqs),
                                int(lookahead_candidate_len),
                                adjusted_lookahead_verify_ms,
                            )
                            reachable_best = (
                                tpot_now
                                if tpot_best is None
                                else min(float(tpot_best), tpot_now)
                            )
                            threshold = reachable_best * (
                                1.0 + self.draft_tpot_stop_margin
                            )
                            should_stop = tpot_next > threshold
                            tpot_best = reachable_best
                            tpot_cost_series[-1].update(
                                {
                                    "lookahead_tpot_ms": float(tpot_next),
                                    "lookahead_verify_ms": float(
                                        adjusted_lookahead_verify_ms
                                    ),
                                    "lookahead_verify_raw_ms": float(
                                        raw_lookahead_verify_ms
                                    ),
                                    "lookahead_cache_credit_ms": float(
                                        cache_credit_ms
                                    ),
                                    "lookahead_draft_len": float(
                                        lookahead_candidate_len
                                    ),
                                    "lookahead_horizon": float(
                                        projection_horizon
                                    ),
                                }
                            )
                        can_stop = boundary_can_stop
                    elif self.draft_tpot_stop_rule in {
                        "lookahead",
                        "lookahead_hysteresis",
                    }:
                        lookahead_verify_ms = (
                            draft_prefetch_state.get(
                                "verify_cost_lookahead_prediction_ms"
                            )
                            if isinstance(draft_prefetch_state, dict)
                            else None
                        )
                        if (
                            lookahead_verify_ms is not None
                            and candidate_len < draft_steps
                            and use_predicted_verify_cost
                        ):
                            projected_alpha = tpot_alpha_history + [
                                [
                                    float(value)
                                    for value in (
                                        calibrated_step_alpha or step_alpha
                                    )
                                ]
                            ]
                            tpot_next = self._expected_tpot_ms_for_len(
                                projected_alpha,
                                len(seqs),
                                candidate_len + 1,
                                float(lookahead_verify_ms),
                            )
                            reachable_best = (
                                tpot_now
                                if tpot_best is None
                                else min(float(tpot_best), tpot_now)
                            )
                            threshold = reachable_best * (
                                1.0 + self.draft_tpot_stop_margin
                            )
                            should_stop = bool(
                                can_stop and tpot_next > threshold
                            )
                            if can_stop:
                                tpot_best = reachable_best
                            tpot_cost_series[-1]["lookahead_tpot_ms"] = float(
                                tpot_next
                            )
                            tpot_cost_series[-1]["lookahead_verify_ms"] = float(
                                lookahead_verify_ms
                            )
                        else:
                            # A static baseline has no route-based next-step
                            # prediction. Preserve the legacy policy in that case
                            # instead of silently drafting the full budget.
                            threshold = tpot_prev * (
                                1.0 + self.draft_tpot_stop_margin
                            )
                            should_stop = tpot_now > threshold
                            if not (can_stop and should_stop):
                                tpot_prev = tpot_now
                    elif self.draft_tpot_stop_rule == "best_margin":
                        reachable_best = (
                            tpot_now
                            if tpot_best is None
                            else min(float(tpot_best), tpot_now)
                        )
                        threshold = reachable_best * (
                            1.0 + self.draft_tpot_stop_margin
                        )
                        should_stop = bool(can_stop and tpot_now > threshold)
                        if can_stop:
                            tpot_best = reachable_best
                    else:
                        threshold = tpot_prev * (1.0 + self.draft_tpot_stop_margin)
                        should_stop = tpot_now > threshold
                        if not (can_stop and should_stop):
                            tpot_prev = tpot_now
                    raw_should_stop = bool(should_stop)
                    if self.draft_tpot_stop_rule == "lookahead_hysteresis":
                        if can_stop and raw_should_stop:
                            tpot_stop_streak += 1
                        else:
                            tpot_stop_streak = 0
                        should_stop = (
                            tpot_stop_streak >= self.draft_tpot_stop_patience
                        )
                    else:
                        tpot_stop_streak = int(can_stop and raw_should_stop)
                    if self.draft_tpot_stop_rule != "transfer_aware_step":
                        tpot_cost_series[-1].update(
                            {
                                "stop_signal": float(raw_should_stop),
                                "stop_streak": float(tpot_stop_streak),
                                "stop_patience": float(self.draft_tpot_stop_patience),
                                "stop_decision": float(can_stop and should_stop),
                            }
                        )
                    if can_stop and should_stop:
                        self._profile["draft_tpot_early_stop_count"] += 1
                        stop = True
            if stop:
                break

            # schedule() already reserved the first decode append slot.
            # For multi-draft decoding, reserve the next slot between iterations.
            if step_idx + 1 < draft_steps:
                for seq in seqs:
                    self.scheduler.append_draft_kv(seq)
        self._profile["draft_loop_ms"] += (
            perf_counter() - draft_loop_t0
        ) * 1000.0
        self._profile["run_draft_calls"] += draft_steps_actual

        # ================= Phase B: rollback draft KV + tokens =================
        t0 = perf_counter()
        for seq in seqs:
            self.scheduler.rollback_draft_kv(seq)
            seq.rollback_tokens_to_draft_start()
        self._profile["rollback_ms"] += (perf_counter() - t0) * 1000.0

        # ================= Phase C: one-shot verify =================
        # Re-append the draft tokens as verify inputs (prefix-cached prefill),
        # optionally wait for prefetch, then call run_verify once.
        # Prepare one-shot verify inputs: existing last token + all draft tokens.
        original_cached_tokens = {seq.seq_id: getattr(seq, "num_cached_tokens", 0) for seq in seqs}
        verify_lengths = []
        base_tokens_map = {seq.seq_id: list(seq.token_ids) for seq in seqs}
        t0 = perf_counter()
        for seq in seqs:
            draft_tokens = draft_tokens_map[seq.seq_id]
            for i, token_id in enumerate(draft_tokens):
                # Reuse the slot reserved by schedule() for the first token,
                # then reserve one extra slot before each subsequent token.
                if i > 0:
                    self.scheduler.append_draft_kv(seq)
                seq.append_token(token_id)
            if draft_tokens:
                # Verify consumes the final proposed token as an input too. The
                # draft loop only reserved storage through the previous input.
                self.scheduler.append_draft_kv(seq)
            # Recompute from last accepted token (num_tokens before draft) and drafts.
            seq.num_cached_tokens = seq._draft_start_num_tokens - 1
            verify_lengths.append(len(draft_tokens) + 1)
        self._profile["prepare_verify_ms"] += (perf_counter() - t0) * 1000.0

        verify_prefetch_call_ms = 0.0
        if draft_prefetch_state is not None and "prefetch_step_id" in draft_prefetch_state:
            wait_call_t0 = perf_counter()
            wait_prof = self.model_runner.call(
                "wait_prefetch_for_verify",
                draft_prefetch_state["prefetch_step_id"],
            )
            verify_prefetch_call_ms = (
                perf_counter() - wait_call_t0
            ) * 1000.0
            self._profile["verify_prefetch_call_ms"] += verify_prefetch_call_ms
            if isinstance(wait_prof, dict):
                for key, value in wait_prof.items():
                    self._profile[key] += float(value)

        # ================= Phase D: verify forward =================
        verify_call_index = int(self._profile["run_verify_calls"])
        infer_t0 = perf_counter()
        draft_total_ms = (infer_t0 - step_t0) * 1000.0
        self._profile["draft_total_ms"] += draft_total_ms
        verify_results = self.model_runner.call("run_verify", seqs, verify_lengths, return_logits)
        infer_ms = (perf_counter() - infer_t0) * 1000.0
        self._profile["verify_ms"] += infer_ms
        self._profile["run_verify_infer_ms_total"] += infer_ms
        self._profile["run_verify_calls"] += 1

        verify_results_map = {}
        for seq, verify_result in zip(seqs, verify_results):
            verify_results_map[seq.seq_id] = verify_result
            trace_len = int(verify_result.size(0)) if isinstance(verify_result, torch.Tensor) else len(verify_result)
            self._profile["verify_trace_tokens_total"] += trace_len

        final_token_ids = []
        # ================= Phase E: acceptance + KV commit =================
        # Per-seq accept via acceptance_strategy, commit accepted KV blocks,
        # rebuild token_ids = base + accepted + next_token.
        perfect_match_outcome = None
        accept_t0 = perf_counter()
        for seq in seqs:
            draft_tokens = draft_tokens_map[seq.seq_id]
            verify_result = verify_results_map[seq.seq_id]
            draft_logits = (
                torch.stack(draft_logits_map[seq.seq_id], dim=0)
                if draft_logits_map[seq.seq_id]
                else None
            )
            accept_result = self.acceptance_strategy.accept(
                draft_tokens,
                verify_result,
                seq.temperature,
                draft_logits,
                getattr(seq, "top_k", 0),
                getattr(seq, "top_p", 1.0),
            )
            num_accepted = int(accept_result["num_accepted"])
            if use_online_feedback:
                self._record_model_free_acceptance_logits_accuracy(
                    drafted=len(draft_tokens),
                    accepted=num_accepted,
                    online_predictions=draft_acceptance_online_alpha_map.get(
                        seq.seq_id
                    ),
                    logits_predictions=draft_acceptance_logits_alpha_map.get(
                        seq.seq_id
                    ),
                    signal_mask=draft_acceptance_logits_signal_map.get(
                        seq.seq_id
                    ),
                )
                self._record_model_free_acceptance_route_accuracy(
                    drafted=len(draft_tokens),
                    accepted=num_accepted,
                    base_predictions=draft_acceptance_base_alpha_map.get(
                        seq.seq_id
                    ),
                    route_predictions=draft_acceptance_route_alpha_map.get(
                        seq.seq_id
                    ),
                    signal_mask=draft_acceptance_route_signal_map.get(
                        seq.seq_id
                    ),
                )
                self._record_model_free_acceptance_expert_accuracy(
                    drafted=len(draft_tokens),
                    accepted=num_accepted,
                    online_predictions=(
                        draft_acceptance_online_alpha_map.get(seq.seq_id)
                    ),
                    logits_predictions=(
                        draft_acceptance_logits_alpha_map.get(seq.seq_id)
                    ),
                    logits_signal_mask=(
                        draft_acceptance_logits_signal_map.get(seq.seq_id)
                    ),
                    route_predictions=(
                        draft_acceptance_route_alpha_map.get(seq.seq_id)
                    ),
                    route_signal_mask=(
                        draft_acceptance_route_signal_map.get(seq.seq_id)
                    ),
                )
                self._record_model_free_online_acceptance(
                    len(draft_tokens),
                    num_accepted,
                    draft_alpha_map.get(seq.seq_id),
                )

            # Keep accepted draft prefix in KV, then append one verify token in token list.
            keep_after_start = num_accepted
            max_tokens = getattr(seq, "max_tokens", None)
            if max_tokens is not None:
                start_completion = seq._draft_start_num_tokens - seq.num_prompt_tokens
                remaining_budget = max_tokens - start_completion
                keep_after_start = max(0, min(keep_after_start, remaining_budget - 1))

            verify_trace_len = int(verify_result.size(0)) if isinstance(verify_result, torch.Tensor) else len(verify_result)
            if verify_trace_len == 0:
                seq.finish_draft()
                self._maybe_mark_finished(seq)
                final_token_ids.append(seq.last_token)
                seq.num_cached_tokens = original_cached_tokens[seq.seq_id]
                continue

            # Deterministic acceptors return traces; sampling acceptors return a sampled token.
            if return_logits:
                next_token = int(accept_result["next_token"])
            else:
                next_pos = min(keep_after_start, verify_trace_len - 1)
                next_token = verify_result[next_pos]

            # An accepted EOS can occur inside the draft prefix, not only in
            # the final verify token. Commit only through that EOS; rejected
            # draft tokens must never terminate the request. Keep the existing
            # acceptance fields as verification statistics, and expose actual
            # emitted-token counts separately for variable-length accounting.
            committed_draft_tokens = keep_after_start
            emitted_bonus_tokens = 1
            eos = getattr(self.scheduler, "eos", -1)
            honor_eos = not getattr(seq, "ignore_eos", False)
            if honor_eos:
                try:
                    eos_position = draft_tokens.index(eos, 0, keep_after_start)
                except ValueError:
                    pass
                else:
                    committed_draft_tokens = eos_position + 1
                    emitted_bonus_tokens = 0
            eos_terminated = honor_eos and (
                emitted_bonus_tokens == 0 or int(next_token) == eos
            )

            for seq_trace in step_trace["sequences"]:
                if seq_trace["seq_id"] == int(seq.seq_id):
                    seq_trace["drafted_tokens"] = int(len(draft_tokens))
                    seq_trace["verify_trace_len"] = int(verify_trace_len)
                    seq_trace["accepted_draft_tokens"] = int(keep_after_start)
                    seq_trace["committed_draft_tokens"] = int(committed_draft_tokens)
                    seq_trace["emitted_bonus_tokens"] = int(emitted_bonus_tokens)
                    seq_trace["emitted_tokens"] = int(committed_draft_tokens + emitted_bonus_tokens)
                    seq_trace["eos_terminated"] = bool(eos_terminated)
                    seq_trace["next_token"] = int(next_token)
                    seq_trace["acceptance_mode"] = str(accept_result.get("mode", self.acceptance_strategy_name))
                    seq_trace["rejected"] = bool(accept_result.get("rejected", keep_after_start < len(draft_tokens)))
                    reject_position = accept_result.get("reject_position")
                    seq_trace["reject_position"] = int(reject_position) if reject_position is not None else None
                    predicted_alpha = draft_alpha_map.get(seq.seq_id)
                    if predicted_alpha:
                        seq_trace["predicted_alpha"] = list(predicted_alpha)
                    acceptance_online_alpha = (
                        draft_acceptance_online_alpha_map.get(seq.seq_id)
                    )
                    if acceptance_online_alpha:
                        seq_trace["model_free_acceptance_online_alpha"] = list(
                            acceptance_online_alpha
                        )
                    acceptance_logits_alpha = (
                        draft_acceptance_logits_alpha_map.get(seq.seq_id)
                    )
                    if acceptance_logits_alpha:
                        seq_trace["model_free_acceptance_logits_alpha"] = list(
                            acceptance_logits_alpha
                        )
                    acceptance_logits_gate = (
                        draft_acceptance_logits_gate_map.get(seq.seq_id)
                    )
                    if acceptance_logits_gate:
                        seq_trace[
                            "model_free_acceptance_logits_accuracy_gate"
                        ] = list(acceptance_logits_gate)
                    acceptance_base_alpha = (
                        draft_acceptance_base_alpha_map.get(seq.seq_id)
                    )
                    if acceptance_base_alpha:
                        seq_trace["model_free_acceptance_base_alpha"] = list(
                            acceptance_base_alpha
                        )
                    acceptance_route_alpha = (
                        draft_acceptance_route_alpha_map.get(seq.seq_id)
                    )
                    if acceptance_route_alpha:
                        seq_trace["model_free_acceptance_route_alpha"] = list(
                            acceptance_route_alpha
                        )
                    acceptance_route_gate = (
                        draft_acceptance_route_gate_map.get(seq.seq_id)
                    )
                    if acceptance_route_gate:
                        seq_trace[
                            "model_free_acceptance_route_accuracy_gate"
                        ] = list(acceptance_route_gate)
                    acceptance_route_signal = (
                        draft_acceptance_route_signal_map.get(seq.seq_id)
                    )
                    if acceptance_route_signal:
                        seq_trace["model_free_acceptance_route_signal"] = list(
                            acceptance_route_signal
                        )
                    acceptance_expert_weights = (
                        draft_acceptance_expert_weights_map.get(seq.seq_id)
                    )
                    if acceptance_expert_weights:
                        seq_trace[
                            "model_free_acceptance_expert_weights"
                        ] = deepcopy(acceptance_expert_weights)
                    calibrated_alpha = draft_calibrated_alpha_map.get(seq.seq_id)
                    if calibrated_alpha:
                        seq_trace["calibrated_alpha"] = list(calibrated_alpha)
                    entropy_lower_bound = draft_entropy_lower_bound_map.get(
                        seq.seq_id
                    )
                    if entropy_lower_bound:
                        seq_trace["model_free_entropy_lower_bound"] = list(
                            entropy_lower_bound
                        )
                    svip_entropy = draft_svip_entropy_map.get(seq.seq_id)
                    if svip_entropy:
                        seq_trace["model_free_entropy"] = list(svip_entropy)
                    svip_base_alpha = draft_svip_base_alpha_map.get(seq.seq_id)
                    if svip_base_alpha:
                        seq_trace["model_free_svip_base_alpha"] = list(
                            svip_base_alpha
                        )
                    route_risk = draft_route_risk_map.get(seq.seq_id)
                    if route_risk:
                        seq_trace["model_free_route_risk"] = list(route_risk)
                    route_kl = draft_route_kl_map.get(seq.seq_id)
                    if route_kl:
                        seq_trace["model_free_route_kl"] = list(route_kl)
                    dynamic_c = draft_dynamic_c_map.get(seq.seq_id)
                    if dynamic_c:
                        seq_trace["model_free_dynamic_c"] = list(dynamic_c)
                    entropy_factor = draft_entropy_factor_map.get(seq.seq_id)
                    if entropy_factor:
                        seq_trace["model_free_entropy_factor"] = list(
                            entropy_factor
                        )
                    route_overlap = draft_route_overlap_map.get(seq.seq_id)
                    if route_overlap:
                        seq_trace["model_free_route_overlap"] = list(route_overlap)
                    route_factor = draft_route_factor_map.get(seq.seq_id)
                    if route_factor:
                        seq_trace["model_free_route_factor"] = list(route_factor)
                    runtime_route_cpu_ratio = (
                        draft_runtime_route_cpu_ratio_map.get(seq.seq_id)
                    )
                    if runtime_route_cpu_ratio:
                        seq_trace[
                            "model_free_runtime_route_weighted_cpu_ratio"
                        ] = list(
                            draft_runtime_route_weighted_cpu_ratio_map[
                                seq.seq_id
                            ]
                        )
                        seq_trace["model_free_runtime_route_cpu_ratio"] = list(
                            runtime_route_cpu_ratio
                        )
                        seq_trace[
                            "model_free_runtime_route_unique_miss_ratio"
                        ] = list(
                            draft_runtime_route_unique_miss_ratio_map[
                                seq.seq_id
                            ]
                        )
                        seq_trace[
                            "model_free_runtime_route_unique_miss_count"
                        ] = list(
                            draft_runtime_route_unique_miss_count_map[
                                seq.seq_id
                            ]
                        )
                        seq_trace[
                            "model_free_runtime_route_signal_step"
                        ] = list(
                            draft_runtime_route_signal_step_map[seq.seq_id]
                        )
                        seq_trace[
                            "model_free_runtime_route_observation_step"
                        ] = list(
                            draft_runtime_route_observation_step_map[seq.seq_id]
                        )
                    online_alpha = draft_online_alpha_map.get(seq.seq_id)
                    if online_alpha:
                        seq_trace["model_free_online_alpha"] = list(
                            online_alpha
                        )
                    accept_probs = accept_result.get("accept_probs")
                    if accept_probs is not None:
                        seq_trace["accept_probs"] = [float(x) for x in accept_probs]
                    break

            self.scheduler.accept_draft_kv(seq, committed_draft_tokens)
            base_tokens = base_tokens_map[seq.seq_id]
            accepted_draft = draft_tokens[:committed_draft_tokens]
            seq.token_ids = base_tokens + accepted_draft + ([next_token] if emitted_bonus_tokens else [])
            seq.num_tokens = len(seq.token_ids)
            seq.last_token = seq.token_ids[-1]
            seq.finish_draft()
            seq.num_cached_tokens = original_cached_tokens[seq.seq_id]

            final_token_ids.append(seq.last_token)
            self._maybe_mark_finished(seq)
            self._profile["accepted_tokens_total"] += keep_after_start
            self._profile["committed_draft_tokens_total"] += committed_draft_tokens
            self._profile["emitted_bonus_tokens_total"] += emitted_bonus_tokens
            self._profile["emitted_tokens_total"] += committed_draft_tokens + emitted_bonus_tokens
            self._profile["draft_tokens_total"] += len(draft_tokens)
            if self.perfect_match_trace_enabled and perfect_match_outcome is None:
                perfect_match_outcome = {
                    "step_index": int(step_index),
                    "seq_id": int(seq.seq_id),
                    "drafted_tokens": int(len(draft_tokens)),
                    "accepted_draft_tokens": int(keep_after_start),
                    "rejected_tokens": int(max(0, len(draft_tokens) - keep_after_start)),
                    "verify_trace_len": int(verify_trace_len),
                }

        accept_ms = (perf_counter() - accept_t0) * 1000.0
        verify_accept_ready_ms = (perf_counter() - infer_t0) * 1000.0
        verify_history_cost_prediction_ms = self._tpot_verify_cost_ms(
            draft_steps_actual
        )
        verify_history_cost_observation_count = int(
            self._tpot_verify_observation_count_by_len.get(
                sum(verify_lengths),
                0,
            )
        )
        route_cost_snapshot = None
        if self.draft_tpot_model_free_route_cost_feature == "joint_work":
            route_cost_snapshot = self._model_free_causal_route_snapshot(
                seqs,
                weighted_cpu_ratio_map=draft_runtime_route_weighted_cpu_ratio_map,
                cpu_ratio_map=draft_runtime_route_cpu_ratio_map,
                unique_miss_ratio_map=draft_runtime_route_unique_miss_ratio_map,
                unique_miss_count_map=draft_runtime_route_unique_miss_count_map,
                signal_step_map=draft_runtime_route_signal_step_map,
                observation_step_map=draft_runtime_route_observation_step_map,
            )
            route_cost_proxy = (
                float(route_cost_snapshot["cpu_ratio"])
                if route_cost_snapshot is not None
                else None
            )
        else:
            route_cost_proxy = self._model_free_aligned_route_cost_proxy(
                seqs,
                draft_runtime_route_cpu_ratio_map,
                draft_runtime_route_signal_step_map,
                draft_runtime_route_observation_step_map,
            )
            if route_cost_proxy is not None:
                route_cost_snapshot = {
                    "cpu_ratio": route_cost_proxy,
                    "weighted_cpu_ratio": route_cost_proxy,
                    "unique_miss_ratio": 0.0,
                    "unique_miss_count": 0.0,
                    "reroute_overlap": 1.0,
                    "signal_age": 0.0,
                }
        route_cost_shadow = None
        if route_cost_snapshot is not None:
            route_cost_shadow = self._model_free_route_cost_prediction(
                snapshot=route_cost_snapshot,
                base_prediction_ms=verify_history_cost_prediction_ms,
                verify_tokens=sum(verify_lengths),
            )
            route_cost_shadow["accuracy_gate_before_outcome"] = int(
                bool(
                    route_cost_shadow.get(
                        "accuracy_gate",
                        self._model_free_route_cost_accuracy_gate(),
                    )
                )
            )
            if self.draft_tpot_model_free_route_cost_feature == "joint_work":
                self._record_model_free_joint_route_cost(
                    snapshot=route_cost_snapshot,
                    base_prediction_ms=verify_history_cost_prediction_ms,
                    verify_tokens=sum(verify_lengths),
                    outcome_ms=verify_accept_ready_ms,
                    preupdate_prediction_ms=float(
                        route_cost_shadow["prediction_ms"]
                    ),
                )
            else:
                self._record_model_free_route_cost_accuracy(
                    base_prediction_ms=verify_history_cost_prediction_ms,
                    shadow_prediction_ms=float(
                        route_cost_shadow["prediction_ms"]
                    ),
                    outcome_ms=verify_accept_ready_ms,
                )
                self._record_model_free_route_cost(
                    route_cost_proxy,
                    verify_accept_ready_ms - verify_history_cost_prediction_ms,
                    verify_tokens=sum(verify_lengths),
                )
            route_cost_shadow["accuracy_gate_after_outcome"] = int(
                self._model_free_route_cost_ensemble.accuracy_gate(
                    sum(verify_lengths)
                )
                if self.draft_tpot_model_free_route_cost_feature == "joint_work"
                else self._model_free_route_cost_accuracy_gate()
            )
        self._record_tpot_verify_cost(sum(verify_lengths), verify_accept_ready_ms)
        self._profile["accept_ms"] += accept_ms
        self._profile["verify_accept_ready_ms"] += verify_accept_ready_ms

        if self.perfect_match_trace_enabled and perfect_match_outcome is not None:
            self.model_runner.call(
                "record_spec_acceptance_for_perfect_match",
                perfect_match_outcome,
            )

        finished_ids = [
            int(seq.seq_id)
            for seq in seqs
            if getattr(seq, "status", None) == SequenceStatus.FINISHED
        ]
        if finished_ids:
            self.model_runner.call("forget_acceptance_state", finished_ids)

        step_dt_ms = (perf_counter() - step_t0) * 1000.0
        self._profile["spec_step_ms"] += step_dt_ms
        step_trace["step_ms"] = step_dt_ms
        step_trace["draft_steps_actual"] = int(draft_steps_actual)
        step_trace["draft_stop_policy"] = self.draft_stop_policy
        step_trace["verify_call_index"] = int(verify_call_index)
        step_trace["verify_token_count"] = int(sum(verify_lengths))
        step_trace["verify_model_call_ms"] = float(infer_ms)
        step_trace["verify_accept_ms"] = float(accept_ms)
        step_trace["verify_accept_ready_ms"] = float(verify_accept_ready_ms)
        step_trace["draft_total_ms"] = float(draft_total_ms)
        step_trace["verify_prefetch_call_ms"] = float(
            verify_prefetch_call_ms
        )
        step_trace["draft_call_ms"] = list(draft_call_ms_series)
        step_trace["draft_cost_prediction_ms"] = list(
            draft_cost_prediction_ms_series
        )
        step_trace["draft_cost_prediction_observation_count"] = list(
            draft_cost_prediction_observation_count_series
        )
        step_trace["verify_history_cost_prediction_ms"] = float(
            verify_history_cost_prediction_ms
        )
        step_trace["verify_history_cost_prediction_error_ms"] = float(
            verify_history_cost_prediction_ms - verify_accept_ready_ms
        )
        step_trace["verify_history_cost_prediction_abs_error_ms"] = abs(
            float(verify_history_cost_prediction_ms - verify_accept_ready_ms)
        )
        step_trace["verify_history_cost_observation_count"] = int(
            verify_history_cost_observation_count
        )
        if route_cost_shadow is not None:
            step_trace["model_free_route_cost_proxy"] = float(
                route_cost_shadow["proxy"]
            )
            step_trace["model_free_route_cost_feature"] = float(
                route_cost_shadow["feature"]
            )
            step_trace["model_free_route_cost_feature_mode"] = str(
                route_cost_shadow["feature_mode"]
            )
            step_trace["model_free_route_cost_verify_tokens"] = int(
                route_cost_shadow["verify_tokens"]
            )
            step_trace["model_free_route_cost_base_prediction_ms"] = float(
                route_cost_shadow["base_prediction_ms"]
            )
            step_trace["model_free_route_cost_shadow_correction_ms"] = float(
                route_cost_shadow["correction_ms"]
            )
            step_trace[
                "model_free_route_cost_shadow_intercept_ms"
            ] = float(route_cost_shadow["intercept_correction_ms"])
            step_trace["model_free_route_cost_shadow_route_ms"] = float(
                route_cost_shadow["route_correction_ms"]
            )
            step_trace["model_free_route_cost_shadow_prediction_ms"] = float(
                route_cost_shadow["prediction_ms"]
            )
            step_trace["model_free_route_cost_slope_ms_per_ratio"] = float(
                route_cost_shadow["slope_ms_per_ratio"]
            )
            step_trace["model_free_route_cost_slope_ms_per_feature"] = float(
                route_cost_shadow["slope_ms_per_feature"]
            )
            step_trace["model_free_route_cost_observation_count"] = int(
                route_cost_shadow["observation_count"]
            )
            step_trace[
                "model_free_route_cost_accuracy_gate_before_outcome"
            ] = bool(route_cost_shadow["accuracy_gate_before_outcome"])
            step_trace[
                "model_free_route_cost_accuracy_gate_after_outcome"
            ] = bool(route_cost_shadow["accuracy_gate_after_outcome"])
            step_trace["model_free_route_cost_loss_count"] = int(
                self._model_free_route_cost_loss_count
            )
            for source_key, trace_key in (
                ("snapshot", "model_free_route_cost_snapshot"),
                ("ensemble_features", "model_free_route_cost_ensemble_features"),
                ("ensemble_weights", "model_free_route_cost_ensemble_weights"),
                (
                    "ensemble_predictions_ms",
                    "model_free_route_cost_ensemble_predictions_ms",
                ),
            ):
                if source_key in route_cost_shadow:
                    step_trace[trace_key] = dict(
                        route_cost_shadow[source_key]
                    )
        if verify_cost_prediction_series:
            step_trace["verify_cost_predictions"] = deepcopy(
                verify_cost_prediction_series
            )
            last_prediction_row = verify_cost_prediction_series[-1]
            step_trace["verify_cost_last_prediction_ms"] = float(
                last_prediction_row["verify_cost_prediction_ms"]
            )
            step_trace["verify_cost_last_prediction_candidate_len"] = int(
                last_prediction_row["verify_cost_candidate_len"]
            )
            realized_prediction = next(
                (
                    row
                    for row in reversed(verify_cost_prediction_series)
                    if int(row["verify_cost_candidate_len"])
                    == int(draft_steps_actual)
                ),
                None,
            )
            if realized_prediction is not None:
                prediction_ms = float(
                    realized_prediction["verify_cost_prediction_ms"]
                )
                step_trace["verify_cost_prediction_ms"] = prediction_ms
                step_trace["verify_cost_prediction_error_ms"] = (
                    prediction_ms - float(verify_accept_ready_ms)
                )
                step_trace["verify_cost_prediction_abs_error_ms"] = abs(
                    prediction_ms - float(verify_accept_ready_ms)
                )
        if tpot_series:
            step_trace["draft_tpot"] = list(tpot_series)
            step_trace["draft_tpot_costs"] = list(tpot_cost_series)
            step_trace["draft_tpot_cost_model"] = self.draft_tpot_cost_model
            step_trace["draft_tpot_stop_rule"] = self.draft_tpot_stop_rule
            step_trace["draft_tpot_model_free_route_cost_mode"] = (
                self.draft_tpot_model_free_route_cost_mode
            )
            step_trace["draft_tpot_verify_model_mode"] = (
                self.draft_tpot_verify_model_mode
            )
            if self._alpha_calibration is not None:
                step_trace["draft_tpot_alpha_calibration_id"] = (
                    self._alpha_calibration.calibration_id
                )
        self._step_traces.append(step_trace)

        return final_token_ids

    def _maybe_mark_finished(self, seq):
        eos = getattr(self.scheduler, "eos", -1)
        ignore_eos = getattr(seq, "ignore_eos", False)
        max_tokens = getattr(seq, "max_tokens", None)
        num_completion_tokens = getattr(seq, "num_completion_tokens", 0)

        reached_eos = (not ignore_eos) and seq.last_token == eos
        reached_max = (max_tokens is not None) and (num_completion_tokens >= max_tokens)
        if reached_eos or reached_max:
            seq.status = SequenceStatus.FINISHED
            if hasattr(self.scheduler, "block_manager"):
                self.scheduler.block_manager.deallocate(seq)
            if hasattr(self.scheduler, "running") and seq in self.scheduler.running:
                self.scheduler.running.remove(seq)
