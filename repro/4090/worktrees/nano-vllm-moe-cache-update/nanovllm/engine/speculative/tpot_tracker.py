"""TPOT cost tracking for SpeculativeEngine (mixin + module helpers).

Extracted verbatim from engine/speculative/spec_engine.py in the 2026-08
structural refactor: expected-TPOT math, alpha calibration, EWMA cost
bookkeeping, draft-step budgeting, and verify bucket boundaries used by
the dynamic stop policy.
"""
def expected_tpot_ms(step_alphas, num_seqs: int, td_ms: float, tv_ms: float) -> float:
    """Expected per-output-token latency (TPOT) for a batched draft of length k.

    ``step_alphas`` is a list over the k draft steps; each element is a list of
    per-sequence acceptance estimates (length ``num_seqs``). For one sequence the
    expected accepted length is the cumulative-product sum
    ``acc_len = sum_i prod_{j<=i} e_j`` (a draft token lands only if every earlier
    token in the run was accepted). The batch produces ``acc_len_s + 1`` tokens per
    sequence per spec iteration (the ``+1`` is the guaranteed verify token), at a
    cost of ``k * td + tv``::

        T(k) = (k * td_ms + tv_ms) / sum_s (acc_len_s + 1)

    With ``k == 0`` this is the no-draft baseline ``tv_ms / num_seqs``.
    """
    if num_seqs <= 0:
        return float("inf")
    k = len(step_alphas)
    cumprod = [1.0] * num_seqs
    acc_len_sum = 0.0
    for alphas in step_alphas:
        for s in range(num_seqs):
            cumprod[s] *= float(alphas[s])
            acc_len_sum += cumprod[s]
    denom = acc_len_sum + num_seqs
    return (k * td_ms + tv_ms) / denom


def expected_output_tokens(step_alphas, num_seqs: int) -> float:
    """Expected output count for one speculative round."""
    if num_seqs <= 0:
        return 0.0
    cumprod = [1.0] * int(num_seqs)
    accepted = 0.0
    for alphas in step_alphas:
        for seq_idx in range(int(num_seqs)):
            alpha = min(1.0, max(0.0, float(alphas[seq_idx])))
            cumprod[seq_idx] *= alpha
            accepted += cumprod[seq_idx]
    return accepted + float(num_seqs)



class TpotTrackerMixin:
    def _calibrate_tpot_alpha(self, alpha: float) -> float:
        if self._alpha_calibration is None:
            return min(1.0, max(0.0, float(alpha)))
        return self._alpha_calibration.calibrate(alpha)


    def _update_ema(self, current: float | None, value: float) -> float:
        alpha = min(1.0, max(1e-6, self.draft_tpot_history_alpha))
        value = float(value)
        return value if current is None else (1.0 - alpha) * float(current) + alpha * value

    def _record_tpot_draft_cost(self, draft_ms: float) -> None:
        if self.draft_tpot_cost_model != "history":
            return
        value = max(0.0, float(draft_ms))
        if getattr(self, "_tpot_system_cost_warmup_active", False):
            self._tpot_system_draft_samples.append(value)
        previous = self._tpot_draft_ms_ema
        if previous is not None:
            prediction_residual = value - float(previous)
            underprediction_error = max(0.0, value - float(previous))
            self._tpot_draft_error_ema = self._update_ema(
                self._tpot_draft_error_ema,
                abs(value - float(previous)),
            )
            self._tpot_draft_underprediction_error_ema = self._update_ema(
                self._tpot_draft_underprediction_error_ema,
                underprediction_error,
            )
            self._tpot_draft_prediction_bias_ema = self._update_ema(
                self._tpot_draft_prediction_bias_ema,
                prediction_residual,
            )
        self._tpot_draft_ms_ema = self._update_ema(previous, value)
        self._tpot_draft_observation_count += 1

    def _record_tpot_verify_cost(self, verify_tokens: int, verify_ms: float) -> None:
        if self.draft_tpot_cost_model != "history":
            return
        verify_tokens = max(1, int(verify_tokens))
        verify_ms = max(0.0, float(verify_ms))
        warmup_target = getattr(self, "_tpot_system_cost_warmup_target", None)
        if (
            bool(getattr(self, "_tpot_system_cost_warmup_active", False))
            and warmup_target == verify_tokens
        ):
            # Disarm immediately: a generation can contain tail rounds whose
            # shape happens to match the target again.  Each repetition should
            # contribute exactly one independent request-level observation.
            self._tpot_system_cost_warmup_target = None
            seen = self._tpot_system_verify_seen_by_len.get(
                verify_tokens, 0
            ) + 1
            self._tpot_system_verify_seen_by_len[verify_tokens] = seen
            if seen > 1:
                system_previous = self._tpot_system_verify_ms_by_len.get(
                    verify_tokens
                )
                if system_previous is not None:
                    system_prediction_residual = (
                        verify_ms - float(system_previous)
                    )
                    system_underprediction_error = max(
                        0.0, verify_ms - float(system_previous)
                    )
                    self._tpot_system_verify_error_by_len[verify_tokens] = (
                        self._update_ema(
                            self._tpot_system_verify_error_by_len.get(
                                verify_tokens
                            ),
                            abs(verify_ms - float(system_previous)),
                        )
                    )
                    self._tpot_system_verify_underprediction_error_by_len[
                        verify_tokens
                    ] = self._update_ema(
                        self._tpot_system_verify_underprediction_error_by_len.get(
                            verify_tokens
                        ),
                        system_underprediction_error,
                    )
                    self._tpot_system_verify_prediction_bias_by_len[
                        verify_tokens
                    ] = self._update_ema(
                        self._tpot_system_verify_prediction_bias_by_len.get(
                            verify_tokens
                        ),
                        system_prediction_residual,
                    )
                self._tpot_system_verify_ms_by_len[verify_tokens] = (
                    self._update_ema(system_previous, verify_ms)
                )
                self._tpot_system_verify_observation_count_by_len[
                    verify_tokens
                ] = self._tpot_system_verify_observation_count_by_len.get(
                    verify_tokens, 0
                ) + 1
        previous = self._tpot_verify_ms_ema
        if previous is not None:
            prediction_residual = verify_ms - float(previous)
            underprediction_error = max(0.0, verify_ms - float(previous))
            self._tpot_verify_error_ema = self._update_ema(
                self._tpot_verify_error_ema,
                abs(verify_ms - float(previous)),
            )
            self._tpot_verify_underprediction_error_ema = self._update_ema(
                self._tpot_verify_underprediction_error_ema,
                underprediction_error,
            )
            self._tpot_verify_prediction_bias_ema = self._update_ema(
                self._tpot_verify_prediction_bias_ema,
                prediction_residual,
            )
        self._tpot_verify_ms_ema = self._update_ema(previous, verify_ms)
        self._tpot_verify_observation_count += 1
        previous_by_len = self._tpot_verify_ms_by_len.get(verify_tokens)
        if previous_by_len is not None:
            prediction_residual_by_len = verify_ms - float(previous_by_len)
            underprediction_error_by_len = max(
                0.0, verify_ms - float(previous_by_len)
            )
            self._tpot_verify_error_by_len[verify_tokens] = self._update_ema(
                self._tpot_verify_error_by_len.get(verify_tokens),
                abs(verify_ms - float(previous_by_len)),
            )
            self._tpot_verify_underprediction_error_by_len[verify_tokens] = (
                self._update_ema(
                    self._tpot_verify_underprediction_error_by_len.get(
                        verify_tokens
                    ),
                    underprediction_error_by_len,
                )
            )
            self._tpot_verify_prediction_bias_by_len[verify_tokens] = (
                self._update_ema(
                    self._tpot_verify_prediction_bias_by_len.get(
                        verify_tokens
                    ),
                    prediction_residual_by_len,
                )
            )
        self._tpot_verify_ms_by_len[verify_tokens] = self._update_ema(
            previous_by_len,
            verify_ms,
        )
        self._tpot_verify_observation_count_by_len[verify_tokens] = (
            self._tpot_verify_observation_count_by_len.get(verify_tokens, 0)
            + 1
        )

    def _tpot_draft_cost_ms(self) -> float:
        if self.draft_tpot_cost_model == "history" and self._tpot_draft_ms_ema is not None:
            return max(1e-6, float(self._tpot_draft_ms_ema))
        if getattr(self, "_tpot_system_draft_ms", None) is not None:
            return max(1e-6, float(self._tpot_system_draft_ms))
        return max(1e-6, self.draft_tpot_td_ms)

    def _tpot_draft_cost_uncertainty_ms(self) -> float:
        """Uncertainty of the online mean draft cost for one draft step.

        Absolute and rectified-underprediction EMAs remain component-accuracy
        metrics.  The action uses only persistent positive signed bias: random
        residual variance must not tax every decision, and overprediction is
        already conservative.  The effective sample size is capped by the EWMA
        memory so the estimate stays responsive when hardware load changes.
        """
        if self.draft_tpot_cost_model != "history":
            return 0.0
        return self._tpot_mean_uncertainty_ms(
            max(0.0, float(self._tpot_draft_prediction_bias_ema or 0.0)),
            self._tpot_draft_observation_count,
        )

    def _tpot_effective_observation_count(self, count: int) -> float:
        """Return finite-memory sample size for the configured cost EWMA."""
        count = max(0, int(count))
        if count <= 0:
            return 0.0
        alpha = min(1.0, max(1e-6, float(self.draft_tpot_history_alpha)))
        ewma_limit = (2.0 - alpha) / alpha
        return min(float(count), ewma_limit)

    def _tpot_mean_uncertainty_ms(
        self,
        risk_ms: float | None,
        observation_count: int,
    ) -> float:
        effective_count = self._tpot_effective_observation_count(
            observation_count
        )
        if effective_count <= 0.0:
            return max(0.0, float(risk_ms or 0.0))
        uncertainty = max(0.0, float(risk_ms or 0.0)) / (
            effective_count ** 0.5
        )
        if (
            getattr(self, "acceptance_model_free_source", "")
            == "online_guarded"
        ):
            # Warmup and a newly visited bucket initially have only one or two
            # residuals. Treating one noisy positive residual as a fully known
            # risk can collapse the controller to K=1 for an entire request.
            # Reuse the acceptance posterior's effective prior weight so this
            # confidence grows online without a model/GPU/cache-specific cap.
            prior_weight = max(
                0.0,
                float(
                    getattr(
                        self,
                        "acceptance_model_free_online_prior_weight",
                        0.0,
                    )
                ),
            )
            uncertainty *= effective_count / max(
                1.0, effective_count + prior_weight
            )
        return uncertainty

    def _tpot_verify_cost_ms(
        self,
        draft_len: int,
        predicted_verify_ms: float | None = None,
    ) -> float:
        if (
            self.draft_tpot_verify_model_mode == "active"
            and predicted_verify_ms is not None
        ):
            return max(1e-6, float(predicted_verify_ms))
        if self.draft_tpot_cost_model != "history":
            return max(1e-6, self.draft_tpot_tv_ms)
        verify_len = max(1, int(draft_len) + 1)
        request_observed = self._tpot_verify_ms_by_len.get(verify_len)
        system_observed = self._tpot_system_verify_ms_by_len.get(verify_len)
        observed = request_observed
        if request_observed is not None and system_observed is not None:
            # Treat the untimed bucket warmup as a system-local prior.  A lone
            # noisy request observation must not erase it, while normal online
            # observations naturally take over without a model/GPU constant.
            request_count = max(
                1,
                int(
                    self._tpot_verify_observation_count_by_len.get(
                        verify_len, 0
                    )
                ),
            )
            system_count = max(
                1,
                int(
                    self._tpot_system_verify_observation_count_by_len.get(
                        verify_len, 0
                    )
                ),
            )
            observed = (
                float(request_observed) * request_count
                + float(system_observed) * system_count
            ) / float(request_count + system_count)
        elif observed is None:
            observed = system_observed
        if observed is None:
            observed = self._tpot_verify_ms_ema
        base = float(observed) if observed is not None else self.draft_tpot_tv_ms
        if self.draft_tpot_verify_cost_floor_ms > 0.0:
            base = max(base, self.draft_tpot_verify_cost_floor_ms)
        # Short verify segments have worse CPU expert batching and expose more
        # graph-outside metadata work; model that as an additive opportunity cost.
        full_draft = max(0, int(self.max_draft_tokens))
        missing_draft = max(0, full_draft - int(draft_len))
        base += self.draft_tpot_short_verify_penalty_ms * float(missing_draft)
        return max(1e-6, base)

    def _tpot_verify_cost_uncertainty_ms(self, draft_len: int) -> float:
        """Online one-sided underprediction risk for a verify bucket.

        Overpredicting verify cost is already safe for draft-length selection,
        so only persistent positive signed bias is charged to the action.
        Absolute and rectified-underprediction errors remain available in
        profiles for component-accuracy evaluation.  An unseen bucket falls
        back to aggregate signed bias, keeping the model hardware/workload
        adaptive without a latency lookup table.
        """
        if self.draft_tpot_cost_model != "history":
            return 0.0
        verify_len = max(1, int(draft_len) + 1)
        request_error = self._tpot_verify_prediction_bias_by_len.get(
            verify_len
        )
        request_count = int(
            self._tpot_verify_observation_count_by_len.get(verify_len, 0)
        )
        system_error = self._tpot_system_verify_prediction_bias_by_len.get(
            verify_len
        )
        system_count = int(
            self._tpot_system_verify_observation_count_by_len.get(verify_len, 0)
        )
        if request_error is not None and system_error is not None:
            total_count = request_count + system_count
            error = max(
                0.0,
                (
                    float(request_error) * request_count
                    + float(system_error) * system_count
                )
                / max(1, total_count),
            )
            return self._tpot_mean_uncertainty_ms(error, total_count)
        if request_error is not None:
            return self._tpot_mean_uncertainty_ms(
                max(0.0, float(request_error)), request_count
            )
        if system_error is not None:
            return self._tpot_mean_uncertainty_ms(
                max(0.0, float(system_error)), system_count
            )
        return self._tpot_mean_uncertainty_ms(
            max(0.0, float(self._tpot_verify_prediction_bias_ema or 0.0)),
            self._tpot_verify_observation_count,
        )

    def _tpot_has_verify_cost_for_draft_len(self, draft_len: int) -> bool:
        verify_len = max(1, int(draft_len) + 1)
        return bool(
            verify_len in self._tpot_verify_ms_by_len
            or verify_len in self._tpot_system_verify_ms_by_len
        )

    def _expected_tpot_ms_for_len(
        self,
        step_alphas,
        num_seqs: int,
        draft_len: int,
        predicted_verify_ms: float | None = None,
    ) -> float:
        return expected_tpot_ms(
            step_alphas,
            num_seqs,
            self._tpot_draft_cost_ms(),
            self._tpot_verify_cost_ms(draft_len, predicted_verify_ms),
        )

    def _transfer_aware_may_decide(self, candidate_len: int, draft_steps: int) -> bool:
        """One-step decisions run from min_steps through Kmax-1.

        Kmax always drafts.  min_steps is the first length that may stop.
        """
        min_k = max(1, int(self.draft_tpot_min_steps))
        return min_k <= int(candidate_len) < int(draft_steps)

    def _budget_draft_steps(self, seqs) -> int:
        limits = [self.max_draft_tokens]
        for seq in seqs:
            max_tokens = getattr(seq, "max_tokens", None)
            if max_tokens is None:
                continue
            completion = seq.num_tokens - seq.num_prompt_tokens
            remaining = max_tokens - completion
            # Need one slot for verify-next token, so accepted draft max is remaining-1.
            limits.append(max(0, remaining - 1))
        return min(limits) if limits else self.max_draft_tokens

    def _tpot_bucket_boundaries(
        self,
        *,
        num_seqs: int,
        draft_steps: int,
    ) -> list[int]:
        """Return draft lengths that fill the configured verify graph buckets."""
        num_seqs = max(1, int(num_seqs))
        draft_steps = max(0, int(draft_steps))
        raw_buckets = getattr(self.config, "verify_cuda_graph_bucket_steps", ())
        boundaries = {
            int(bucket) // num_seqs - 1
            for bucket in raw_buckets
            if int(bucket) >= num_seqs
        }
        selected = sorted(
            value for value in boundaries if 1 <= value <= draft_steps
        )
        if not selected:
            selected = list(range(1, draft_steps + 1))
        elif draft_steps not in selected:
            selected.append(draft_steps)
        return selected
