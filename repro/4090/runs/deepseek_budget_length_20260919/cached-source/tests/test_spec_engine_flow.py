import unittest
from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.speculative.spec_engine import SpeculativeEngine


class _Seq:
    def __init__(self, seq_id: int, token_ids: list[int], temperature: float = 0.0, max_tokens: int = 16):
        self.seq_id = seq_id
        self.token_ids = list(token_ids)
        self.num_tokens = len(self.token_ids)
        self.num_cached_tokens = 0
        self.last_token = self.token_ids[-1]
        self._draft_start_num_tokens = self.num_tokens
        self.draft_token_ids = []
        self.is_drafting = False
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.num_prompt_tokens = len(token_ids)
        self.ignore_eos = False
        self.is_finished = False

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens:]

    def append_token(self, token_id: int):
        self.token_ids.append(token_id)
        self.num_tokens += 1
        self.last_token = token_id

    def start_draft(self):
        self._draft_start_num_tokens = self.num_tokens
        self.draft_token_ids = []
        self.is_drafting = True

    def append_draft_token(self, token_id: int):
        self.draft_token_ids.append(token_id)
        self.append_token(token_id)

    def rollback_tokens_to_draft_start(self):
        self.token_ids = self.token_ids[:self._draft_start_num_tokens]
        self.num_tokens = len(self.token_ids)
        self.last_token = self.token_ids[-1]

    def finish_draft(self):
        self.is_drafting = False
        self.draft_token_ids = []


class _DummyScheduler:
    def __init__(self):
        self.ops = []
        self.eos = -1
        self.running = []

    def start_draft_kv(self, seq):
        self.ops.append(("start", seq.seq_id))

    def append_draft_kv(self, seq):
        self.ops.append(("append", seq.seq_id))

    def rollback_draft_kv(self, seq):
        self.ops.append(("rollback", seq.seq_id))

    def accept_draft_kv(self, seq, num_accepted):
        self.ops.append(("accept", seq.seq_id, num_accepted))


class _DummyModelRunner:
    def __init__(self):
        self.draft_calls = 0
        self.verify_calls = 0
        self.last_verify_lengths = None
        self.wait_calls = 0

    def call(self, name, *args):
        if name == "run_draft":
            seqs = args[0]
            self.draft_calls += 1
            if self.draft_calls == 1:
                return [11 for _ in seqs], {"prefetch_step_id": 1}
            return [12 for _ in seqs], {"prefetch_step_id": 1}
        if name == "wait_prefetch_for_verify":
            self.wait_calls += 1
            return {"verify_prefetch_wait_ms": 0.1}
        if name == "run_verify":
            seqs = args[0]
            self.verify_calls += 1
            self.last_verify_lengths = list(args[1]) if len(args) > 1 else None
            return [[11, 12, 99] for _ in seqs]
        if name == "forget_acceptance_state":
            return None
        raise RuntimeError(name)


class _TpotModelRunner(_DummyModelRunner):
    def __init__(
        self,
        *,
        alpha: float,
        include_lookahead: bool,
        route_factor: float = 1.0,
        runtime_route_factor: float | None = None,
        svip_base_alpha: float | None = None,
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.route_factor = float(route_factor)
        self.runtime_route_factor = runtime_route_factor
        self.svip_base_alpha = svip_base_alpha
        self.include_lookahead = bool(include_lookahead)
        self.verify_cost_controls = []
        self.verify_cost_lookahead_tokens = []
        self.start_verify_cost_controls = []
        self.acceptance_controls = []

    def call(self, name, *args):
        if name == "start_verify_cost_round":
            self.start_verify_cost_controls.append(
                bool(args[1]) if len(args) > 1 else True
            )
            return {"verify_cost_prediction_ms": 80.0}
        if name == "run_draft":
            seqs = args[0]
            self.draft_calls += 1
            observe_verify_cost = bool(args[2]) if len(args) > 2 else True
            predict_verify_cost = bool(args[3]) if len(args) > 3 else True
            self.verify_cost_controls.append(
                (observe_verify_cost, predict_verify_cost)
            )
            self.verify_cost_lookahead_tokens.append(
                args[4] if len(args) > 4 else None
            )
            collect_acceptance = bool(args[6]) if len(args) > 6 else True
            self.acceptance_controls.append(collect_acceptance)
            state = {
                "prefetch_step_id": self.draft_calls,
                "model_free_runtime_route_cpu_ratio": 0.25,
                "model_free_runtime_route_unique_miss_ratio": 0.5,
                "model_free_runtime_route_unique_miss_count": 4.0,
                "model_free_runtime_route_signal_step": self.draft_calls - 1,
            }
            if self.runtime_route_factor is not None:
                state["model_free_runtime_route_factor"] = float(
                    self.runtime_route_factor
                )
            if collect_acceptance:
                state["acceptance_alpha"] = [self.alpha for _ in seqs]
                state["acceptance_model_free_entropy_lower_bound"] = [
                    self.alpha for _ in seqs
                ]
                state["acceptance_model_free_route_overlap"] = [
                    self.route_factor for _ in seqs
                ]
                state["acceptance_model_free_route_factor"] = [
                    self.route_factor for _ in seqs
                ]
                if self.svip_base_alpha is not None:
                    state["acceptance_model_free_svip_base_alpha"] = [
                        float(self.svip_base_alpha) for _ in seqs
                    ]
            if predict_verify_cost:
                state["verify_cost_prediction_ms"] = 80.0
            if self.include_lookahead and predict_verify_cost:
                state["verify_cost_lookahead_prediction_ms"] = 200.0
            return [10 + self.draft_calls for _ in seqs], state
        return super().call(name, *args)


class _LowInitialTpotModelRunner(_TpotModelRunner):
    def call(self, name, *args):
        if name == "start_verify_cost_round":
            self.start_verify_cost_controls.append(
                bool(args[1]) if len(args) > 1 else True
            )
            return {"verify_cost_prediction_ms": 10.0}
        result = super().call(name, *args)
        if name == "run_draft" and isinstance(result, tuple):
            result[1]["verify_cost_lookahead_prediction_ms"] = 80.0
        return result


class _SamplingModelRunner:
    def __init__(self):
        self.calls = []

    def call(self, name, *args):
        self.calls.append((name, args))
        if name == "run":
            raise AssertionError("standard_sampling should not fall back to baseline sampling")
        if name == "run_draft":
            seqs = args[0]
            return_logits = bool(args[1]) if len(args) > 1 else False
            self.assert_return_logits = return_logits
            logits = torch.full((len(seqs), 16), -1000.0)
            logits[:, 11] = 0.0
            return [11 for _ in seqs], {"prefetch_step_id": 3}, logits
        if name == "wait_prefetch_for_verify":
            return {"verify_prefetch_wait_ms": 0.0}
        if name == "run_verify":
            seqs = args[0]
            return_logits = bool(args[2]) if len(args) > 2 else False
            self.assert_verify_return_logits = return_logits
            logits = torch.full((2, 16), -1000.0)
            logits[0, 11] = 0.0
            logits[1, 13] = 0.0
            return [logits for _ in seqs]
        raise RuntimeError(name)


class _SamplingLegacyDraftTupleModelRunner(_SamplingModelRunner):
    def call(self, name, *args):
        result = super().call(name, *args)
        if name == "run_draft":
            token_ids, _prefetch_state, logits = result
            return token_ids, logits
        return result


class _SamplingTpotModelRunner(_SamplingModelRunner):
    def __init__(self):
        super().__init__()
        self.draft_calls = 0

    def call(self, name, *args):
        if name == "start_verify_cost_round":
            return {"verify_cost_prediction_ms": 80.0}
        if name == "run_draft":
            seqs = args[0]
            self.draft_calls += 1
            logits = torch.full((len(seqs), 16), -1000.0)
            logits[:, 11] = 0.0
            return [11 for _ in seqs], {
                "prefetch_step_id": self.draft_calls,
                "acceptance_alpha": [0.9 for _ in seqs],
                "verify_cost_prediction_ms": 80.0,
                "verify_cost_lookahead_prediction_ms": 200.0,
            }, logits
        return super().call(name, *args)


class _TransferAwareTpotModelRunner(_DummyModelRunner):
    def __init__(self, *, state_complete=True, next_ms=500.0, error_ms=0.0):
        super().__init__()
        self.state_complete = bool(state_complete)
        self.next_ms = float(next_ms)
        self.error_ms = float(error_ms)
        self.controls = []
        self.next_draft_ms = []

    def call(self, name, *args):
        if name == "start_verify_cost_round":
            return None
        if name == "run_draft":
            seqs = args[0]
            self.draft_calls += 1
            predict = bool(args[3]) if len(args) > 3 else True
            self.controls.append(predict)
            self.next_draft_ms.append(args[5] if len(args) > 5 else None)
            state = {
                "prefetch_step_id": self.draft_calls,
                "acceptance_alpha": [0.9 for _ in seqs],
            }
            if predict:
                state.update(
                    {
                        "verify_cost_prediction_ms": 10.0,
                        "verify_cost_error_p90_ms": self.error_ms,
                        "verify_cost_lookahead_prediction_ms": self.next_ms,
                        "verify_cost_lookahead_error_p90_ms": self.error_ms,
                        "verify_cost_state_complete": self.state_complete,
                    }
                )
            return [10 + self.draft_calls for _ in seqs], state
        return super().call(name, *args)


class TestSpecEngineFlow(unittest.TestCase):
    def test_model_free_route_cost_shadow_learns_monotone_online_slope(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(max_draft_tokens=6),
        )
        for proxy, residual in ((0.2, -2.0), (0.4, 0.0), (0.6, 2.0)):
            engine._record_model_free_route_cost(proxy, residual)

        prediction = engine._model_free_route_cost_shadow(0.8, 10.0)

        assert prediction["observation_count"] == 3
        assert prediction["slope_ms_per_ratio"] > 0.0
        assert prediction["correction_ms"] > 0.0
        assert prediction["prediction_ms"] > 10.0

    def test_model_free_route_cost_shadow_rejects_negative_slope(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(max_draft_tokens=6),
        )
        engine._record_model_free_route_cost(0.2, 2.0)
        engine._record_model_free_route_cost(0.8, -2.0)

        prediction = engine._model_free_route_cost_shadow(1.0, 10.0)

        assert prediction["slope_ms_per_ratio"] == 0.0
        assert prediction["correction_ms"] == 0.0
        assert prediction["prediction_ms"] == 10.0

    def test_model_free_route_cost_token_work_scales_with_verify_shape(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(
                max_draft_tokens=9,
                draft_tpot_model_free_route_cost_feature="token_work",
                acceptance_model_free_online_prior_weight=0.0,
            ),
        )
        for proxy, residual in ((0.2, -1.0), (0.4, 0.0), (0.6, 1.0)):
            engine._record_model_free_route_cost(
                proxy,
                residual,
                verify_tokens=5,
            )

        short = engine._model_free_route_cost_shadow(
            0.5,
            10.0,
            verify_tokens=5,
        )
        long = engine._model_free_route_cost_shadow(
            0.5,
            10.0,
            verify_tokens=10,
        )

        assert short["feature_mode"] == "token_work"
        assert short["feature"] == pytest.approx(2.5)
        assert long["feature"] == pytest.approx(5.0)
        assert long["correction_ms"] > short["correction_ms"]
        assert long["slope_ms_per_ratio"] == pytest.approx(
            long["slope_ms_per_feature"] * 10
        )

    def test_model_free_route_cost_ratio_is_length_independent(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(
                max_draft_tokens=9,
                draft_tpot_model_free_route_cost_feature="ratio",
            ),
        )
        engine._record_model_free_route_cost(0.2, -1.0)
        engine._record_model_free_route_cost(0.8, 1.0)

        short = engine._model_free_route_cost_shadow(
            0.6,
            10.0,
            verify_tokens=5,
        )
        long = engine._model_free_route_cost_shadow(
            0.6,
            10.0,
            verify_tokens=10,
        )

        assert short["feature_mode"] == "ratio"
        assert short["feature"] == pytest.approx(0.6)
        assert long["feature"] == pytest.approx(0.6)
        assert long["correction_ms"] == pytest.approx(
            short["correction_ms"]
        )

    def test_model_free_route_cost_accuracy_gate_selects_lower_mae_expert(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(max_draft_tokens=6),
        )
        assert engine._model_free_route_cost_accuracy_gate() is False

        engine._record_model_free_route_cost_accuracy(
            base_prediction_ms=10.0,
            shadow_prediction_ms=12.0,
            outcome_ms=12.0,
        )
        assert engine._model_free_route_cost_accuracy_gate() is True

        engine._record_model_free_route_cost_accuracy(
            base_prediction_ms=12.0,
            shadow_prediction_ms=20.0,
            outcome_ms=12.0,
        )
        assert engine._model_free_route_cost_accuracy_gate() is False

    def test_model_free_acceptance_route_gate_is_causal_and_request_local(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(max_draft_tokens=4),
        )

        # Cold start preserves the conservative route guard.
        assert engine._model_free_acceptance_route_accuracy_gate() is True
        engine._record_model_free_acceptance_route_accuracy(
            drafted=4,
            accepted=2,
            base_predictions=[0.8, 0.8, 0.8, 0.01],
            route_predictions=[0.6, 0.6, 0.6, 0.99],
        )

        # Only outcomes [1, 1, 0] are observable. The tempting fourth values
        # are censored and cannot influence the gate.
        assert engine._model_free_acceptance_route_loss_count == 3
        assert engine._model_free_acceptance_base_abs_error_sum == pytest.approx(
            1.2
        )
        assert engine._model_free_acceptance_route_abs_error_sum == pytest.approx(
            1.4
        )
        assert engine._model_free_acceptance_route_accuracy_gate() is False

        engine._reset_model_free_online_history()
        assert engine._model_free_acceptance_route_loss_count == 0
        assert engine._model_free_acceptance_route_accuracy_gate() is True

    def test_model_free_acceptance_logits_gate_is_causal_and_reactivates(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(max_draft_tokens=2),
        )

        # Cold start preserves the existing logits/entropy guard.
        assert engine._model_free_acceptance_logits_accuracy_gate() is True

        engine._record_model_free_acceptance_logits_accuracy(
            drafted=2,
            accepted=1,
            online_predictions=[0.95, 0.95],
            logits_predictions=[0.5, 0.1],
        )
        assert engine._model_free_acceptance_logits_loss_count == 2
        assert engine._model_free_acceptance_online_abs_error_sum == (
            pytest.approx(1.0)
        )
        assert engine._model_free_acceptance_logits_abs_error_sum == (
            pytest.approx(0.6)
        )
        assert engine._model_free_acceptance_logits_accuracy_gate() is True

        engine._record_model_free_acceptance_logits_accuracy(
            drafted=1,
            accepted=1,
            online_predictions=[0.95],
            logits_predictions=[0.1],
        )
        assert engine._model_free_acceptance_logits_accuracy_gate() is False
        profile = engine.get_profile()
        assert profile["model_free_acceptance_online_mae"] == pytest.approx(
            1.05 / 3
        )
        assert profile["model_free_acceptance_logits_mae"] == pytest.approx(
            1.5 / 3
        )
        assert profile[
            "model_free_acceptance_online_brier_score"
        ] == pytest.approx((0.05**2 + 0.95**2 + 0.05**2) / 3)
        assert profile[
            "model_free_acceptance_logits_brier_score"
        ] == pytest.approx((0.5**2 + 0.1**2 + 0.9**2) / 3)
        assert profile["model_free_acceptance_logits_gate_loss"] == "brier"

        engine._reset_model_free_online_history()
        assert engine._model_free_acceptance_logits_loss_count == 0
        assert engine._model_free_acceptance_online_brier_sum == 0.0
        assert engine._model_free_acceptance_logits_brier_sum == 0.0
        assert engine._model_free_acceptance_logits_accuracy_gate() is True

    def test_model_free_safe_acceptance_experts_use_aligned_route_outcomes(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(
                max_draft_tokens=3,
                acceptance_model_free_expert_policy="depth_safe_hedge",
                acceptance_model_free_online_prior_weight=2.0,
            ),
        )

        # Depths after the first rejection are censored.  Route also sleeps at
        # depth two because its causal signal mask is false there.
        for _ in range(2):
            engine._record_model_free_acceptance_expert_accuracy(
                drafted=3,
                accepted=1,
                online_predictions=[0.6, 0.6, 0.6],
                logits_predictions=[0.9, 0.1, 0.9],
                logits_signal_mask=[True, True, True],
                route_predictions=[0.9, 0.1, 0.9],
                route_signal_mask=[True, False, True],
            )

        profile = engine._model_free_acceptance_mixer.profile()
        counts = profile["count_by_depth"]
        assert counts["1"] == {"online": 2, "logits": 2, "route": 2}
        assert counts["2"] == {"online": 2, "logits": 2, "route": 0}
        assert counts["3"] == {"online": 0, "logits": 0, "route": 0}
        paired = profile["paired_fallback"]["by_depth"]
        assert paired["1"]["route"]["safe"] is True
        assert paired["2"]["route"]["count"] == 0

    def test_model_free_acceptance_route_gate_can_reactivate(self):
        engine = SpeculativeEngine(
            None,
            None,
            SimpleNamespace(max_draft_tokens=2),
        )
        engine._record_model_free_acceptance_route_accuracy(
            drafted=1,
            accepted=1,
            base_predictions=[0.9],
            route_predictions=[0.7],
        )
        assert engine._model_free_acceptance_route_accuracy_gate() is False

        engine._record_model_free_acceptance_route_accuracy(
            drafted=2,
            accepted=0,
            base_predictions=[0.9, 0.0],
            route_predictions=[0.1, 1.0],
        )
        assert engine._model_free_acceptance_route_accuracy_gate() is True
        profile = engine.get_profile()
        assert profile["model_free_acceptance_base_mae"] == pytest.approx(0.5)
        assert profile["model_free_acceptance_route_mae"] == pytest.approx(0.2)
        assert profile["model_free_acceptance_route_accuracy_gate"] is True

    def test_model_free_acceptance_route_gate_changes_later_decision(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=0.9,
            include_lookahead=False,
            route_factor=0.5,
        )
        config = SimpleNamespace(
            max_draft_tokens=2,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_signal_interval=1,
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=1,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[2, 3],
        )
        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_tpot_draft_cost(0.1)
        for verify_len in (2, 3):
            engine._record_tpot_verify_cost(verify_len, 100.0)

        engine.speculative_step([seq])
        first = engine.get_profile()["step_traces"][0]["sequences"][0]
        assert first["model_free_acceptance_route_accuracy_gate"][0] is True
        assert first["predicted_alpha"][0] == pytest.approx(0.45)
        assert engine._model_free_acceptance_route_accuracy_gate() is False

        engine.speculative_step([seq])
        second = engine.get_profile()["step_traces"][1]["sequences"][0]
        assert second["model_free_acceptance_route_accuracy_gate"][0] is False
        assert second["predicted_alpha"][0] > first["predicted_alpha"][0]

    def test_model_free_route_cost_proxy_requires_causal_step_alignment(self):
        seqs = [SimpleNamespace(seq_id=7)]
        proxy = SpeculativeEngine._model_free_aligned_route_cost_proxy(
            seqs,
            {7: [0.2, 0.8, 0.6]},
            {7: [10, 11, 11]},
            {7: [9, 10, 11]},
        )

        # Duplicate deliveries for signal step 11 collapse to the latest value.
        assert proxy == pytest.approx((0.2 + 0.6) / 2.0)

    def test_draft_verify_accept_flow(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _DummyModelRunner()
        config = SimpleNamespace(max_draft_tokens=2, acceptance_strategy="greedy", acceptance_threshold=0.7)

        engine = SpeculativeEngine(model_runner=model_runner, scheduler=scheduler, config=config)
        token_ids = engine.speculative_step([seq])

        self.assertEqual(token_ids, [99])
        self.assertEqual(model_runner.verify_calls, 1)
        self.assertEqual(model_runner.wait_calls, 1)
        self.assertEqual(seq.last_token, 99)
        self.assertEqual(seq.token_ids, [1, 2, 3, 11, 12, 99])
        self.assertFalse(seq.is_drafting)
        self.assertIn(("start", 1), scheduler.ops)
        self.assertIn(("rollback", 1), scheduler.ops)
        self.assertIn(("accept", 1, 2), scheduler.ops)
        append_ops = [x for x in scheduler.ops if x[0] == "append"]
        # One append is needed between draft iterations and two more reserve
        # KV slots for both draft tokens when verify replays the full trace.
        self.assertEqual(len(append_ops), 3)

    def test_accept_next_token_uses_clamped_keep_prefix(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0, max_tokens=2)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _DummyModelRunner()
        config = SimpleNamespace(max_draft_tokens=4, acceptance_strategy="greedy", acceptance_threshold=0.7)

        engine = SpeculativeEngine(model_runner=model_runner, scheduler=scheduler, config=config)
        token_ids = engine.speculative_step([seq])

        # remaining budget = 2, so only 1 draft token can be kept before verify-next.
        self.assertEqual(token_ids, [12])
        self.assertEqual(seq.token_ids, [1, 2, 3, 11, 12])
        self.assertIn(("accept", 1, 1), scheduler.ops)

    def test_draft_steps_are_limited_by_remaining_budget(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0, max_tokens=2)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _DummyModelRunner()
        config = SimpleNamespace(max_draft_tokens=8, acceptance_strategy="greedy", acceptance_threshold=0.7)

        engine = SpeculativeEngine(model_runner=model_runner, scheduler=scheduler, config=config)
        engine.speculative_step([seq])

        # Only one draft iteration is useful under this budget.
        self.assertEqual(model_runner.draft_calls, 1)
        self.assertEqual(model_runner.verify_calls, 1)
        self.assertEqual(model_runner.last_verify_lengths, [2])

    def test_tpot_lookahead_stops_before_predicted_expensive_step(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.9, include_lookahead=True)
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        self.assertEqual(model_runner.draft_calls, 1)
        trace = engine.get_profile()["step_traces"][0]
        self.assertEqual(trace["draft_steps_actual"], 1)
        self.assertGreater(
            trace["draft_tpot_costs"][0]["lookahead_tpot_ms"],
            trace["draft_tpot"][0],
        )

    def test_tpot_lookahead_uses_calibrated_alpha_for_projection(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.9, include_lookahead=True)
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._alpha_calibration = SimpleNamespace(
            calibration_id="test-calibration",
            calibrate=lambda _value: 0.2,
        )
        engine.speculative_step([seq])

        cost = engine.get_profile()["step_traces"][0]["draft_tpot_costs"][0]
        self.assertAlmostEqual(
            cost["lookahead_tpot_ms"],
            (2.0 * 19.0 + 200.0) / (1.0 + 0.2 + 0.2 * 0.2),
            places=6,
        )

    def test_tpot_lookahead_without_prediction_falls_back_to_first_increase(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.05, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="off",
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        self.assertEqual(model_runner.draft_calls, 1)
        trace = engine.get_profile()["step_traces"][0]
        self.assertNotIn("lookahead_tpot_ms", trace["draft_tpot_costs"][0])

    def test_active_verify_prediction_is_deferred_until_min_steps(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.9, include_lookahead=True)
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=3,
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        self.assertEqual(
            model_runner.verify_cost_controls,
            [(True, False), (True, False), (True, True)],
        )
        self.assertEqual(model_runner.draft_calls, 3)

    def test_active_verify_prediction_is_skipped_at_final_draft_step(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.99, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=3,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=2,
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        self.assertEqual(
            model_runner.verify_cost_controls,
            [(True, False), (True, True), (True, False)],
        )

    def test_min_steps_excludes_unreachable_t0_from_lookahead_baseline(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _LowInitialTpotModelRunner(
            alpha=0.99,
            include_lookahead=True,
        )
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=3,
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        # The artificial T(0)=10 ms point is below every feasible K>=3 point.
        # It must not force a stop at the minimum length.
        self.assertEqual(model_runner.draft_calls, 4)
        trace = engine.get_profile()["step_traces"][0]
        self.assertEqual(trace["verify_cost_last_prediction_candidate_len"], 3)
        self.assertNotIn("verify_cost_prediction_error_ms", trace)

    def test_bucket_lookahead_targets_next_efficient_verify_boundary(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.9, include_lookahead=True)
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="bucket_lookahead",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=6,
            draft_tpot_lookahead_cache_credit_ms_per_step=8.5,
            verify_cuda_graph_bucket_steps=[3, 5, 7, 10, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        self.assertEqual(model_runner.start_verify_cost_controls, [False])
        self.assertEqual(model_runner.draft_calls, 6)
        self.assertEqual(
            model_runner.verify_cost_controls,
            [(True, False)] * 5 + [(True, True)],
        )
        self.assertEqual(
            model_runner.verify_cost_lookahead_tokens,
            [None] * 5 + [10],
        )
        trace = engine.get_profile()["step_traces"][0]
        boundary_cost = trace["draft_tpot_costs"][-1]
        self.assertEqual(boundary_cost["lookahead_draft_len"], 9.0)
        self.assertEqual(boundary_cost["lookahead_horizon"], 3.0)
        self.assertEqual(boundary_cost["lookahead_verify_raw_ms"], 200.0)
        self.assertEqual(boundary_cost["lookahead_cache_credit_ms"], 25.5)
        self.assertEqual(boundary_cost["lookahead_verify_ms"], 174.5)

    def test_model_free_boundary_selects_only_exact_graph_k(self):
        for alpha, expected_k in [(0.3, 6), (0.99, 9)]:
            with self.subTest(alpha=alpha):
                seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
                scheduler = _DummyScheduler()
                scheduler.running = [seq]
                model_runner = _TpotModelRunner(
                    alpha=alpha, include_lookahead=False
                )
                config = SimpleNamespace(
                    max_draft_tokens=9,
                    acceptance_strategy="greedy",
                    acceptance_threshold=0.7,
                    acceptance_predictor_enabled=True,
                    acceptance_predictor_kind="model_free",
                    draft_stop_policy="tpot",
                    draft_tpot_stop_rule="model_free_boundary",
                    draft_tpot_verify_model_mode="off",
                    draft_tpot_cost_model="history",
                    draft_tpot_history_alpha=1e-6,
                    draft_tpot_min_steps=6,
                    draft_tpot_model_free_forecast_window=3,
                    verify_cuda_graph_bucket_steps=[1, 2, 3, 4, 5, 7, 10],
                )

                engine = SpeculativeEngine(model_runner, scheduler, config)
                engine._tpot_draft_ms_ema = 19.0
                engine.speculative_step([seq])

                assert model_runner.draft_calls == expected_k
                trace = engine.get_profile()["step_traces"][0]
                assert trace["draft_steps_actual"] == expected_k
                decision = trace["draft_tpot_costs"][5]
                assert decision["lookahead_draft_len"] == 9.0
                assert decision["lookahead_horizon"] == 3.0
                assert decision["forecast_window"] == 3.0
                assert decision["stop_decision"] == float(expected_k == 6)
                assert model_runner.acceptance_controls == (
                    [True] * 6
                    + ([False] * 3 if expected_k == 9 else [])
                )

    def test_model_free_boundary_requires_configured_material_gain(self):
        for margin_ms, expected_k in [(0.0, 9), (0.5, 6)]:
            with self.subTest(margin_ms=margin_ms):
                seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
                scheduler = _DummyScheduler()
                scheduler.running = [seq]
                model_runner = _TpotModelRunner(
                    alpha=0.94, include_lookahead=False
                )
                config = SimpleNamespace(
                    max_draft_tokens=9,
                    acceptance_strategy="greedy",
                    acceptance_threshold=0.7,
                    acceptance_predictor_enabled=True,
                    acceptance_predictor_kind="model_free",
                    draft_stop_policy="tpot",
                    draft_tpot_stop_rule="model_free_boundary",
                    draft_tpot_verify_model_mode="off",
                    draft_tpot_cost_model="history",
                    draft_tpot_history_alpha=1e-6,
                    draft_tpot_min_steps=6,
                    draft_tpot_model_free_forecast_window=3,
                    draft_tpot_continue_min_improve_ms=margin_ms,
                    verify_cuda_graph_bucket_steps=[1, 2, 3, 4, 5, 7, 10],
                )

                engine = SpeculativeEngine(model_runner, scheduler, config)
                engine._tpot_draft_ms_ema = 19.0
                engine.speculative_step([seq])

                assert model_runner.draft_calls == expected_k
                decision = engine.get_profile()["step_traces"][0][
                    "draft_tpot_costs"
                ][5]
                assert decision["continue_min_improve_ms"] == margin_ms
                assert decision["stop_decision"] == float(expected_k == 6)

    def test_model_free_online_history_uses_only_censored_verify_feedback(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.01, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=6,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_history",
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=4,
            draft_tpot_model_free_forecast_window=3,
            draft_tpot_continue_min_improve_ms=0.5,
            verify_cuda_graph_bucket_steps=[5, 7],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._tpot_draft_ms_ema = 19.0
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 6
        assert model_runner.acceptance_controls == [False] * 6
        profile = engine.get_profile()
        trace = profile["step_traces"][0]
        assert trace["sequences"][0]["predicted_alpha"] == [0.9] * 6
        assert profile["model_free_online_observations_by_depth"] == {
            1: 1.0,
            2: 1.0,
            3: 1.0,
            4: 0.0,
            5: 0.0,
            6: 0.0,
        }
        # Two successes and the first rejection are pooled into a causal
        # request-level empirical prior. Sparse/unseen depths shrink toward it
        # instead of remaining optimistically pinned to 0.9.
        assert profile["model_free_global_alpha"] == pytest.approx(9.2 / 11.0)
        assert profile["model_free_global_observation_count"] == 3.0
        assert profile["model_free_online_alpha_by_depth"][1] == pytest.approx(
            (8.0 * (9.2 / 11.0) + 1.0) / 9.0
        )
        assert profile["model_free_online_alpha_by_depth"][2] == pytest.approx(
            (8.0 * (9.2 / 11.0) + 1.0) / 9.0
        )
        assert profile["model_free_online_alpha_by_depth"][3] == pytest.approx(
            8.0 * (9.2 / 11.0) / 9.0
        )
        assert profile["model_free_online_alpha_by_depth"][4] == pytest.approx(
            9.2 / 11.0
        )
        assert profile["model_free_online_alpha_lower_by_depth"][4] < (
            profile["model_free_online_alpha_by_depth"][4]
        )

    def test_svip_entropy_replaces_acceptance_history_and_keeps_route_guard(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=0.64,
            include_lookahead=False,
            runtime_route_factor=0.25,
        )
        config = SimpleNamespace(
            max_draft_tokens=2,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="svip_entropy",
            acceptance_model_free_route_discount=True,
            acceptance_model_free_route_source="runtime_cache",
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=1,
            draft_tpot_model_free_forecast_window=1,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[2, 3],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_tpot_draft_cost(0.1)
        for verify_len in (2, 3):
            engine._record_tpot_verify_cost(verify_len, 100.0)
        engine.speculative_step([seq])

        sequence = engine.get_profile()["step_traces"][0]["sequences"][0]
        # The first asynchronous route sample predates this request. The second
        # is causal, so sqrt(0.25) discounts the entropy lower bound.
        assert sequence["predicted_alpha"] == pytest.approx([0.64, 0.32])
        assert sequence["model_free_acceptance_base_alpha"] == pytest.approx(
            [0.64, 0.64]
        )
        assert sequence["model_free_acceptance_route_alpha"] == pytest.approx(
            [0.64, 0.32]
        )
        assert sequence["model_free_acceptance_route_signal"] == [False, True]
        assert sequence["model_free_route_factor"] == pytest.approx([1.0, 0.5])
        # Verify outcomes never update the accepted-prefix posterior in this
        # source; the only acceptance input is the current entropy signal.
        assert engine.get_profile()["model_free_global_observation_count"] == 0.0
        assert engine.get_profile()["model_free_route_cost_observation_count"] == 1

    def test_svip_reroute_kl_base_replaces_constant_entropy_alpha(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=0.64,
            svip_base_alpha=0.8,
            include_lookahead=False,
            runtime_route_factor=0.25,
        )
        config = SimpleNamespace(
            max_draft_tokens=2,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="svip_entropy",
            acceptance_model_free_route_discount=True,
            acceptance_model_free_route_source="runtime_cache",
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=1,
            draft_tpot_model_free_forecast_window=1,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[2, 3],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_tpot_draft_cost(0.1)
        for verify_len in (2, 3):
            engine._record_tpot_verify_cost(verify_len, 100.0)
        engine.speculative_step([seq])

        sequence = engine.get_profile()["step_traces"][0]["sequences"][0]
        assert sequence["predicted_alpha"] == pytest.approx([0.8, 0.4])
        assert sequence["model_free_acceptance_base_alpha"] == pytest.approx(
            [0.8, 0.8]
        )

    def test_svip_entropy_searches_past_an_expensive_adjacent_bucket(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=1.0,
            include_lookahead=False,
            runtime_route_factor=1.0,
        )
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="svip_entropy",
            acceptance_model_free_route_discount=True,
            acceptance_model_free_route_source="runtime_cache",
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=1,
            draft_tpot_model_free_forecast_window=1,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[2, 3, 4, 5],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_tpot_draft_cost(0.1)
        engine._record_tpot_draft_cost(0.1)
        for verify_len, cost_ms in ((2, 20.0), (3, 100.0), (4, 100.0), (5, 20.0)):
            for _ in range(2):
                engine._record_tpot_verify_cost(verify_len, cost_ms)
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 4
        costs = engine.get_profile()["step_traces"][0]["draft_tpot_costs"]
        first_decision = costs[0]
        assert first_decision["lookahead_global_candidate_count"] == 3.0
        assert first_decision["lookahead_draft_len"] == 4.0

    def test_model_free_hybrid_collects_only_boundary_forecast_window(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.99, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=9,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="hybrid",
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=6,
            draft_tpot_model_free_forecast_window=3,
            draft_tpot_continue_min_improve_ms=0.5,
            verify_cuda_graph_bucket_steps=[1, 2, 3, 4, 5, 7, 10],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._tpot_draft_ms_ema = 19.0
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 9
        assert model_runner.acceptance_controls == (
            [False] * 3 + [True] * 3 + [False] * 3
        )
        profile = engine.get_profile()
        predicted = profile["step_traces"][0]["sequences"][0][
            "predicted_alpha"
        ]
        assert predicted[:3] == [0.9] * 3
        assert predicted[3:6] == [0.99] * 3
        assert predicted[6:] == [0.9] * 3
        assert profile["model_free_online_observations_by_depth"][1] == 1.0

    def test_model_free_online_guarded_combines_all_three_signals(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=0.4,
            include_lookahead=False,
            route_factor=0.8,
        )
        config = SimpleNamespace(
            max_draft_tokens=9,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=6,
            draft_tpot_model_free_forecast_window=3,
            draft_tpot_continue_min_improve_ms=0.5,
            verify_cuda_graph_bucket_steps=[1, 2, 3, 4, 5, 7, 10],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        for depth in range(1, 10):
            engine._record_model_free_entropy(depth, 0.8)
        engine._record_model_free_acceptance_logits_accuracy(
            drafted=1,
            accepted=0,
            online_predictions=[0.9],
            logits_predictions=[0.1],
        )
        assert engine._model_free_acceptance_logits_accuracy_gate() is True
        engine._tpot_draft_ms_ema = 19.0
        engine.speculative_step([seq])

        profile = engine.get_profile()
        sequence = profile["step_traces"][0]["sequences"][0]
        assert model_runner.acceptance_controls == [False] * 5 + [True]
        assert sequence["model_free_online_alpha"] == [0.9] * 6
        assert sequence["model_free_entropy_factor"] == [0.75]
        assert sequence["model_free_route_factor"] == [0.8]
        assert sequence["predicted_alpha"] == pytest.approx(
            [0.9] * 5 + [0.54]
        )
        assert profile["model_free_entropy_reference_by_depth"][6] == pytest.approx(
            0.6
        )
        assert profile["model_free_entropy_observations_by_depth"][1] == 1
        assert profile["model_free_entropy_observations_by_depth"][6] == 2

    def test_model_free_online_guarded_reuses_signal_between_samples(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.99, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=9,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_signal_interval=4,
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=1e-6,
            draft_tpot_min_steps=6,
            draft_tpot_model_free_forecast_window=3,
            draft_tpot_continue_min_improve_ms=0.5,
            verify_cuda_graph_bucket_steps=[1, 2, 3, 4, 5, 7, 10],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._model_free_boundary_count = 1
        engine._model_free_latest_signal_guard = 0.5
        engine._tpot_draft_ms_ema = 19.0
        engine.speculative_step([seq])

        profile = engine.get_profile()
        sequence = profile["step_traces"][0]["sequences"][0]
        assert model_runner.acceptance_controls == [False] * 6
        assert sequence["predicted_alpha"] == pytest.approx(
            [0.9] * 5 + [0.45]
        )
        assert sequence["model_free_online_alpha"] == [0.9] * 6
        assert "model_free_entropy_lower_bound" not in sequence
        assert profile["model_free_boundary_count"] == 2
        assert profile["model_free_latest_signal_guard"] == 0.5

    def test_model_free_samples_signals_across_lower_k_boundaries(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=1.0,
            include_lookahead=False,
            route_factor=1.0,
        )
        config = SimpleNamespace(
            max_draft_tokens=6,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_signal_interval=4,
            acceptance_model_free_online_prior_alpha=0.99,
            acceptance_model_free_online_prior_weight=100.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_min_steps=1,
            draft_tpot_stop_margin=0.0,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[2, 3, 4, 5, 6, 7],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_tpot_draft_cost(0.1)
        for verify_len in range(2, 8):
            for _ in range(2):
                engine._record_tpot_verify_cost(verify_len, 100.0)
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 6
        assert model_runner.acceptance_controls == [
            True,
            False,
            False,
            False,
            True,
            False,
        ]

    def test_model_free_active_route_cost_reaches_mpc_after_accuracy_gate(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(
            alpha=1.0,
            include_lookahead=False,
            route_factor=1.0,
        )
        config = SimpleNamespace(
            max_draft_tokens=6,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_signal_interval=4,
            acceptance_model_free_online_prior_alpha=0.99,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_model_free_route_cost_mode="active",
            draft_tpot_model_free_route_cost_feature="token_work",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_min_steps=1,
            draft_tpot_stop_margin=0.0,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[2, 3, 4, 5, 6, 7],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_model_free_route_cost(0.25, 8.0, verify_tokens=2)
        engine._record_model_free_route_cost(0.25, 9.0, verify_tokens=3)
        engine._record_model_free_route_cost_accuracy(
            base_prediction_ms=100.0,
            shadow_prediction_ms=101.0,
            outcome_ms=101.0,
        )
        engine._record_tpot_draft_cost(0.1)
        for verify_len in range(2, 8):
            for _ in range(2):
                engine._record_tpot_verify_cost(verify_len, 100.0)

        engine.speculative_step([seq])

        costs = engine.get_profile()["step_traces"][0]["draft_tpot_costs"]
        active = [row for row in costs if row.get("route_cost_accuracy_gate")]
        assert active
        assert all(row["route_cost_signal_available"] == 1.0 for row in active)
        assert all(row["route_cost_active_correction_ms"] > 0.0 for row in active)
        assert all(
            row["route_cost_lookahead_feature"]
            > row["route_cost_feature"]
            for row in active
        )
        profile = engine.get_profile()
        assert profile["model_free_boundary_count"] == 5
        sequence = profile["step_traces"][0]["sequences"][0]
        assert sequence["model_free_entropy_lower_bound"] == [1.0, 1.0]
        assert sequence["model_free_route_factor"] == [1.0, 1.0]
        assert sequence["model_free_runtime_route_cpu_ratio"] == [0.25] * 6
        assert sequence[
            "model_free_runtime_route_unique_miss_ratio"
        ] == [0.5] * 6
        assert sequence["model_free_runtime_route_signal_step"] == [0, 1, 2, 3, 4, 5]
        assert sequence[
            "model_free_runtime_route_observation_step"
        ] == [1, 2, 3, 4, 5, 6]

    def test_model_free_semantic_history_is_request_local(self):
        config = SimpleNamespace(
            max_draft_tokens=6,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.5,
            draft_tpot_min_steps=4,
            verify_cuda_graph_bucket_steps=[5, 7],
        )
        engine = SpeculativeEngine(None, None, config)
        first = _Seq(seq_id=10, token_ids=[1, 2, 3])
        second = _Seq(seq_id=11, token_ids=[1, 2, 3])

        engine._prepare_model_free_request([first])
        engine._model_free_online_success[1] += 1.0
        engine._model_free_online_trials[1] += 1.0
        engine._model_free_global_success += 1.0
        engine._model_free_global_trials += 1.0
        engine._model_free_entropy_sum[1] = 0.5
        engine._model_free_entropy_count[1] = 1
        engine._model_free_boundary_count = 3
        engine._model_free_latest_signal_guard = 0.5
        engine._record_tpot_draft_cost(12.0)
        engine._record_tpot_verify_cost(5, 40.0)

        engine.get_profile(reset=True)
        mid_request = engine.get_profile()
        assert mid_request["model_free_online_observations_by_depth"][1] == 1.0
        assert mid_request["model_free_global_observation_count"] == 1.0
        assert mid_request["model_free_entropy_observations_by_depth"][1] == 1
        assert mid_request["model_free_boundary_count"] == 3
        assert mid_request["model_free_latest_signal_guard"] == 0.5
        assert mid_request["draft_tpot_draft_ms_ema"] == 12.0
        assert mid_request["draft_tpot_verify_ms_ema"] == 40.0

        engine._prepare_model_free_request([second])

        profile = engine.get_profile()
        assert profile["model_free_online_observations_by_depth"][1] == 0.0
        assert profile["model_free_global_observation_count"] == 0.0
        assert profile["model_free_entropy_observations_by_depth"][1] == 0
        assert profile["model_free_boundary_count"] == 0
        assert profile["model_free_latest_signal_guard"] == 1.0
        assert profile["draft_tpot_draft_observation_count"] == 0
        assert profile["draft_tpot_verify_observation_count"] == 0
        assert "draft_tpot_draft_ms_ema" not in profile
        assert "draft_tpot_verify_ms_ema" not in profile

    def test_explicit_verify_warmup_keeps_bucket_cost_across_requests(self):
        config = SimpleNamespace(
            max_draft_tokens=3,
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.5,
            draft_tpot_verify_model_mode="off",
            draft_tpot_tv_ms=80.0,
            draft_tpot_verify_cost_floor_ms=0.0,
            draft_tpot_short_verify_penalty_ms=0.0,
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_online_prior_weight=8.0,
        )
        engine = SpeculativeEngine(None, None, config)
        first = _Seq(seq_id=10, token_ids=[1, 2, 3])
        second = _Seq(seq_id=11, token_ids=[1, 2, 3])

        engine.begin_verify_cost_warmup()
        engine.arm_verify_cost_warmup_bucket(3)
        engine._record_tpot_verify_cost(2, 999.0)  # unrelated tail shape
        engine._record_tpot_verify_cost(3, 100.0)  # shape-local cold sample
        engine.arm_verify_cost_warmup_bucket(3)
        engine._record_tpot_verify_cost(3, 50.0)
        engine.arm_verify_cost_warmup_bucket(3)
        engine._record_tpot_verify_cost(3, 70.0)
        engine.end_verify_cost_warmup()
        engine._prepare_model_free_request([first])
        engine._prepare_model_free_request([second])

        assert engine._tpot_verify_observation_count == 0
        assert engine._tpot_has_verify_cost_for_draft_len(2) is True
        assert engine._tpot_verify_cost_ms(2) == pytest.approx(60.0)
        assert engine._tpot_verify_cost_uncertainty_ms(2) == pytest.approx(
            20.0 / (2.0 ** 0.5) * 2.0 / (2.0 + 8.0)
        )
        profile = engine.get_profile()
        assert profile["draft_tpot_system_verify_ms_by_len"] == {3: 60.0}
        assert profile[
            "draft_tpot_system_verify_observation_count_by_len"
        ] == {3: 2}
        assert 2 not in profile["draft_tpot_system_verify_ms_by_len"]

    def test_model_free_optimism_uses_only_observable_prefix(self):
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
        )
        engine = SpeculativeEngine(None, None, config)

        engine._record_model_free_online_acceptance(
            drafted=4,
            accepted=2,
            predictions=[0.9, 0.8, 0.7, 0.99],
        )

        # Outcomes are [1, 1, 0]; the post-rejection fourth prediction is
        # censored and cannot make the controller look artificially optimistic.
        assert engine._model_free_prediction_error_count == 3
        assert engine._model_free_online_optimism_bias() == pytest.approx(
            (-0.1 - 0.2 + 0.7) / (3.0 + 8.0)
        )
        profile = engine.get_profile()
        assert profile["model_free_prediction_error_count"] == 3
        assert profile["model_free_prediction_bias"] == pytest.approx(
            (-0.1 - 0.2 + 0.7) / 3.0
        )
        assert profile["model_free_optimism_bias"] == pytest.approx(
            (-0.1 - 0.2 + 0.7) / (3.0 + 8.0)
        )

    def test_model_free_guarded_decision_records_statistical_and_cost_risk(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.99, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=6,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.5,
            draft_tpot_min_steps=4,
            draft_tpot_stop_margin=0.0,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[5, 7],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine._record_tpot_verify_cost(5, 40.0)
        engine._record_tpot_verify_cost(5, 50.0)
        engine.speculative_step([seq])

        decision = engine.get_profile()["step_traces"][0][
            "draft_tpot_costs"
        ][3]
        assert decision["forecast_alpha_lower_mean"] < decision[
            "forecast_alpha_mean"
        ]
        assert decision["lookahead_tpot_ms"] > decision[
            "lookahead_tpot_nominal_ms"
        ]
        assert decision["draft_cost_uncertainty_ms"] >= 0.0
        assert decision["lookahead_verify_uncertainty_ms"] == pytest.approx(
            10.0 / (2.0 ** 0.5) * 2.0 / (2.0 + 8.0)
        )
        assert decision["cost_cold_start"] == 0.0

    def test_model_free_guarded_starts_at_smallest_observed_cost_bucket(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.99, include_lookahead=False)
        config = SimpleNamespace(
            max_draft_tokens=6,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            acceptance_predictor_kind="model_free",
            acceptance_model_free_source="online_guarded",
            acceptance_model_free_online_prior_alpha=0.9,
            acceptance_model_free_online_prior_weight=8.0,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="model_free_boundary",
            draft_tpot_verify_model_mode="off",
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_min_steps=4,
            draft_tpot_stop_margin=0.0,
            draft_tpot_continue_min_improve_ms=0.0,
            verify_cuda_graph_bucket_steps=[5, 7],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 4
        decision = engine.get_profile()["step_traces"][0][
            "draft_tpot_costs"
        ][3]
        assert decision["cost_cold_start"] == 1.0
        assert decision["stop_decision"] == 1.0

    def test_lookahead_hysteresis_requires_consecutive_stop_signals(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TpotModelRunner(alpha=0.9, include_lookahead=True)
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead_hysteresis",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=1,
            draft_tpot_stop_patience=2,
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        self.assertEqual(model_runner.draft_calls, 2)
        costs = engine.get_profile()["step_traces"][0]["draft_tpot_costs"]
        self.assertEqual(costs[0]["stop_streak"], 1.0)
        self.assertEqual(costs[0]["stop_decision"], 0.0)
        self.assertEqual(costs[1]["stop_streak"], 2.0)
        self.assertEqual(costs[1]["stop_decision"], 1.0)

    def test_standard_sampling_uses_logits_for_sampling_temperature(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=1.0, max_tokens=4)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _SamplingModelRunner()
        config = SimpleNamespace(
            max_draft_tokens=1,
            acceptance_strategy="standard_sampling",
            acceptance_threshold=0.7,
        )

        engine = SpeculativeEngine(model_runner=model_runner, scheduler=scheduler, config=config)
        token_ids = engine.speculative_step([seq])

        self.assertEqual(token_ids, [13])
        self.assertEqual(seq.token_ids, [1, 2, 3, 11, 13])
        self.assertTrue(model_runner.assert_return_logits)
        self.assertTrue(model_runner.assert_verify_return_logits)
        self.assertNotIn("run", [name for name, _ in model_runner.calls])

    def test_standard_sampling_accepts_legacy_draft_logits_tuple(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=1.0, max_tokens=4)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _SamplingLegacyDraftTupleModelRunner()
        config = SimpleNamespace(
            max_draft_tokens=1,
            acceptance_strategy="standard_sampling",
            acceptance_threshold=0.7,
        )

        engine = SpeculativeEngine(model_runner=model_runner, scheduler=scheduler, config=config)
        token_ids = engine.speculative_step([seq])

        self.assertEqual(token_ids, [13])
        self.assertEqual(seq.token_ids, [1, 2, 3, 11, 13])

    def test_validated_sampling_uses_verify_cost_lookahead(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.8, max_tokens=8)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _SamplingTpotModelRunner()
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="standard_sampling",
            acceptance_threshold=0.7,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
            draft_tpot_verify_model_sampling_validated=True,
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        trace = engine.get_profile()["step_traces"][0]
        self.assertEqual(model_runner.draft_calls, 1)
        self.assertIn("lookahead_tpot_ms", trace["draft_tpot_costs"][0])

    def test_validated_sampling_rejects_uncalibrated_temperature(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=1.0, max_tokens=8)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _SamplingTpotModelRunner()
        config = SimpleNamespace(
            max_draft_tokens=4,
            acceptance_strategy="standard_sampling",
            acceptance_threshold=0.7,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="lookahead",
            draft_tpot_verify_model_mode="active",
            draft_tpot_verify_model_sampling_validated=True,
            draft_tpot_verify_model_temperature=0.8,
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        with self.assertRaisesRegex(ValueError, "sampling temperature"):
            engine.speculative_step([seq])

    def test_transfer_aware_step_compares_only_k_and_k_plus_one_at_k6(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TransferAwareTpotModelRunner(next_ms=500.0)
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="transfer_aware_step",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=6,
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_alpha_error_p90=0.0,
            draft_tpot_draft_error_p90_ms=0.0,
            draft_tpot_uncertainty_scale=1.0,
            verify_cuda_graph_bucket_steps=[5, 7, 8, 9, 10, 11, 12, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 6
        assert model_runner.controls == [False] * 5 + [True]
        assert all(value is not None for value in model_runner.next_draft_ms)
        trace = engine.get_profile()["step_traces"][0]
        cost = trace["draft_tpot_costs"][-1]
        assert cost["lookahead_horizon"] == 1.0
        assert cost["lookahead_draft_len"] == 7.0
        assert cost["stop_decision"] == 1.0
        assert cost["draft_ms"] == pytest.approx(sum(trace["draft_call_ms"]))

    def test_transfer_aware_min_steps_four_can_stop_before_k6(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TransferAwareTpotModelRunner(next_ms=500.0)
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="transfer_aware_step",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=4,
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_alpha_error_p90=0.0,
            draft_tpot_draft_error_p90_ms=0.0,
            draft_tpot_uncertainty_scale=1.0,
            verify_cuda_graph_bucket_steps=[5, 6, 7, 8, 9, 10, 11, 12, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])
        assert model_runner.draft_calls == 4
        assert model_runner.controls == [False] * 3 + [True]
        cost = engine.get_profile()["step_traces"][0]["draft_tpot_costs"][-1]
        assert cost["lookahead_draft_len"] == 5.0
        assert cost["stop_decision"] == 1.0

    def test_transfer_aware_tiny_lookahead_gain_continues_without_hysteresis(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        # Same current/next verify cost: extra accepted length makes T(K+1)
        # look slightly better, which previously walked past K=6.
        model_runner = _TransferAwareTpotModelRunner(next_ms=10.0)
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="transfer_aware_step",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=6,
            draft_tpot_continue_min_improve_ms=0.0,
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_alpha_error_p90=0.0,
            draft_tpot_draft_error_p90_ms=0.0,
            draft_tpot_uncertainty_scale=0.0,
            verify_cuda_graph_bucket_steps=[5, 7, 8, 9, 10, 11, 12, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])
        assert model_runner.draft_calls > 6

    def test_transfer_aware_tiny_lookahead_gain_stops_with_hysteresis(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TransferAwareTpotModelRunner(next_ms=10.0)
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="transfer_aware_step",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=6,
            draft_tpot_continue_min_improve_ms=1.0,
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_alpha_error_p90=0.0,
            draft_tpot_draft_error_p90_ms=0.0,
            draft_tpot_uncertainty_scale=0.0,
            verify_cuda_graph_bucket_steps=[5, 7, 8, 9, 10, 11, 12, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])
        assert model_runner.draft_calls == 6
        cost = engine.get_profile()["step_traces"][0]["draft_tpot_costs"][-1]
        assert cost["continue_min_improve_ms"] == 1.0
        assert cost["stop_decision"] == 1.0

    def test_transfer_aware_uncertain_state_fails_open_until_k12(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TransferAwareTpotModelRunner(
            state_complete=False,
            next_ms=500.0,
        )
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="transfer_aware_step",
            draft_tpot_verify_model_mode="active",
            draft_tpot_min_steps=6,
            verify_cuda_graph_bucket_steps=[5, 7, 8, 9, 10, 11, 12, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 12
        assert model_runner.controls == [False] * 5 + [True] * 6 + [False]
        profile = engine.get_profile()
        assert profile["draft_transfer_aware_fail_open_count"] == 6
        assert profile["step_traces"][0]["draft_steps_actual"] == 12

    def test_transfer_aware_shadow_matches_hot_path_without_stopping(self):
        seq = _Seq(seq_id=1, token_ids=[1, 2, 3], temperature=0.0)
        scheduler = _DummyScheduler()
        scheduler.running = [seq]
        model_runner = _TransferAwareTpotModelRunner(next_ms=500.0)
        config = SimpleNamespace(
            max_draft_tokens=12,
            acceptance_strategy="greedy",
            acceptance_threshold=0.7,
            acceptance_predictor_enabled=True,
            draft_stop_policy="tpot",
            draft_tpot_stop_rule="transfer_aware_step",
            draft_tpot_verify_model_mode="shadow",
            draft_tpot_min_steps=6,
            draft_tpot_cost_model="history",
            draft_tpot_history_alpha=0.2,
            draft_tpot_alpha_error_p90=0.0,
            draft_tpot_draft_error_p90_ms=0.0,
            draft_tpot_uncertainty_scale=1.0,
            verify_cuda_graph_bucket_steps=[5, 7, 8, 9, 10, 11, 12, 13],
        )

        engine = SpeculativeEngine(model_runner, scheduler, config)
        engine.speculative_step([seq])

        assert model_runner.draft_calls == 12
        assert model_runner.controls == [False] * 5 + [True] * 6 + [False]
        profile = engine.get_profile()
        assert profile.get("draft_tpot_early_stop_count", 0) == 0
        assert profile.get("draft_transfer_aware_fail_open_count", 0) == 0
        evaluated = [
            row
            for row in profile["step_traces"][0]["draft_tpot_costs"]
            if row["prediction_complete"]
        ]
        assert len(evaluated) == 6
        assert all(row["stop_signal"] == 1.0 for row in evaluated)
        assert all(row["stop_decision"] == 0.0 for row in evaluated)

    def test_transfer_aware_step_rejects_batch_greater_than_one(self):
        seqs = [
            _Seq(seq_id=1, token_ids=[1, 2, 3]),
            _Seq(seq_id=2, token_ids=[1, 2, 3]),
        ]
        engine = SpeculativeEngine(
            _TransferAwareTpotModelRunner(),
            _DummyScheduler(),
            SimpleNamespace(
                max_draft_tokens=12,
                acceptance_strategy="greedy",
                draft_tpot_stop_rule="transfer_aware_step",
            ),
        )
        with pytest.raises(ValueError, match="batch size 1"):
            engine.speculative_step(seqs)


if __name__ == "__main__":
    unittest.main()
