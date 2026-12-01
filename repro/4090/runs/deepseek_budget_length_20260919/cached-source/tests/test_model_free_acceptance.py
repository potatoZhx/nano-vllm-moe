from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nanovllm.config.validation import validate_speculative
from nanovllm.engine.speculative import model_free_acceptance
from nanovllm.engine.speculative.model_free_acceptance import (
    DraftModelFreeAcceptanceEstimator,
    svip_entropy_lower_bound,
)


def _estimator(
    *,
    layers=2,
    top_k=2,
    svip_mode="entropy",
    route_kl_scale=2.0,
    record_route=False,
    route_discount=True,
    route_floor=0.5,
):
    return DraftModelFreeAcceptanceEstimator(
        num_layers=layers,
        top_k=top_k,
        max_bs=2,
        device=torch.device("cpu"),
        entropy_gamma=0.2,
        svip_mode=svip_mode,
        route_kl_scale=route_kl_scale,
        record_route=record_route,
        route_discount=route_discount,
        route_floor=route_floor,
    )


def _record(
    estimator: DraftModelFreeAcceptanceEstimator,
    layer: int,
    original_ids,
    original_weights,
    modified_ids,
    modified_weights,
):
    estimator.record_layer(
        layer,
        torch.tensor([original_ids], dtype=torch.int64),
        torch.tensor([original_weights], dtype=torch.float32),
        torch.tensor([modified_ids], dtype=torch.int64),
        torch.tensor([modified_weights], dtype=torch.float32),
    )


def test_full_vocab_entropy_proxy_matches_scalar_reference():
    estimator = _estimator(route_discount=False)
    logits = torch.zeros(1, 4)
    estimator.set_token_features_from_logits(logits)
    estimator.run_predictor(1, torch.empty(1, 1))

    expected = svip_entropy_lower_bound(np.log(4.0), gamma=0.2)
    assert estimator.alpha_buf[0].item() == pytest.approx(expected, abs=1e-6)
    assert estimator.entropy_lower_bound_buf[0].item() == pytest.approx(
        expected, abs=1e-6
    )


def test_entropy_only_mode_does_not_attach_route_recorder():
    estimator = _estimator(route_discount=False)

    class Model:
        def set_draft_feature_recorder(self, _recorder):
            raise AssertionError("entropy-only mode must not record MoE routes")

    estimator.attach(Model())
    estimator.set_token_features_from_logits(torch.tensor([[3.0, 0.0]]))
    estimator.run_predictor(1, torch.empty(1, 1))
    assert estimator.route_overlap_buf[0].item() == 1.0
    assert estimator.route_factor_buf[0].item() == 1.0


def test_chunked_entropy_matches_full_softmax(monkeypatch):
    estimator = _estimator(route_discount=False)
    logits = torch.tensor(
        [[-4.0, 0.0, 1.0, 8.0, -2.0], [2.0, 2.0, -1.0, 0.5, 0.0]]
    )
    probs = torch.softmax(logits.float(), dim=-1)
    entropy = -(probs * probs.log()).sum(dim=-1)
    expected = [svip_entropy_lower_bound(value) for value in entropy.tolist()]

    monkeypatch.setattr(model_free_acceptance, "_ENTROPY_FULL_MAX_ELEMENTS", 0)
    estimator.set_token_features_from_logits(logits)
    estimator.run_predictor(2, torch.empty(2, 1))

    assert estimator.alpha_buf.tolist() == pytest.approx(expected, abs=1e-6)


def test_route_overlap_matches_expert_ids_not_topk_slots():
    estimator = _estimator()
    # Same distribution in a different top-k order must not look disturbed.
    _record(estimator, 0, [1, 2], [0.7, 0.3], [2, 1], [0.3, 0.7])
    _record(estimator, 1, [4, 5], [0.6, 0.4], [4, 5], [0.6, 0.4])
    estimator.set_token_features_from_logits(torch.tensor([[20.0, -20.0]]))
    estimator.run_predictor(1, torch.empty(1, 1))

    assert estimator.route_overlap_buf[0].item() == pytest.approx(1.0)
    assert estimator.alpha_buf[0].item() == pytest.approx(1.0, abs=1e-5)


def test_typical_route_overlap_does_not_double_discount_entropy_signal():
    estimator = _estimator()
    # Layer 0 shares only expert 2: min(0.3, 0.4) = 0.3. Layer 1 is exact.
    _record(estimator, 0, [1, 2], [0.7, 0.3], [2, 3], [0.4, 0.6])
    _record(estimator, 1, [4, 5], [0.6, 0.4], [4, 5], [0.6, 0.4])
    estimator.set_token_features_from_logits(torch.zeros(1, 4))
    estimator.run_predictor(1, torch.empty(1, 1))

    entropy_signal = svip_entropy_lower_bound(np.log(4.0), gamma=0.2)
    assert estimator.route_overlap_buf[0].item() == pytest.approx(0.65)
    assert estimator.route_factor_buf[0].item() == pytest.approx(1.0)
    assert estimator.alpha_buf[0].item() == pytest.approx(entropy_signal, abs=1e-6)


def test_abnormally_low_route_overlap_discounts_below_floor():
    estimator = _estimator(layers=1, route_floor=0.5)
    _record(estimator, 0, [1, 2], [0.75, 0.25], [2, 3], [0.25, 0.75])
    estimator.set_token_features_from_logits(torch.zeros(1, 4))
    estimator.run_predictor(1, torch.empty(1, 1))

    entropy_signal = svip_entropy_lower_bound(np.log(4.0), gamma=0.2)
    assert estimator.route_overlap_buf[0].item() == pytest.approx(0.25)
    assert estimator.route_factor_buf[0].item() == pytest.approx(0.5)
    assert estimator.alpha_buf[0].item() == pytest.approx(
        0.5 * entropy_signal, abs=1e-6
    )


def test_reroute_kl_mode_replaces_constant_c_with_raw_route_risk():
    estimator = _estimator(
        layers=2,
        svip_mode="reroute_kl",
        route_kl_scale=2.0,
        record_route=True,
        route_discount=False,
    )
    # Layer overlap is 0.3 and 1.0, so mean overlap/base alpha is 0.65.
    _record(estimator, 0, [1, 2], [0.7, 0.3], [2, 3], [0.4, 0.6])
    _record(estimator, 1, [4, 5], [0.6, 0.4], [4, 5], [0.6, 0.4])
    estimator.set_entropy_from_sampler(torch.tensor([np.log(4.0)]))
    estimator.run_predictor(1, torch.empty(1, 1))

    expected_risk = 0.35
    expected_kl = 2.0 * expected_risk**2
    assert estimator.route_overlap_buf[0].item() == pytest.approx(0.65)
    assert estimator.route_risk_buf[0].item() == pytest.approx(expected_risk)
    assert estimator.route_kl_buf[0].item() == pytest.approx(expected_kl)
    assert estimator.svip_base_alpha_buf[0].item() == pytest.approx(0.65)
    assert estimator.alpha_buf[0].item() == pytest.approx(0.65)
    assert estimator.dynamic_c_buf[0].item() == pytest.approx(
        expected_kl / (2.0 * np.log(4.0))
    )


def test_reroute_kl_mode_predicts_one_without_reroute_at_high_entropy():
    estimator = _estimator(
        layers=1,
        svip_mode="reroute_kl",
        record_route=True,
        route_discount=False,
    )
    _record(estimator, 0, [1, 2], [0.5, 0.5], [1, 2], [0.5, 0.5])
    estimator.set_entropy_from_sampler(torch.tensor([10.0]))
    estimator.run_predictor(1, torch.empty(1, 1))

    assert estimator.entropy_lower_bound_buf[0].item() == 0.0
    assert estimator.route_kl_buf[0].item() == 0.0
    assert estimator.alpha_buf[0].item() == 1.0


def test_reroute_entropy_mode_uses_dynamic_route_conditioned_c():
    estimator = _estimator(
        layers=1,
        svip_mode="reroute_entropy",
        route_kl_scale=1.25,
        record_route=True,
        route_discount=False,
    )
    _record(estimator, 0, [1, 2], [0.8, 0.2], [1, 3], [0.6, 0.4])
    estimator.set_entropy_from_sampler(torch.tensor([0.5]))
    estimator.run_predictor(1, torch.empty(1, 1))

    # overlap=min(0.8, 0.6)=0.6, so c_t=1.25*(1-0.6)=0.5.
    assert estimator.dynamic_c_buf[0].item() == pytest.approx(0.5)
    assert estimator.route_kl_buf[0].item() == pytest.approx(0.5)
    assert estimator.alpha_buf[0].item() == pytest.approx(0.5)


def test_readback_exposes_ablation_diagnostics_and_original_routes():
    estimator = _estimator(layers=1)
    _record(estimator, 0, [7, 8], [0.75, 0.25], [7, 9], [0.8, 0.2])
    estimator.set_token_features_from_logits(torch.tensor([[3.0, 1.0, 0.0]]))
    estimator.original_route_readback_enabled = True
    estimator.run_predictor(1, torch.empty(1, 1))

    alphas, routes = estimator.read_outputs(
        [SimpleNamespace(seq_id=11)], include_original_routes=True
    )
    diagnostics = estimator.get_last_diagnostics()
    assert 0.0 <= alphas[0] <= 1.0
    assert routes.shape == (1, 1, 2)
    assert routes[:, 0, :].tolist() == [[7.0, 8.0]]
    assert diagnostics["acceptance_model_free_route_overlap"] == pytest.approx(
        [0.75]
    )
    assert diagnostics["acceptance_model_free_route_factor"] == pytest.approx(
        [1.0]
    )
    assert len(
        diagnostics["acceptance_model_free_entropy_lower_bound"]
    ) == 1


def _validation_config(**overrides):
    values = {
        "draft_stop_policy": "tpot",
        "max_draft_tokens": 4,
        "draft_top_c": 0,
        "draft_reroute_policy": "entropy_cache_bias",
        "draft_reroute_gamma0": 4.0,
        "draft_reroute_miss_gate": 0.25,
        "draft_reroute_artifact": "",
        "acceptance_strategy": "greedy",
        "spec_verify_miss_policy": "cpu",
        "acceptance_predictor_kind": "model_free",
        "acceptance_predictor_step_horizon": 32,
        "acceptance_model_free_entropy_gamma": 0.2,
        "acceptance_model_free_svip_mode": "entropy",
        "acceptance_model_free_route_kl_scale": 2.0,
        "acceptance_model_free_route_floor": 0.5,
        "acceptance_model_free_route_source": "overlap",
        "acceptance_model_free_signal_interval": 1,
        "acceptance_predictor_enabled": True,
        "acceptance_predictor_path": "",
        "inference_mode": "spec",
        "transfer_aware_profile": False,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def test_model_free_config_needs_no_checkpoint():
    validate_speculative(_validation_config())


def test_trained_config_still_requires_checkpoint():
    with pytest.raises(AssertionError, match="requires acceptance_predictor_path"):
        validate_speculative(
            _validation_config(acceptance_predictor_kind="trained")
        )
