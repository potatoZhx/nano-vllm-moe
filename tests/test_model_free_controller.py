import pytest

from nanovllm.engine.speculative.model_free_controller import (
    BucketRouteCostEnsemble,
    DepthAcceptanceMixer,
)


def test_depth_mixer_is_sleeping_and_depth_local():
    mixer = DepthAcceptanceMixer(4, hierarchy_weight=2.0)

    cold_prediction, cold_weights = mixer.predict(
        3, {"online": 0.9, "logits": 0.7}
    )
    assert cold_weights == pytest.approx({"online": 0.5, "logits": 0.5})
    assert cold_prediction == pytest.approx(0.8)
    assert "route" not in cold_weights

    for _ in range(4):
        mixer.observe(
            3,
            0.0,
            {"online": 0.9, "logits": 0.7, "route": 0.1},
        )
    _, learned = mixer.predict(
        3, {"online": 0.9, "logits": 0.7, "route": 0.1}
    )
    assert learned["route"] > learned["logits"] > learned["online"]

    # Evidence at depth three is only a hierarchical prior at depth one.
    _, other_depth = mixer.predict(
        1, {"online": 0.9, "logits": 0.7, "route": 0.1}
    )
    assert other_depth["route"] > other_depth["online"]
    assert other_depth["route"] < learned["route"]


def test_depth_safe_mixer_falls_back_until_paired_expert_is_no_worse():
    mixer = DepthAcceptanceMixer(
        4,
        hierarchy_weight=2.0,
        safe_fallback=True,
    )

    cold_prediction, cold_weights = mixer.predict(
        3,
        {"online": 0.9, "logits": 0.7, "route": 0.1},
    )
    assert cold_weights == {"online": 1.0}
    assert cold_prediction == pytest.approx(0.9)

    # The logits expert is better on these paired targets, whereas route is
    # substantially worse.  Two outcomes are the minimum evidence for the
    # scale-free one-standard-error admission rule.
    for _ in range(2):
        mixer.observe(
            3,
            1.0,
            {"online": 0.6, "logits": 0.9, "route": 0.1},
        )
    _, learned = mixer.predict(
        3,
        {"online": 0.6, "logits": 0.9, "route": 0.1},
    )
    assert learned["logits"] > learned["online"]
    assert "route" not in learned

    profile = mixer.profile()
    assert profile["policy"] == "depth_safe_hedge"
    assert profile["paired_fallback"]["by_depth"]["3"]["logits"][
        "safe"
    ] is True
    assert profile["paired_fallback"]["by_depth"]["3"]["route"][
        "safe"
    ] is False


def test_bucket_route_cost_ensemble_uses_route_and_reroute_signals():
    ensemble = BucketRouteCostEnsemble(hierarchy_weight=2.0)
    light = {
        "cpu_ratio": 0.1,
        "weighted_cpu_ratio": 0.1,
        "unique_miss_ratio": 0.1,
        "reroute_overlap": 0.9,
        "signal_age": 0.0,
    }
    heavy = {
        "cpu_ratio": 0.9,
        "weighted_cpu_ratio": 0.8,
        "unique_miss_ratio": 0.7,
        "reroute_overlap": 0.2,
        "signal_age": 0.0,
    }
    for snapshot, outcome in ((light, 11.0), (heavy, 19.0)) * 4:
        ensemble.observe(
            base_ms=10.0,
            verify_tokens=5,
            snapshot=snapshot,
            outcome_ms=outcome,
        )

    prediction = ensemble.predict(
        base_ms=10.0,
        verify_tokens=5,
        snapshot=heavy,
    )
    assert prediction["prediction_ms"] > 10.0
    assert prediction["features"]["cpu_route_work"] == pytest.approx(4.5)
    assert prediction["features"]["reroute_gap_work"] == pytest.approx(4.0)
    assert prediction["weights"]["base"] < 0.5
    assert prediction["accuracy_gate"] is True
    profile = ensemble.profile()
    assert profile["global_mae_ms"]["base"] == pytest.approx(5.0)
    assert profile["global_relative_mae"]["base"] < 1.0


def test_bucket_route_cost_ensemble_falls_back_on_paired_regression():
    ensemble = BucketRouteCostEnsemble(hierarchy_weight=2.0)
    snapshot = {
        "cpu_ratio": 0.8,
        "weighted_cpu_ratio": 0.8,
        "unique_miss_ratio": 0.8,
        "reroute_overlap": 0.2,
        "signal_age": 0.0,
    }
    assert ensemble.predict(
        base_ms=10.0, verify_tokens=4, snapshot=snapshot
    )["accuracy_gate"] is False

    # First teach the route regressors an inappropriate positive correction,
    # then make the stable base predictor win the paired prequential score.
    for outcome in (20.0, 20.0, 10.0, 10.0, 10.0, 10.0):
        ensemble.observe(
            base_ms=10.0,
            verify_tokens=4,
            snapshot=snapshot,
            outcome_ms=outcome,
        )
    prediction = ensemble.predict(
        base_ms=10.0, verify_tokens=4, snapshot=snapshot
    )
    assert prediction["prediction_ms"] > 10.0
    assert prediction["accuracy_gate"] is False
    assert ensemble.profile()["paired_fallback"]["by_bucket"]["4"][
        "accuracy_gate"
    ] is False


def test_reroute_feature_is_age_shrunk_but_route_work_remains_causal():
    ensemble = BucketRouteCostEnsemble(hierarchy_weight=1.0)
    fresh = {
        "cpu_ratio": 0.5,
        "weighted_cpu_ratio": 0.4,
        "unique_miss_ratio": 0.3,
        "reroute_overlap": 0.5,
        "signal_age": 0.0,
    }
    stale = dict(fresh, signal_age=8.0)
    _, fresh_features = ensemble.predictions(
        base_ms=10.0, verify_tokens=6, snapshot=fresh
    )
    _, stale_features = ensemble.predictions(
        base_ms=10.0, verify_tokens=6, snapshot=stale
    )
    assert stale_features["cpu_route_work"] == fresh_features["cpu_route_work"]
    assert stale_features["reroute_gap_work"] == pytest.approx(
        fresh_features["reroute_gap_work"] / 3.0
    )
