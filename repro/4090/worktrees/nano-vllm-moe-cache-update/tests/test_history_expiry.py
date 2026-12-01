"""History lifetime across expiry, re-observation, and read-only cursors."""
from dataclasses import asdict

import pytest

from test_candidate_streaming import build
from test_predictive_prefetch import _meta


@pytest.mark.parametrize("expire", [False, True])
def test_reobservation_after_expired_query_exposes_legacy_lifetime_difference(expire):
    scores = []
    for streaming in [False, True]:
        rt = build(streaming=streaming, seed=4)
        rt.config.predictive_history_expire_on_observe = expire
        step = 11 + rt.config.prefetch_history_ttl_steps
        kwargs = dict(layer_start=0, layer_end=1, step_id=step, inflight_keys=set())
        candidates = (list(rt._iter_cyclic_segment_candidates(**kwargs)) if streaming
                      else rt._cyclic_segment_candidates(**kwargs))
        assert not candidates
        rt.observe_verify(_meta(0, [8], step+1, mode='verify', weights=[1.]), step+1)
        scores.append(rt.verify_segment_index.entries_by_segment[0][(0, 8)].score_sum)
    assert scores[0] == 1.
    if expire:
        assert scores[1] == 1.
    else:
        # Existing cursor TTL gates visibility but retains old accumulators.
        # This is a policy difference, not full lifetime equivalence.
        assert scores[1] > scores[0]


@pytest.mark.parametrize("beyond_ttl", [False, True])
def test_observation_expiry_is_strict_and_independent_of_intervening_queries(beyond_ttl):
    rt = build(streaming=True, seed=4)
    rt.config.predictive_history_expire_on_observe = True
    old = rt.verify_segment_index.entries_by_segment[0][(0, 8)]
    score = old.score_sum
    step = 10 + rt.config.prefetch_history_ttl_steps + int(beyond_ttl)
    rt.observe_verify(_meta(0, [8], step, mode='verify', weights=[1.]), step)
    new = rt.verify_segment_index.entries_by_segment[0][(0, 8)]
    assert new.score_sum == pytest.approx(1. if beyond_ttl else 1. + rt.config.prefetch_history_decay * score)
    assert new.first_seen_step == (step if beyond_ttl else 10)
    assert (new is old) is (not beyond_ttl)


@pytest.mark.parametrize("experts", [[], [0]])
def test_empty_or_all_hit_observation_expires_only_observed_layers(experts):
    rt = build(streaming=True, seed=4)
    rt.config.predictive_history_expire_on_observe = True
    untouched = {key:asdict(entry) for key, entry in rt.verify_segment_index.entries_by_segment[1].items()}
    slots = [(cache.slot_to_expert[:], cache.active_slot_pending_expert[:]) for cache in rt.layer_caches.values()]
    step = 11 + rt.config.prefetch_history_ttl_steps
    rt.observe_verify(_meta(0, experts, step, mode='verify', weights=[1.] * len(experts)), step)
    assert not rt.verify_segment_index.entries_by_segment[0]
    assert {key:asdict(entry) for key, entry in rt.verify_segment_index.entries_by_segment[1].items()} == untouched
    assert [(cache.slot_to_expert[:], cache.active_slot_pending_expert[:]) for cache in rt.layer_caches.values()] == slots
    assert rt._verify_history_step_by_layer[0] == step
    assert rt.get_profile()['predictive_cyclic_history_observe_expired_candidate_count'] > 0
    # Duplicate and delayed observations cannot repeat expiry or roll readiness back.
    count = rt.get_profile()['predictive_cyclic_history_observe_expired_candidate_count']
    rt.observe_verify(_meta(0, [8], step-1, mode='verify'), step-1)
    assert not rt.verify_segment_index.entries_by_segment[0]
    assert rt.get_profile()['predictive_cyclic_history_observe_expired_candidate_count'] == count


def test_prefill_history_also_restarts_an_expired_accumulator():
    rt = build(streaming=True, seed=4)
    rt.config.predictive_history_expire_on_observe = True
    rt.observe_prefill(_meta(0, [8], 10, mode='prefill', weights=[3.]), 10)
    step = 11 + rt.config.prefetch_history_ttl_steps
    rt.observe_prefill(_meta(0, [8], step, mode='prefill', weights=[1.]), step)
    entry = rt.long_term_segment_index.entries_by_segment[0][(0, 8)]
    assert entry.score_sum == 1. and entry.first_seen_step == step
