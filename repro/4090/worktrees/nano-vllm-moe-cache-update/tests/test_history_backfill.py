"""Fresh history backfills spare draft predictions without bypassing confidence."""
import pytest

from test_predictive_cyclic_prefetch import runtime, candidates
from test_predictive_prefetch import _meta


def setup_runtime():
    rt = runtime()
    rt.config.predictive_history_backfill = True
    rt.config.cache_strategy = 'lru'
    rt.note_verify_step(9)
    rt.observe_verify(_meta(1, [2, 3], 9, mode='verify', weights=[2., 1.]), 9)
    rt.begin_draft_iteration(10)
    rt.observe_draft(_meta(1, [0], 10), 10)
    return rt


def test_backfill_is_opt_in_draft_only_and_counts_successful_transfers():
    rt = setup_runtime()
    assert [c.expert_idx for c in candidates(rt)] == [2, 3]
    rt.config.predictive_history_backfill = False
    assert candidates(rt) == []
    rt.config.predictive_history_backfill = True
    rt.end_draft_iteration()
    assert candidates(rt) == []
    rt.begin_draft_iteration(11)
    rt.observe_draft(_meta(1, [0], 11), 11)
    assert rt.submit_draft_segment_indexed_prefetch(step_id=11, phase='start', frontier_layer_idx=0) == 1
    # The second candidate cannot evict the current draft's known hit in slot 0.
    assert set(rt.inflight) == {(1, 2)}
    assert rt.layer_caches[1].slot_to_expert[0] == 0
    assert rt._profile['predictive_cyclic_draft_submit_history_backfill_count'] == 1


@pytest.mark.parametrize('confidence', [0., .25, 1.])
def test_backfill_uses_current_causal_confidence_without_mutating_history(confidence):
    rt = setup_runtime()
    rt.begin_draft_iteration(11)
    meta = _meta(1, [0], 11)
    meta[1].draft_route_confidence = confidence
    rt.observe_draft(meta, 11)
    result = candidates(rt, step=11)
    if confidence == 0:
        assert result == []
    else:
        assert result[0].confidence == confidence
        assert result[0].priority == pytest.approx(confidence * (1.2*2. + .1) - .01*2)
    entry = rt.verify_segment_index.entries_by_segment[1][(1, 2)]
    assert entry.confidence == 1.


def test_old_layer_or_old_expert_history_cannot_backfill():
    rt = setup_runtime()
    rt.note_verify_step(12)
    assert candidates(rt, step=12) == []
    rt.publish_verify_history(_meta(1, [4], 12, mode='verify'), 12)
    assert [c.expert_idx for c in candidates(rt, step=12)] == [4]
    # The decay window retains old entries, but these are not eligible backfill.
    assert (1, 2) in rt.verify_segment_index.entries_by_segment[1]


def test_primary_predictions_keep_priority_and_rank_limit():
    rt = setup_runtime()
    rt.observe_draft(_meta(2, [4], 10, weights=[.01]), 10)
    query = dict(layer_start=1, layer_end=3, step_id=10, inflight_keys=set())
    all_candidates = rt._cyclic_segment_candidates(**query)
    assert [(c.layer_idx, c.expert_idx) for c in all_candidates] == [(2, 4), (1, 2), (1, 3)]
    limited = rt._cyclic_segment_candidates(**query, max_candidates=1)
    assert [(c.layer_idx, c.expert_idx) for c in limited] == [(2, 4)]
    rt.begin_draft_iteration(11)
    rt.observe_draft(_meta(1, [4], 11), 11)
    assert [c.expert_idx for c in candidates(rt, step=11)] == [4]


def test_pending_misses_are_not_duplicated_and_all_hot_slots_reject_backfill():
    rt = setup_runtime()
    cache = rt.layer_caches[1]
    cache.active_slot_pending_expert[1] = 2
    rt.begin_draft_iteration(11)
    rt.observe_draft(_meta(1, [0, 2], 11), 11)
    assert [c.expert_idx for c in candidates(rt, step=11)] == [3]
    assert rt.submit_draft_segment_indexed_prefetch(step_id=11, phase='start', frontier_layer_idx=0) == 0
    assert not rt.inflight
    assert not any(rt._round_loaded.values())


def test_late_draft_does_not_restore_an_old_confidence_or_hit_set():
    rt = setup_runtime()
    old = _meta(1, [0], 10)
    rt.begin_draft_iteration(11)
    newer = _meta(1, [0], 11)
    newer[1].draft_route_confidence = 0.
    rt.observe_draft(newer, 11)
    rt.observe_draft(old, 10)
    assert candidates(rt, step=11) == []
    rt.end_draft_iteration()
    rt.begin_draft_iteration(15)
    rt.observe_draft(old, 10)
    assert 1 not in rt._draft_signal_step_by_layer
