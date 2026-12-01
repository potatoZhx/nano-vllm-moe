"""Historical observation is independent of momentary cache/transfer eligibility."""
from dataclasses import asdict
import pytest

from test_predictive_cyclic_prefetch import runtime, candidates
from test_predictive_prefetch import _meta, _weights


@pytest.mark.parametrize("retain", [False, True])
@pytest.mark.parametrize("source", ["prefill", "verify"])
def test_resident_history_becomes_eligible_after_eviction_without_new_metadata(retain, source):
    rt = runtime()
    rt.config.predictive_history_retain_residents = retain
    cache = rt.layer_caches[1]
    getattr(rt, "observe_"+source)(_meta(1, [0], 8, mode=source), 8)
    before = cache.access_count[:]
    rt.begin_draft_iteration(9)
    assert candidates(rt, step=9) == []
    cache.put_to_slot(0, 4, _weights()["gate_up"], _weights()["down"])
    result = candidates(rt, step=9)
    assert [c.expert_idx for c in result] == ([0] if retain else [])
    if retain:
        assert result[0].last_seen_step == 8
    assert cache.access_count == before


@pytest.mark.parametrize("retain", [False, True])
def test_pending_history_becomes_eligible_after_cancellation_and_never_duplicates(retain):
    rt = runtime()
    rt.config.predictive_history_retain_residents = retain
    cache = rt.layer_caches[1]
    cache.active_slot_pending_expert[1] = 2
    rt.observe_verify(_meta(1, [2], 8, mode="verify"), 8)
    rt.begin_draft_iteration(9)
    assert candidates(rt, step=9) == []
    cache.active_slot_pending_expert[1] = -1
    assert [c.expert_idx for c in candidates(rt, step=9)] == ([2] if retain else [])


def test_cached_reobservation_refreshes_history_generation_without_double_decay():
    rt = runtime()
    rt.config.predictive_history_retain_residents = True
    rt.observe_verify(_meta(1, [2], 8, mode="verify"), 8)
    cache = rt.layer_caches[1]
    cache.put_to_slot(1, 2, _weights()["gate_up"], _weights()["down"])
    newer = _meta(1, [2], 9, mode="verify", weights=[3.])
    rt.publish_verify_history(newer, 9)
    entry = rt.verify_segment_index.entries_by_segment[1][(1, 2)]
    expected = asdict(entry)
    assert entry.last_seen_step == 9 and entry.score_sum == pytest.approx(.9+3.)
    rt.observe_verify(newer, 9)
    rt.publish_verify_history(_meta(1, [2], 8, mode="verify"), 8)
    assert asdict(entry) == expected


def test_retaining_history_does_not_bypass_zero_draft_confidence():
    rt = runtime()
    rt.config.predictive_history_retain_residents = True
    rt.config.predictive_history_backfill = True
    rt.observe_verify(_meta(1, [2], 8, mode="verify"), 8)
    rt.note_verify_step(8)
    rt.begin_draft_iteration(9)
    draft = _meta(1, [0], 9)
    draft[1].draft_route_confidence = 0.
    rt.observe_draft(draft, 9)
    assert candidates(rt, step=9) == []


def test_retention_leaves_ground_truth_counts_identical():
    pair = [runtime(), runtime()]
    pair[1].config.predictive_history_retain_residents = True
    for step in range(1, 20):
        for rt in pair:
            rt.observe_verify(_meta(1, [0, 2, 3], step, mode="verify"), step)
        assert pair[0].layer_caches[1].access_count == pair[1].layer_caches[1].access_count
        assert pair[0].layer_caches[1].last_access_step == pair[1].layer_caches[1].last_access_step


def test_latest_window_with_retention_keeps_only_new_observation_after_eviction():
    rt = runtime()
    rt.config.predictive_history_retain_residents = True
    rt.config.predictive_verify_history_window = "latest"
    rt.observe_verify(_meta(1, [2], 8, mode="verify"), 8)
    rt.observe_verify(_meta(1, [0], 9, mode="verify"), 9)
    rt.begin_draft_iteration(10)
    assert candidates(rt, step=10) == []
    rt.layer_caches[1].put_to_slot(0, 4, _weights()["gate_up"], _weights()["down"])
    assert [(c.expert_idx, c.last_seen_step) for c in candidates(rt, step=10)] == [(0, 9)]
