"""Published ordering must preserve dispatch, including rejection backtracking."""
from dataclasses import asdict
import random

import pytest

from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def build(*, streaming=False, policy="lru", strategy="lru", seed=0):
    rng = random.Random(seed)
    pool = {layer: {expert: _weights() for expert in range(16)} for layer in range(4)}
    caches = {layer: _make_cache(num_experts=16, slots=4, cpu_pool=pool[layer]) for layer in pool}
    for layer, cache in caches.items():
        for expert in range(4):
            cache.put_to_slot(expert, expert, pool[layer][expert]["gate_up"], pool[layer][expert]["down"])
    cfg = _config(predictive_next_segment=True, predictive_reroute_confidence=True,
                  predictive_candidate_streaming=streaming, predictive_admission_policy=policy,
                  predictive_admission_margin=.25, cache_strategy=strategy,
                  draft_prefetch_segment_size=2, verify_prefetch_segment_size=2,
                  draft_prefetch_min_per_boundary=3, draft_prefetch_max_per_boundary=3,
                  verify_prefetch_max_per_boundary=3)
    rt = _build_runtime(caches, pool, cfg)
    rt.begin_draft_iteration(10)
    for layer in range(4):
        scores = [rng.random() for _ in range(16)]
        # Partially ready mixed sources with empty/all-hit snapshots too.
        ids = list(range(4)) if seed % 3 == 0 and layer == 2 else list(range(16))
        meta = _meta(layer, ids, 10, weights=scores[:len(ids)])
        (rt.observe_draft if layer % 2 else rt.observe_verify)(meta, 10)
        cache = caches[layer]
        cache.last_access_step[:] = [rng.randrange(5) for _ in range(16)]
        cache.access_count[:] = [rng.randrange(30) for _ in range(16)]
        rt._round_loaded[layer] = {expert for expert in range(16) if rng.randrange(8) == 0}
        if seed % 2:
            cache.active_slot_pending_expert[1] = 15
    return rt


@pytest.mark.parametrize("phase", ["draft", "verify"])
@pytest.mark.parametrize("policy", ["lru", "signal", "lru_margin"])
@pytest.mark.parametrize("strategy", ["lru", "lfu"])
@pytest.mark.parametrize("rank_limit", ["0", "1", "2"])
def test_streaming_matches_eager_transactions(phase, policy, strategy, rank_limit, monkeypatch):
    monkeypatch.setenv("NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER", rank_limit)
    for seed in range(8):
        pair = [build(streaming=s, policy=policy, strategy=strategy, seed=seed) for s in [False, True]]
        results = []
        for rt in pair:
            if phase == "draft":
                n = rt.submit_draft_segment_indexed_prefetch(step_id=11, phase="start", frontier_layer_idx=0)
            else:
                rt.end_draft_iteration()
                n = rt.submit_verify_segment_prefetch(step_id=11, target_layer_start=2, target_layer_end=4)
            results.append((n, [(key, t.active_slot_idx, t.active_generation, t.active_slot_prev_expert)
                               for key, t in rt.inflight.items()], dict(rt._round_loaded),
                            [c.active_slot_pending_expert[:] for c in rt.layer_caches.values()]))
        assert results[0] == results[1]


@pytest.mark.parametrize("step", [9, 10, 11, 40, 75])
@pytest.mark.parametrize("limit", [None, 1, 3, 8])
def test_cursor_matches_full_sorted_candidates_and_expiry(step, limit):
    for seed in range(6):
        a, b = [build(seed=seed) for _ in range(2)]
        kwargs = dict(layer_start=0, layer_end=4, step_id=step,
                      inflight_keys={(1, 8), (2, 9)}, max_candidates=limit)
        # Eager bounded legacy uses a static formula even for future diagnostic
        # calls. Compare the explicit clamped-age unbounded reference there.
        ref_kwargs = {**kwargs, "max_candidates": None if step < 10 else limit}
        reference = a._cyclic_segment_candidates(**ref_kwargs)
        if limit is not None:
            reference = reference[:limit]
        streamed = list(b._iter_cyclic_segment_candidates(**kwargs))
        assert [asdict(c) for c in reference] == [asdict(c) for c in streamed]


def test_cursor_does_not_reintroduce_an_initially_resident_expert_after_eviction():
    rt = build(policy="signal", seed=4)
    query = dict(layer_start=0, layer_end=4, step_id=11, inflight_keys=set())
    cursor = rt._iter_cyclic_segment_candidates(**query)
    expected = [asdict(c) for c in rt._cyclic_segment_candidates(**query)]
    for cache in rt.layer_caches.values():
        cache.expert_to_slot.clear()
        cache.active_slot_pending_expert[:] = [-1] * 4
    assert [asdict(c) for c in cursor] == expected


def test_linear_age_does_not_rebuild_published_order(monkeypatch):
    rt = build(seed=2)
    index = rt.verify_segment_index
    orders = {key: value for key, value in index._ranked_cache_by_segment.items()}
    for step in range(11, 30):
        list(rt._iter_cyclic_segment_candidates(layer_start=0, layer_end=4,
             step_id=step, inflight_keys=set(), max_candidates=3))
    assert all(index._ranked_cache_by_segment[key] is value for key, value in orders.items())


def test_actual_cursor_timing_is_exported_and_reset_with_runtime_profile():
    rt = build(streaming=True, seed=4)
    assert rt.submit_draft_segment_indexed_prefetch(step_id=11, phase="start", frontier_layer_idx=0) > 0
    profile = rt.get_profile(reset=True)
    assert profile["predictive_candidate_cursor_count"] > 0
    assert profile["predictive_candidate_cursor_ms"] > 0
    assert "predictive_candidate_cursor_count" not in rt.get_profile()
