"""Compare whole index snapshots across metadata and pending transitions."""
from dataclasses import asdict
import random

import pytest

from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


@pytest.mark.parametrize("policy", ["lru", "signal", "lru_margin"])
@pytest.mark.parametrize("optimization", ["index", "lazy", "both"])
def test_index_fast_path_matches_reference_with_partial_and_late_metadata(policy, optimization):
    rng = random.Random(22)
    pool = {layer: {expert: _weights() for expert in range(12)} for layer in range(12)}
    runtimes = []
    for fast in [False, True]:
        caches = {layer: _make_cache(num_experts=12, slots=4, cpu_pool=weights)
                  for layer, weights in pool.items()}
        for cache in caches.values():
            for slot in range(4):
                cache.put_to_slot(slot, slot, _weights()["gate_up"], _weights()["down"])
        cfg = _config(predictive_next_segment=True, predictive_reroute_confidence=True,
                      predictive_index_fast_path=fast and optimization in {'index', 'both'},
                      predictive_rank_cache_lazy=fast and optimization in {'lazy', 'both'},
                      predictive_admission_policy=policy,
                      draft_prefetch_segment_size=4, verify_prefetch_segment_size=4)
        runtimes.append(_build_runtime(caches, pool, cfg))
    for step in range(1, 61):
        layers = rng.sample(range(12), rng.randrange(1, 13))
        metadata = {}
        for layer in layers:
            ids = rng.sample(range(12), rng.randrange(1, 9))
            metadata.update(_meta(layer, ids, step, weights=[rng.random() for _ in ids]))
            metadata[layer].draft_route_confidence = rng.random()
        pending = {layer: rng.choice([-1, 4, 5, 6]) for layer in range(12)}
        snapshots = []
        for rt in runtimes:
            if step % 5 == 1:
                rt.end_draft_iteration()
            rt.begin_draft_iteration(step)
            for layer, cache in rt.layer_caches.items():
                cache.active_slot_pending_expert[0] = pending[layer]
            rt.observe_prefill(metadata, step)
            rt.observe_verify(metadata, step)
            rt.observe_draft(metadata, step)
            rt.observe_draft(metadata, step-1)  # late metadata cannot overwrite newer layers
            candidates = rt._cyclic_segment_candidates(layer_start=0, layer_end=12,
                step_id=step, inflight_keys={(1, 7), (5, 8)})
            limited = {name: [[asdict(c) for c in getattr(rt, name).candidates_for_layer_range(
                layer_start=0, layer_end=12, step_id=step, layer_caches=rt.layer_caches,
                inflight_keys={(1, 7), (5, 8)}, max_candidates=limit)] for limit in [1, 4, 9]]
                       for name in ['draft_segment_index', 'verify_segment_index', 'long_term_segment_index']}
            snapshots.append(([asdict(c) for c in candidates], limited, {
                name: {s: {key: asdict(v) for key, v in entries.items()}
                       for s, entries in getattr(rt, name).entries_by_segment.items()}
                for name in ['draft_segment_index', 'verify_segment_index', 'long_term_segment_index']}))
        assert snapshots[0] == snapshots[1]
