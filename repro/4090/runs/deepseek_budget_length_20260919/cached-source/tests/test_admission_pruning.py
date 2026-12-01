"""Rejection pruning must preserve each boundary's successful transactions."""
import random

import pytest

from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


@pytest.mark.parametrize('phase', ['draft', 'verify'])
@pytest.mark.parametrize('policy', ['signal', 'lru_margin'])
@pytest.mark.parametrize('strategy', ['lru', 'lfu'])
@pytest.mark.parametrize('source', ['draft', 'verify'])
def test_pruning_matches_unpruned_reservations_and_protection(phase, policy, strategy, source, monkeypatch):
    monkeypatch.setenv('NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER', '0')
    pruned_count, submitted_count = 0, 0
    for seed in range(10):
        rng = random.Random(seed)
        scores = {layer: ([1.] * 4 + [.2] * 12 if seed == 0 else [rng.random() for _ in range(16)])
                  for layer in range(4)}
        access = {layer: [rng.randrange(5) for _ in range(16)] for layer in range(4)}
        frequency = {layer: [rng.randrange(30) for _ in range(16)] for layer in range(4)}
        protection = {layer: {expert for expert in range(16) if seed and rng.randrange(8) == 0}
                      for layer in range(4)}
        runtimes = []
        for pruning in (False, True):
            pool = {layer: {expert: _weights() for expert in range(16)} for layer in range(4)}
            caches = {layer: _make_cache(num_experts=16, slots=4, cpu_pool=pool[layer]) for layer in pool}
            for layer, cache in caches.items():
                for expert in range(4):
                    cache.put_to_slot(expert, expert, pool[layer][expert]['gate_up'], pool[layer][expert]['down'])
            cfg = _config(predictive_next_segment=True, predictive_reroute_confidence=True,
                          predictive_admission_policy=policy, predictive_admission_margin=.25,
                          predictive_admission_prune=pruning, cache_strategy=strategy,
                          draft_prefetch_segment_size=2, verify_prefetch_segment_size=2,
                          draft_prefetch_min_per_boundary=3, draft_prefetch_max_per_boundary=3,
                          verify_prefetch_max_per_boundary=3)
            rt = _build_runtime(caches, pool, cfg)
            rt.begin_draft_iteration(10)
            for layer in range(4):
                meta = _meta(layer, list(range(16)), 10, mode=source, weights=scores[layer])
                (rt.observe_draft if source == 'draft' else rt.observe_verify)(meta, 10)
                caches[layer].last_access_step[:] = access[layer]
                caches[layer].access_count[:] = frequency[layer]
                rt._round_loaded[layer] = set(protection[layer])
                if seed % 3 == 2:
                    caches[layer].active_slot_pending_expert[1] = 15
            if phase == 'draft':
                count = rt.submit_draft_segment_indexed_prefetch(step_id=10, phase='start', frontier_layer_idx=0)
            else:
                rt.end_draft_iteration()
                count = rt.submit_verify_segment_prefetch(step_id=10, target_layer_start=2, target_layer_end=4)
            runtimes.append((rt, count))
        (a, na), (b, nb) = runtimes
        assert na == nb
        submitted_count += nb
        transactions = lambda rt: [(key, ticket.active_slot_idx, ticket.active_generation, ticket.active_slot_prev_expert)
                                    for key, ticket in rt.inflight.items()]
        assert transactions(a) == transactions(b)
        assert a._round_loaded == b._round_loaded
        for layer in range(4):
            assert a.layer_caches[layer].active_slot_pending_expert == b.layer_caches[layer].active_slot_pending_expert
        assert b._profile['predictive_cyclic_signal_admission_checks'] <= a._profile['predictive_cyclic_signal_admission_checks']
        pruned_count += b._profile[f'predictive_cyclic_{phase}_admission_pruned_candidate_count']
    assert pruned_count > 0
    assert submitted_count > 0
