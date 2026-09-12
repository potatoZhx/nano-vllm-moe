"""Real runtime/index/cache integration for cyclic, confidence-weighted admission."""
import pytest

from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def runtime():
    pool = {layer: {expert: _weights() for expert in range(5)} for layer in range(4)}
    caches = {layer: _make_cache(num_experts=5, slots=2, cpu_pool=pool[layer]) for layer in pool}
    for cache in caches.values():
        cache.put_to_slot(0, 0, _weights()["gate_up"], _weights()["down"])
    cfg = _config(predictive_next_segment=True, predictive_reroute_confidence=True,
                  verify_prefetch_segment_size=1, verify_prefetch_max_per_boundary=4)
    return _build_runtime(caches, pool, cfg)


def candidates(rt, layer=1, step=10):
    return rt._cyclic_segment_candidates(layer_start=layer, layer_end=layer+1,
        step_id=step, inflight_keys=set())


def test_draft_cycles_next_segment_and_prefetches_history_before_draft_metadata():
    rt = runtime()
    assert [rt._draft_segment_indexed_target_segment_id(i) for i in range(4)] == [1, 2, 3, 0]
    rt.observe_verify(_meta(1, [2], 9, mode="verify"), 9)
    rt.begin_draft_iteration(10)
    assert rt.maybe_submit_phase1(10) == 0
    assert rt.submit_draft_segment_indexed_prefetch(
        step_id=10, phase="draft_segment_start", frontier_layer_idx=0) == 1
    assert set(rt.inflight) == {(1, 2)}
    assert rt._profile["verify_history_prefetch_submit_count"] == 1
    # Deferred submission leaves old active mapping intact until publication.
    assert rt.layer_caches[1].is_cached_cpu(0)


def test_layer_readiness_suppresses_history_even_if_all_draft_routes_are_hits():
    rt = runtime()
    rt.observe_verify(_meta(1, [2], 9, mode="verify"), 9)
    rt.begin_draft_iteration(10)
    assert [c.expert_idx for c in candidates(rt)] == [2]
    rt.observe_draft(_meta(1, [0], 10), 10)
    assert candidates(rt) == []
    rt.end_draft_iteration()
    rt.begin_draft_iteration(12)
    assert [c.expert_idx for c in candidates(rt, step=12)] == [2]


def test_latest_history_replaces_only_arriving_layers_without_changing_access_counts():
    rt = runtime()
    rt.config.predictive_verify_history_window = 'latest'
    rt.observe_verify({**_meta(1, [2], 9, mode='verify'), **_meta(2, [4], 9, mode='verify')}, 9)
    old_count = rt.layer_caches[1].access_count[2]
    rt.observe_verify(_meta(1, [3], 10, mode='verify'), 10)
    assert [c.expert_idx for c in candidates(rt, step=10)] == [3]
    assert [c.expert_idx for c in candidates(rt, layer=2, step=10)] == [4]
    assert rt.layer_caches[1].access_count[2] == old_count
    # Early publication and the normal observation path share generation checks.
    rt.publish_verify_history(_meta(1, [2], 9, mode='verify'), 9)
    rt.publish_verify_history(_meta(1, [2], 10, mode='verify'), 10)
    assert [c.expert_idx for c in candidates(rt, step=10)] == [3]
    rt.publish_verify_history(_meta(1, [0], 11, mode='verify'), 11)
    assert candidates(rt, step=11) == []
    assert rt._verify_history_step_by_layer[1] == 11


@pytest.mark.parametrize("phase", ["draft", "verify"])
@pytest.mark.parametrize("latest,refresh_layer,layer_fresh,expert_fresh", [
    (9, False, 1, 1), (10, False, 0, 0), (10, True, 1, 0),
])
def test_actual_history_submissions_record_phase_and_both_generations(
        phase, latest, refresh_layer, layer_fresh, expert_fresh):
    rt = runtime()
    rt.config.draft_prefetch_max_per_boundary = 1
    rt.config.verify_prefetch_max_per_boundary = 1
    rt.observe_verify(_meta(1, [2], 9, mode="verify"), 9)
    if refresh_layer:
        rt.observe_verify(_meta(1, [3], 10, mode="verify", weights=[.01]), 10)
    rt.note_verify_step(latest)
    rt.begin_draft_iteration(11)
    if phase == "draft":
        count = rt.submit_draft_segment_indexed_prefetch(
            step_id=11, phase="draft_segment_start", frontier_layer_idx=0)
    else:
        rt.end_draft_iteration()
        count = rt.submit_verify_segment_prefetch(step_id=11, target_layer_start=1, target_layer_end=2)
    assert count == 1 and set(rt.inflight) == {(1, 2)}
    profile = rt.get_profile(reset=True)
    assert profile[f"predictive_cyclic_{phase}_submit_verify_history_count"] == 1
    assert profile[f"predictive_cyclic_{phase}_submit_verify_latest_layer_count"] == layer_fresh
    assert profile[f"predictive_cyclic_{phase}_submit_verify_latest_expert_count"] == expert_fresh
    assert rt.get_profile().get(f"predictive_cyclic_{phase}_submit_verify_history_count", 0) == 0


def test_newest_signal_confidence_discounts_score_and_count_in_verify_rank_limit():
    rt = runtime()
    rt.begin_draft_iteration(10)
    meta = _meta(1, [2], 10)
    meta[1].draft_route_confidence = 0.25
    rt.observe_draft(meta, 10)
    c, = candidates(rt)
    assert c.confidence == 0.25
    assert c.priority == pytest.approx(0.25 * (1.5 + 0.1))
    limited = rt.draft_segment_index.candidates_for_layer_range(
        layer_start=1, layer_end=2, step_id=10, layer_caches=rt.layer_caches,
        inflight_keys=set(), max_candidates=1)
    assert limited[0].priority == c.priority
    assert limited[0].confidence == c.confidence
    rt.begin_draft_iteration(11)
    newer = _meta(1, [3], 11)
    newer[1].draft_route_confidence = 0.5
    rt.observe_draft(newer, 11)
    rt.observe_draft(meta, 10)  # late completion cannot undo a newer snapshot
    assert [c.expert_idx for c in candidates(rt, step=11)] == [3]
    rt.end_draft_iteration()
    assert rt.submit_verify_segment_prefetch(
        step_id=12, target_layer_start=1, target_layer_end=2) == 1
    assert set(rt.inflight) == {(1, 3)}


def test_no_newer_round_signal_leaks_and_zero_confidence_is_not_admitted():
    rt = runtime()
    rt.observe_prefill(_meta(1, [4], 1, mode="prefill"), 1)
    rt.begin_draft_iteration(2)
    assert candidates(rt, step=2)[0].source == "prefill_history"
    meta = _meta(1, [2], 2)
    meta[1].draft_route_confidence = 0.0
    rt.observe_draft(meta, 2)
    assert candidates(rt, step=2) == []
    rt.end_draft_iteration()
    rt.begin_draft_iteration(5)
    rt.observe_draft(meta, 2)
    assert candidates(rt, step=5)[0].source == "prefill_history"


def test_signal_admission_keeps_more_valuable_residents_and_replaces_unpredicted_one():
    rt = runtime()
    rt.config.predictive_admission_policy = "signal"
    cache = rt.layer_caches[1]
    cache.put_to_slot(1, 1, _weights()["gate_up"], _weights()["down"])
    rt.begin_draft_iteration(10)
    rt.observe_draft(_meta(1, [0, 1, 2], 10, weights=[0.5, 0.4, 0.1]), 10)
    assert set(rt.draft_segment_index.entries_by_segment[1]) == {(1, 0), (1, 1), (1, 2)}
    assert rt.submit_draft_segment_indexed_prefetch(
        step_id=10, phase="draft_segment_start", frontier_layer_idx=0) == 0
    assert cache.slot_to_expert == [0, 1]
    rt.begin_draft_iteration(11)
    rt.observe_draft(_meta(1, [0, 2], 11, weights=[0.6, 0.4]), 11)
    assert rt.submit_draft_segment_indexed_prefetch(
        step_id=11, phase="draft_segment_start", frontier_layer_idx=0) == 1
    assert rt.inflight[(1, 2)].active_slot_idx == 1


def test_signal_victim_strict_protection_pending_and_lru_ties():
    from nanovllm.expert.prefetcher.indexes import select_signal_victim_slot
    args = dict(slots=[0, 1], pending=[-1, -1], access_values=[9, 3],
                protected_experts={0, 1}, signal_values={0: 0.1, 1: 0.1}, incoming_value=1)
    assert select_signal_victim_slot(**args) is None
    args["protected_experts"] = set()
    assert select_signal_victim_slot(**args) == 1
    args["pending"] = [-1, 2]
    assert select_signal_victim_slot(**args) == 0
    args["incoming_value"] = 0.1  # equal value does not justify a transfer
    assert select_signal_victim_slot(**args) is None


@pytest.mark.parametrize("policy,incoming,margin,expected", [
    ("signal", .4, 0., 1),
    ("lru_margin", .4, 0., None),
    ("lru_margin", .65, .5, None),
    ("lru_margin", .65, .25, 0),
])
def test_lru_admission_margin_keeps_eviction_order(policy, incoming, margin, expected):
    rt = runtime()
    rt.config.predictive_admission_policy = policy
    rt.config.predictive_admission_margin = margin
    cache = rt.layer_caches[1]
    cache.put_to_slot(1, 1, _weights()["gate_up"], _weights()["down"])
    cache.last_access_step[0], cache.last_access_step[1] = 1, 2
    rt.begin_draft_iteration(10)
    rt.observe_draft(_meta(1, [0, 1, 2], 10, weights=[.5, .1, incoming]), 10)
    assert set(rt.draft_segment_index.entries_by_segment[1]) == {(1, 0), (1, 1), (1, 2)}
    assert rt._select_protected_victim(cache, 1, 2, 10) == expected


@pytest.mark.parametrize('policy', ['lru', 'lru_margin'])
def test_frequency_breaks_only_lru_recency_ties_and_preserves_round_protection(policy):
    rt = runtime()
    rt.config.cache_strategy = 'lru'
    rt.config.predictive_lru_frequency_tiebreak = True
    rt.config.predictive_admission_policy = policy
    cache = rt.layer_caches[1]
    cache.put_to_slot(1, 1, _weights()['gate_up'], _weights()['down'])
    rt.begin_draft_iteration(10)
    rt.observe_draft(_meta(1, [2], 10), 10)
    cache.last_access_step[:2] = [3, 3]
    cache.access_count[:2] = [1000, 1]
    assert rt._select_protected_victim(cache, 1, 2, 10) == 1
    # Recency retains absolute precedence over lifetime popularity.
    cache.last_access_step[:2] = [2, 3]
    assert rt._select_protected_victim(cache, 1, 2, 10) == 0
    cache.last_access_step[:2] = [3, 3]
    rt._round_loaded[1] = {1}
    assert rt._select_protected_victim(cache, 1, 2, 10) == 0
    rt._round_loaded[1] = {0, 1}
    assert rt._select_protected_victim(cache, 1, 2, 10) == 1
    cache.active_slot_pending_expert[1] = 4
    assert rt._select_protected_victim(cache, 1, 2, 10) == 0


@pytest.mark.parametrize("source", ["draft_live", "verify_history", "prefill_history"])
@pytest.mark.parametrize("policy", ["lru", "lfu"])
def test_signal_direct_lookup_matches_full_segment_scoring(source, policy):
    import random
    from nanovllm.expert.prefetcher.indexes import PrefetchCandidate, compute_priority, select_signal_victim_slot
    rng = random.Random(20260911)
    rt = runtime()
    rt.config.predictive_admission_policy = "signal"
    rt.config.cache_strategy = policy
    index = {"draft_live": rt.draft_segment_index, "verify_history": rt.verify_segment_index,
             "prefill_history": rt.long_term_segment_index}[source]
    index.segment_size = 4
    if source == "draft_live":
        rt._draft_signal_step_by_layer[1] = 100
    elif source == "verify_history":
        rt._verify_history_step_by_layer[1] = 100
    cache = rt.layer_caches[1]
    for _ in range(100):
        incoming = rng.randrange(2, 5)
        cache.slot_to_expert[:] = [0, rng.choice([-1, 1])]
        cache.active_slot_pending_expert[:] = [rng.choice([-1, 4]) for _ in range(2)]
        cache.last_access_step[:] = [rng.randrange(10) for _ in range(5)]
        cache.access_count[:] = [rng.randrange(10) for _ in range(5)]
        protected = {e for e in [0, 1] if rng.randrange(2)}
        rt._round_loaded[1] = set(protected)
        entries = {}
        for layer in range(4):
            for expert in range(5):
                if rng.randrange(4) == 0:
                    continue
                entries[layer, expert] = PrefetchCandidate(
                    layer_idx=layer, expert_idx=expert, source=source,
                    score_sum=rng.random(), activation_count=rng.randrange(10),
                    first_seen_step=0, last_seen_step=rng.randrange(110), priority=0,
                    confidence=rng.choice([0., .25, .5, 1.]))
        index.entries_by_segment[0] = entries
        values = {}
        for (layer, expert), entry in entries.items():
            age = max(0, 100 - entry.last_seen_step)
            if layer == 1 and age <= rt.config.prefetch_history_ttl_steps:
                values[expert] = compute_priority(source, entry.score_sum, entry.activation_count,
                                                  age, rt.config, confidence=entry.confidence)
        expected = select_signal_victim_slot(
            slots=cache.slot_to_expert, pending=cache.active_slot_pending_expert,
            access_values=cache.last_access_step if policy == "lru" else cache.access_count,
            protected_experts=protected | {incoming},
            signal_values=values, incoming_value=values.get(incoming, 0.))
        assert rt._select_publish_slot(cache, layer_idx=1, expert_idx=incoming, step_id=100) == expected


def test_ready_only_publication_preserves_pending_work_across_tokens_and_rounds():
    rt = runtime()
    rt.observe_verify(_meta(1, [2], 9, mode="verify"), 9)
    rt.begin_draft_iteration(10)
    rt.submit_draft_segment_indexed_prefetch(step_id=10, phase="start", frontier_layer_idx=0)

    class DelayedEvent:
        ready = False
        def query(self):
            return self.ready
        def synchronize(self):
            raise AssertionError("ready-only publication must not wait")

    event = DelayedEvent()
    rt.inflight[(1, 2)].ready_event = event
    rt.end_draft_iteration()
    rt.begin_draft_iteration(12)
    assert rt.publish_direct_active_ready(step_id=12) == 0
    assert rt.layer_caches[1].is_cached_cpu(0)
    assert rt.layer_caches[1].is_pending_cpu(2)
    event.ready = True
    assert rt.publish_direct_active_ready(step_id=12) == 1
    assert rt.layer_caches[1].is_cached_cpu(2)


def test_target_wait_only_publishes_due_layer_and_retains_inflight_accounting():
    rt = runtime()
    rt.observe_verify(_meta(1, [2], 9, mode="verify"), 9)
    rt.begin_draft_iteration(10)
    rt.submit_draft_segment_indexed_prefetch(step_id=10, phase="start", frontier_layer_idx=0)

    class DelayedEvent:
        ready = False
        def query(self):
            return self.ready
        def synchronize(self):
            raise AssertionError("target publication must not synchronize the host")

    # CPU staging is already copied; delay the ticket observer to isolate the
    # scheduler's deadline selection and accounting from GPU execution ordering.
    ticket = rt.inflight[(1, 2)]
    ticket.ready_event = event = DelayedEvent()
    assert rt.publish_direct_active_ready(10, wait_for_layer_range=(2, 3)) == 0
    assert rt.layer_caches[1].is_pending_cpu(2)
    assert rt.publish_direct_active_ready(10, wait_for_layer_range=(1, 2)) == 1
    assert ticket.publication_queued and (1, 2) in rt.inflight
    assert rt.layer_caches[1].is_cached_cpu(2)
    assert rt._profile["prefetch_completed_count"] == 0
    assert rt.publish_direct_active_ready(11, wait_for_layer_range=(1, 2)) == 0
    event.ready = True
    assert rt.publish_direct_active_ready(12) == 0
    assert not rt.inflight
    assert rt._profile["prefetch_completed_count"] == 1
    assert rt._profile["publish_count"] == 1
    assert rt._profile["direct_active_prefetch_target_wait_enqueued_count"] == 1
    # Per-request profiles use the public reset/export API, not _profile.
    assert rt.get_profile(reset=True)["direct_active_prefetch_target_wait_enqueued_count"] == 1
    assert rt.get_profile()["direct_active_prefetch_target_wait_enqueued_count"] == 0


def test_target_wait_does_not_queue_unmap_and_direct_dma_legacy_tickets():
    from types import SimpleNamespace
    rt = runtime()
    rt.observe_verify(_meta(1, [2], 9, mode="verify"), 9)
    rt.begin_draft_iteration(10)
    rt.submit_draft_segment_indexed_prefetch(step_id=10, phase="start", frontier_layer_idx=0)
    ticket = rt.inflight[(1, 2)]
    ticket.source = "draft_direct_active"
    ticket.ready_event = SimpleNamespace(query=lambda: False)
    assert rt.publish_direct_active_ready(10, wait_for_layer_range=(1, 2)) == 0
    assert rt.layer_caches[1].is_pending_cpu(2)


@pytest.mark.parametrize("limit", [None, 1, 3, 20])
@pytest.mark.parametrize("draft_layers", [[], [0, 1, 2, 3], [0, 2], [2, 3]])
def test_source_partition_preserves_full_scan_order_and_rank_limit(limit, draft_layers):
    rt = runtime()
    for layer in range(4):
        rt.observe_prefill(_meta(layer, [1, 3], 1, mode="prefill"), 1)
        if layer != 2:
            rt.observe_verify(_meta(layer, [1, 2, 4], 8, mode="verify"), 8)
    rt.begin_draft_iteration(10)
    for layer in draft_layers:
        meta = _meta(layer, [1, 2], 10, weights=[0.8, 0.2])
        meta[layer].draft_route_confidence = 1 - layer * 0.2
        rt.observe_draft(meta, 10)
    inflight = {(0, 2)}
    expected = []
    for index in (rt.draft_segment_index, rt.verify_segment_index, rt.long_term_segment_index):
        for c in index.candidates_for_layer_range(layer_start=0, layer_end=4, step_id=11,
                                                  layer_caches=rt.layer_caches, inflight_keys=inflight):
            source = (rt.draft_segment_index if c.layer_idx in rt._draft_signal_step_by_layer
                      else rt.verify_segment_index if c.layer_idx in rt._verify_history_step_by_layer
                      else rt.long_term_segment_index)
            if source is index and c.priority > 0:
                expected.append(c)
    expected.sort(key=lambda c: (-c.priority, c.layer_idx, c.expert_idx))
    expected = expected[:limit]
    actual = rt._cyclic_segment_candidates(layer_start=0, layer_end=4, step_id=11,
                                           inflight_keys=inflight, max_candidates=limit)
    assert [(c.layer_idx, c.expert_idx, c.priority, c.confidence) for c in actual] == [
        (c.layer_idx, c.expert_idx, c.priority, c.confidence) for c in expected]
