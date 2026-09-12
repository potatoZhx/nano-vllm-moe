"""Versioned candidate publication while decode consumes the previous view."""
from dataclasses import asdict
import threading
from unittest.mock import MagicMock

import pytest

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.expert.prefetcher.candidate_snapshot import build_candidate_segments
from test_predictive_cyclic_prefetch import runtime
from test_predictive_prefetch import _meta


def setup():
    rt = runtime()
    rt.config.predictive_candidate_streaming = True
    rt.config.predictive_rank_cache_lazy = True
    rt.config.predictive_metadata_early_publish = True
    rt.config.predictive_candidate_snapshots = True
    runner = object.__new__(ModelRunner)
    runner.config = rt.config
    runner.prefetch_runtime = rt
    runner.profile_enabled = False
    runner._prefetch_runtime_lock = threading.RLock()
    return runner, rt


def query(rt, step=11, layer=1):
    return list(rt._iter_cyclic_segment_candidates(layer_start=layer, layer_end=layer+1,
                                                   step_id=step, inflight_keys=set()))


def publish(runner, rt, mode, step, layer=1, expert=2):
    metadata = _meta(layer, [expert], step, mode=mode)
    with runner._prefetch_runtime_lock:
        getattr(rt, "observe_" + mode)(metadata, step)
    runner._publish_prefetch_candidate_view(metadata, mode=mode, step_id=step)
    return metadata


@pytest.mark.parametrize("new_round", [False, True])
def test_decode_can_consume_old_published_view_while_new_sort_is_paused(monkeypatch, new_round):
    runner, rt = setup()
    publish(runner, rt, "verify", 8, expert=4)
    rt.begin_draft_iteration(9)
    publish(runner, rt, "draft", 9, expert=2)
    rt.begin_draft_iteration(10)
    newer = _meta(1, [3], 10)
    rt.publish_draft_snapshot(newer, 10)
    entered, release = threading.Event(), threading.Event()
    failures = []
    def paused(captured, config):
        entered.set()
        assert release.wait(2)
        return build_candidate_segments(captured, config)
    monkeypatch.setattr("nanovllm.expert.prefetcher.candidate_snapshot.build_candidate_segments", paused)
    def worker():
        try:
            runner._publish_prefetch_candidate_view(newer, mode="draft", step_id=10)
        except BaseException as error:
            failures.append(error)
    thread = threading.Thread(target=worker)
    thread.start()
    try:
        assert entered.wait(2)
        assert runner._prefetch_runtime_lock.acquire(timeout=.2)
        try:
            assert [c.expert_idx for c in query(rt)] == [2]
            if new_round:
                rt.end_draft_iteration()
                rt.begin_draft_iteration(12)
                assert [c.expert_idx for c in query(rt, step=12)] == [4]
        finally:
            runner._prefetch_runtime_lock.release()
    finally:
        release.set()
        thread.join(2)
    assert not thread.is_alive() and not failures
    assert [c.expert_idx for c in query(rt, step=12)] == ([4] if new_round else [3])
    if new_round:
        assert rt._profile["predictive_candidate_snapshot_stale_round_count"] == 1


def test_late_prepared_segment_cannot_overwrite_newer_publication():
    runner, rt = setup()
    rt.begin_draft_iteration(10)
    old = _meta(1, [2], 10)
    rt.observe_draft(old, 10)
    captured = rt.capture_candidate_snapshot(old, mode="draft", step_id=10)
    prepared = build_candidate_segments(captured, rt.config)
    rt.begin_draft_iteration(11)
    publish(runner, rt, "draft", 11, expert=3)
    assert not rt.install_candidate_snapshot(prepared)
    assert [c.expert_idx for c in query(rt)] == [3]


def test_partial_and_all_hit_snapshots_replace_only_the_ready_layers():
    runner, rt = setup()
    rt.begin_draft_iteration(10)
    publish(runner, rt, "verify", 8, layer=1, expert=4)
    publish(runner, rt, "verify", 8, layer=2, expert=4)
    publish(runner, rt, "draft", 10, layer=1, expert=2)
    assert [c.source for c in query(rt, layer=2)] == ["verify_history"]
    rt.begin_draft_iteration(11)
    publish(runner, rt, "draft", 11, layer=1, expert=0)
    assert query(rt) == []
    assert rt._published_candidate_versions["draft"][1] == 11
    assert [c.expert_idx for c in query(rt, layer=2)] == [4]


def test_snapshot_owns_values_across_later_canonical_observations():
    runner, rt = setup()
    rt.begin_draft_iteration(10)
    publish(runner, rt, "verify", 8, expert=4)
    old = [asdict(c) for c in query(rt)]
    # Decay updates the same canonical candidate object. The published value
    # must remain unchanged until an explicit complete replacement is installed.
    metadata = _meta(1, [4], 9, mode="verify", weights=[5.])
    rt.observe_verify(metadata, 9)
    assert [asdict(c) for c in query(rt)] == old
    runner._publish_prefetch_candidate_view(metadata, mode="verify", step_id=9)
    assert query(rt)[0].score_sum > old[0]["score_sum"]


def test_prefill_is_available_before_any_verify_history():
    runner, rt = setup()
    publish(runner, rt, "prefill", 1, expert=4)
    rt.begin_draft_iteration(2)
    assert query(rt, step=2)[0].source == "prefill_history"


def test_snapshot_install_accounting_is_exported():
    runner, rt = setup()
    publish(runner, rt, "verify", 8, expert=4)
    assert rt.get_profile()["predictive_candidate_snapshot_install_count"] == 1


@pytest.mark.parametrize("reuse", [False, True])
def test_unchanged_owned_candidates_can_be_shared_without_canonical_aliasing(reuse):
    runner, rt = setup()
    rt.config.predictive_snapshot_reuse_unchanged = reuse
    initial = _meta(1, [2, 3, 4], 8, mode="verify")
    rt.observe_verify(initial, 8)
    runner._publish_prefetch_candidate_view(initial, mode="verify", step_id=8)
    before = rt._published_candidate_indexes["verify"].entries_by_segment[1]
    before_values = {key: asdict(value) for key, value in before.items()}
    newer = _meta(1, [3], 9, mode="verify", weights=[5.])
    rt.observe_verify(newer, 9)
    captured = rt.capture_candidate_snapshot(newer, mode="verify", step_id=9)
    prepared = build_candidate_segments(captured, rt.config)
    rt.install_candidate_snapshot(prepared)
    after = rt._published_candidate_indexes["verify"].entries_by_segment[1]
    assert (before[(1, 2)] is after[(1, 2)]) == reuse
    assert before[(1, 3)] is not after[(1, 3)]
    assert prepared[1].snapshot_reused_candidates == (2 if reuse else 0)
    rt.observe_verify(_meta(1, [2], 10, mode="verify", weights=[8.]), 10)
    assert {key: asdict(value) for key, value in before.items()} == before_values
    assert asdict(after[(1, 2)]) == before_values[(1, 2)]


@pytest.mark.parametrize("incremental", [False, True])
def test_reuse_matches_full_cloning_across_partial_delayed_and_repeated_observations(incremental):
    import random
    rng = random.Random(62)
    pair = [setup(), setup()]
    pair[1][1].config.predictive_snapshot_reuse_unchanged = True
    pair[1][1].config.predictive_snapshot_incremental_order = incremental
    for step in range(2, 82):
        layer, expert = rng.choice([1, 2]), rng.choice([2, 3, 4])
        weight = rng.random()
        for runner, rt in pair:
            rt.begin_draft_iteration(step)
            metadata = _meta(layer, [expert], step, mode="verify", weights=[weight])
            rt.observe_verify(metadata, step)
            runner._publish_prefetch_candidate_view(metadata, mode="verify", step_id=step)
            if step % 4 == 0:
                # Same-generation duplicate capture and a delayed older call
                # must neither apply decay twice nor reuse a changed value.
                rt.observe_verify(metadata, step)
                runner._publish_prefetch_candidate_view(metadata, mode="verify", step_id=step-1)
        for layer in [1, 2]:
            assert [asdict(c) for c in query(pair[0][1], step=step, layer=layer)] == [asdict(c) for c in query(pair[1][1], step=step, layer=layer)]


def test_incremental_static_order_matches_full_sort_with_changes_removals_and_ties():
    import copy
    import random
    from nanovllm.expert.prefetcher.candidate_snapshot import CandidateBuildInput
    from nanovllm.expert.prefetcher.indexes import PrefetchCandidate
    rng = random.Random(912)
    configs = [copy.copy(setup()[1].config) for _ in range(2)]
    configs[1].predictive_snapshot_reuse_unchanged = True
    configs[1].predictive_snapshot_incremental_order = True
    canonical, previous = {}, [None, None]
    for step in range(1, 161):
        frozen = [{key: asdict(entry) for key, entry in old.entries_by_segment[0].items()}
                  if old else {} for old in previous]
        for expert in rng.sample(range(128), rng.choice([1, 8, 32, 128])):
            key = (0, expert)
            if expert % 7 == step % 7:
                canonical.pop(key, None)
                continue
            # Small discrete values intentionally create many exact ties.
            if key not in canonical:
                canonical[key] = PrefetchCandidate(0, expert, 'verify_history', 0., 0, step, step, 0.)
            entry = canonical[key]
            entry.score_sum = float(rng.randrange(4))
            entry.activation_count = rng.randrange(4)
            entry.confidence = rng.choice([0., .5, 1.])
            entry.last_seen_step = step
        if step % 19 == 0:
            canonical.clear()
        built = []
        for index, config in enumerate(configs):
            old = previous[index]
            captured = CandidateBuildInput('verify', 0, step, step, {0:dict(canonical)}, {0:step},
                {0:old.entries_by_segment[0]} if old else {},
                {0:old._ranked_cache_by_segment.get(0, [])} if old else {},
                old.snapshot_static_ranks if old else {})
            new = build_candidate_segments(captured, config)[1]
            if old:
                assert {key:asdict(entry) for key, entry in old.entries_by_segment[0].items()} == frozen[index]
            built.append(new)
        assert [asdict(entry) for entry in built[0]._ranked_cache_by_segment.get(0, [])] == [
            asdict(entry) for entry in built[1]._ranked_cache_by_segment.get(0, [])]
        previous = built
