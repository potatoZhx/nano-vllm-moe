"""Reader/transfer ordering, including cancellation and staging reuse."""
from types import SimpleNamespace

import pytest
import torch

from nanovllm.engine.model_runner import ModelRunner
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.cache_lut import warmup_cache_lut_kernels
from nanovllm.expert.prefetcher import PredictivePrefetchRuntime
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU
from nanovllm.scheduling.cache_strategy import create_cache_strategy
from nanovllm.scheduling.prefetch_strategy import create_prefetch_strategy
from nanovllm.config.file_config import build_config


def cache_fixture(staging=1, weight_copy="torch"):
    cache = LayerExpertCache(4, 2, (4, 4), (4, 4), torch.device("cuda"),
                             torch.float32, staging_slots_per_layer=staging,
                             enable_prefetch=True, fused_lut_updates=True,
                             deferred_weight_copy=weight_copy)
    old = torch.ones((4, 4), pin_memory=True)
    new = torch.full((4, 4), 7.0, pin_memory=True)
    cache.put_to_slot(0, 0, old, old)
    cache.put_to_slot(1, 2, old, old)
    warmup_cache_lut_kernels(torch.device("cuda"))
    if weight_copy == "triton":
        from nanovllm.expert.cache_copy import copy_expert_pair
        copy_expert_pair(cache.gate_up_buffer[1], cache.down_buffer[1],
                         cache.gate_up_buffer[0], cache.down_buffer[0])
    torch.cuda.synchronize()
    return cache, old, new


def read_pair(cache, expert=0):
    selected = torch.full((1,), expert, dtype=torch.int64, device="cuda")
    slots, hit = cache.remap_experts_to_slots(selected)
    return torch.stack((cache.gate_up_buffer[slots.clamp_min(0), 0, 0],
                        cache.down_buffer[slots.clamp_min(0), 0, 0])) * hit


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("staging", [0, 1])
@pytest.mark.parametrize("weight_copy", ["torch", "triton"])
def test_deferred_graph_reader_keeps_old_weights_until_compute_publication(staging, weight_copy):
    cache, old, new = cache_fixture(staging, weight_copy)
    compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(compute):
        for _ in range(3):
            read_pair(cache)
    compute.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=compute):
        output = read_pair(cache)
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    assert cache.commit_deferred_active_prefetch(reservation) is None
    ready = cache.begin_async_put_to_active(reservation, new, new, transfer)
    ready.synchronize()
    with torch.cuda.stream(compute):
        graph.replay()
        before = output.clone()
        assert cache.commit_deferred_active_prefetch(reservation) is not None
        after = read_pair(cache, 1)
    compute.synchronize()
    assert before.flatten().tolist() == [1.0, 1.0]
    assert after.flatten().tolist() == [7.0, 7.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("staging", [0, 1])
@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("weight_copy", ["torch", "triton"])
def test_target_wait_orders_unfinished_h2d_after_old_reader_without_host_wait(staging, batched, weight_copy):
    cache, old, new = cache_fixture(staging, weight_copy)
    compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(compute):
        for _ in range(3):
            read_pair(cache)
    compute.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=compute):
        output = read_pair(cache)
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    # A reservation with no submitted DMA cannot be published in either mode.
    assert cache.commit_deferred_active_prefetch(reservation, wait_on_compute=True) is None
    with torch.cuda.stream(transfer):
        torch.cuda._sleep(1_000_000_000)
    ready = cache.begin_async_put_to_active(reservation, new, new, transfer)
    assert not ready.query()
    with torch.cuda.stream(compute):
        graph.replay()
        before = output.clone()
        if batched:
            assert cache.commit_deferred_active_prefetch_host_only(reservation, wait_on_compute=True) is not None
            assert not ready.query(), "weight enqueue unexpectedly waited on the host"
            if staging:
                assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is None
            # Batch index materialization may synchronize. The production
            # target-wait config therefore requires per-ticket LUT publication.
            cache.apply_deferred_active_prefetch_device_updates([(0, 1, 0)])
        else:
            assert cache.commit_deferred_active_prefetch(reservation, wait_on_compute=True) is not None
        after = read_pair(cache, 1)
    if not batched:
        assert not ready.query(), "publication unexpectedly waited on the host"
    if staging and not batched:
        assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is None
    with torch.cuda.stream(compute):
        # Supersede after queued publication, preserving the earlier new reader.
        cache.put_to_slot(0, 3, old, old)
        superseded = read_pair(cache, 3)
    compute.synchronize()
    assert before.flatten().tolist() == [1.0, 1.0]
    assert after.flatten().tolist() == [7.0, 7.0]
    assert superseded.flatten().tolist() == [1.0, 1.0]
    assert cache.commit_deferred_active_prefetch(reservation, wait_on_compute=True) is None
    if staging:
        next_reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 1, 1)
        assert next_reservation is not None
        cache.cancel_deferred_active_prefetch(next_reservation)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_staging_is_not_reused_until_compute_has_consumed_it():
    cache, old, new = cache_fixture()
    compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    cache.begin_async_put_to_active(reservation, new, new, transfer).synchronize()
    with torch.cuda.stream(compute):
        torch.cuda._sleep(500_000_000)
        assert cache.commit_deferred_active_prefetch(reservation) is not None
    assert not compute.query()
    assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is None
    compute.synchronize()
    next_res = cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3)
    assert next_res is not None
    cache.cancel_deferred_active_prefetch(next_res)
    assert read_pair(cache, 1).flatten().tolist() == [7.0, 7.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_cancel_inflight_preserves_active_weights_and_leases_staging():
    cache, old, new = cache_fixture()
    transfer = torch.cuda.Stream()
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    with torch.cuda.stream(transfer):
        torch.cuda._sleep(500_000_000)
    ready = cache.begin_async_put_to_active(reservation, new, new, transfer)
    assert not ready.query()
    assert cache.commit_deferred_active_prefetch(reservation) is None
    cache.cancel_deferred_active_prefetch(reservation)
    assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is None
    ready.synchronize()
    assert read_pair(cache).flatten().tolist() == [1.0, 1.0]
    assert cache.is_cached_cpu(0) and not cache.is_pending_cpu(1)
    assert cache.reserve_active_slot_for_prefetch_deferred(0, 1, 3) is not None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_direct_dma_waits_for_old_reader_and_unmap():
    cache, old, new = cache_fixture()
    compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(compute):
        torch.cuda._sleep(500_000_000)
        old_output = read_pair(cache)
        reservation = cache.reserve_active_slot_for_prefetch(0, 0, 1)
    ready = cache.begin_async_put_to_active(reservation, new, new, transfer)
    assert not ready.query()
    assert cache.commit_active_prefetch(reservation) is None
    ready.synchronize()
    assert old_output.flatten().tolist() == [1.0, 1.0]
    with torch.cuda.stream(compute):
        assert cache.commit_active_prefetch(reservation) is not None
        new_output = read_pair(cache, 1)
    compute.synchronize()
    assert new_output.flatten().tolist() == [7.0, 7.0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_segment_safe_direct_dma_keeps_old_mapping_until_target_wait():
    cache, old, new = cache_fixture()
    compute, transfer = torch.cuda.Stream(), torch.cuda.Stream()
    source_boundary = torch.cuda.Event()
    with torch.cuda.stream(compute):
        torch.cuda._sleep(300_000_000)
        old_output = read_pair(cache)
        source_boundary.record(compute)

    reservation = cache.reserve_active_slot_for_prefetch_segment_safe(0, 0, 1)
    assert reservation is not None and reservation.segment_safe
    assert cache.is_cached_cpu(0)
    transfer.wait_event(source_boundary)
    with torch.cuda.stream(transfer):
        torch.cuda._sleep(1_000_000_000)
    ready = cache.begin_async_put_to_active(reservation, new, new, transfer)
    assert not ready.query()

    with torch.cuda.stream(compute):
        # Work in the source segment is disjoint from the target slot. At the
        # target boundary, publication queues a device wait without host sync.
        torch.cuda._sleep(300_000_000)
        assert cache.commit_segment_safe_active_prefetch(
            reservation, wait_on_compute=True
        ) is not None
        new_output = read_pair(cache, 1)
    assert not ready.query(), "target publication unexpectedly waited on the host"
    compute.synchronize()

    assert old_output.flatten().tolist() == [1.0, 1.0]
    assert new_output.flatten().tolist() == [7.0, 7.0]
    assert not cache.is_cached_cpu(0)
    assert cache.is_cached_cpu(1)


def test_cancelled_segment_safe_write_invalidates_overwritten_resident():
    cache = LayerExpertCache(
        4, 2, (4, 4), (4, 4), torch.device("cpu"), torch.float32,
        enable_prefetch=True,
    )
    old = torch.ones((4, 4))
    new = torch.full((4, 4), 7.0)
    cache.put_to_slot(0, 0, old, old)
    reservation = cache.reserve_active_slot_for_prefetch_segment_safe(0, 0, 1)
    assert reservation is not None
    cache.begin_async_put_to_active(reservation, new, new, None)

    cache.cancel_segment_safe_active_prefetch(reservation)

    assert cache.slot_to_expert[0] == -1
    assert not cache.is_cached_cpu(0)
    assert not cache.is_cached_cpu(1)
    assert not cache.is_pending_cpu(1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("deferred", [False, True])
def test_explicit_put_supersedes_inflight_transfer_without_late_overwrite(deferred):
    cache, old, new = cache_fixture()
    transfer = torch.cuda.Stream()
    reserve = (cache.reserve_active_slot_for_prefetch_deferred if deferred
               else cache.reserve_active_slot_for_prefetch)
    reservation = reserve(0, 0, 1)
    with torch.cuda.stream(transfer):
        torch.cuda._sleep(300_000_000)
    ready = cache.begin_async_put_to_active(reservation, new, new, transfer)
    cache.put_to_slot(0, 3, old, old)
    ready.synchronize()
    torch.cuda.synchronize()
    commit = cache.commit_deferred_active_prefetch if deferred else cache.commit_active_prefetch
    assert commit(reservation) is None
    assert read_pair(cache, 3).flatten().tolist() == [1.0, 1.0]
    assert not cache._deferred_active_writes


@pytest.mark.parametrize("phase", ["same_round_next_token", "verify", "next_round", "current"])
def test_worker_keeps_observation_but_closes_old_active_write_window(phase):
    config, _ = build_config("/data1/models/Qwen3-30B-A3B", config="generic")
    config.prefetch_runtime_mode = "draft_segment_indexed"
    config.prefetch_runtime_kind = "predictive"
    config.prefetch_step_budget = 16
    config.prefetch_max_inflight = 16
    config.cache_strategy = "lru"
    cache = LayerExpertCache(4, 2, (4, 4), (4, 4), torch.device("cpu"), torch.float32)
    weights = {"gate_up": torch.ones(4, 4), "down": torch.ones(4, 4)}
    cache.put_to_slot(0, 0, weights["gate_up"], weights["down"])
    rt = PredictivePrefetchRuntime(config, {12: cache}, {12: {1: weights}},
                                   create_cache_strategy("lru"),
                                   create_prefetch_strategy("noop", config), SimpleNamespace())
    rt.begin_draft_iteration(100)
    rt.begin_draft_iteration(101)
    if phase in {"verify", "next_round"}:
        rt.end_draft_iteration()
    if phase == "next_round":
        rt.begin_draft_iteration(200)
    step = 101 if phase == "current" else 100
    metadata = {12: LayerRuntimeMetaCPU(step, "draft", 12, 1,
                  selected_experts=torch.tensor([[1]]), routing_weights=torch.tensor([[1.0]]))}
    runner = object.__new__(ModelRunner)
    runner.config, runner.prefetch_runtime = config, rt
    runner.profile_enabled = False
    runner._active_draft_prefetch_step_id = 200 if phase == "next_round" else 101
    runner.runtime_meta_recorder = SimpleNamespace(collect=lambda *a, **kw: metadata)
    runner._observe_perfect_match_metadata = lambda **kw: None
    runner._record_verify_metadata_profile_from_runtime_meta = lambda *a, **kw: None
    item = dict(handle=SimpleNamespace(event=None, buffer_bytes=12), mode="draft", step_id=step,
                enqueue_ms=0, enqueue_ts_ms=0, submit_after_phase="after_draft_segment",
                frontier_layer_idx=23, record_verify_consumed=False)
    runner._process_prefetch_metadata_item(item, block=True, processing_origin="worker")
    assert bool(rt.inflight) == (phase == "current")
    assert bool(rt.draft_segment_index.entries_by_segment) == (phase != "next_round")
