"""Admission capacity, device boundary ordering and warmup-prior lifecycle."""
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from nanovllm.engine.speculative.spec_engine import SpeculativeEngine
from nanovllm.expert.cache import LayerExpertCache
from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def runtime(**options):
    pool = {layer: {expert: _weights() for expert in range(12)} for layer in range(2)}
    caches = {layer: _make_cache(num_experts=12, slots=10, cpu_pool=p) for layer, p in pool.items()}
    config = _config(predictive_next_segment=True, predictive_candidate_streaming=True,
                     predictive_dynamic_budget=True, predictive_budget_ema_alpha=.5,
                     predictive_draft_budget_ratio=.25, predictive_verify_budget_ratio=.8,
                     verify_prefetch_segment_size=1, verify_prefetch_max_per_boundary=8,
                     prefetch_step_budget=8, **options)
    result = _build_runtime(caches, pool, config)
    result._calibrated_bytes_per_ms = 32 / .4
    return result


def test_verify_capacity_uses_measured_source_bucket_and_adapts_down():
    rt = runtime()
    rt.observe_verify(_meta(1, list(range(10)), 1, mode="verify"), 1)
    rt.record_segment_compute_ms("verify", 0, 4, bucket=5)
    rt.record_segment_compute_ms("verify", 0, 1, bucket=2)
    rt.prepare_segment_prefetch("verify", 0, 5)
    assert rt.segment_transfer_budget_ms("verify", 12) == pytest.approx(3.2)
    assert rt.submit_verify_segment_prefetch(step_id=2, target_layer_start=1, target_layer_end=2) == 8
    rt.publish_direct_active_ready(2)
    rt.record_segment_compute_ms("verify", 0, 1, bucket=5)
    assert rt.segment_transfer_budget_ms("verify", 12) == pytest.approx(2)
    rt.prepare_segment_prefetch("verify", 0, 2)
    assert rt.segment_transfer_budget_ms("verify", 12) == pytest.approx(.8)


def test_warmup_discards_first_sample_and_draft_keeps_smaller_window():
    rt = runtime()
    rt._cost_calibrating = True
    for value in (100, 3, 3.2):
        rt.record_segment_compute_ms("draft", 0, value)
    rt.prepare_segment_prefetch("draft", 0, 1)
    assert rt.segment_transfer_budget_ms("draft", 3) == pytest.approx(.775)
    assert rt._estimated_expert_transfer_ms(_weights()) == pytest.approx(.4)


def test_admission_refills_after_top_candidate_reservation_failure():
    rt = runtime()
    rt.config.verify_prefetch_max_per_boundary = 2
    rt.observe_verify(_meta(1, [1, 2, 3], 1, mode="verify", weights=[.6, .3, .1]), 1)
    rt.prepare_segment_prefetch("verify", 0, 5)
    cache = rt.layer_caches[1]
    original = cache.reserve_active_slot_for_prefetch_deferred
    def reserve(**kwargs):
        return None if kwargs["expert_idx"] == 1 else original(**kwargs)
    with patch.object(cache, "reserve_active_slot_for_prefetch_deferred", side_effect=reserve):
        assert rt.submit_verify_segment_prefetch(step_id=2, target_layer_start=1, target_layer_end=2) == 2
    assert set(rt.inflight) == {(1, 2), (1, 3)}


def test_boundary_event_precedes_every_transfer_stream_without_host_sync():
    rt = runtime(predictive_segment_fence=True)
    calls = []
    class Event:
        def record(self, stream):
            calls.append(("record", stream))
    class Stream:
        def wait_event(self, event):
            assert isinstance(event, Event)
            calls.append(("wait", self))
    streams = [Stream(), Stream()]
    rt.transfer_streams = streams
    with patch("torch.cuda.Event", Event), patch("torch.cuda.current_stream", return_value="compute"):
        rt.prepare_segment_prefetch("verify", 2, 5)
    assert calls == [("record", "compute"), ("wait", streams[0]), ("wait", streams[1])]


def test_cost_prior_survives_request_reset_but_acceptance_does_not():
    engine = SpeculativeEngine(None, None, SimpleNamespace(
        max_draft_tokens=4, acceptance_strategy="greedy", acceptance_threshold=.7,
        draft_tpot_cost_model="history", acceptance_model_free_online_prior_weight=8))
    engine.begin_verify_cost_warmup()
    engine._record_tpot_draft_cost(9)
    engine._model_free_route_cost_count = 17
    engine.freeze_warmup_cost_prior()
    engine.end_verify_cost_warmup()
    engine._model_free_route_cost_count = 99
    engine._model_free_online_trials[1] += 7
    engine._model_free_request_ids = (10,)
    engine._prepare_model_free_request([SimpleNamespace(seq_id=11)])
    assert engine._tpot_draft_cost_ms() == 9
    assert engine._model_free_route_cost_count == 17
    assert engine._model_free_online_trials[1] == 8


def test_publication_cost_is_reserved_for_each_admitted_expert():
    rt = runtime()
    rt._transfer_calibration = {"expert_transfer_ms": .4}
    rt._calibrated_publication_ms = .1
    rt.record_segment_compute_ms("verify", 0, 5, bucket=5)
    rt.prepare_segment_prefetch("verify", 0, 5)
    # Four milliseconds of total work allows 8 experts at .5 ms each.
    assert rt.segment_transfer_budget_ms("verify", 12) == pytest.approx(8 * .4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA publication ordering")
def test_device_boundary_preserves_old_reader_and_publishes_for_next_reader():
    old = torch.ones(16, 16).pin_memory()
    new = torch.full((16, 16), 2.).pin_memory()
    pool = {0: {"gate_up": old, "down": old}, 1: {"gate_up": new, "down": new}}
    cache = LayerExpertCache(2, 1, (16, 16), (16, 16), torch.device("cuda"), torch.float32,
                             cpu_expert_pool=pool, staging_slots_per_layer=2, enable_prefetch=True)
    cache.put_to_slot(0, 0, old, old)
    rt = _build_runtime({0: cache}, {0: pool}, _config(predictive_segment_fence=True))
    torch.cuda.synchronize()
    torch.cuda._sleep(10_000_000)
    old_reader = cache.gate_up_buffer[0].clone()
    rt.prepare_segment_prefetch("verify", 0, 5)
    reservation = cache.reserve_active_slot_for_prefetch_deferred(0, 0, 1)
    cache.begin_async_put_to_active(reservation, new, new, rt.transfer_stream)
    assert cache.commit_deferred_active_prefetch(reservation, wait_on_compute=True) is not None
    new_reader = cache.gate_up_buffer[0].clone()
    torch.cuda.synchronize()
    assert torch.equal(old_reader.cpu(), old)
    assert torch.equal(new_reader.cpu(), new)
    assert cache.expert_to_slot == {1: 0}
