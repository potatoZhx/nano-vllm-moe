"""Executable counterexamples for the committed Qwen cache-update protocol.

This is an audit, not a performance test or a full-model correctness test.
It uses production cache/prefetch/planner/GEMM code with small BF16 weights.
Explicit completion orders make allowed bad interleavings deterministic.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from nanovllm.config.file_config import build_config
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.cache_lut import warmup_cache_lut_kernels
from nanovllm.expert.placement import build_verify_graph_safe_plan_gpu
from nanovllm.expert.prefetcher import PredictivePrefetchRuntime
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU
from nanovllm.layers.fuse_moe.functional import fused_moe_linear
from nanovllm.scheduling.cache_strategy import create_cache_strategy
from nanovllm.scheduling.prefetch_strategy import create_prefetch_strategy


def meta(layer, step):
    return {layer: LayerRuntimeMetaCPU(
        step_id=step, mode="draft", layer_idx=layer, token_count=1,
        selected_experts=torch.tensor([[1]]),
        routing_weights=torch.tensor([[1.0]]),
    )}


def fixture(layer=36):
    config, _ = build_config("/data1/models/Qwen3-30B-A3B", config="qwen_best_20260911")
    pool = {
        expert: {
            "gate_up": torch.full((64, 32), value, dtype=torch.bfloat16, pin_memory=True),
            "down": torch.full((32, 32), value, dtype=torch.bfloat16, pin_memory=True),
        }
        for expert, value in [(0, 0.03125), (1, 0.0625), (2, 0.125)]
    }
    cache = LayerExpertCache(
        num_experts=4, slots_per_layer=2, gate_up_shape=(64, 32), down_shape=(32, 32),
        device=torch.device("cuda"), dtype=torch.bfloat16, cpu_expert_pool=pool,
        staging_slots_per_layer=2, enable_prefetch=True, fused_lut_updates=True,
    )
    cache.put_to_slot(0, 0, pool[0]["gate_up"], pool[0]["down"])
    cache.put_to_slot(1, 2, pool[2]["gate_up"], pool[2]["down"])
    cache.last_access_step[0], cache.last_access_step[2] = 0, 100
    runtime = PredictivePrefetchRuntime(
        config=config, layer_caches={layer: cache}, cpu_expert_pool={layer: pool},
        cache_strategy=create_cache_strategy("lru"),
        prefetch_strategy=create_prefetch_strategy("noop", config),
        runtime_meta_recorder=SimpleNamespace(),
    )
    torch.cuda.synchronize()
    return runtime, cache, pool


class Reader:
    """Captured production verify route planner and two expert GEMMs."""
    def __init__(self, cache):
        self.cache = cache
        self.hidden = torch.ones((2, 32), device="cuda", dtype=torch.bfloat16)
        self.experts = torch.zeros((2, 1), device="cuda", dtype=torch.int64)
        self.weights = torch.ones((2, 1), device="cuda", dtype=torch.bfloat16)
        self.stream = torch.cuda.Stream()
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                self.forward()
        self.stream.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=self.stream):
            self.output = self.forward()
        torch.cuda.synchronize()

    def forward(self):
        plan = build_verify_graph_safe_plan_gpu(
            0, self.experts, self.weights, self.cache, num_experts=4,
        )
        self.miss = plan.cpu_route_mask
        indices = plan.gpu_route_indices
        gate_up = fused_moe_linear(self.hidden[indices], self.cache.gate_up_buffer, plan.gpu_m_sizes)
        gate, up = gate_up.chunk(2, dim=-1)
        output = fused_moe_linear(F.silu(gate) * up, self.cache.down_buffer, plan.gpu_m_sizes)
        return output * plan.gpu_route_weights.index_select(0, indices).unsqueeze(-1)

    def run(self, expert=0, after=None):
        with torch.cuda.stream(self.stream):
            self.experts.fill_(expert)
            if after is not None:
                self.stream.wait_event(after)
            self.graph.replay()
        self.stream.synchronize()
        return {
            "output0": float(self.output[0, 0]),
            "cpu_miss": bool(self.miss[0]),
            "expert_to_slot": self.cache.expert_to_slot_lut.tolist(),
        }


def expected(pool, expert):
    x = torch.ones((2, 32), device="cuda", dtype=torch.bfloat16)
    gate, up = F.linear(x, pool[expert]["gate_up"].cuda()).chunk(2, dim=-1)
    return float(F.linear(F.silu(gate) * up, pool[expert]["down"].cuda())[0, 0])


def deferred_verify_not_ready():
    rt, cache, pool = fixture()
    reader = Reader(cache)
    old, new = expected(pool, 0), expected(pool, 1)
    rt.begin_draft_iteration(100)
    rt.observe_draft(meta(36, 100), 100)
    # Bounded device delay ensures the real ready query takes its false branch.
    # A real queued weight transfer can create this state without this delay.
    with torch.cuda.stream(rt.transfer_stream):
        torch.cuda._sleep(1_000_000_000)
    assert rt.submit_verify_segment_prefetch(
        step_id=102, target_layer_start=36, target_layer_end=48,
    ) == 1
    ticket, = rt.inflight.values()
    ready_at_boundary = ticket.ready_event.query()
    assert not ready_at_boundary
    assert rt.publish_direct_active_ready(102) == 0
    # Choose H2D-complete -> old-LUT reader -> later publication. This extra
    # wait selects a legal interleaving; it does not cause the LUT mismatch.
    bad = reader.run(after=ticket.ready_event)
    assert not bad["cpu_miss"] and bad["output0"] == new and new != old
    with torch.cuda.stream(reader.stream):
        assert rt.publish_direct_active_ready(102) == 1
    repaired = reader.run(expert=1)
    assert not repaired["cpu_miss"] and repaired["output0"] == new
    return dict(ready_at_boundary=ready_at_boundary, expected_old=old,
                expected_new=new, observed_old_route=bad, after_publication=repaired)


def draft_s0_to_s3():
    rt, cache, pool = fixture()
    reader = Reader(cache)
    rt.begin_draft_iteration(100)
    rt.observe_draft(meta(36, 100), 100)
    rt.begin_draft_iteration(101)
    assert rt.drain_direct_active_ready(101) == 0
    target = rt._draft_segment_indexed_target_segment_id(11)
    assert target == 3
    assert rt.submit_draft_segment_indexed_prefetch(
        step_id=101, phase="after_draft_segment", frontier_layer_idx=11,
    ) == 1
    ticket, = rt.inflight.values()
    bad = reader.run(after=ticket.ready_event)
    assert not bad["cpu_miss"] and bad["output0"] == expected(pool, 1)
    return dict(target_segment=target, old_route_observed=bad,
                expected_old=expected(pool, 0), expected_new=expected(pool, 1))


def late_draft_after_drain(after_end=False):
    rt, cache, pool = fixture(layer=12)
    reader = Reader(cache)
    rt.begin_draft_iteration(100)
    rt.begin_draft_iteration(101)
    assert rt.drain_direct_active_ready(101) == 0
    if after_end:
        rt.end_draft_iteration()
    # Drive the actual worker-item handler, including its stale-step predicate,
    # the predictive observe gate and the submit dispatcher. Only metadata D2H
    # and unrelated profiling/perfect-match diagnostics are replaced here.
    active = sorted(rt._active_draft_iteration_steps)
    assert 100 in rt._valid_draft_iteration_steps
    process_metadata(rt, step=100)
    ticket, = rt.inflight.values()
    bad = reader.run(after=ticket.ready_event)
    assert not bad["cpu_miss"] and bad["output0"] == expected(pool, 1)
    return dict(active_steps=active, accepted_old_step=100,
                after_end_draft_iteration=after_end, old_route_observed=bad)


def process_metadata(rt, step):
    runner = object.__new__(ModelRunner)
    runner.config = rt.config
    runner.profile_enabled = False
    runner.rank = 0
    runner.prefetch_runtime = rt
    runner.layer_caches = rt.layer_caches
    runner.runtime_meta_recorder = SimpleNamespace(collect=lambda *a, **kw: meta(12, step))
    runner._observe_perfect_match_metadata = lambda **kw: None
    runner._record_verify_metadata_profile_from_runtime_meta = lambda *a, **kw: None
    handle = SimpleNamespace(event=None, buffer_bytes=12)
    item = dict(handle=handle, mode="draft", step_id=step, enqueue_ms=0,
                enqueue_ts_ms=0, record_verify_consumed=False,
                submit_after_phase="after_draft_segment", frontier_layer_idx=23)
    assert runner._process_prefetch_metadata_item(item, block=True, processing_origin="worker")


def new_round_rejects_old_metadata():
    rt, _, _ = fixture(layer=12)
    rt.begin_draft_iteration(100)
    rt.end_draft_iteration()
    rt.begin_draft_iteration(200)
    process_metadata(rt, step=100)
    assert not rt.inflight
    assert rt._profile["predictive_draft_stale_observe_count"] == 1
    return dict(active_steps=sorted(rt._active_draft_iteration_steps), rejected_step=100)


def unmap_does_not_revoke_existing_plan():
    _, cache, pool = fixture()
    reader = Reader(cache)
    selected = torch.zeros((2, 1), device="cuda", dtype=torch.int64)
    routing = torch.ones((2, 1), device="cuda", dtype=torch.bfloat16)
    plan = build_verify_graph_safe_plan_gpu(0, selected, routing, cache, 4)
    gate_up = fused_moe_linear(reader.hidden, cache.gate_up_buffer, plan.gpu_m_sizes)
    torch.cuda.synchronize()  # The old plan/gate-up are complete; down is not submitted yet.
    reservation = cache.reserve_active_slot_for_prefetch(36, 0, 1)
    ready = cache.begin_async_put_to_active(reservation, pool[1]["gate_up"], pool[1]["down"], torch.cuda.Stream())
    ready.synchronize()
    gate, up = gate_up.chunk(2, dim=-1)
    mixed = fused_moe_linear(F.silu(gate) * up, cache.down_buffer, plan.gpu_m_sizes)
    observed = float(mixed[0, 0])
    assert observed == 2 * expected(pool, 0)
    assert observed not in (expected(pool, 0), expected(pool, 1))
    assert not bool(plan.cpu_route_mask[0]) and cache.expert_to_slot_lut[0].item() == -1
    return dict(old_route_plan_was_hit=True, lut_now_unmapped=True,
                expected_old=expected(pool, 0), expected_new=expected(pool, 1),
                mixed_old_gate_new_down=observed,
                scope="API counterexample; phase1 requires completion of previous readers")


def cancellation_does_not_restore():
    _, cache, pool = fixture()
    reader = Reader(cache)
    reservation = cache.reserve_active_slot_for_prefetch_deferred(36, 0, 1)
    ready = cache.begin_async_put_to_active(reservation, pool[1]["gate_up"], pool[1]["down"], torch.cuda.Stream())
    ready.synchronize()
    cache.cancel_deferred_active_prefetch(reservation)
    bad = reader.run()
    assert cache.active_slot_pending_expert[0] == -1
    assert cache.is_cached_cpu(0) and bad["output0"] == expected(pool, 1)
    return dict(pending_cleared=True, old_route_observed=bad,
                scope="API counterexample; cancellation is not routine best-config execution")


def phase1_safe_control():
    rt, cache, pool = fixture()
    reader = Reader(cache)
    before = reader.run()
    assert before["output0"] == expected(pool, 0)
    rt.observe_verify(meta(36, 99), 99)
    # Match the mainline precondition: previous readers are complete, and
    # unmap and later graph replay share the compute stream.
    with torch.cuda.stream(reader.stream):
        rt.begin_draft_iteration(100)
        rt.drain_direct_active_ready(100)
        assert rt.maybe_submit_phase1(100) == 1
    ticket, = rt.inflight.values()
    miss = reader.run(after=ticket.ready_event)
    assert miss["cpu_miss"] and miss["output0"] == 0.0
    with torch.cuda.stream(reader.stream):
        assert rt.publish_direct_active_ready(100) == 1
    published = reader.run(expert=1)
    assert not published["cpu_miss"] and published["output0"] == expected(pool, 1)
    return dict(before=before, during_transfer_or_unpublished=miss, after_publish=published)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    warmup_cache_lut_kernels(torch.device("cuda"))
    torch.cuda.synchronize()
    cases = {
        "verify_not_ready_at_boundary": deferred_verify_not_ready,
        "draft_s0_to_s3": draft_s0_to_s3,
        "late_same_round_draft_after_drain": late_draft_after_drain,
        "late_draft_during_verify": lambda: late_draft_after_drain(after_end=True),
        "cancel_after_overwrite": cancellation_does_not_restore,
        "unmap_does_not_revoke_existing_plan": unmap_does_not_revoke_existing_plan,
        "phase1_with_completed_previous_readers": phase1_safe_control,
        "new_round_rejects_old_metadata": new_round_rejects_old_metadata,
    }
    result = {"commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
              "torch": torch.__version__, "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(), "runs": []}
    for repeat in range(args.repeat):
        for name, fn in cases.items():
            value = fn()
            result["runs"].append(dict(repeat=repeat, case=name, result=value))
            print(f"{repeat}: {name}: confirmed", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
