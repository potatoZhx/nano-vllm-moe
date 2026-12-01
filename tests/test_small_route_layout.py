from __future__ import annotations

import pytest
import torch

from nanovllm.expert.placement import _build_grouped_layout_for_contiguous_routes


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_slots", [1, 2, 42, 64])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("num_routes", [6, 8])
def test_small_layout_replays_live_cached_slots(monkeypatch, num_slots, dtype, num_routes):
    torch.manual_seed(619)
    slots = torch.zeros(num_routes, device="cuda", dtype=dtype)
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_PLAN", "1")
    monkeypatch.setenv("NANOVLLM_QWEN_ROUTE_PLAN", "1")
    _build_grouped_layout_for_contiguous_routes(slots, num_slots)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        counts, order = _build_grouped_layout_for_contiguous_routes(slots, num_slots)
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_PLAN", "0")
    monkeypatch.setenv("NANOVLLM_QWEN_ROUTE_PLAN", "0")
    for _ in range(20):
        slots.random_(0, num_slots)
        graph.replay()
        expected_counts, expected_order = _build_grouped_layout_for_contiguous_routes(slots, num_slots)
        assert torch.equal(counts, expected_counts)
        assert torch.equal(order, expected_order)


def test_small_layout_keeps_cpu_fallback(monkeypatch):
    monkeypatch.setenv("NANOVLLM_DEEPSEEK_ROUTE_PLAN", "1")
    slots = torch.tensor([4, 0, 4, 1, 0, 4])
    counts, order = _build_grouped_layout_for_contiguous_routes(slots, 6)
    assert counts.tolist() == [2, 1, 0, 0, 3, 0]
    assert order.tolist() == [1, 4, 3, 0, 2, 5]
