from types import SimpleNamespace

import pytest
import torch

from nanovllm.expert.placement import (
    build_verify_graph_safe_plan_gpu, _build_verify_graph_safe_plan_reference,
)
from nanovllm.expert.verify_route_plan import verify_route_tensors


def cache_state(slots, shift=0, holes=True):
    ids = (torch.arange(slots, device='cuda', dtype=torch.int64)*2+shift) % 128
    if holes and slots > 1:
        ids[1::4] = -1
    valid = ids[ids >= 0]
    mask = torch.zeros(128, device='cuda', dtype=torch.bool)
    mask[valid] = True
    mapping = torch.full((128,), -1, device='cuda', dtype=torch.int64)
    mapping[valid] = torch.arange(slots, device='cuda', dtype=torch.int64)[ids >= 0]
    return SimpleNamespace(num_slots=slots, expert_to_slot_lut=mapping,
        get_cached_expert_mask=lambda: mask, get_slot_to_expert_lut=lambda: ids)


def expected_tensors(ids, weights, cache, compact):
    plan = _build_verify_graph_safe_plan_reference(0, ids, weights, cache, 128, compact)
    return (plan.flat_selected_effective, plan.cpu_route_mask, plan.gpu_m_sizes,
            plan.gpu_route_indices, plan.gpu_route_weights, plan.substitution_lut, plan.gpu_route_mask)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
@pytest.mark.parametrize('slots,tokens', [(1,1), (42,1), (42,5), (59,10)])
@pytest.mark.parametrize('compact', [False, True])
@pytest.mark.parametrize('dtype', [torch.float16, torch.bfloat16])
def test_fused_plan_matches_reference_with_holes(slots, tokens, compact, dtype):
    torch.manual_seed(37)
    cache = cache_state(slots)
    ids = torch.randint(128, (tokens,8), device='cuda', dtype=torch.int64)
    weights = torch.rand(tokens,8,device='cuda',dtype=dtype)
    actual = verify_route_tensors(ids.reshape(-1), weights.reshape(-1),
        cache.get_cached_expert_mask(), cache.get_slot_to_expert_lut(), cache.expert_to_slot_lut, compact)
    expected = expected_tensors(ids, weights, cache, compact)
    for a,b in zip(actual,expected):
        assert torch.equal(a,b)
    dispatched = build_verify_graph_safe_plan_gpu(0, ids, weights, cache, 128, compact)
    assert torch.equal(dispatched.gpu_m_sizes, expected[2])
    assert torch.equal(dispatched.gpu_route_indices, expected[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_fused_plan_graph_replay_reads_live_cache_luts():
    cache = cache_state(42)
    ids = torch.arange(40,device='cuda',dtype=torch.int64).reshape(5,8)
    weights = torch.rand(5,8,device='cuda',dtype=torch.bfloat16)
    def call():
        return verify_route_tensors(ids.reshape(-1), weights.reshape(-1),
            cache.get_cached_expert_mask(), cache.get_slot_to_expert_lut(), cache.expert_to_slot_lut)
    call()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = call()
    for shift in (0,1,3,10):
        newer = cache_state(42, shift)
        cache.get_cached_expert_mask().copy_(newer.get_cached_expert_mask())
        cache.get_slot_to_expert_lut().copy_(newer.get_slot_to_expert_lut())
        cache.expert_to_slot_lut.copy_(newer.expert_to_slot_lut)
        ids.random_(0,128)
        graph.replay()
        for a,b in zip(actual,expected_tensors(ids, weights, cache, False)):
            assert torch.equal(a,b)
