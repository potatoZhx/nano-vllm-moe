"""Shared verify work must overlap CPU execution without changing the merge."""
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from nanovllm.models import qwen3_moe
from nanovllm.models.deepseek_v2 import DeepseekV2HeterogeneousSparseMoeBlock


@pytest.mark.parametrize("all_cpu", [False, True])
@pytest.mark.parametrize("has_shared", [False, True])
def test_shared_overlap_preserves_output_scaling_and_dependency_order(
    monkeypatch, all_cpu, has_shared
):
    events = []
    hidden = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    ids = torch.tensor([[0, 1], [0, 1]])
    weights = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    monkeypatch.setattr(
        qwen3_moe, "moe_router_topk", lambda *args: (ids, weights)
    )
    plan = SimpleNamespace(
        cpu_route_mask=torch.tensor([False, True, False, True]),
        gpu_route_indices=torch.tensor([0, 2]),
        gpu_route_weights=weights.flatten(),
        gpu_m_sizes=torch.tensor([2]),
    )
    monkeypatch.setattr(
        qwen3_moe, "build_verify_graph_safe_plan_gpu", lambda **kwargs: plan
    )

    def gemm(x, weight, counts):
        events.append("gpu_gate_up" if weight == 2 else "gpu_down")
        return x * weight

    monkeypatch.setattr(qwen3_moe, "fused_moe_linear", gemm)

    class Shared(nn.Module):
        def forward(self, x):
            events.append("shared")
            return x * 11

    def begin(*args, **kwargs):
        events.append("cpu_submit")
        assert kwargs.get("include_gpu_cached_routes", False) == all_cpu

    def finish(x):
        events.append("cpu_finish")
        return x * 7

    block = DeepseekV2HeterogeneousSparseMoeBlock.__new__(
        DeepseekV2HeterogeneousSparseMoeBlock
    )
    nn.Module.__init__(block)
    block.layer_idx = 1
    block.num_selected = 2
    block.num_experts = 2
    block.norm_topk_prob = False
    block.gate = nn.Identity()
    block.act_fn = nn.Identity()
    block.verify_all_cpu_experts = all_cpu
    block.verify_compact_gpu_routes = False
    block.runtime_meta_recorder = None
    block._graph_kt_cpu_route_count = torch.zeros((), dtype=torch.int64)
    block._graph_kt_active_route_count = torch.zeros((), dtype=torch.int64)
    block.expert_cache = SimpleNamespace(get_layer_buffers=lambda: (2, 3))
    block.cpu_backend = SimpleNamespace(
        begin_forward_graph_verify=begin, finish_forward_graph_verify=finish
    )
    block.shared_experts = Shared() if has_shared else None
    block.routed_scaling_factor = 2.5

    outputs = []
    for overlap in [False, True]:
        events.clear()
        block.verify_overlap_shared_experts = overlap
        outputs.append(block.forward_verify_kt_hybrid(hidden))
        assert events.count("cpu_submit") == events.count("cpu_finish") == 1
        if has_shared:
            assert events.count("shared") == 1
            if overlap:
                assert events.index("cpu_submit") < events.index("shared")
                assert events.index("shared") < events.index("cpu_finish")
                if not all_cpu:
                    assert events.index("gpu_down") < events.index("shared")
            else:
                assert events.index("cpu_finish") < events.index("shared")
        else:
            assert "shared" not in events

    routed = hidden * 7
    if not all_cpu:
        routed = routed + hidden * 6 * weights[:, :1]
    expected = routed * 2.5 + (hidden * 11 if has_shared else 0)
    assert torch.equal(outputs[0], expected)
    assert torch.equal(outputs[1], expected)
