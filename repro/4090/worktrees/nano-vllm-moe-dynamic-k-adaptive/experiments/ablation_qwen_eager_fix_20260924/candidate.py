"""Diagnostic candidate: fuse GPU-only work, never enable CUDA graphs."""
from contextlib import nullcontext
from functools import partial

import torch

from nanovllm.expert.placement import (
    MoEExecutionPlan, _build_topc0_substitution_lut,
    _build_grouped_layout, _build_grouped_layout_masked,
    _build_grouped_layout_for_contiguous_routes,
)
from nanovllm.layers.fuse_moe.functional import fused_moe_linear


@torch.library.custom_op('qwen_eager_probe::grouped_gemm', mutates_args=())
def grouped_gemm_op(x: torch.Tensor, weight: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    return fused_moe_linear(x, weight, counts)


@grouped_gemm_op.register_fake
def _(x, weight, counts):
    return torch.empty((x.shape[0], weight.shape[1]), device=x.device, dtype=x.dtype)


@partial(torch.compile, fullgraph=True, mode='max-autotune-no-cudagraphs')
def verify_tensors(selected, weights, cached, slot_to_expert, expert_to_slot, compact):
    selected = selected.reshape(-1).to(torch.int64)
    weights = weights.reshape(-1)
    substitution = _build_topc0_substitution_lut(cached.numel(), cached, slot_to_expert, selected.device)
    effective = substitution.index_select(0, selected)
    miss = ~cached.index_select(0, selected)
    slots = expert_to_slot.index_select(0, effective)
    indices = torch.arange(selected.numel(), dtype=torch.int64, device=selected.device)
    if compact:
        counts, indices = _build_grouped_layout_masked(slots, indices, ~miss, slot_to_expert.numel())
    else:
        counts, indices = _build_grouped_layout(slots, indices, slot_to_expert.numel())
    gpu_weights = torch.where(miss, torch.zeros_like(weights), weights)
    return selected, effective, miss, counts, indices, gpu_weights, substitution, torch.ones_like(selected, dtype=torch.bool)


def verify_plan(layer_idx, selected_experts, routing_weights, expert_cache, num_experts, compact_gpu_routes=False):
    flat, effective, miss, counts, indices, weights, lut, gpu_mask = verify_tensors(
        selected_experts, routing_weights, expert_cache.get_cached_expert_mask(),
        expert_cache.get_slot_to_expert_lut(), expert_cache.expert_to_slot_lut, compact_gpu_routes)
    return MoEExecutionPlan(layer_idx=layer_idx, gpu_route_indices=indices, gpu_m_sizes=counts,
        cpu_route_indices=None, cpu_task_expert_ids=None, cpu_task_offsets=None,
        flat_selected_original=flat, flat_selected_effective=effective, gpu_route_weights=weights,
        cpu_graph_enabled=True, substitution_lut=lut, gpu_route_mask=gpu_mask, cpu_route_mask=miss)


@partial(torch.compile, fullgraph=True, mode='max-autotune-no-cudagraphs')
def draft_tensors(selected, expert_to_slot, slot_to_expert):
    flat = selected.reshape(-1).to(torch.int64)
    slots = expert_to_slot.index_select(0, flat)
    counts, indices = _build_grouped_layout_for_contiguous_routes(slots, slot_to_expert.numel())
    return flat, counts, indices


def draft_plan(layer_idx, selected_experts, routing_weights, expert_cache):
    flat, counts, indices = draft_tensors(selected_experts, expert_cache.expert_to_slot_lut,
                                        expert_cache.get_slot_to_expert_lut())
    return MoEExecutionPlan(layer_idx=layer_idx, gpu_route_indices=indices, gpu_m_sizes=counts,
        cpu_route_indices=None, cpu_task_expert_ids=None, cpu_task_offsets=None,
        flat_selected_original=flat, flat_selected_effective=flat)


@partial(torch.compile, fullgraph=True, mode='max-autotune-no-cudagraphs')
def cached_gpu(hidden, indices, weights, counts, gate_up_weight, down_weight, top_k):
    route_hidden = hidden[torch.div(indices, top_k, rounding_mode='floor')]
    projected = grouped_gemm_op(route_hidden, gate_up_weight, counts)
    left, right = projected.chunk(2, dim=-1)
    activated = torch.nn.functional.silu(left) * right
    expert_out = grouped_gemm_op(activated, down_weight, counts)
    expert_out = expert_out * weights.index_select(0, indices).unsqueeze(-1)
    routes = torch.zeros(hidden.shape[0]*top_k, hidden.shape[-1], device=hidden.device, dtype=hidden.dtype)
    routes.index_copy_(0, indices, expert_out)
    return routes.reshape(hidden.shape[0], top_k, hidden.shape[-1]).sum(dim=1)


def install_plans():
    import nanovllm.models.qwen3_moe as model
    model.build_verify_graph_safe_plan_gpu = verify_plan
    model.build_cached_draft_plan_gpu = draft_plan


def install_gpu_core():
    import nanovllm.models.qwen3_moe as model
    block = model.Qwen3MoeHeterogeneousSparseMoeBlock
    old_verify = block.forward_verify_kt_hybrid
    old_heter = model.heterogeneous_moe_forward

    def verify(self, hidden):
        if self.expert_cache.num_slots == 0 or self.verify_compact_gpu_routes or self.verify_all_cpu_experts:
            return old_verify(self, hidden)
        assert self.runtime_meta_recorder is None
        ids, weights = model.moe_router_topk(self.gate(hidden), self.num_selected,
                                            self.norm_topk_prob, hidden.dtype)
        plan = verify_plan(self.layer_idx, ids, weights, self.expert_cache, self.num_experts)
        self._graph_kt_cpu_route_count.copy_(plan.cpu_route_mask.sum(dtype=torch.int64))
        self._graph_kt_active_route_count.fill_(ids.numel())
        self.cpu_backend.begin_forward_graph_verify(hidden, ids, weights)
        gate, down = self.expert_cache.get_layer_buffers()
        out = cached_gpu(hidden, plan.gpu_route_indices, plan.gpu_route_weights,
                         plan.gpu_m_sizes, gate, down, weights.shape[1])
        return out + self.cpu_backend.finish_forward_graph_verify(hidden)

    def heter(**kw):
        plan = kw.get('plan')
        if plan is None or plan.cpu_route_indices is not None or plan.cpu_graph_enabled:
            return old_heter(**kw)
        gate, down = kw['expert_cache'].get_layer_buffers()
        weights = plan.gpu_route_weights if plan.gpu_route_weights is not None else kw['routing_weights'].reshape(-1)
        return cached_gpu(kw['hidden_states'], plan.gpu_route_indices, weights,
                         plan.gpu_m_sizes, gate, down, kw['routing_weights'].shape[1])

    block.forward_verify_kt_hybrid = verify
    model.heterogeneous_moe_forward = heter


def install_quiet_events():
    import sys
    from nanovllm.utils import verify_op_events as events
    old = events.verify_op_event
    def fast(label, layer_idx=-1):
        return nullcontext() if not events._capture_stack else old(label, layer_idx)
    for module in tuple(sys.modules.values()):
        if module is not None and getattr(module, '__name__', '').startswith('nanovllm.'):
            if getattr(module, 'verify_op_event', None) is old:
                module.verify_op_event = fast
