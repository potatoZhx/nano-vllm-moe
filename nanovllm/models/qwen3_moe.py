from __future__ import annotations

import os
from glob import glob
from time import perf_counter
from typing import TYPE_CHECKING

import torch
from torch import nn
import torch.distributed as dist
from safetensors import safe_open
from transformers import Qwen3MoeConfig

from nanovllm.utils.loader import default_weight_loader
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.attention import Attention
from nanovllm.layers.layernorm import RMSNorm
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
from nanovllm.layers.rotary_embedding import get_rope
from nanovllm.layers.fuse_moe import MergedColumnParallelFusedMoeLinear, RowParallelFusedMoeLinear, get_expert_counts_and_idx
from nanovllm.layers.fuse_moe.functional import fused_moe_linear
from nanovllm.layers.fuse_moe.cpu_backend import FusedTorchCpuMoeBackend, TorchPackedCpuMoeBackend
from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend
from nanovllm.layers.fuse_moe.kt_backend import KtKernelCpuMoeBackend
from nanovllm.layers.fuse_moe.heterogeneous import (
    heterogeneous_moe_forward,
    _accumulate_gpu_routes_deterministic,
)
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.placement import (
    _build_grouped_layout,
    apply_verify_cache_fill_no_cpu_policy_ids,
    apply_verify_cache_fill_policy,
    build_cache_fill_no_cpu_verify_plan_gpu,
    build_cached_draft_plan_gpu,
    build_draft_plan_gpu,
    build_prefill_plan_gpu,
    build_verify_plan_gpu,
    build_verify_graph_safe_plan_gpu,
    collect_cache_fill_no_cpu_expert_ids,
)
from nanovllm.scheduling.draft_reroute import ROUND_ROBIN, DraftReroutePolicy
from nanovllm.scheduling.draft_reroute_profile import DraftRerouteProfile
from nanovllm.scheduling.draft_scheduler import DraftScheduler
from nanovllm.utils.context import get_context
from nanovllm.utils.verify_op_events import verify_op_event

if TYPE_CHECKING:
    from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder


class Qwen3MoeAttention(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: tuple | None = None,
        sliding_window: int | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.sliding_window = sliding_window

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        layer_idx = int(getattr(self, "layer_idx", -1))
        with verify_op_event("attn.qkv_proj", layer_idx):
            qkv = self.qkv_proj(hidden_states)
        with verify_op_event("attn.qkv_split", layer_idx):
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        with verify_op_event("attn.q_norm", layer_idx):
            q = self.q_norm(q.view(-1, self.num_heads, self.head_dim))
        with verify_op_event("attn.k_norm", layer_idx):
            k = self.k_norm(k.view(-1, self.num_kv_heads, self.head_dim))
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        with verify_op_event("attn.rope", layer_idx):
            q, k = self.rotary_emb(positions, q, k)
        with verify_op_event("attn.flash_kvcache", layer_idx):
            o = self.attn(q, k, v)
        with verify_op_event("attn.o_proj", layer_idx):
            output = self.o_proj(o.flatten(1, -1))
        return output


class Qwen3MoeMLP(nn.Module):

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


class Qwen3MoeExperts(nn.ModuleList):

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        for _ in range(self.num_experts):
            self.append(Qwen3MoeMLP(hidden_size, intermediate_size, hidden_act))

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=self.num_experts).permute(2, 1, 0)

        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
        for expert_idx in expert_hit:
            idx, top_x = torch.where(expert_mask[expert_idx].squeeze(0))
            current_state = hidden_states[None, top_x].reshape(-1, hidden_states.shape[-1])
            current_hidden_states = self[expert_idx](current_state) * top_k_weights[top_x, idx, None]
            final_hidden_states.index_add_(0, top_x, current_hidden_states.to(hidden_states.dtype))
        return final_hidden_states

def moe_router_topk(router_logits, num_selected: int, norm_topk_prob: bool, dtype):
    """Router gate -> fp32 softmax -> topk -> optional renormalization.

    Shared by every MoE block variant; previously duplicated at four call
    sites. For the 2D [tokens, experts] logits used here, dim=-1 and the
    historical dim=1 are equivalent.
    """
    routing_weights = nn.functional.softmax(router_logits, dim=-1, dtype=torch.float32)
    routing_weights, selected_experts = torch.topk(routing_weights, num_selected, dim=-1)
    if norm_topk_prob:
        routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
    return selected_experts, routing_weights.to(dtype)


class Qwen3MoeSparseMoeBlock(nn.Module):
    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts_per_tok: int,
        norm_topk_prob: bool,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate = RowParallelLinear(hidden_size, num_experts, bias=False)
        self.experts = Qwen3MoeExperts(num_experts, hidden_size, intermediate_size, hidden_act)
        self.num_experts_per_tok = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob

    def route_tokens_to_experts(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        selected_experts, routing_weights = moe_router_topk(
            router_logits, self.num_experts_per_tok, self.norm_topk_prob, hidden_states.dtype
        )
        return selected_experts, routing_weights

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        router_logits = self.gate(hidden_states)
        selected_experts, routing_weights = self.route_tokens_to_experts(hidden_states, router_logits)
        final_hidden_states = self.experts(hidden_states, selected_experts, routing_weights)
        return final_hidden_states


class Qwen3MoeFusedSparseMoeBlock(nn.Module):
    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        num_experts_per_tok: int,
        norm_topk_prob: bool,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.num_selected = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.hidden_size = hidden_size
        self.moe_intermediate_size = intermediate_size

        self.gate = RowParallelLinear(hidden_size, num_experts, bias=False)
        self.gate_up_proj = MergedColumnParallelFusedMoeLinear(hidden_size, [intermediate_size] * 2, num_experts)
        self.down_proj = RowParallelFusedMoeLinear(intermediate_size, hidden_size, num_experts)
        self.act_fn = SiluAndMul()
        self.heterogeneous_enabled = False
        self.expert_cache: LayerExpertCache | None = None
        self.cpu_expert_pool: dict[int, dict[str, torch.Tensor]] | None = None

    def enable_heterogeneous(
        self,
        expert_cache: LayerExpertCache,
        cpu_expert_pool: dict[int, dict[str, torch.Tensor]],
    ):
        self.expert_cache = expert_cache
        self.cpu_expert_pool = cpu_expert_pool
        self.heterogeneous_enabled = True

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.heterogeneous_enabled:
            router_logits = self.gate(hidden_states)
            selected_experts, routing_weights = moe_router_topk(
                router_logits, self.num_selected, self.norm_topk_prob, hidden_states.dtype
            )
            return heterogeneous_moe_forward(
                hidden_states=hidden_states,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
                expert_cache=self.expert_cache,
                cpu_expert_pool=self.cpu_expert_pool,
                act_fn=self.act_fn,
            )

        M, hidden_dim = hidden_states.shape
        router_logits = self.gate(hidden_states)
        selected_experts, routing_weights = moe_router_topk(
            router_logits, self.num_selected, self.norm_topk_prob, hidden_states.dtype
        )

        expanded_hidden = hidden_states.repeat_interleave(self.num_selected, dim=0)
        selected_experts = selected_experts.reshape(-1)
        m_sizes, sort_idx, inv_sort_idx = get_expert_counts_and_idx(
            selected_experts, self.num_experts
        )

        expanded_hidden = expanded_hidden[sort_idx]
        gate_up = self.gate_up_proj(expanded_hidden, m_sizes)
        expert_output = self.down_proj(self.act_fn(gate_up), m_sizes)
        expert_output = expert_output[inv_sort_idx]
        expert_output = expert_output.view(M, self.num_selected, hidden_dim)
        output = (expert_output * routing_weights.unsqueeze(-1)).sum(dim=1)

        return output


class Qwen3MoeHeterogeneousSparseMoeBlock(nn.Module):
    def __init__(
        self,
        layer_idx: int,
        num_experts: int,
        hidden_size: int,
        num_experts_per_tok: int,
        norm_topk_prob: bool,
        moe_intermediate_size: int = 0,
    ) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = num_experts
        self.num_selected = num_experts_per_tok
        self.norm_topk_prob = norm_topk_prob
        self.moe_intermediate_size = moe_intermediate_size

        self.gate = RowParallelLinear(hidden_size, num_experts, bias=False)
        self.act_fn = SiluAndMul()
        self.expert_cache: LayerExpertCache | None = None
        self.cpu_expert_pool: dict[int, dict[str, torch.Tensor]] | None = None
        self.execution_mode = "normal"
        self.draft_scheduler: DraftScheduler | None = None
        self.draft_top_c = 0
        self.cpu_expert_execution_enabled = False
        self.cpu_expert_parallel_mode = "serial"
        self.cpu_expert_num_threads = 4
        self.cpu_expert_backend_name = "torch"
        self.draft_cuda_graph_cpu_backend = "none"
        self.draft_cpu_graph_mode = False
        self.cpu_expert_packed_min_routes = 32
        self.cpu_backend: object | None = None
        self.cpu_gpu_parallel_execution_enabled = "auto"
        self.cpu_gpu_parallel_min_cpu_route_ratio = 0.0
        self.spec_verify_miss_policy = "cpu"
        self.cache_strategy = "lru"
        self.verify_compact_gpu_routes = False
        self.verify_all_cpu_experts = False
        self._parallel_stream: torch.cuda.Stream | None = None
        self.graph_kt_cpu_all_routes_batch_sizes: frozenset[int] = frozenset()
        self._last_profile: dict[str, float] = {}
        # Updated by the graph-capturable KT-direct hybrid path.  Keeping these
        # as fixed-shape device buffers lets the standard decode graph expose
        # exact miss-route evidence after replay without capture-unsafe host
        # reads in the MoE forward itself.
        self.register_buffer(
            "_graph_kt_cpu_route_count",
            torch.zeros((), dtype=torch.int64),
            persistent=False,
        )
        self.register_buffer(
            "_graph_kt_active_route_count",
            torch.zeros((), dtype=torch.int64),
            persistent=False,
        )
        self.runtime_meta_recorder: ModelRuntimeMetaRecorder | None = None
        self.draft_feature_recorder = None
        self.gpu_fallback_workspace: GpuFallbackWorkspace | None = None
        self.draft_reroute_policy: DraftReroutePolicy | None = None

    def enable_heterogeneous(
        self,
        expert_cache: LayerExpertCache,
        cpu_expert_pool: dict[int, dict[str, torch.Tensor]],
        cpu_expert_execution_enabled: bool = False,
        cpu_expert_parallel_mode: str = "serial",
        cpu_expert_num_threads: int = 4,
        cpu_expert_backend: str = "torch",
        draft_cuda_graph_cpu_backend: str = "none",
        cpu_expert_workspace_max_routes: int = 8192,
        cpu_expert_packed_min_routes: int = 32,
        cpu_expert_strict_dtype: bool = True,
        cpu_gpu_parallel_execution_enabled: str = "auto",
        cpu_gpu_parallel_min_cpu_route_ratio: float = 0.0,
        spec_verify_miss_policy: str = "cpu",
        cache_strategy: str = "lru",
        gpu_fallback_workspace: GpuFallbackWorkspace | None = None,
        kt_weight_path: str = "",
        kt_method: str = "BF16",
        kt_num_threads: int = 0,
        kt_threadpool_count: int = 1,
        kt_chunked_prefill_size: int = 4096,
        kt_direct_backend: str = "auto",
        kt_graph_output_copy: str = "dma",
        kt_llamafile_extension_path: str = "",
        kt_single_weight: bool = True,
        kt_numa_nodes: list[int] | None = None,
        kt_capture_bs: list[int] | None = None,
        draft_reroute_policy: str = ROUND_ROBIN,
        draft_reroute_gamma0: float = 4.0,
        draft_reroute_miss_gate: float = 0.25,
        draft_reroute_protect_top1: bool = True,
        draft_reroute_cond_sim: torch.Tensor | None = None,
        draft_reroute_skip_err: torch.Tensor | None = None,
        verify_compact_gpu_routes: bool = False,
        verify_all_cpu_experts: bool = False,
    ) -> None:
        self.expert_cache = expert_cache
        self.cpu_expert_pool = cpu_expert_pool
        self.cpu_expert_execution_enabled = bool(cpu_expert_execution_enabled)
        self.cpu_expert_parallel_mode = cpu_expert_parallel_mode
        self.cpu_expert_num_threads = int(cpu_expert_num_threads)
        self.cpu_expert_backend_name = cpu_expert_backend
        self.draft_cuda_graph_cpu_backend = str(draft_cuda_graph_cpu_backend)
        self.cpu_expert_packed_min_routes = int(cpu_expert_packed_min_routes)
        self.gpu_fallback_workspace = gpu_fallback_workspace
        if cpu_expert_backend == "torch_packed":
            self.cpu_backend = TorchPackedCpuMoeBackend(
                layer_idx=self.layer_idx,
                cpu_expert_pool=cpu_expert_pool,
                max_routes=cpu_expert_workspace_max_routes,
                strict_dtype=cpu_expert_strict_dtype,
            )
        elif cpu_expert_backend == "fused":
            self.cpu_backend = FusedTorchCpuMoeBackend(
                layer_idx=self.layer_idx,
                cpu_expert_pool=cpu_expert_pool,
                max_routes=cpu_expert_workspace_max_routes,
                moe_intermediate_size=self.moe_intermediate_size,
                strict_dtype=cpu_expert_strict_dtype,
            )
        elif cpu_expert_backend == "kt_kernel":
            hidden_size = expert_cache.gate_up_buffer.shape[2]
            moe_int_size = expert_cache.gate_up_buffer.shape[1] // 2
            gpu_mask = torch.zeros(self.num_experts, dtype=torch.bool)
            expert_cache_snapshot = expert_cache.get_cached_expert_mask()
            gpu_mask.copy_(expert_cache_snapshot.detach().to("cpu", dtype=torch.bool))
            self.cpu_backend = KtKernelCpuMoeBackend(
                layer_idx=self.layer_idx,
                cpu_expert_pool=cpu_expert_pool,
                max_routes=cpu_expert_workspace_max_routes,
                moe_intermediate_size=moe_int_size,
                hidden_size=hidden_size,
                num_experts=self.num_experts,
                num_experts_per_tok=self.num_selected,
                gpu_expert_mask=gpu_mask,
                weight_path=kt_weight_path,
                kt_method=kt_method,
                kt_num_threads=kt_num_threads,
                kt_threadpool_count=kt_threadpool_count,
                kt_chunked_prefill_size=kt_chunked_prefill_size,
            )
        elif cpu_expert_backend == "kt_direct":
            hidden_size = expert_cache.gate_up_buffer.shape[2]
            moe_int_size = expert_cache.gate_up_buffer.shape[1] // 2
            self.cpu_backend = KtDirectCpuMoeBackend(
                layer_idx=self.layer_idx,
                cpu_expert_pool=cpu_expert_pool,
                max_routes=cpu_expert_workspace_max_routes,
                moe_intermediate_size=moe_int_size,
                hidden_size=hidden_size,
                num_experts=self.num_experts,
                num_experts_per_tok=self.num_selected,
                gpu_expert_mask=expert_cache.get_cached_expert_mask(),
                kt_num_threads=kt_num_threads,
                kt_threadpool_count=kt_threadpool_count,
                kt_chunked_prefill_size=kt_chunked_prefill_size,
                kt_direct_backend=kt_direct_backend,
                kt_graph_output_copy=kt_graph_output_copy,
                kt_llamafile_extension_path=kt_llamafile_extension_path,
                kt_single_weight=kt_single_weight,
                kt_numa_nodes=kt_numa_nodes,
                kt_capture_bs=kt_capture_bs,
                strict_dtype=cpu_expert_strict_dtype,
            )
        elif cpu_expert_backend == "torch":
            self.cpu_backend = None
        else:
            raise ValueError(f"Unsupported CPU expert backend: {cpu_expert_backend}")
        self.cpu_gpu_parallel_execution_enabled = str(cpu_gpu_parallel_execution_enabled)
        self.cpu_gpu_parallel_min_cpu_route_ratio = float(cpu_gpu_parallel_min_cpu_route_ratio)
        self.spec_verify_miss_policy = str(spec_verify_miss_policy)
        self.cache_strategy = str(cache_strategy)
        self.verify_compact_gpu_routes = bool(verify_compact_gpu_routes)
        self.verify_all_cpu_experts = bool(verify_all_cpu_experts)
        self._parallel_stream = None
        if draft_reroute_policy == ROUND_ROBIN or expert_cache.num_slots == 0:
            self.draft_reroute_policy = None
        else:
            self.draft_reroute_policy = DraftReroutePolicy(
                policy=draft_reroute_policy,
                num_experts=self.num_experts,
                top_k=self.num_selected,
                norm_topk_prob=self.norm_topk_prob,
                cached_expert_mask=expert_cache.get_cached_expert_mask(),
                slot_to_expert_lut=expert_cache.get_slot_to_expert_lut(),
                gamma0=draft_reroute_gamma0,
                miss_gate=draft_reroute_miss_gate,
                protect_top1=draft_reroute_protect_top1,
                cond_sim=draft_reroute_cond_sim,
                skip_err=draft_reroute_skip_err,
            )

    def set_speculative_execution(
        self,
        mode: str,
        draft_scheduler: DraftScheduler | None = None,
        draft_top_c: int = 0,
    ) -> None:
        self.execution_mode = mode
        self.draft_scheduler = draft_scheduler
        self.draft_top_c = draft_top_c

    def set_runtime_meta_recorder(
        self,
        recorder: ModelRuntimeMetaRecorder | None,
    ) -> None:
        self.runtime_meta_recorder = recorder

    def set_draft_feature_recorder(self, recorder) -> None:
        self.draft_feature_recorder = recorder

    def set_draft_cpu_graph_mode(self, enabled: bool) -> None:
        self.draft_cpu_graph_mode = bool(enabled)

    def _get_parallel_stream(self) -> torch.cuda.Stream | None:
        if self.cpu_gpu_parallel_execution_enabled == "off":
            return None
        if self._parallel_stream is None and torch.cuda.is_available():
            self._parallel_stream = torch.cuda.Stream()
        return self._parallel_stream

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.expert_cache is None:
            raise RuntimeError("Heterogeneous MoE block is not initialized with expert cache.")

        layer_idx = int(self.layer_idx)
        profile: dict[str, float] = {}
        t_route0 = perf_counter()
        with verify_op_event("moe.router_gate", layer_idx):
            router_logits = self.gate(hidden_states)
        with verify_op_event("moe.softmax_topk", layer_idx):
            router_probs = nn.functional.softmax(router_logits, dim=1, dtype=torch.float32)
            routing_weights, selected_experts = torch.topk(router_probs, self.num_selected, dim=-1)
            reroute_active = self.execution_mode == "draft" and self.draft_reroute_policy is not None
            selected_weights = routing_weights if reroute_active else None
            if self.norm_topk_prob:
                if reroute_active:
                    routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
                else:
                    routing_weights /= routing_weights.sum(dim=-1, keepdim=True)
            routing_weights = routing_weights.to(hidden_states.dtype)

        if int(hidden_states.shape[0]) in self.graph_kt_cpu_all_routes_batch_sizes:
            # For the legacy F16 qlen=2 kernel, a mixed list containing masked
            # (-1) GPU-cache routes defeats the grouped-MoE fast path and is
            # less stable than computing the complete top-k on CPU.  CPUInfer
            # owns every expert, so this is an exact execution alternative.
            self._graph_kt_cpu_route_count.fill_(selected_experts.numel())
            self._graph_kt_active_route_count.fill_(selected_experts.numel())
            with verify_op_event("moe.cpu_submit", layer_idx):
                self.cpu_backend.begin_forward_graph_verify(
                    hidden_states,
                    selected_experts,
                    routing_weights,
                    include_gpu_cached_routes=True,
                )
            with verify_op_event("moe.cpu_sync_copy", layer_idx):
                return self.cpu_backend.finish_forward_graph_verify(hidden_states)
        profile["route_ms"] = (perf_counter() - t_route0) * 1000.0

        if self.runtime_meta_recorder is not None:
            uncached_route_mask = None
            if bool(getattr(self.runtime_meta_recorder, "wants_route_status", False)):
                _, gpu_mask_for_meta = self.expert_cache.remap_experts_to_slots(selected_experts)
                uncached_route_mask = (~gpu_mask_for_meta).reshape(-1)
            with verify_op_event("moe.runtime_metadata_record", layer_idx):
                self.runtime_meta_recorder.record_layer(
                    layer_idx=self.layer_idx,
                    selected_experts=selected_experts,
                    routing_weights=routing_weights,
                    uncached_route_mask=uncached_route_mask,
                )

        if self.expert_cache.num_slots == 0:
            # Pure offload also during large prefill: never stage routed weights
            # on GPU or enter the cached GPU plan builder.
            out = self.cpu_backend.forward_all_cpu(hidden_states, selected_experts, routing_weights)
            self._last_profile = profile
            return out

        t_plan0 = perf_counter()
        execution_experts = selected_experts
        execution_weights = routing_weights
        if self.execution_mode == "draft":
            if self.draft_scheduler is None:
                raise RuntimeError("Draft execution requires a draft scheduler.")
            if self.draft_reroute_policy is not None:
                assert selected_weights is not None
                with verify_op_event("moe.draft_reroute", layer_idx):
                    execution_experts, execution_weights = self.draft_reroute_policy(
                        router_logits,
                        router_probs,
                        selected_experts,
                        selected_weights,
                        hidden_states.dtype,
                    )
            graph_safe_cpu = (
                self.draft_cpu_graph_mode
                and self.draft_top_c > 0
                and self.cpu_expert_backend_name == "fused"
                and self.draft_cuda_graph_cpu_backend in {"fused", "fused_sync"}
                and self.cpu_backend is not None
                and hasattr(self.cpu_backend, "forward_graph")
            )
            active_token_mask = None
            if graph_safe_cpu:
                context = get_context()
                if context.slot_mapping is not None:
                    active_token_mask = context.slot_mapping[: hidden_states.shape[0]].ge(0)
            async_sidecar_enabled = os.getenv(
                "NANOVLLM_DRAFT_GRAPH_FUSED_ASYNC_SIDE_COMPUTE",
                "0",
            ).strip().lower() in {"1", "true", "yes", "y", "on"}
            use_graph_cpu_plan = graph_safe_cpu and (
                self.draft_cuda_graph_cpu_backend == "fused_sync" or async_sidecar_enabled
            )
            with verify_op_event("moe.plan", layer_idx):
                if self.draft_reroute_policy is not None:
                    plan = build_cached_draft_plan_gpu(
                        layer_idx=self.layer_idx,
                        selected_experts=execution_experts,
                        routing_weights=execution_weights,
                        expert_cache=self.expert_cache,
                    )
                else:
                    plan = build_draft_plan_gpu(
                        layer_idx=self.layer_idx,
                        selected_experts=selected_experts,
                        routing_weights=routing_weights,
                        expert_cache=self.expert_cache,
                        draft_scheduler=self.draft_scheduler,
                        num_experts=self.num_experts,
                        top_c=self.draft_top_c if use_graph_cpu_plan else 0,
                        graph_safe_cpu=use_graph_cpu_plan,
                        graph_async_cpu=(self.draft_cuda_graph_cpu_backend == "fused" and async_sidecar_enabled),
                        active_token_mask=active_token_mask if use_graph_cpu_plan else None,
                    )
            if (self.runtime_meta_recorder is not None
                    and getattr(self.runtime_meta_recorder, "reroute_confidence_enabled", False)):
                self.runtime_meta_recorder.record_draft_reroute(
                    self.layer_idx, selected_experts, routing_weights,
                    plan.flat_selected_effective.reshape_as(selected_experts), execution_weights,
                )
            if self.draft_feature_recorder is not None:
                # Record the route that really executes, not merely the output
                # of an optional explicit reroute policy.  In the common
                # top-c=0 path ``build_draft_plan_gpu`` substitutes cache misses
                # through its LUT; that is DeepSeek's effective reroute and was
                # previously invisible to the model-free controller.
                effective_experts = (
                    execution_experts
                    if self.draft_reroute_policy is not None
                    else plan.flat_selected_effective.reshape_as(
                        selected_experts
                    )
                )
                with verify_op_event("moe.draft_feature_record", layer_idx):
                    self.draft_feature_recorder.record_layer(
                        getattr(
                            self, "draft_feature_layer_idx", self.layer_idx
                        ),
                        selected_experts,
                        routing_weights,
                        effective_experts,
                        execution_weights,
                    )
        elif self.execution_mode == "verify":
            # ── pre-transfer measurement (shared across all verify miss policies) ──
            _flat_sel = selected_experts.reshape(-1)
            _total_active = float(_flat_sel.numel())
            if _total_active > 0:
                _, _gpu_mask = self.expert_cache.remap_experts_to_slots(selected_experts)
                profile["pre_transfer_cache_miss_sum"] = float((~_gpu_mask).sum().item())
                profile["pre_transfer_active_count_sum"] = _total_active
            else:
                profile["pre_transfer_cache_miss_sum"] = 0.0
                profile["pre_transfer_active_count_sum"] = 0.0

            if self.spec_verify_miss_policy == "cache_fill_no_cpu":
                active_ids, miss_ids = collect_cache_fill_no_cpu_expert_ids(
                    selected_experts=selected_experts,
                    expert_cache=self.expert_cache,
                    profile=profile,
                )
                profile["activated_expert_set_size_sum"] = float(len(active_ids))
                fill_result = apply_verify_cache_fill_no_cpu_policy_ids(
                    layer_idx=self.layer_idx,
                    active_expert_ids=active_ids,
                    miss_expert_ids=miss_ids,
                    expert_cache=self.expert_cache,
                    step_id=0,
                    cache_strategy=self.cache_strategy,
                    profile=profile,
                )
                if fill_result.cpu_expert_count > 0:
                    plan = build_verify_plan_gpu(
                        layer_idx=self.layer_idx,
                        selected_experts=selected_experts,
                        routing_weights=routing_weights,
                        expert_cache=self.expert_cache,
                        num_experts=self.num_experts,
                    )
                else:
                    plan = build_cache_fill_no_cpu_verify_plan_gpu(
                        layer_idx=self.layer_idx,
                        selected_experts=selected_experts,
                        routing_weights=routing_weights,
                        expert_cache=self.expert_cache,
                        num_experts=self.num_experts,
                        profile=profile,
                        check_remaining_misses=False,
                    )
            else:
                if self.spec_verify_miss_policy == "cache_fill":
                    apply_verify_cache_fill_policy(
                        layer_idx=self.layer_idx,
                        selected_experts=selected_experts,
                        routing_weights=routing_weights,
                        expert_cache=self.expert_cache,
                        step_id=0,
                        profile=profile,
                    )
                plan = build_verify_plan_gpu(
                    layer_idx=self.layer_idx,
                    selected_experts=selected_experts,
                    routing_weights=routing_weights,
                    expert_cache=self.expert_cache,
                    num_experts=self.num_experts,
                )
        else:
            plan = None
        profile["plan_ms"] = (perf_counter() - t_plan0) * 1000.0

        flat_selected = selected_experts.reshape(-1).to(torch.int64)
        profile["moe_profile_count"] = 1.0
        is_stream_capturing = bool(flat_selected.is_cuda and torch.cuda.is_current_stream_capturing())
        if "activated_expert_set_size_sum" not in profile:
            if is_stream_capturing or getattr(self, "_skip_expert_set_profile", False):
                # torch.unique() may not be graph-capture-safe on current runtime.
                # Experiment-only matched eager execution can disable this
                # otherwise unconditional diagnostic when profiling is off.
                profile["activated_expert_set_size_sum"] = 0.0
            else:
                profile["activated_expert_set_size_sum"] = float(torch.unique(flat_selected).numel())

        with verify_op_event("moe.heterogeneous_forward", layer_idx):
            out = heterogeneous_moe_forward(
                hidden_states=hidden_states,
                selected_experts=execution_experts,
                routing_weights=execution_weights,
                expert_cache=self.expert_cache,
                cpu_expert_pool=self.cpu_expert_pool,
                act_fn=self.act_fn,
                plan=plan,
                cpu_expert_execution_enabled=self.cpu_expert_execution_enabled,
                cpu_expert_parallel_mode=self.cpu_expert_parallel_mode,
                cpu_expert_num_threads=self.cpu_expert_num_threads,
                cpu_gpu_parallel_execution_enabled=self.cpu_gpu_parallel_execution_enabled,
                cpu_gpu_parallel_min_cpu_route_ratio=self.cpu_gpu_parallel_min_cpu_route_ratio,
                cpu_gpu_parallel_stream=self._get_parallel_stream(),
                cpu_backend=self.cpu_backend,
                cpu_backend_min_routes=self.cpu_expert_packed_min_routes,
                gpu_fallback_workspace=self.gpu_fallback_workspace,
                profile=profile,
            )
        if (
            "cpu_route_ratio_sum" not in profile
            or "cpu_weight_mass_ratio_sum" not in profile
            or "realized_cpu_expert_count_sum" not in profile
            or "cpu_routes_sum" not in profile
        ):
            if plan is not None and plan.cpu_route_indices is not None and plan.cpu_route_indices.numel() > 0:
                total_routes = float(flat_selected.numel())
                cpu_routes = float(plan.cpu_route_indices.numel())
                flat_weights = routing_weights.reshape(-1).float()
                cpu_weight_mass = float(flat_weights.index_select(0, plan.cpu_route_indices).sum().item())
                total_weight_mass = float(flat_weights.sum().item())
                profile["cpu_route_ratio_sum"] = cpu_routes / total_routes if total_routes > 0 else 0.0
                profile["cpu_routes_sum"] = cpu_routes
                profile["cpu_weight_mass_ratio_sum"] = (
                    cpu_weight_mass / total_weight_mass if total_weight_mass > 0 else 0.0
                )
                if plan.cpu_task_expert_ids is not None:
                    profile["realized_cpu_expert_count_sum"] = float(plan.cpu_task_expert_ids.numel())
                else:
                    profile["realized_cpu_expert_count_sum"] = 0.0
            else:
                profile["cpu_route_ratio_sum"] = 0.0
                profile["cpu_routes_sum"] = 0.0
                profile["cpu_weight_mass_ratio_sum"] = 0.0
                profile["realized_cpu_expert_count_sum"] = 0.0

        if "pre_transfer_cache_miss_sum" not in profile:
            profile["pre_transfer_cache_miss_sum"] = 0.0
        if "pre_transfer_active_count_sum" not in profile:
            profile["pre_transfer_active_count_sum"] = 0.0
        layer_prefix = f"layer_{int(self.layer_idx)}_"
        profile[f"{layer_prefix}realized_cpu_expert_count_sum"] = float(
            profile.get("realized_cpu_expert_count_sum", 0.0)
        )
        profile[f"{layer_prefix}cpu_routes_sum"] = float(profile.get("cpu_routes_sum", 0.0))
        profile[f"{layer_prefix}active_expert_count_sum"] = float(
            profile.get("activated_expert_set_size_sum", 0.0)
        )
        profile[f"{layer_prefix}active_routes_sum"] = float(
            profile.get("pre_transfer_active_count_sum", 0.0)
        )
        profile[f"{layer_prefix}moe_profile_count"] = 1.0

        self._last_profile = profile
        return out

    @torch.no_grad()
    def forward_verify_kt_hybrid(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Graph-capturable verify: GPU cached experts + kt_direct miss experts."""
        layer_idx = int(self.layer_idx)
        with verify_op_event("moe.router_gate", layer_idx):
            router_logits = self.gate(hidden_states)
        with verify_op_event("moe.softmax_topk", layer_idx):
            selected_experts, routing_weights = moe_router_topk(
                router_logits, self.num_selected, self.norm_topk_prob, hidden_states.dtype
            )

        all_cpu = self.verify_all_cpu_experts or self.expert_cache.num_slots == 0
        with verify_op_event("moe.plan", layer_idx):
            if all_cpu:
                cpu_route_mask = torch.ones(
                    selected_experts.numel(),
                    dtype=torch.bool,
                    device=selected_experts.device,
                )
                self._graph_kt_cpu_route_count.copy_(
                    cpu_route_mask.sum(dtype=torch.int64)
                )
                self._graph_kt_active_route_count.fill_(selected_experts.numel())
            else:
                cpu_route_mask = None
            plan = None
            if not all_cpu:
                plan = build_verify_graph_safe_plan_gpu(
                    layer_idx=self.layer_idx,
                    selected_experts=selected_experts,
                    routing_weights=routing_weights,
                    expert_cache=self.expert_cache,
                    num_experts=self.num_experts,
                    compact_gpu_routes=self.verify_compact_gpu_routes,
                )
            if plan is not None:
                self._graph_kt_cpu_route_count.copy_(
                    plan.cpu_route_mask.sum(dtype=torch.int64)
                )
                self._graph_kt_active_route_count.fill_(selected_experts.numel())

        if self.runtime_meta_recorder is not None:
            with verify_op_event("moe.runtime_metadata_record", layer_idx):
                self.runtime_meta_recorder.record_layer(
                    layer_idx=self.layer_idx,
                    selected_experts=selected_experts,
                    routing_weights=routing_weights,
                    uncached_route_mask=(
                        cpu_route_mask if plan is None else plan.cpu_route_mask
                    ),
                )

        if plan is None:
            with verify_op_event("moe.cpu_submit", layer_idx):
                self.cpu_backend.begin_forward_graph_verify(
                    hidden_states,
                    selected_experts,
                    routing_weights,
                    include_gpu_cached_routes=True,
                )
            with verify_op_event("moe.cpu_sync_copy", layer_idx):
                return self.cpu_backend.finish_forward_graph_verify(
                    hidden_states
                ).to(dtype=hidden_states.dtype, device=hidden_states.device)

        with verify_op_event("moe.cpu_submit", layer_idx):
            self.cpu_backend.begin_forward_graph_verify(
                hidden_states, selected_experts, routing_weights,
            )

        top_k = routing_weights.size(1)
        gpu_route_indices = plan.gpu_route_indices
        with verify_op_event("moe.gpu_gather", layer_idx):
            gpu_token_indices = torch.div(gpu_route_indices, top_k, rounding_mode="floor")
            gpu_hidden = hidden_states[gpu_token_indices]
            gpu_weights = plan.gpu_route_weights.index_select(0, gpu_route_indices)
            gpu_active_mask = (
                (~plan.cpu_route_mask)
                .index_select(0, gpu_route_indices)
                .unsqueeze(-1)
                if self.verify_compact_gpu_routes
                else None
            )

        gate_up_buffer, down_buffer = self.expert_cache.get_layer_buffers()
        with verify_op_event("moe.gpu_gate_up", layer_idx):
            gate_up = fused_moe_linear(gpu_hidden, gate_up_buffer, plan.gpu_m_sizes)
            if gpu_active_mask is not None:
                gate_up = torch.where(
                    gpu_active_mask,
                    gate_up,
                    torch.zeros((), dtype=gate_up.dtype, device=gate_up.device),
                )
        with verify_op_event("moe.gpu_down", layer_idx):
            gpu_expert_out = fused_moe_linear(self.act_fn(gate_up), down_buffer, plan.gpu_m_sizes)
            if gpu_active_mask is not None:
                gpu_expert_out = torch.where(
                    gpu_active_mask,
                    gpu_expert_out,
                    torch.zeros(
                        (),
                        dtype=gpu_expert_out.dtype,
                        device=gpu_expert_out.device,
                    ),
                )
        with verify_op_event("moe.gpu_weight_mul", layer_idx):
            gpu_expert_out.mul_(gpu_weights.unsqueeze(-1))

        with verify_op_event("moe.cpu_sync_copy", layer_idx):
            kt_output = self.cpu_backend.finish_forward_graph_verify(hidden_states)

        with verify_op_event("moe.accumulate", layer_idx):
            num_tokens, hidden_dim = hidden_states.shape
            num_routes = num_tokens * top_k
            route_buffer = torch.zeros(
                num_routes, hidden_dim, dtype=gpu_expert_out.dtype, device=hidden_states.device,
            )
            route_buffer.index_copy_(0, gpu_route_indices.to(torch.int64), gpu_expert_out)
            token_output = route_buffer.view(num_tokens, top_k, hidden_dim).sum(dim=1)
            output = token_output.to(dtype=hidden_states.dtype)
            output.add_(kt_output.to(dtype=hidden_states.dtype, device=hidden_states.device))
        return output

    def graph_kt_hybrid_profile(self) -> dict[str, float]:
        """Read the latest fixed-shape KT hybrid route counters after replay."""
        cpu_routes = float(self._graph_kt_cpu_route_count.item())
        active_routes = float(self._graph_kt_active_route_count.item())
        route_ratio = cpu_routes / active_routes if active_routes > 0.0 else 0.0
        layer_prefix = f"layer_{int(self.layer_idx)}_"
        return {
            "pre_transfer_cache_miss_sum": cpu_routes,
            "pre_transfer_active_count_sum": active_routes,
            "moe_profile_count": 1.0,
            "cpu_route_ratio_sum": route_ratio,
            "cpu_routes_sum": cpu_routes,
            "cpu_weight_mass_ratio_sum": 0.0,
            "realized_cpu_expert_count_sum": 0.0,
            "activated_expert_set_size_sum": 0.0,
            f"{layer_prefix}realized_cpu_expert_count_sum": 0.0,
            f"{layer_prefix}cpu_routes_sum": cpu_routes,
            f"{layer_prefix}active_expert_count_sum": 0.0,
            f"{layer_prefix}active_routes_sum": active_routes,
            f"{layer_prefix}moe_profile_count": 1.0,
        }

    def consume_profile(self) -> dict[str, float]:
        out = self._last_profile
        self._last_profile = {}
        return out


# Qwen3MoeSparseMoeBlock
class Qwen3MoeBlock(Qwen3MoeFusedSparseMoeBlock):
    pass


class Qwen3MoeRMSNorm(RMSNorm):
    pass


class Qwen3MoeDecoderLayer(nn.Module):

    def __init__(
        self,
        config: Qwen3MoeConfig,
        layer_idx: int,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        rope_theta = getattr(config, "rope_theta", None)
        rope_scaling = getattr(config, "rope_scaling", None)
        if isinstance(rope_scaling, dict):
            rope_scaling = None
        if rope_theta is None:
            rope_parameters = getattr(config, "rope_parameters", None)
            if isinstance(rope_parameters, dict):
                rope_theta = float(rope_parameters.get("rope_theta", 10000.0))
        if rope_theta is None:
            rope_theta = 10000.0
        self.self_attn = Qwen3MoeAttention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            head_dim=getattr(config, "head_dim", None),
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', False),
            rope_theta=rope_theta,
            rope_scaling=rope_scaling,
            sliding_window=config.sliding_window,
        )
        if (layer_idx not in config.mlp_only_layers) and (
            config.num_experts > 0 and (layer_idx + 1) % config.decoder_sparse_step == 0
        ):
            if getattr(config, "enable_heterogeneous", False):
                self.mlp = Qwen3MoeHeterogeneousSparseMoeBlock(
                    layer_idx=layer_idx,
                    num_experts=config.num_experts,
                    hidden_size=config.hidden_size,
                    num_experts_per_tok=config.num_experts_per_tok,
                    norm_topk_prob=config.norm_topk_prob,
                    moe_intermediate_size=getattr(config, "moe_intermediate_size", 0),
                )
            else:
                self.mlp = Qwen3MoeBlock(
                    num_experts=config.num_experts,
                    hidden_size=config.hidden_size,
                    intermediate_size=config.moe_intermediate_size,
                    num_experts_per_tok=config.num_experts_per_tok,
                    norm_topk_prob=config.norm_topk_prob,
                    hidden_act=config.hidden_act,
                )
        else:
            self.mlp = Qwen3MoeMLP(
                hidden_size=config.hidden_size,
                intermediate_size=config.intermediate_size,
                hidden_act=config.hidden_act,
            )
        setattr(self.self_attn, "layer_idx", int(layer_idx))
        self.input_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        layer_idx = int(self.layer_idx)
        with verify_op_event("layer.total", layer_idx):
            residual = hidden_states
            with verify_op_event("layer.input_layernorm", layer_idx):
                hidden_states = self.input_layernorm(hidden_states)
            with verify_op_event("layer.attention", layer_idx):
                hidden_states = self.self_attn(positions, hidden_states)
            with verify_op_event("layer.attn_residual_add", layer_idx):
                hidden_states = residual + hidden_states

            residual = hidden_states
            with verify_op_event("layer.post_attention_layernorm", layer_idx):
                hidden_states = self.post_attention_layernorm(hidden_states)
            with verify_op_event("layer.moe", layer_idx):
                hidden_states = self.mlp(hidden_states)
            with verify_op_event("layer.moe_residual_add", layer_idx):
                hidden_states = residual + hidden_states
            return hidden_states

    def forward_verify_prefix(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        residual_out: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prefix: attention + norm + gate/topk.  Graph-capturable for fixed shapes.

        Writes the pre-MoE residual into *residual_out* (in-place) so that the
        caller can pass it to the suffix after the eager gap.  Returns
        (post_layernorm_hidden, selected_experts, routing_weights).
        """
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states = residual + hidden_states

        residual_out.copy_(hidden_states)

        hidden_states = self.post_attention_layernorm(hidden_states)

        mlp = self.mlp
        router_logits = mlp.gate(hidden_states)
        router_probs = nn.functional.softmax(router_logits, dim=1, dtype=torch.float32)
        routing_weights, selected_experts = torch.topk(
            router_probs, mlp.num_selected, dim=-1,
        )
        if mlp.norm_topk_prob:
            routing_weights = routing_weights / routing_weights.sum(dim=-1, keepdim=True)
        routing_weights = routing_weights.to(hidden_states.dtype)
        return hidden_states, selected_experts, routing_weights

    def forward_verify_suffix_gpu_only(
        self,
        hidden_states: torch.Tensor,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        """Suffix: GPU-only plan build + grouped GEMM + scatter + residual.

        Assumes all active experts are resident in the GPU cache (no CPU routes).
        Called after the eager gap has finished cache-fill.
        """
        mlp = self.mlp
        expert_cache = mlp.expert_cache
        top_k = routing_weights.size(1)

        flat_selected = selected_experts.reshape(-1).to(torch.int64)
        flat_weights = routing_weights.reshape(-1)

        gpu_slots = expert_cache.expert_to_slot_lut.index_select(0, flat_selected)
        gpu_route_indices = torch.arange(
            flat_selected.numel(), dtype=torch.int64, device=flat_selected.device,
        )
        m_sizes, gpu_route_indices = _build_grouped_layout(
            gpu_slots, gpu_route_indices, expert_cache.num_slots,
        )

        gpu_token_indices = torch.div(gpu_route_indices, top_k, rounding_mode="floor")
        gpu_hidden = hidden_states[gpu_token_indices]
        gpu_weights = flat_weights.index_select(0, gpu_route_indices)

        gate_up_buffer, down_buffer = expert_cache.get_layer_buffers()
        gate_up = fused_moe_linear(gpu_hidden, gate_up_buffer, m_sizes)
        gpu_expert_out = fused_moe_linear(mlp.act_fn(gate_up), down_buffer, m_sizes)
        gpu_expert_out.mul_(gpu_weights.unsqueeze(-1))

        output = torch.zeros_like(hidden_states)
        _accumulate_gpu_routes_deterministic(output, gpu_route_indices, gpu_expert_out, top_k)
        return residual + output

    def forward_verify_kt_hybrid(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Full graph-capturable verify forward: attn + hybrid MoE (GPU cached + kt_direct miss)."""
        layer_idx = int(self.layer_idx)
        with verify_op_event("layer.total", layer_idx):
            residual = hidden_states
            with verify_op_event("layer.input_layernorm", layer_idx):
                hidden_states = self.input_layernorm(hidden_states)
            with verify_op_event("layer.attention", layer_idx):
                hidden_states = self.self_attn(positions, hidden_states)
            with verify_op_event("layer.attn_residual_add", layer_idx):
                hidden_states = residual + hidden_states

            residual = hidden_states
            with verify_op_event("layer.post_attention_layernorm", layer_idx):
                hidden_states = self.post_attention_layernorm(hidden_states)
            with verify_op_event("layer.moe", layer_idx):
                hidden_states = self.mlp.forward_verify_kt_hybrid(hidden_states)
            with verify_op_event("layer.moe_residual_add", layer_idx):
                hidden_states = residual + hidden_states
            return hidden_states


class Qwen3MoeModel(nn.Module):

    def __init__(
        self,
        config: Qwen3MoeConfig,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3MoeDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = Qwen3MoeRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.verify_prefetch_controller = None

    def set_verify_prefetch_controller(self, controller) -> None:
        self.verify_prefetch_controller = controller

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        return self.forward_layers(
            hidden_states,
            position_ids,
            start_layer=0,
            end_layer=len(self.layers),
            apply_norm=True,
        )

    def forward_layers(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        start_layer: int,
        end_layer: int,
        apply_norm: bool,
    ) -> torch.Tensor:
        for decoder_layer in self.layers:
            layer_idx = decoder_layer.layer_idx
            if layer_idx < start_layer or layer_idx >= end_layer:
                continue
            controller = self.verify_prefetch_controller
            if controller is not None:
                controller.before_verify_layer(layer_idx)
            hidden_states = decoder_layer(
                hidden_states,
                position_ids,
            )
            if controller is not None:
                controller.after_verify_layer(layer_idx)
        if apply_norm:
            with verify_op_event("model.final_norm", -1):
                hidden_states = self.norm(hidden_states)
        return hidden_states

    def forward_verify_prefix_suffix(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        residual_buf: torch.Tensor,
        selected_experts_buf: torch.Tensor,
        routing_weights_buf: torch.Tensor,
        *,
        prefix_replay_fn,
        eager_gap_fn,
        suffix_fn,
        dense_replay_fn,
        apply_norm: bool,
    ) -> torch.Tensor:
        """Three-phase verify loop: prefix graph → eager gap → suffix per layer."""
        for decoder_layer in self.layers:
            layer_idx = decoder_layer.layer_idx
            is_moe = isinstance(decoder_layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock)
            controller = self.verify_prefetch_controller
            if controller is not None:
                controller.before_verify_layer(layer_idx)
            if is_moe:
                prefix_replay_fn(layer_idx, decoder_layer, hidden_states, position_ids, residual_buf,
                                 selected_experts_buf, routing_weights_buf)
                fallback = eager_gap_fn(layer_idx, decoder_layer, selected_experts_buf, routing_weights_buf)
                hidden_states = suffix_fn(layer_idx, decoder_layer, hidden_states,
                                          selected_experts_buf, routing_weights_buf, residual_buf, fallback)
            else:
                hidden_states = dense_replay_fn(layer_idx, decoder_layer, hidden_states, position_ids)
            if controller is not None:
                controller.after_verify_layer(layer_idx)
        if apply_norm:
            hidden_states = self.norm(hidden_states)
        return hidden_states

    def forward_verify_kt_hybrid_layers(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        apply_norm: bool,
    ) -> torch.Tensor:
        """Graph-capturable full verify loop: MoE layers use hybrid GPU+kt_direct."""
        for decoder_layer in self.layers:
            is_moe = isinstance(decoder_layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock)
            if is_moe:
                hidden_states = decoder_layer.forward_verify_kt_hybrid(
                    hidden_states, position_ids,
                )
            else:
                hidden_states = decoder_layer(hidden_states, position_ids)
        if apply_norm:
            with verify_op_event("model.final_norm", -1):
                hidden_states = self.norm(hidden_states)
        return hidden_states

    def forward_verify_kt_hybrid_segment(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.Tensor,
        *,
        start_layer: int,
        end_layer: int,
        apply_norm: bool,
    ) -> torch.Tensor:
        """Graph-capturable verify segment: layers [start_layer, end_layer) with hybrid GPU+kt_direct."""
        for decoder_layer in self.layers:
            layer_idx = decoder_layer.layer_idx
            if layer_idx < start_layer or layer_idx >= end_layer:
                continue
            is_moe = isinstance(decoder_layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock)
            if is_moe:
                hidden_states = decoder_layer.forward_verify_kt_hybrid(
                    hidden_states, position_ids,
                )
            else:
                hidden_states = decoder_layer(hidden_states, position_ids)
        if apply_norm:
            with verify_op_event("model.final_norm", -1):
                hidden_states = self.norm(hidden_states)
        return hidden_states


class Qwen3MoeForCausalLM(nn.Module):
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    def __init__(
        self,
        config: Qwen3MoeConfig,
    ) -> None:
        super().__init__()
        self.model = Qwen3MoeModel(config)
        self.num_experts = config.num_experts
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    def forward(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, position_ids)

    def forward_draft_segment(
        self,
        input_ids: torch.Tensor | None,
        hidden_states: torch.Tensor | None,
        position_ids: torch.Tensor,
        *,
        start_layer: int,
        end_layer: int,
        apply_norm: bool,
    ) -> torch.Tensor:
        if hidden_states is None:
            if input_ids is None:
                raise ValueError("input_ids are required for the first draft segment")
            hidden_states = self.model.embed_tokens(input_ids)
        return self.model.forward_layers(
            hidden_states,
            position_ids,
            start_layer=int(start_layer),
            end_layer=int(end_layer),
            apply_norm=bool(apply_norm),
        )

    def forward_verify_kt_hybrid_segment(
        self,
        input_ids: torch.Tensor | None,
        hidden_states: torch.Tensor | None,
        position_ids: torch.Tensor,
        *,
        start_layer: int,
        end_layer: int,
        apply_norm: bool,
    ) -> torch.Tensor:
        if hidden_states is None:
            if input_ids is None:
                raise ValueError("input_ids required for first verify segment")
            hidden_states = self.model.embed_tokens(input_ids)
        return self.model.forward_verify_kt_hybrid_segment(
            hidden_states,
            position_ids,
            start_layer=int(start_layer),
            end_layer=int(end_layer),
            apply_norm=bool(apply_norm),
        )
    
    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def enable_heterogeneous_mode(
        self,
        layer_caches: dict[int, LayerExpertCache],
        cpu_expert_pool: dict[int, dict[int, dict[str, torch.Tensor]]],
        cpu_expert_execution_enabled: bool = False,
        cpu_expert_parallel_mode: str = "serial",
        cpu_expert_num_threads: int = 4,
        cpu_expert_backend: str = "torch",
        draft_cuda_graph_cpu_backend: str = "none",
        cpu_expert_workspace_max_routes: int = 8192,
        cpu_expert_packed_min_routes: int = 32,
        cpu_expert_strict_dtype: bool = True,
        cpu_gpu_parallel_execution_enabled: str = "auto",
        cpu_gpu_parallel_min_cpu_route_ratio: float = 0.0,
        spec_verify_miss_policy: str = "cpu",
        cache_strategy: str = "lru",
        gpu_fallback_workspace: GpuFallbackWorkspace | None = None,
        kt_weight_path: str = "",
        kt_method: str = "BF16",
        kt_num_threads: int = 0,
        kt_threadpool_count: int = 1,
        kt_chunked_prefill_size: int = 4096,
        kt_direct_backend: str = "auto",
        kt_graph_output_copy: str = "dma",
        kt_llamafile_extension_path: str = "",
        kt_single_weight: bool = True,
        kt_numa_nodes: list[int] | None = None,
        kt_capture_bs: list[int] | None = None,
        draft_reroute_policy: str = ROUND_ROBIN,
        draft_reroute_gamma0: float = 4.0,
        draft_reroute_miss_gate: float = 0.25,
        draft_reroute_protect_top1: bool = True,
        draft_reroute_profile: DraftRerouteProfile | None = None,
        verify_compact_gpu_routes: bool = False,
        verify_all_cpu_experts: bool = False,
    ):
        reroute_layer_idx = 0
        for layer_idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                assert layer_idx in layer_caches, f"No cache for layer {layer_idx}"
                assert layer_idx in cpu_expert_pool, f"No cpu expert pool for layer {layer_idx}"
                cond_sim = None
                skip_err = None
                if draft_reroute_profile is not None and draft_reroute_profile.cond_sim is not None:
                    if reroute_layer_idx >= int(draft_reroute_profile.cond_sim.shape[0]):
                        raise ValueError("draft reroute artifact has fewer layers than the model MoE blocks")
                    cond_sim = draft_reroute_profile.cond_sim[reroute_layer_idx]
                    if draft_reroute_profile.skip_err is None:
                        raise ValueError("draft reroute artifact must include skip_err when cond_sim is present")
                    skip_err = draft_reroute_profile.skip_err[reroute_layer_idx]
                layer.mlp.enable_heterogeneous(
                    layer_caches[layer_idx],
                    cpu_expert_pool[layer_idx],
                    cpu_expert_execution_enabled=cpu_expert_execution_enabled,
                    cpu_expert_parallel_mode=cpu_expert_parallel_mode,
                    cpu_expert_num_threads=cpu_expert_num_threads,
                    cpu_expert_backend=cpu_expert_backend,
                    draft_cuda_graph_cpu_backend=draft_cuda_graph_cpu_backend,
                    cpu_expert_workspace_max_routes=cpu_expert_workspace_max_routes,
                    cpu_expert_packed_min_routes=cpu_expert_packed_min_routes,
                    cpu_expert_strict_dtype=cpu_expert_strict_dtype,
                    cpu_gpu_parallel_execution_enabled=cpu_gpu_parallel_execution_enabled,
                    cpu_gpu_parallel_min_cpu_route_ratio=cpu_gpu_parallel_min_cpu_route_ratio,
                    spec_verify_miss_policy=spec_verify_miss_policy,
                    cache_strategy=cache_strategy,
                    gpu_fallback_workspace=gpu_fallback_workspace,
                    kt_weight_path=kt_weight_path,
                    kt_method=kt_method,
                    kt_num_threads=kt_num_threads,
                    kt_threadpool_count=kt_threadpool_count,
                    kt_chunked_prefill_size=kt_chunked_prefill_size,
                    kt_direct_backend=kt_direct_backend,
                    kt_graph_output_copy=kt_graph_output_copy,
                    kt_llamafile_extension_path=kt_llamafile_extension_path,
                    kt_single_weight=kt_single_weight,
                    kt_numa_nodes=kt_numa_nodes,
                    kt_capture_bs=kt_capture_bs,
                    draft_reroute_policy=draft_reroute_policy,
                    draft_reroute_gamma0=draft_reroute_gamma0,
                    draft_reroute_miss_gate=draft_reroute_miss_gate,
                    draft_reroute_protect_top1=draft_reroute_protect_top1,
                    draft_reroute_cond_sim=cond_sim,
                    draft_reroute_skip_err=skip_err,
                    verify_compact_gpu_routes=verify_compact_gpu_routes,
                    verify_all_cpu_experts=verify_all_cpu_experts,
                )
                reroute_layer_idx += 1
        if (
            draft_reroute_profile is not None
            and draft_reroute_profile.cond_sim is not None
            and reroute_layer_idx != int(draft_reroute_profile.cond_sim.shape[0])
        ):
            raise ValueError("draft reroute artifact layer count does not match the model MoE block count")

    def set_speculative_execution_mode(
        self,
        mode: str,
        draft_scheduler: DraftScheduler | None = None,
        draft_top_c: int = 0,
    ) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                layer.mlp.set_speculative_execution(mode, draft_scheduler, draft_top_c)

    def set_graph_kt_cpu_all_routes_batch_sizes(self, batch_sizes: set[int]) -> None:
        resolved = frozenset(int(size) for size in batch_sizes if int(size) > 0)
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                layer.mlp.graph_kt_cpu_all_routes_batch_sizes = resolved

    def set_draft_cpu_graph_mode(self, enabled: bool) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                layer.mlp.set_draft_cpu_graph_mode(enabled)

    def set_verify_prefetch_controller(self, controller) -> None:
        if hasattr(self.model, "set_verify_prefetch_controller"):
            self.model.set_verify_prefetch_controller(controller)

    def check_draft_cpu_graph_errors(self) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                backend = getattr(layer.mlp, "cpu_backend", None)
                if backend is not None and hasattr(backend, "check_graph_errors"):
                    backend.check_graph_errors()

    def set_runtime_meta_recorder(
        self,
        recorder: ModelRuntimeMetaRecorder | None,
    ) -> None:
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                layer.mlp.set_runtime_meta_recorder(recorder)

    def set_draft_feature_recorder(self, recorder) -> int:
        """Attach the acceptance-predictor feature recorder to every MoE block.

        Returns the number of MoE blocks wired (used to assert the predictor's
        num_layers matches the model's MoE-layer count).
        """
        count = 0
        for layer in self.model.layers:
            if isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                layer.mlp.set_draft_feature_recorder(recorder)
                count += 1
        return count

    def get_and_reset_heterogeneous_profile(self) -> dict[str, float]:
        agg: dict[str, float] = {}
        for layer in self.model.layers:
            if not isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                continue
            prof = layer.mlp.consume_profile()
            for key, value in prof.items():
                agg[key] = float(agg.get(key, 0.0) + value)
        return agg

    def forward_graph_kt_hybrid(
        self,
        input_ids: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> torch.Tensor:
        """Exact graph-safe decode using cached GPU experts and KT CPU misses."""
        hidden_states = self.model.embed_tokens(input_ids)
        return self.model.forward_verify_kt_hybrid_layers(
            hidden_states,
            position_ids,
            apply_norm=True,
        )

    def get_graph_kt_hybrid_profile(self) -> dict[str, float]:
        """Aggregate route counters written by the latest hybrid graph replay."""
        agg: dict[str, float] = {}
        for layer in self.model.layers:
            if not isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                continue
            for key, value in layer.mlp.graph_kt_hybrid_profile().items():
                agg[key] = float(agg.get(key, 0.0) + value)
        return agg

    def load_model(
        self,
        path: str,
    ) -> None:
        for file in glob(os.path.join(path, "*.safetensors")):
            with safe_open(file, "pt", "cpu") as f:
                for weight_name in f.keys():
                    weight_tensor = f.get_tensor(weight_name)
                    is_expert = "mlp.experts" in weight_name
                    is_loaded = False

                    # Process experts params name
                    if is_expert:
                        mlp_module_name, expert_module_name = weight_name.split(".experts.")
                        expert_idx = int(expert_module_name.split(".")[0])
                        proj_name = expert_module_name.replace(f"{expert_idx}.", "")
                        weight_name = f"{mlp_module_name}.{proj_name}"

                    # Load packed modules
                    for k in self.packed_modules_mapping:
                        if k in weight_name:
                            v, shard_id = self.packed_modules_mapping[k]
                            param_name = weight_name.replace(k, v)
                            param = self.get_parameter(param_name)
                            weight_loader = getattr(param, "weight_loader")
                            if is_expert:
                                weight_loader(param, weight_tensor, expert_idx, shard_id)
                            else:
                                weight_loader(param, weight_tensor, shard_id)
                            is_loaded = True
                            break

                    # Load other modules
                    if not is_loaded:
                        param = self.get_parameter(weight_name)
                        weight_loader = getattr(param, "weight_loader", default_weight_loader)
                        if is_expert:
                            weight_loader(param, weight_tensor, expert_idx)
                        else:
                            weight_loader(param, weight_tensor)
                        is_loaded = True
                    
                    assert is_loaded, f"Weight {weight_name} not loaded"
