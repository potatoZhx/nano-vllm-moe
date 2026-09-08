from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch
import torch.nn.functional as F

from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.cpu_weights import ExpertTensor, copy_expert_tensor
from nanovllm.expert.placement import MoEExecutionPlan, build_moe_execution_plan
from nanovllm.layers.activation import SiluAndMul
from nanovllm.layers.fuse_moe.cpu_backend import TorchPackedCpuMoeBackend, get_cpu_expert_weights
from nanovllm.layers.fuse_moe.functional import fused_moe_linear
from nanovllm.utils.verify_op_events import verify_op_event


class GpuFallbackWorkspace:
    """Pre-allocated GPU buffer pool for unified expert fallback."""

    def __init__(self, max_experts, gate_up_shape, down_shape, device, dtype):
        self.max_experts = max_experts
        self.gate_up = torch.empty((max_experts, *gate_up_shape), device=device, dtype=dtype)
        self.down = torch.empty((max_experts, *down_shape), device=device, dtype=dtype)
        self._expert_to_slot: dict[int, int] = {}
        self._slot_free = [True] * max_experts

    def acquire_slots(self, expert_ids, cpu_expert_pool):
        self.release_all()
        mapping = {}
        for eid in expert_ids:
            for i, free in enumerate(self._slot_free):
                if free:
                    self._slot_free[i] = False
                    self._expert_to_slot[eid] = i
                    mapping[eid] = i
                    params = cpu_expert_pool[eid]
                    copy_expert_tensor(self.gate_up[i], params["gate_up"], non_blocking=True)
                    copy_expert_tensor(self.down[i], params["down"], non_blocking=True)
                    break
        return mapping

    def release_all(self):
        for slot in self._expert_to_slot.values():
            self._slot_free[slot] = True
        self._expert_to_slot.clear()


class GpuFallbackStagingWorkspace:
    """Reusable single-expert weights for the legacy GPU fallback path.

    CPU backends can reject a large prefill batch even when normal decode is
    supported.  Keeping one expert's weights resident avoids repeatedly
    allocating large CUDA tensors in that infrequent sequential fallback.
    """

    def __init__(self, gate_up_shape, down_shape, device, dtype):
        self.gate_up = torch.empty(gate_up_shape, device=device, dtype=dtype)
        self.down = torch.empty(down_shape, device=device, dtype=dtype)

    @property
    def nbytes(self) -> int:
        return int(
            self.gate_up.numel() * self.gate_up.element_size()
            + self.down.numel() * self.down.element_size()
        )

    @staticmethod
    def _view_for(weight: torch.Tensor, source: ExpertTensor) -> torch.Tensor:
        if weight.ndim != len(source.shape):
            raise ValueError(
                "fallback staging/source rank mismatch: "
                f"workspace={tuple(weight.shape)} source={tuple(source.shape)}"
            )
        if any(
            source_size > workspace_size
            for source_size, workspace_size in zip(source.shape, weight.shape)
        ):
            raise ValueError(
                "fallback staging workspace is too small: "
                f"workspace={tuple(weight.shape)} source={tuple(source.shape)}"
            )
        return weight[tuple(slice(0, int(size)) for size in source.shape)]

    def stage(
        self,
        params: dict[str, ExpertTensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        gate_up = self._view_for(self.gate_up, params["gate_up"])
        down = self._view_for(self.down, params["down"])
        copy_expert_tensor(gate_up, params["gate_up"], non_blocking=True)
        copy_expert_tensor(down, params["down"], non_blocking=True)
        return gate_up, down


def heterogeneous_moe_forward(
    hidden_states: torch.Tensor,
    selected_experts: torch.Tensor,
    routing_weights: torch.Tensor,
    expert_cache: LayerExpertCache,
    cpu_expert_pool: dict[int, dict[str, ExpertTensor]] | None,
    act_fn: SiluAndMul,
    plan: MoEExecutionPlan | None = None,
    cpu_expert_execution_enabled: bool = False,
    cpu_expert_parallel_mode: str = "serial",
    cpu_expert_num_threads: int = 4,
    cpu_gpu_parallel_execution_enabled: str = "auto",
    cpu_gpu_parallel_min_cpu_route_ratio: float = 0.0,
    cpu_gpu_parallel_stream: torch.cuda.Stream | None = None,
    cpu_backend: object | None = None,
    cpu_backend_min_routes: int = 32,
    gpu_fallback_workspace: GpuFallbackWorkspace | GpuFallbackStagingWorkspace | None = None,
    profile: dict | None = None,
) -> torch.Tensor:
    """Run MoE with GPU cached experts + fallback path for uncached experts."""
    layer_idx = int(getattr(expert_cache, "layer_idx", -1))
    top_k = routing_weights.size(1)
    flat_selected = selected_experts.reshape(-1)
    flat_weights = routing_weights.reshape(-1)

    if plan is None:
        plan = build_moe_execution_plan(selected_experts, expert_cache)

    has_gpu_work = plan.gpu_route_indices.numel() > 0 and plan.gpu_m_sizes is not None
    cpu_indices = plan.cpu_route_indices
    has_cpu_work = cpu_indices is not None and cpu_indices.numel() > 0
    cpu_route_ratio = (float(cpu_indices.numel()) / float(flat_selected.numel())) if has_cpu_work else 0.0
    cpu_routes = int(cpu_indices.numel()) if has_cpu_work else 0
    if os.environ.get("NANOVLLM_VG_DEBUG", ""):
        layer = getattr(expert_cache, "layer_idx", plan.layer_idx) if expert_cache is not None else plan.layer_idx
        print(f"[VG_DEBUG] heterogeneous_moe layer_idx={layer} "
              f"num_tokens={hidden_states.shape[0]} top_k={top_k} "
              f"total_routes={flat_selected.numel()} cpu_routes={cpu_routes} "
              f"gpu_routes={plan.gpu_route_indices.numel()}",
              flush=True)
    if has_cpu_work and bool(getattr(plan, "cpu_graph_enabled", False)):
        active_cpu_backend = cpu_backend
    else:
        effective_backend_min_routes = int(
            getattr(cpu_backend, "min_routes", cpu_backend_min_routes)
        )
        active_cpu_backend = (
            cpu_backend
            if has_cpu_work and int(cpu_indices.numel()) >= effective_backend_min_routes
            else None
        )
    backend_large_batch_gpu_fallback = False
    supports_batch_size = getattr(active_cpu_backend, "supports_batch_size", None)
    if callable(supports_batch_size) and not supports_batch_size(int(hidden_states.shape[0])):
        # Decode-focused backends can decline large warmup/prefill batches.
        active_cpu_backend = None
        backend_large_batch_gpu_fallback = True
    graph_cpu_enabled = (
        bool(getattr(plan, "cpu_graph_enabled", False))
        and hidden_states.is_cuda
        and active_cpu_backend is not None
        and hasattr(active_cpu_backend, "forward_graph")
    )
    effective_flat_weights = (
        plan.gpu_route_weights
        if getattr(plan, "gpu_route_weights", None) is not None
        else flat_weights
    )

    if profile is not None:
        is_stream_capturing = bool(hidden_states.is_cuda and torch.cuda.is_current_stream_capturing())
        if graph_cpu_enabled and plan.cpu_route_mask is not None:
            if is_stream_capturing:
                profile["cpu_route_ratio_sum"] = 0.0
                profile["cpu_routes_sum"] = 0.0
                profile["cpu_weight_mass_ratio_sum"] = 0.0
            else:
                cpu_route_count = float(plan.cpu_route_mask.sum().item())
                total_routes = float(flat_selected.numel())
                cpu_weight_mass = float(flat_weights.masked_select(plan.cpu_route_mask).sum().item())
                total_weight_mass = float(flat_weights.sum().item())
                profile["cpu_route_ratio_sum"] = cpu_route_count / total_routes if total_routes > 0 else 0.0
                profile["cpu_routes_sum"] = cpu_route_count
                profile["cpu_weight_mass_ratio_sum"] = (
                    cpu_weight_mass / total_weight_mass if total_weight_mass > 0 else 0.0
                )
        else:
            profile["cpu_route_ratio_sum"] = float(cpu_route_ratio)
            profile["cpu_routes_sum"] = float(cpu_routes)
        if has_cpu_work and not graph_cpu_enabled:
            cpu_weight_mass = float(flat_weights.index_select(0, cpu_indices).sum().item())
            total_weight_mass = float(flat_weights.sum().item())
            profile["cpu_weight_mass_ratio_sum"] = (
                cpu_weight_mass / total_weight_mass if total_weight_mass > 0 else 0.0
            )
        elif not has_cpu_work:
            profile["cpu_weight_mass_ratio_sum"] = 0.0
            profile["cpu_routes_sum"] = 0.0
        if plan.cpu_task_expert_ids is not None:
            profile["realized_cpu_expert_count_sum"] = float(plan.cpu_task_expert_ids.numel())
        else:
            profile["realized_cpu_expert_count_sum"] = 0.0
        if has_cpu_work and cpu_backend is not None and active_cpu_backend is None:
            profile["cpu_backend_fallback_count"] = float(profile.get("cpu_backend_fallback_count", 0.0) + 1.0)

    if has_cpu_work and cpu_expert_pool is None and active_cpu_backend is None:
        raise RuntimeError("Missing cpu_expert_pool for uncached expert fallback.")

    parallel_mode = cpu_gpu_parallel_execution_enabled
    if parallel_mode == "auto":
        can_overlap_cpu_gpu = (
            has_gpu_work
            and has_cpu_work
            and hidden_states.is_cuda
            and cpu_expert_execution_enabled
            and not backend_large_batch_gpu_fallback
        )
    elif parallel_mode == "on":
        can_overlap_cpu_gpu = (
            has_gpu_work
            and has_cpu_work
            and hidden_states.is_cuda
            and cpu_expert_execution_enabled
            and not backend_large_batch_gpu_fallback
            and cpu_route_ratio >= float(cpu_gpu_parallel_min_cpu_route_ratio)
        )
    else:
        can_overlap_cpu_gpu = False

    output: torch.Tensor | None = None

    def _zero_output() -> torch.Tensor:
        nonlocal output
        if output is None:
            with verify_op_event("moe.output_zero", layer_idx):
                output = torch.zeros_like(hidden_states)
        return output

    if graph_cpu_enabled:
        t_parallel0 = perf_counter()
        output = _zero_output()
        cpu_graph_state = None
        graph_async = bool(getattr(plan, "cpu_graph_async", False))
        async_sidecar_enabled = os.getenv(
            "NANOVLLM_DRAFT_GRAPH_FUSED_ASYNC_SIDE_COMPUTE",
            "0",
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        submit_cpu_graph = (not graph_async) or async_sidecar_enabled
        if submit_cpu_graph and hasattr(active_cpu_backend, "begin_forward_graph") and hasattr(active_cpu_backend, "finish_forward_graph"):
            cpu_graph_state = active_cpu_backend.begin_forward_graph(
                hidden_states=hidden_states,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
                cpu_route_mask=plan.cpu_route_mask,
                top_k=top_k,
                async_sidecar=graph_async,
            )
        gpu_token_indices, gpu_expert_out, gpu_gather_ms, gpu_compute_ms = _run_gpu_cached_expert_path(
            hidden_states=hidden_states,
            flat_weights=effective_flat_weights,
            top_k=top_k,
            gpu_route_indices=plan.gpu_route_indices,
            gpu_m_sizes=plan.gpu_m_sizes,
            expert_cache=expert_cache,
            act_fn=act_fn,
        )
        if graph_async:
            t_scatter0 = perf_counter()
            _accumulate_gpu_routes_deterministic(
                output=output,
                gpu_route_indices=plan.gpu_route_indices,
                gpu_expert_out=gpu_expert_out,
                top_k=top_k,
            )
            merge_ms = (perf_counter() - t_scatter0) * 1000.0
            _prof_add(profile, "gpu_gather_ms", gpu_gather_ms / 1000.0)
            _prof_add(profile, "gpu_compute_ms", gpu_compute_ms / 1000.0)
            _prof_add(profile, "scatter_ms", merge_ms / 1000.0)
            _prof_add(profile, "parallel_wall_ms", (perf_counter() - t_parallel0) / 1000.0)
            if profile is not None:
                profile["cpu_graph_bridge_count"] = float(profile.get("cpu_graph_bridge_count", 0.0) + 1.0)
                profile["cpu_graph_async_count"] = float(profile.get("cpu_graph_async_count", 0.0) + 1.0)
                if not async_sidecar_enabled:
                    profile["cpu_graph_async_sidecar_skipped_count"] = float(
                        profile.get("cpu_graph_async_sidecar_skipped_count", 0.0) + 1.0
                    )
            return output
        if cpu_graph_state is not None:
            cpu_result = active_cpu_backend.finish_forward_graph(cpu_graph_state)
        else:
            cpu_result = active_cpu_backend.forward_graph(
                hidden_states=hidden_states,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
                cpu_route_mask=plan.cpu_route_mask,
                top_k=top_k,
            )
        t_scatter0 = perf_counter()
        _accumulate_graph_cpu_route_deltas(
            output=output,
            top_k=top_k,
            gpu_route_indices=plan.gpu_route_indices,
            gpu_expert_out=gpu_expert_out,
            cpu_route_deltas=cpu_result.outputs_cpu,
        )
        merge_ms = (perf_counter() - t_scatter0) * 1000.0
        _prof_add(profile, "gpu_gather_ms", gpu_gather_ms / 1000.0)
        _prof_add(profile, "gpu_compute_ms", gpu_compute_ms / 1000.0)
        _prof_add(profile, "scatter_ms", merge_ms / 1000.0)
        _prof_add(profile, "cpu_to_gpu_merge_ms", merge_ms / 1000.0)
        _prof_add(profile, "parallel_wall_ms", (perf_counter() - t_parallel0) / 1000.0)
        if profile is not None:
            profile["cpu_graph_bridge_count"] = float(profile.get("cpu_graph_bridge_count", 0.0) + 1.0)
        return output

    if can_overlap_cpu_gpu:
        t_parallel0 = perf_counter()
        output = _zero_output()
        if cpu_gpu_parallel_stream is not None:
            gpu_stream = cpu_gpu_parallel_stream
        else:
            gpu_stream = torch.cuda.Stream(device=hidden_states.device)
        current_stream = torch.cuda.current_stream(device=hidden_states.device)
        gpu_stream.wait_stream(current_stream)
        with torch.cuda.stream(gpu_stream):
            gpu_token_indices, gpu_expert_out, gpu_gather_ms, gpu_compute_ms = _run_gpu_cached_expert_path(
                hidden_states=hidden_states,
                flat_weights=effective_flat_weights,
                top_k=top_k,
                gpu_route_indices=plan.gpu_route_indices,
                gpu_m_sizes=plan.gpu_m_sizes,
                expert_cache=expert_cache,
                act_fn=act_fn,
            )

        if active_cpu_backend is not None:
            cpu_result = active_cpu_backend.forward(
                hidden_states=hidden_states,
                flat_weights=flat_weights,
                top_k=top_k,
                cpu_indices=cpu_indices,
                cpu_task_expert_ids=plan.cpu_task_expert_ids,
                cpu_task_offsets=plan.cpu_task_offsets,
                act_fn=act_fn,
                parallel_mode=cpu_expert_parallel_mode,
                num_threads=cpu_expert_num_threads,
                cpu_task_expert_ids_host=plan.cpu_task_expert_ids_host,
                cpu_task_offsets_host=plan.cpu_task_offsets_host,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
            )
            cpu_outputs = cpu_result.outputs_cpu
            prep_ms = cpu_result.prep_ms
            compute_ms = cpu_result.compute_ms
        else:
            cpu_token_indices_chunks, cpu_outputs_chunks, prep_ms, compute_ms = _compute_real_cpu_expert_outputs(
                hidden_states=hidden_states,
                flat_weights=flat_weights,
                top_k=top_k,
                cpu_indices=cpu_indices,
                cpu_task_expert_ids=plan.cpu_task_expert_ids,
                cpu_task_offsets=plan.cpu_task_offsets,
                flat_selected_original=plan.flat_selected_original,
                cpu_expert_pool=cpu_expert_pool,
                act_fn=act_fn,
                cpu_expert_parallel_mode=cpu_expert_parallel_mode,
                cpu_expert_num_threads=cpu_expert_num_threads,
            )
            non_empty: list[torch.Tensor] = [o for o in cpu_outputs_chunks if o.numel() > 0]
            cpu_outputs = torch.cat(non_empty, dim=0) if non_empty else torch.empty(0, hidden_states.shape[-1], dtype=hidden_states.dtype)

        torch.cuda.current_stream(device=hidden_states.device).wait_stream(gpu_stream)

        # Unified deterministic accumulation (same order as standard mode)
        t_scatter0 = perf_counter()
        _accumulate_mixed_routes_deterministic(
            output=output,
            top_k=top_k,
            gpu_route_indices=plan.gpu_route_indices,
            gpu_expert_out=gpu_expert_out,
            cpu_route_indices=cpu_indices,
            cpu_outputs=cpu_outputs,
        )
        merge_ms = (perf_counter() - t_scatter0) * 1000.0

        gpu_core_ms = gpu_gather_ms + gpu_compute_ms
        cpu_core_ms = prep_ms + compute_ms
        overlap_est_ms = min(gpu_core_ms, cpu_core_ms)
        critical_path_est_ms = max(gpu_core_ms, cpu_core_ms) + merge_ms
        parallel_wall_ms = (perf_counter() - t_parallel0) * 1000.0

        _prof_add(profile, "gpu_gather_ms", gpu_gather_ms / 1000.0)
        _prof_add(profile, "gpu_compute_ms", gpu_compute_ms / 1000.0)
        _prof_add(profile, "scatter_ms", merge_ms / 1000.0)
        _prof_add(profile, "cpu_prepare_ms", prep_ms / 1000.0)
        _prof_add(profile, "cpu_compute_ms", compute_ms / 1000.0)
        _prof_add(profile, "cpu_to_gpu_merge_ms", merge_ms / 1000.0)
        _prof_add(profile, "parallel_overlap_est_ms", overlap_est_ms / 1000.0)
        _prof_add(profile, "parallel_critical_path_est_ms", critical_path_est_ms / 1000.0)
        _prof_add(profile, "parallel_wall_ms", parallel_wall_ms / 1000.0)
        _prof_add(profile, "cpu_wait_ms", max(0.0, gpu_core_ms - cpu_core_ms) / 1000.0)
        _prof_add(profile, "gpu_wait_ms", max(0.0, cpu_core_ms - gpu_core_ms) / 1000.0)
        if profile is not None:
            profile["parallel_enabled_count"] = float(profile.get("parallel_enabled_count", 0.0) + 1.0)
        return output

    # GPU path: cached experts are remapped to contiguous slot buffers.
    gpu_route_indices_save: torch.Tensor | None = None
    gpu_expert_out_save: torch.Tensor | None = None
    if has_gpu_work:
        gpu_token_indices, gpu_expert_out_save, gpu_gather_ms, gpu_compute_ms = _run_gpu_cached_expert_path(
            hidden_states=hidden_states,
            flat_weights=effective_flat_weights,
            top_k=top_k,
            gpu_route_indices=plan.gpu_route_indices,
            gpu_m_sizes=plan.gpu_m_sizes,
            expert_cache=expert_cache,
            act_fn=act_fn,
        )
        gpu_route_indices_save = plan.gpu_route_indices
        _prof_add(profile, "gpu_gather_ms", gpu_gather_ms / 1000.0)
        _prof_add(profile, "gpu_compute_ms", gpu_compute_ms / 1000.0)

        if not has_cpu_work:
            t_scatter0 = perf_counter()
            with verify_op_event("moe.accumulate", layer_idx):
                out = _accumulate_gpu_routes_full(
                    num_tokens=int(hidden_states.shape[0]),
                    hidden_dim=int(hidden_states.shape[-1]),
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                    gpu_route_indices=gpu_route_indices_save,
                    gpu_expert_out=gpu_expert_out_save,
                    top_k=top_k,
                )
            _prof_add(profile, "scatter_ms", perf_counter() - t_scatter0)
            return out

    # CPU path for uncached experts.
    cpu_route_indices_save: torch.Tensor | None = None
    cpu_outputs_save: torch.Tensor | None = None
    if has_cpu_work:
        output = _zero_output()
        if cpu_expert_execution_enabled and active_cpu_backend is not None:
            cpu_result = active_cpu_backend.forward(
                hidden_states=hidden_states,
                flat_weights=flat_weights,
                top_k=top_k,
                cpu_indices=cpu_indices,
                cpu_task_expert_ids=plan.cpu_task_expert_ids,
                cpu_task_offsets=plan.cpu_task_offsets,
                act_fn=act_fn,
                parallel_mode=cpu_expert_parallel_mode,
                num_threads=cpu_expert_num_threads,
                cpu_task_expert_ids_host=plan.cpu_task_expert_ids_host,
                cpu_task_offsets_host=plan.cpu_task_offsets_host,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
            )
            cpu_route_indices_save = cpu_indices
            cpu_outputs_save = cpu_result.outputs_cpu
            prep_ms = cpu_result.prep_ms
            compute_ms = cpu_result.compute_ms
            _prof_add(profile, "cpu_prepare_ms", prep_ms / 1000.0)
            _prof_add(profile, "cpu_compute_ms", compute_ms / 1000.0)
        elif cpu_expert_execution_enabled and not backend_large_batch_gpu_fallback:
            token_indices_chunks, cpu_outputs_chunks, prep_ms, compute_ms = _compute_real_cpu_expert_outputs(
                hidden_states=hidden_states,
                flat_weights=flat_weights,
                top_k=top_k,
                cpu_indices=cpu_indices,
                cpu_task_expert_ids=plan.cpu_task_expert_ids,
                cpu_task_offsets=plan.cpu_task_offsets,
                flat_selected_original=plan.flat_selected_original,
                cpu_expert_pool=cpu_expert_pool,
                act_fn=act_fn,
                cpu_expert_parallel_mode=cpu_expert_parallel_mode,
                cpu_expert_num_threads=cpu_expert_num_threads,
            )
            cpu_route_indices_save = cpu_indices
            # Flatten per-expert output chunks into a single tensor
            non_empty: list[torch.Tensor] = [o for o in cpu_outputs_chunks if o.numel() > 0]
            cpu_outputs_save = torch.cat(non_empty, dim=0) if non_empty else torch.empty(0, hidden_states.shape[-1], dtype=hidden_states.dtype)
            _prof_add(profile, "cpu_prepare_ms", prep_ms / 1000.0)
            _prof_add(profile, "cpu_compute_ms", compute_ms / 1000.0)
        else:
            cpu_route_indices_save = cpu_indices
            cpu_outputs_save, prep_ms, compute_ms = _compute_gpu_fallback_outputs(
                hidden_states=hidden_states,
                flat_weights=flat_weights,
                top_k=top_k,
                cpu_indices=cpu_indices,
                flat_selected_original=plan.flat_selected_original,
                cpu_expert_pool=cpu_expert_pool,
                act_fn=act_fn,
                gpu_fallback_workspace=gpu_fallback_workspace,
            )
            _prof_add(profile, "cpu_prepare_ms", prep_ms / 1000.0)
            _prof_add(profile, "cpu_compute_ms", compute_ms / 1000.0)

        # Unified deterministic accumulation
        t_scatter0 = perf_counter()
        _accumulate_mixed_routes_deterministic(
            output=output,
            top_k=top_k,
            gpu_route_indices=gpu_route_indices_save if gpu_route_indices_save is not None else torch.empty(0, dtype=torch.int64, device=hidden_states.device),
            gpu_expert_out=gpu_expert_out_save if gpu_expert_out_save is not None else torch.empty(0, hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device),
            cpu_route_indices=cpu_route_indices_save,
            cpu_outputs=cpu_outputs_save,
        )
        merge_ms = (perf_counter() - t_scatter0) * 1000.0
        _prof_add(profile, "cpu_to_gpu_merge_ms", merge_ms / 1000.0)

    if output is None:
        output = _zero_output()
    return output


def _accumulate_gpu_routes_deterministic(
    output: torch.Tensor,
    gpu_route_indices: torch.Tensor,
    gpu_expert_out: torch.Tensor,
    top_k: int,
) -> None:
    """Accumulate route outputs with fixed token/top-k reduction order."""
    if gpu_route_indices.numel() == 0:
        return

    num_tokens, hidden_dim = output.shape
    num_routes = num_tokens * top_k
    route_buffer = _get_route_buffer_cache().get(num_routes, hidden_dim, gpu_expert_out.dtype, output.device)
    route_buffer.index_copy_(0, gpu_route_indices.to(torch.int64), gpu_expert_out)
    token_output = route_buffer.view(num_tokens, top_k, hidden_dim).sum(dim=1)
    output.add_(token_output.to(dtype=output.dtype))


def _accumulate_gpu_routes_full(
    *,
    num_tokens: int,
    hidden_dim: int,
    dtype: torch.dtype,
    device: torch.device,
    gpu_route_indices: torch.Tensor,
    gpu_expert_out: torch.Tensor,
    top_k: int,
) -> torch.Tensor:
    """Return token outputs for a GPU-only plan covering every token/top-k route."""
    num_routes = int(num_tokens) * int(top_k)
    route_buffer = _get_route_buffer_cache().get_uninitialized(
        num_routes,
        int(hidden_dim),
        gpu_expert_out.dtype,
        device,
    )
    route_buffer.index_copy_(0, gpu_route_indices.to(torch.int64), gpu_expert_out)
    return route_buffer.view(int(num_tokens), int(top_k), int(hidden_dim)).sum(dim=1).to(dtype=dtype)


class _RouteBufferCache:
    """Pre-allocated route buffer reused across calls to avoid per-layer allocation."""

    __slots__ = ("_buffer",)

    def __init__(self) -> None:
        self._buffer: torch.Tensor | None = None

    def get(
        self,
        num_routes: int,
        hidden_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        b = self._buffer
        if (
            b is None
            or b.size(0) < num_routes
            or b.size(1) != hidden_dim
            or b.dtype != dtype
            or b.device != device
        ):
            self._buffer = torch.zeros((num_routes, hidden_dim), dtype=dtype, device=device)
            return self._buffer
        # Reuse: zero only the rows that will be read by view().sum().
        # index_copy_ overwrites filled positions; unfilled positions must be zero.
        b[:num_routes].zero_()
        return b[:num_routes]

    def get_uninitialized(
        self,
        num_routes: int,
        hidden_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> torch.Tensor:
        b = self._buffer
        if (
            b is None
            or b.size(0) < num_routes
            or b.size(1) != hidden_dim
            or b.dtype != dtype
            or b.device != device
        ):
            self._buffer = torch.empty((num_routes, hidden_dim), dtype=dtype, device=device)
            return self._buffer
        return b[:num_routes]


_route_buffer_cache: _RouteBufferCache | None = None


def _get_route_buffer_cache() -> _RouteBufferCache:
    global _route_buffer_cache
    if _route_buffer_cache is None:
        _route_buffer_cache = _RouteBufferCache()
    return _route_buffer_cache


def _accumulate_mixed_routes_deterministic(
    output: torch.Tensor,
    top_k: int,
    gpu_route_indices: torch.Tensor,
    gpu_expert_out: torch.Tensor,
    cpu_route_indices: torch.Tensor,
    cpu_outputs: torch.Tensor,
) -> None:
    """Accumulate GPU+CPU route outputs using view+sum to match standard mode.

    Standard mode (Qwen3MoeFusedSparseMoeBlock) uses:
        expert_output.view(M, top_k, hidden_dim).sum(dim=1)

    This function uses a reusable route buffer to restore token-major order
    regardless of whether outputs come from GPU (sorted by slot) or CPU
    (sorted by expert), ensuring identical BF16 accumulation to standard mode.
    """
    num_tokens, hidden_dim = output.shape
    device = output.device
    dtype = output.dtype

    has_gpu = gpu_route_indices.numel() > 0
    has_cpu = cpu_route_indices is not None and cpu_route_indices.numel() > 0

    if not has_gpu and not has_cpu:
        return

    num_routes = num_tokens * top_k
    route_buffer = _get_route_buffer_cache().get(num_routes, hidden_dim, dtype, device)
    if has_gpu:
        route_buffer.index_copy_(0, gpu_route_indices.to(torch.int64), gpu_expert_out.to(dtype=dtype))
    if has_cpu:
        # kt_kernel returns per-token output, not per-route
        if cpu_outputs.shape == output.shape:
            output.add_(cpu_outputs.to(dtype=output.dtype, device=device))
        else:
            route_buffer.index_copy_(0, cpu_route_indices.to(torch.int64), cpu_outputs.to(dtype=dtype, device=device))
    if has_cpu and cpu_outputs.shape != output.shape:
        token_output = route_buffer.view(num_tokens, top_k, hidden_dim).sum(dim=1)
        output.add_(token_output.to(dtype=output.dtype))
    elif has_gpu:
        token_output = route_buffer.view(num_tokens, top_k, hidden_dim).sum(dim=1)
        output.add_(token_output.to(dtype=output.dtype))


def _accumulate_graph_cpu_route_deltas(
    output: torch.Tensor,
    top_k: int,
    gpu_route_indices: torch.Tensor,
    gpu_expert_out: torch.Tensor,
    cpu_route_deltas: torch.Tensor,
) -> None:
    """Accumulate fixed-shape graph CPU route deltas without overwriting GPU rows.

    The fused CPU graph backend returns a route-major tensor with zeros for
    non-CPU routes. The graph-safe plan also runs every route on the GPU side,
    with CPU-selected route weights zeroed. Therefore CPU output must be added
    to the route buffer as deltas; using index_copy_ over all route indices
    would overwrite valid non-CPU GPU routes with zero CPU rows.
    """
    num_tokens, hidden_dim = output.shape
    num_routes = num_tokens * top_k
    route_buffer = _get_route_buffer_cache().get(num_routes, hidden_dim, output.dtype, output.device)
    if gpu_route_indices.numel() > 0:
        route_buffer.index_copy_(0, gpu_route_indices.to(torch.int64), gpu_expert_out.to(dtype=output.dtype))
    route_buffer.add_(cpu_route_deltas.to(dtype=output.dtype, device=output.device))
    token_output = route_buffer.view(num_tokens, top_k, hidden_dim).sum(dim=1)
    output.add_(token_output.to(dtype=output.dtype))


def _run_gpu_cached_expert_path(
    hidden_states: torch.Tensor,
    flat_weights: torch.Tensor,
    top_k: int,
    gpu_route_indices: torch.Tensor,
    gpu_m_sizes: torch.Tensor,
    expert_cache: LayerExpertCache,
    act_fn: SiluAndMul,
) -> tuple[torch.Tensor, torch.Tensor, float, float]:
    layer_idx = int(getattr(expert_cache, "layer_idx", -1))
    t_gather0 = perf_counter()
    with verify_op_event("moe.gpu_gather", layer_idx):
        gpu_token_indices = torch.div(gpu_route_indices, top_k, rounding_mode="floor")
        gpu_hidden = hidden_states[gpu_token_indices]
        gpu_weights = flat_weights.index_select(0, gpu_route_indices)
    gather_ms = (perf_counter() - t_gather0) * 1000.0

    gate_up_buffer, down_buffer = expert_cache.get_layer_buffers()
    t_comp0 = perf_counter()
    with verify_op_event("moe.gpu_gate_up", layer_idx):
        gate_up = fused_moe_linear(gpu_hidden, gate_up_buffer, gpu_m_sizes)
    with verify_op_event("moe.gpu_down", layer_idx):
        gpu_expert_out = fused_moe_linear(act_fn(gate_up), down_buffer, gpu_m_sizes)
    with verify_op_event("moe.gpu_weight_mul", layer_idx):
        gpu_expert_out.mul_(gpu_weights.unsqueeze(-1))
    compute_ms = (perf_counter() - t_comp0) * 1000.0
    return gpu_token_indices, gpu_expert_out, gather_ms, compute_ms


def _compute_real_cpu_expert_outputs(
    hidden_states: torch.Tensor,
    flat_weights: torch.Tensor,
    top_k: int,
    cpu_indices: torch.Tensor,
    cpu_task_expert_ids: torch.Tensor | None,
    cpu_task_offsets: torch.Tensor | None,
    flat_selected_original: torch.Tensor,
    cpu_expert_pool: dict[int, dict[str, ExpertTensor]],
    act_fn: SiluAndMul,
    cpu_expert_parallel_mode: str,
    cpu_expert_num_threads: int,
) -> tuple[list[torch.Tensor], list[torch.Tensor], float, float]:
    prep_t0 = perf_counter()
    if cpu_task_expert_ids is None or cpu_task_offsets is None:
        cpu_experts = flat_selected_original.index_select(0, cpu_indices)
        route_order = torch.argsort(cpu_indices, stable=True)
        experts_by_route = cpu_experts.index_select(0, route_order)
        expert_order = torch.argsort(experts_by_route, stable=True)
        final_order = route_order.index_select(0, expert_order)
        sorted_experts = cpu_experts.index_select(0, final_order)
        cpu_indices = cpu_indices.index_select(0, final_order)
        cpu_task_expert_ids, counts = torch.unique_consecutive(sorted_experts, return_counts=True)
        cpu_task_offsets = torch.zeros(
            cpu_task_expert_ids.numel() + 1,
            dtype=torch.int64,
            device=cpu_indices.device,
        )
        cpu_task_offsets[1:] = torch.cumsum(counts.to(torch.int64), dim=0)

    # Match model activation dtype to reduce CPU/GPU numerical drift.
    compute_dtype = hidden_states.dtype
    token_indices = torch.div(cpu_indices, top_k, rounding_mode="floor")
    hidden_cpu = hidden_states.index_select(0, token_indices).to("cpu", dtype=compute_dtype, non_blocking=False)
    weights_cpu = flat_weights.index_select(0, cpu_indices).to("cpu", dtype=compute_dtype, non_blocking=False)
    prep_ms = (perf_counter() - prep_t0) * 1000.0

    num_tasks = int(cpu_task_expert_ids.numel())
    task_offsets_host = [int(x) for x in cpu_task_offsets.detach().to("cpu", non_blocking=False).tolist()]
    task_expert_ids_host = [int(x) for x in cpu_task_expert_ids.detach().to("cpu", non_blocking=False).tolist()]
    token_indices_chunks: list[torch.Tensor] = []
    cpu_outputs: list[torch.Tensor] = [torch.empty(0)] * num_tasks

    def run_task(task_idx: int) -> torch.Tensor:
        start = task_offsets_host[task_idx]
        end = task_offsets_host[task_idx + 1]
        if start >= end:
            return torch.empty((0, hidden_states.shape[-1]), dtype=compute_dtype, device="cpu")

        expert_idx = task_expert_ids_host[task_idx]
        params = cpu_expert_pool.get(expert_idx)
        if params is None:
            raise RuntimeError(f"Missing CPU expert weights for expert {expert_idx}")

        hidden_chunk = hidden_cpu[start:end]
        weight_chunk = weights_cpu[start:end]
        gate_up_weight, down_weight = get_cpu_expert_weights(
            cpu_expert_pool,
            expert_idx,
            compute_dtype,
            strict_packed_dtype=False,
        )
        gate_up = F.linear(hidden_chunk, gate_up_weight)
        cpu_out = F.linear(act_fn(gate_up), down_weight)
        cpu_out.mul_(weight_chunk.unsqueeze(-1))
        return cpu_out

    for i in range(num_tasks):
        start = task_offsets_host[i]
        end = task_offsets_host[i + 1]
        token_indices_chunks.append(token_indices[start:end])

    compute_t0 = perf_counter()
    can_parallel = cpu_expert_parallel_mode == "expert_parallel" and cpu_expert_num_threads > 1 and num_tasks > 1
    if can_parallel:
        max_workers = min(cpu_expert_num_threads, num_tasks)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(run_task, i) for i in range(num_tasks)]
            for i, fut in enumerate(futures):
                cpu_outputs[i] = fut.result()
    else:
        for i in range(num_tasks):
            cpu_outputs[i] = run_task(i)
    compute_ms = (perf_counter() - compute_t0) * 1000.0

    return token_indices_chunks, cpu_outputs, prep_ms, compute_ms


def _merge_real_cpu_outputs(
    output: torch.Tensor,
    token_indices: list[torch.Tensor],
    cpu_outputs: list[torch.Tensor],
    output_dtype: torch.dtype,
    output_device: torch.device,
) -> float:
    merge_t0 = perf_counter()
    non_empty_tokens: list[torch.Tensor] = []
    non_empty_outputs: list[torch.Tensor] = []
    for tokens, cpu_out in zip(token_indices, cpu_outputs):
        if tokens.numel() > 0:
            non_empty_tokens.append(tokens)
            non_empty_outputs.append(cpu_out)

    if non_empty_outputs:
        packed_tokens = torch.cat(non_empty_tokens, dim=0).to(device=output_device, dtype=torch.int64)
        if len(non_empty_outputs) == 1:
            packed_cpu = non_empty_outputs[0]
        else:
            packed_cpu = torch.cat(non_empty_outputs, dim=0)
        out = packed_cpu.to(device=output_device, dtype=output_dtype, non_blocking=False)
        output.index_add_(0, packed_tokens, out)
    return (perf_counter() - merge_t0) * 1000.0


def _merge_packed_cpu_outputs(
    output: torch.Tensor,
    token_indices: torch.Tensor,
    outputs_cpu: torch.Tensor,
    output_dtype: torch.dtype,
    output_device: torch.device,
) -> float:
    merge_t0 = perf_counter()
    # kt_kernel returns per-token output (empty token_indices) → add directly
    if token_indices.numel() == 0 and outputs_cpu.numel() > 0:
        out = outputs_cpu.to(device=output_device, dtype=output_dtype, non_blocking=False)
        if out.shape == output.shape:
            output.add_(out)
        else:
            output.add_(out.to(dtype=output_dtype))
    elif token_indices.numel() > 0:
        non_blocking = bool(output_device.type == "cuda" and outputs_cpu.is_pinned())
        out = outputs_cpu.to(device=output_device, dtype=output_dtype, non_blocking=non_blocking)
        output.index_add_(0, token_indices, out)
    return (perf_counter() - merge_t0) * 1000.0


def _run_real_cpu_expert_execution(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    flat_weights: torch.Tensor,
    top_k: int,
    cpu_indices: torch.Tensor,
    cpu_task_expert_ids: torch.Tensor | None,
    cpu_task_offsets: torch.Tensor | None,
    flat_selected_original: torch.Tensor,
    cpu_expert_pool: dict[int, dict[str, ExpertTensor]],
    act_fn: SiluAndMul,
    cpu_expert_parallel_mode: str = "serial",
    cpu_expert_num_threads: int = 4,
) -> tuple[float, float, float]:
    token_indices, cpu_outputs, prep_ms, compute_ms = _compute_real_cpu_expert_outputs(
        hidden_states=hidden_states,
        flat_weights=flat_weights,
        top_k=top_k,
        cpu_indices=cpu_indices,
        cpu_task_expert_ids=cpu_task_expert_ids,
        cpu_task_offsets=cpu_task_offsets,
        flat_selected_original=flat_selected_original,
        cpu_expert_pool=cpu_expert_pool,
        act_fn=act_fn,
        cpu_expert_parallel_mode=cpu_expert_parallel_mode,
        cpu_expert_num_threads=cpu_expert_num_threads,
    )
    merge_ms = _merge_real_cpu_outputs(
        output=output,
        token_indices=token_indices,
        cpu_outputs=cpu_outputs,
        output_dtype=hidden_states.dtype,
        output_device=hidden_states.device,
    )
    return prep_ms, compute_ms, merge_ms


def _run_packed_cpu_expert_execution(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    flat_weights: torch.Tensor,
    top_k: int,
    cpu_indices: torch.Tensor,
    cpu_task_expert_ids: torch.Tensor,
    cpu_task_offsets: torch.Tensor,
    cpu_backend: TorchPackedCpuMoeBackend,
    act_fn: SiluAndMul,
    cpu_expert_parallel_mode: str = "serial",
    cpu_expert_num_threads: int = 4,
    cpu_task_expert_ids_host: list[int] | None = None,
    cpu_task_offsets_host: list[int] | None = None,
) -> tuple[float, float, float]:
    result = cpu_backend.forward(
        hidden_states=hidden_states,
        flat_weights=flat_weights,
        top_k=top_k,
        cpu_indices=cpu_indices,
        cpu_task_expert_ids=cpu_task_expert_ids,
        cpu_task_offsets=cpu_task_offsets,
        act_fn=act_fn,
        parallel_mode=cpu_expert_parallel_mode,
        num_threads=cpu_expert_num_threads,
        cpu_task_expert_ids_host=cpu_task_expert_ids_host,
        cpu_task_offsets_host=cpu_task_offsets_host,
    )
    merge_ms = _merge_packed_cpu_outputs(
        output=output,
        token_indices=result.token_indices,
        outputs_cpu=result.outputs_cpu,
        output_dtype=hidden_states.dtype,
        output_device=hidden_states.device,
    )
    return result.prep_ms, result.compute_ms, merge_ms


def _run_legacy_gpu_fallback(
    hidden_states: torch.Tensor,
    output: torch.Tensor,
    flat_weights: torch.Tensor,
    top_k: int,
    cpu_indices: torch.Tensor,
    flat_selected_original: torch.Tensor,
    cpu_expert_pool: dict[int, dict[str, ExpertTensor]],
    act_fn: SiluAndMul,
) -> None:
    cpu_token_indices = torch.div(cpu_indices, top_k, rounding_mode="floor")
    cpu_hidden = hidden_states[cpu_token_indices]
    cpu_experts = flat_selected_original.index_select(0, cpu_indices)
    cpu_weights = flat_weights.index_select(0, cpu_indices)

    for expert_idx in cpu_experts.unique().tolist():
        expert_mask = cpu_experts == expert_idx
        h = cpu_hidden[expert_mask]
        params = cpu_expert_pool[expert_idx]
        gate_up_weight = params["gate_up"].to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True)
        down_weight = params["down"].to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True)
        gate_up = F.linear(h, gate_up_weight)
        out = F.linear(act_fn(gate_up), down_weight)
        out = out * cpu_weights[expert_mask].unsqueeze(-1)
        output.index_add_(0, cpu_token_indices[expert_mask], out)


def _compute_gpu_fallback_outputs(
    hidden_states: torch.Tensor,
    flat_weights: torch.Tensor,
    top_k: int,
    cpu_indices: torch.Tensor,
    flat_selected_original: torch.Tensor,
    cpu_expert_pool: dict[int, dict[str, ExpertTensor]],
    act_fn: SiluAndMul,
    gpu_fallback_workspace: GpuFallbackWorkspace | GpuFallbackStagingWorkspace | None = None,
) -> tuple[torch.Tensor, float, float]:
    """Compute GPU fallback outputs using the same fused_moe_linear path
    as the cached expert path, avoiding F.linear vs Triton precision skew."""
    prep_t0 = perf_counter()
    cpu_token_indices = torch.div(cpu_indices, top_k, rounding_mode="floor")
    cpu_hidden = hidden_states[cpu_token_indices]
    cpu_experts = flat_selected_original.index_select(0, cpu_indices)
    cpu_weights = flat_weights.index_select(0, cpu_indices)
    unique_experts = cpu_experts.unique()
    num_uniq = int(unique_experts.numel())
    prep_ms = (perf_counter() - prep_t0) * 1000.0

    result = torch.zeros(cpu_indices.numel(), hidden_states.shape[-1], dtype=hidden_states.dtype, device=hidden_states.device)
    compute_t0 = perf_counter()

    if isinstance(gpu_fallback_workspace, GpuFallbackStagingWorkspace) and num_uniq > 0:
        # The CPU backend rejects only exceptional large batches.  Process
        # their uncached experts sequentially through stable device buffers so
        # request-to-request allocator fragmentation cannot consume the
        # fallback weights' memory budget.
        for expert_idx in unique_experts.tolist():
            expert_mask = cpu_experts == expert_idx
            h = cpu_hidden[expert_mask]
            gate_up_weight, down_weight = gpu_fallback_workspace.stage(
                cpu_expert_pool[expert_idx]
            )
            gate_up = F.linear(h, gate_up_weight)
            out = F.linear(act_fn(gate_up), down_weight)
            out = out * cpu_weights[expert_mask].unsqueeze(-1)
            result[expert_mask] = out
    elif gpu_fallback_workspace is not None and num_uniq > 0:
        # Use Triton grouped GEMM (same as cached path) via workspace buffers.
        slot_map = gpu_fallback_workspace.acquire_slots(
            unique_experts.tolist(), cpu_expert_pool
        )
        # Map each route to its workspace slot
        expert_to_slot_t = torch.full(
            (int(flat_selected_original.max()) + 1,), -1, dtype=torch.int64, device=cpu_experts.device
        )
        for eid, sid in slot_map.items():
            expert_to_slot_t[eid] = sid
        cpu_slots = expert_to_slot_t.index_select(0, cpu_experts)
        # Build grouped layout by workspace slot.
        # m_sizes must have one entry per workspace slot (max_experts).
        m_sizes = torch.zeros(gpu_fallback_workspace.max_experts, dtype=torch.int32, device=cpu_experts.device)
        for sid, cnt in [(s, int((cpu_slots == s).sum().item())) for s in sorted(slot_map.values())]:
            m_sizes[sid] = cnt
        sort_idx = cpu_slots.argsort(stable=True)
        inv_sort_idx = sort_idx.argsort(stable=True)
        sorted_hidden = cpu_hidden.index_select(0, sort_idx)

        # Fused gate_up projection (same kernel as cached path)
        sorted_gate_up = fused_moe_linear(sorted_hidden, gpu_fallback_workspace.gate_up, m_sizes)
        # Apply activation
        sorted_act = act_fn(sorted_gate_up)
        # Fused down projection
        sorted_out = fused_moe_linear(sorted_act, gpu_fallback_workspace.down, m_sizes)
        # Multiply by routing weights
        sorted_out.mul_(cpu_weights.index_select(0, sort_idx).unsqueeze(-1))

        # Reorder to original route order
        result = sorted_out.index_select(0, inv_sort_idx)

        gpu_fallback_workspace.release_all()
    else:
        # Fallback: per-expert F.linear (legacy path, may introduce precision skew)
        for expert_idx in unique_experts.tolist():
            expert_mask = cpu_experts == expert_idx
            h = cpu_hidden[expert_mask]
            params = cpu_expert_pool[expert_idx]
            gate_up_weight = params["gate_up"].to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True)
            down_weight = params["down"].to(device=hidden_states.device, dtype=hidden_states.dtype, non_blocking=True)
            gate_up = F.linear(h, gate_up_weight)
            out = F.linear(act_fn(gate_up), down_weight)
            out = out * cpu_weights[expert_mask].unsqueeze(-1)
            result[expert_mask] = out

    compute_ms = (perf_counter() - compute_t0) * 1000.0
    return result, prep_ms, compute_ms


def _prof_add(profile: dict | None, key: str, dt_sec: float) -> None:
    if profile is None:
        return
    profile[key] = float(profile.get(key, 0.0) + dt_sec * 1000.0)
