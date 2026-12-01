"""Verify-phase CUDA graph capture and replay (mixin for ModelRunner).

Extracted verbatim from engine/model_runner.py in the 2026-08 structural
refactor: per-layer prefix graphs, kt_hybrid graphs (flat + segmented), bucket
selection, and eager-gap execution.
"""
from time import perf_counter

import os
import torch

from nanovllm.engine.profiling import nvtx_range

from nanovllm.expert.placement import (
    apply_verify_cache_fill_no_cpu_policy_ids,
    apply_verify_cache_fill_policy,
    collect_cache_fill_no_cpu_expert_ids,
)
from nanovllm.utils.context import set_context, get_context, reset_context


class VerifyGraphMixin:
    # ------------------------------------------------------------------ #
    #  Verify CUDA Graph: prefix graph capture and replay                 #
    # ------------------------------------------------------------------ #

    @torch.inference_mode()
    def capture_verify_cudagraph(self):
        """Capture per-layer prefix CUDA graphs for verify (prefill-like) mode."""
        from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock

        config = self.config
        if not getattr(config, "verify_cuda_graph", False):
            self.verify_prefix_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
            self.verify_dense_graphs: dict[tuple[int, int], torch.cuda.CUDAGraph] = {}
            self.verify_graph_bs: list[int] = []
            self.verify_graph_vars: dict = {}
            self.verify_kt_hybrid_graphs: dict[int, torch.cuda.CUDAGraph] = {}
            return

        if getattr(config, "verify_cuda_graph_kt_hybrid", False):
            self._capture_verify_cudagraph_kt_hybrid()
            return

        hf_config = config.hf_config
        hidden_size = int(hf_config.hidden_size)
        num_experts_per_tok = int(getattr(hf_config, "num_experts_per_tok", 8))
        max_seqs = min(config.max_num_seqs, 64)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        bucket_steps = sorted(set(getattr(config, "verify_cuda_graph_bucket_steps", [4, 8, 12, 16])))
        self.verify_graph_bs = bucket_steps
        max_bucket = max(bucket_steps)

        input_ids = torch.zeros(max_bucket, dtype=torch.int64)
        positions = torch.zeros(max_bucket, dtype=torch.int64)
        cu_seqlens_q = torch.zeros(max_seqs + 1, dtype=torch.int32)
        cu_seqlens_k = torch.zeros(max_seqs + 1, dtype=torch.int32)
        slot_mapping = torch.full((max_bucket,), -1, dtype=torch.int32)
        block_tables = torch.zeros(max_seqs, max_num_blocks, dtype=torch.int32)
        hidden_states = torch.zeros(max_bucket, hidden_size, dtype=self.model.lm_head.weight.dtype,
                                    device=self.model.lm_head.weight.device)
        residual_buf = torch.zeros_like(hidden_states)
        selected_experts_buf = torch.zeros(max_bucket, num_experts_per_tok, dtype=torch.int64,
                                           device=hidden_states.device)
        routing_weights_buf = torch.zeros(max_bucket, num_experts_per_tok, dtype=hidden_states.dtype,
                                          device=hidden_states.device)

        self.verify_prefix_graphs = {}
        self.verify_dense_graphs = {}
        self.verify_kt_hybrid_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        verify_graph_pool = getattr(self, "draft_graph_pool", None)

        self._set_speculative_execution_mode("verify")
        try:
            for bs in reversed(bucket_steps):
                cu_seqlens_q[0] = 0
                cu_seqlens_q[1] = bs
                cu_seqlens_k[0] = 0
                cu_seqlens_k[1] = bs
                set_context(
                    True,
                    cu_seqlens_q=cu_seqlens_q[:2],
                    cu_seqlens_k=cu_seqlens_k[:2],
                    max_seqlen_q=bs,
                    max_seqlen_k=config.max_model_len,
                    slot_mapping=slot_mapping[:bs],
                    block_tables=block_tables[:1],
                )

                hidden_states[:bs] = self.model.model.embed_tokens(input_ids[:bs])

                for layer in self.model.model.layers:
                    layer_idx = layer.layer_idx
                    is_moe = isinstance(layer.mlp, Qwen3MoeHeterogeneousSparseMoeBlock)

                    if is_moe:
                        h, se, rw = layer.forward_verify_prefix(
                            hidden_states[:bs], positions[:bs], residual_buf[:bs],
                        )
                        selected_experts_buf[:bs].copy_(se)
                        routing_weights_buf[:bs].copy_(rw)
                        hidden_states[:bs].copy_(h)
                        torch.cuda.synchronize()

                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=verify_graph_pool):
                            h, se, rw = layer.forward_verify_prefix(
                                hidden_states[:bs], positions[:bs], residual_buf[:bs],
                            )
                            selected_experts_buf[:bs].copy_(se)
                            routing_weights_buf[:bs].copy_(rw)
                            hidden_states[:bs].copy_(h)
                        if verify_graph_pool is None:
                            verify_graph_pool = graph.pool()
                        self.verify_prefix_graphs[(bs, layer_idx)] = graph

                        # The captured prefix is value-independent; the suffix is
                        # intentionally left eager so real verify can first
                        # perform cache-fill for any selected experts that are
                        # not resident in GPU slots. Running the GPU-only suffix
                        # here would use dummy routing and can see -1 slots.
                    else:
                        hidden_states[:bs] = layer(hidden_states[:bs], positions[:bs])
                        torch.cuda.synchronize()
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=verify_graph_pool):
                            hidden_states[:bs] = layer(hidden_states[:bs], positions[:bs])
                        if verify_graph_pool is None:
                            verify_graph_pool = graph.pool()
                        self.verify_dense_graphs[(bs, layer_idx)] = graph

                torch.cuda.synchronize()
                reset_context()
        finally:
            self._set_speculative_execution_mode("normal")

        self.verify_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            hidden_states=hidden_states,
            residual_buf=residual_buf,
            selected_experts_buf=selected_experts_buf,
            routing_weights_buf=routing_weights_buf,
        )
        self._verify_graph_pool = verify_graph_pool

    def _capture_verify_cudagraph_kt_hybrid(self):
        """Capture full-model CUDA graphs for verify with hybrid GPU + kt_direct."""
        if self._verify_segment_graph_enabled():
            self._capture_verify_cudagraph_kt_hybrid_segments()
            return
        from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCPUBuffer
        from nanovllm.utils.verify_op_events import verify_op_capture_context

        config = self.config
        hf_config = config.hf_config
        hidden_size = int(hf_config.hidden_size)
        max_seqs = min(config.max_num_seqs, 64)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        bucket_steps = sorted(set(getattr(config, "verify_cuda_graph_bucket_steps", [4, 8, 12, 16])))
        self.verify_graph_bs = bucket_steps
        max_bucket = max(bucket_steps)

        for bs in bucket_steps:
            KtDirectCPUBuffer.capture_bs.add(bs)

        input_ids = torch.zeros(max_bucket, dtype=torch.int64)
        positions = torch.zeros(max_bucket, dtype=torch.int64)
        cu_seqlens_q = torch.zeros(max_seqs + 1, dtype=torch.int32)
        cu_seqlens_k = torch.zeros(max_seqs + 1, dtype=torch.int32)
        slot_mapping = torch.full((max_bucket,), -1, dtype=torch.int32)
        block_tables = torch.zeros(max_seqs, max_num_blocks, dtype=torch.int32)
        hidden_states = torch.zeros(
            max_bucket, hidden_size,
            dtype=self.model.lm_head.weight.dtype,
            device=self.model.lm_head.weight.device,
        )

        self.verify_kt_hybrid_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_prefix_graphs = {}
        self.verify_dense_graphs = {}
        verify_graph_pool = getattr(self, "draft_graph_pool", None)

        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        record_verify_metadata = (
            runtime_meta_recorder is not None
            and not self._skip_verify_metadata_offload()
        )

        self._set_speculative_execution_mode("verify")
        try:
            for bs in reversed(bucket_steps):
                cu_seqlens_q[0] = 0
                cu_seqlens_q[1] = bs
                cu_seqlens_k[0] = 0
                cu_seqlens_k[1] = bs
                set_context(
                    True,
                    cu_seqlens_q=cu_seqlens_q[:2],
                    cu_seqlens_k=cu_seqlens_k[:2],
                    max_seqlen_q=bs,
                    max_seqlen_k=config.max_model_len,
                    slot_mapping=slot_mapping[:bs],
                    block_tables=block_tables[:1],
                )

                if record_verify_metadata:
                    runtime_meta_recorder.arm(
                        mode="verify_kt_hybrid",
                        step_id=0,
                        token_capacity=max_bucket,
                        logical_token_count=bs,
                    )

                hidden_states[:bs] = self.model.model.embed_tokens(input_ids[:bs])
                self.model.model.forward_verify_kt_hybrid_layers(
                    hidden_states[:bs], positions[:bs], apply_norm=True,
                )
                torch.cuda.synchronize()

                if record_verify_metadata:
                    runtime_meta_recorder.arm(
                        mode="verify_kt_hybrid",
                        step_id=0,
                        token_capacity=max_bucket,
                        logical_token_count=bs,
                    )

                graph = torch.cuda.CUDAGraph()
                with verify_op_capture_context(bs, -1):
                    with torch.cuda.graph(graph, pool=verify_graph_pool):
                        hidden_states[:bs] = self.model.model.embed_tokens(input_ids[:bs])
                        hidden_states[:bs] = self.model.model.forward_verify_kt_hybrid_layers(
                            hidden_states[:bs], positions[:bs], apply_norm=True,
                        )
                if verify_graph_pool is None:
                    verify_graph_pool = graph.pool()
                self.verify_kt_hybrid_graphs[bs] = graph

                torch.cuda.synchronize()
                reset_context()

            if record_verify_metadata:
                runtime_meta_recorder.reset()
        finally:
            self._set_speculative_execution_mode("normal")

        self.verify_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            hidden_states=hidden_states,
        )
        self._verify_graph_pool = verify_graph_pool

    def _capture_verify_cudagraph_kt_hybrid_segments(self):
        """Capture per-segment CUDA graphs for verify with hybrid GPU + kt_direct."""
        from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCPUBuffer
        from nanovllm.utils.verify_op_events import verify_op_capture_context

        boundaries = self._verify_segment_boundaries()
        config = self.config
        hf_config = config.hf_config
        hidden_size = int(hf_config.hidden_size)
        num_hidden_layers = int(hf_config.num_hidden_layers)
        max_seqs = min(config.max_num_seqs, 64)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size

        bucket_steps = sorted(set(getattr(config, "verify_cuda_graph_bucket_steps", [4, 8, 12, 16])))
        self.verify_graph_bs = bucket_steps
        max_bucket = max(bucket_steps)

        for bs in bucket_steps:
            KtDirectCPUBuffer.capture_bs.add(bs)

        input_ids = torch.zeros(max_bucket, dtype=torch.int64)
        positions = torch.zeros(max_bucket, dtype=torch.int64)
        cu_seqlens_q = torch.zeros(max_seqs + 1, dtype=torch.int32)
        cu_seqlens_k = torch.zeros(max_seqs + 1, dtype=torch.int32)
        slot_mapping = torch.full((max_bucket,), -1, dtype=torch.int32)
        block_tables = torch.zeros(max_seqs, max_num_blocks, dtype=torch.int32)

        dtype = self.model.lm_head.weight.dtype
        device = self.model.lm_head.weight.device
        segment_outputs = [
            torch.zeros(max_bucket, hidden_size, dtype=dtype, device=device)
            for _ in boundaries
        ]

        self.verify_kt_hybrid_segment_graphs: dict[int, list[torch.cuda.CUDAGraph]] = {}
        self.verify_kt_hybrid_segment_boundaries: dict[int, list[tuple[int, int]]] = {}
        self.verify_kt_hybrid_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self.verify_prefix_graphs = {}
        self.verify_dense_graphs = {}
        verify_graph_pool = getattr(self, "draft_graph_pool", None)

        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        record_verify_metadata = (
            runtime_meta_recorder is not None
            and not self._skip_verify_metadata_offload()
        )

        self._set_speculative_execution_mode("verify")
        try:
            for bs in reversed(bucket_steps):
                graphs: list[torch.cuda.CUDAGraph] = []
                cu_seqlens_q[0] = 0
                cu_seqlens_q[1] = bs
                cu_seqlens_k[0] = 0
                cu_seqlens_k[1] = bs
                set_context(
                    True,
                    cu_seqlens_q=cu_seqlens_q[:2],
                    cu_seqlens_k=cu_seqlens_k[:2],
                    max_seqlen_q=bs,
                    max_seqlen_k=config.max_model_len,
                    slot_mapping=slot_mapping[:bs],
                    block_tables=block_tables[:1],
                )

                if record_verify_metadata:
                    runtime_meta_recorder.arm(
                        mode="verify_kt_hybrid",
                        step_id=0,
                        token_capacity=max_bucket,
                        logical_token_count=bs,
                    )

                for seg_idx, (layer_start, layer_end) in enumerate(boundaries):
                    apply_norm = int(layer_end) >= num_hidden_layers
                    if seg_idx == 0:
                        segment_outputs[0][:bs] = self.model.forward_verify_kt_hybrid_segment(
                            input_ids[:bs], None, positions[:bs],
                            start_layer=int(layer_start), end_layer=int(layer_end),
                            apply_norm=apply_norm,
                        )
                    else:
                        segment_outputs[seg_idx][:bs] = self.model.forward_verify_kt_hybrid_segment(
                            None, segment_outputs[seg_idx - 1][:bs], positions[:bs],
                            start_layer=int(layer_start), end_layer=int(layer_end),
                            apply_norm=apply_norm,
                        )
                torch.cuda.synchronize()

                if record_verify_metadata:
                    runtime_meta_recorder.arm(
                        mode="verify_kt_hybrid",
                        step_id=0,
                        token_capacity=max_bucket,
                        logical_token_count=bs,
                    )

                for seg_idx, (layer_start, layer_end) in enumerate(boundaries):
                    graph = torch.cuda.CUDAGraph()
                    apply_norm = int(layer_end) >= num_hidden_layers
                    with verify_op_capture_context(bs, seg_idx):
                        with torch.cuda.graph(graph, pool=verify_graph_pool):
                            if seg_idx == 0:
                                segment_outputs[0][:bs] = self.model.forward_verify_kt_hybrid_segment(
                                    input_ids[:bs], None, positions[:bs],
                                    start_layer=int(layer_start), end_layer=int(layer_end),
                                    apply_norm=apply_norm,
                                )
                            else:
                                segment_outputs[seg_idx][:bs] = self.model.forward_verify_kt_hybrid_segment(
                                    None, segment_outputs[seg_idx - 1][:bs], positions[:bs],
                                    start_layer=int(layer_start), end_layer=int(layer_end),
                                    apply_norm=apply_norm,
                                )
                    if verify_graph_pool is None:
                        verify_graph_pool = graph.pool()
                    graphs.append(graph)

                self.verify_kt_hybrid_segment_graphs[bs] = graphs
                self.verify_kt_hybrid_segment_boundaries[bs] = list(boundaries)
                torch.cuda.synchronize()
                if record_verify_metadata:
                    runtime_meta_recorder.reset()
                reset_context()
        finally:
            self._set_speculative_execution_mode("normal")

        self.verify_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            slot_mapping=slot_mapping,
            block_tables=block_tables,
            hidden_states=segment_outputs[-1],
            segment_outputs=segment_outputs,
        )
        self._verify_graph_pool = verify_graph_pool

    def _can_use_verify_cudagraph(self, num_tokens: int) -> bool:
        if not getattr(self.config, "verify_cuda_graph", False):
            return False
        kt_hybrid = getattr(self.config, "verify_cuda_graph_kt_hybrid", False)
        if kt_hybrid:
            if self._verify_segment_graph_enabled():
                if not getattr(self, "verify_kt_hybrid_segment_graphs", None):
                    return False
            elif not getattr(self, "verify_kt_hybrid_graphs", None):
                return False
        else:
            if not self.verify_prefix_graphs:
                return False
        context = get_context()
        if context.cu_seqlens_q is not None and context.cu_seqlens_q.numel() > 2:
            return False
        if context.block_tables is not None and self.verify_graph_vars:
            gv_bt = self.verify_graph_vars.get("block_tables")
            if gv_bt is not None and context.block_tables.shape[1] > gv_bt.shape[1]:
                return False
        return any(b >= num_tokens for b in self.verify_graph_bs)

    def _select_verify_bucket(self, num_tokens: int) -> int:
        for b in self.verify_graph_bs:
            if b >= num_tokens:
                return b
        return self.verify_graph_bs[-1]

    def _verify_graph_eager_gap(
        self,
        layer_idx: int,
        layer,
        selected_experts: torch.Tensor,
        routing_weights: torch.Tensor,
        runtime_meta_recorder,
    ) -> bool:
        """Run the non-captured verify cache-fill gap.

        Returns True when the suffix must fall back to the normal MoE path because
        some active experts could not be made resident in GPU slots.
        """
        mlp = layer.mlp
        profile = getattr(mlp, "_last_profile", None)
        if profile is None:
            profile = {}
            mlp._last_profile = profile

        # ── pre-transfer cache stats (mirrors eager MoE forward path) ──
        # When verify_cuda_graph is enabled, the normal MoE forward() is
        # bypassed by prefix graph replay + eager gap + GPU-only suffix.
        # Record pre-transfer miss/active counts here so that cache hit
        # rate and miss-per-layer metrics are comparable to the eager path.
        flat_sel = selected_experts.reshape(-1)
        total_active = float(flat_sel.numel())
        if total_active > 0:
            _, gpu_mask = mlp.expert_cache.remap_experts_to_slots(selected_experts)
            miss_count = int((~gpu_mask).sum().item())
            profile["pre_transfer_cache_miss_sum"] = float(miss_count)
            profile["pre_transfer_active_count_sum"] = total_active
            # Debug: check if prefetcher published experts are hits (NANOVLLM_DEBUG_PREFETCH_SUBMIT=1)
            if int(os.environ.get("NANOVLLM_DEBUG_PREFETCH_SUBMIT", "0")) > 0:
                pf_runtime = getattr(self, "prefetch_runtime", None)
                if pf_runtime is not None and hasattr(pf_runtime, "_recent_published"):
                    published_hit = 0
                    published_miss = 0
                    flat_mask = gpu_mask.reshape(-1)
                    for idx in range(flat_sel.numel()):
                        eid = int(flat_sel[idx].item())
                        key = (int(mlp.layer_idx), eid)
                        if key in pf_runtime._recent_published:
                            if bool(flat_mask[idx].item()):
                                published_hit += 1
                            else:
                                published_miss += 1
                    if published_hit + published_miss > 0:
                        self._profile["_dbg_published_hit"] = int(self._profile.get("_dbg_published_hit", 0)) + published_hit
                        self._profile["_dbg_published_miss"] = int(self._profile.get("_dbg_published_miss", 0)) + published_miss
        else:
            profile["pre_transfer_cache_miss_sum"] = 0.0
            profile["pre_transfer_active_count_sum"] = 0.0
        profile["moe_profile_count"] = 1.0
        # GPU-only suffix path has zero CPU routes; defaults are overwritten
        # when the eager fallback path calls MoE forward().
        for key in ("cpu_route_ratio_sum", "cpu_routes_sum",
                     "cpu_weight_mass_ratio_sum", "realized_cpu_expert_count_sum"):
            if key not in profile:
                profile[key] = 0.0

        if runtime_meta_recorder is not None:
            runtime_meta_recorder.record_layer(
                layer_idx=mlp.layer_idx,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
            )

        if mlp.spec_verify_miss_policy == "cache_fill_no_cpu":
            active_ids, miss_ids = collect_cache_fill_no_cpu_expert_ids(
                selected_experts=selected_experts,
                expert_cache=mlp.expert_cache,
                profile=profile,
            )
            profile["activated_expert_set_size_sum"] = float(len(active_ids))
            fill_result = apply_verify_cache_fill_no_cpu_policy_ids(
                layer_idx=mlp.layer_idx,
                active_expert_ids=active_ids,
                miss_expert_ids=miss_ids,
                expert_cache=mlp.expert_cache,
                step_id=0,
                cache_strategy=mlp.cache_strategy,
                profile=profile,
            )
            return fill_result.cpu_expert_count > 0

        if mlp.spec_verify_miss_policy == "cache_fill":
            fill_result = apply_verify_cache_fill_policy(
                layer_idx=mlp.layer_idx,
                selected_experts=selected_experts,
                routing_weights=routing_weights,
                expert_cache=mlp.expert_cache,
                step_id=0,
                profile=profile,
            )
            return fill_result.cpu_expert_count > 0

        return True

    def _run_verify_with_prefix_graph(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Execute verify forward using prefix CUDA graphs + eager gap + eager suffix."""
        from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock

        num_tokens = input_ids.numel()
        bucket = self._select_verify_bucket(num_tokens)
        _vg_debug = os.environ.get("NANOVLLM_VG_DEBUG", "")
        if _vg_debug:
            print(f"[VG_DEBUG] step_id={getattr(self, '_current_verify_prefetch_step_id', -1)} "
                  f"num_tokens={num_tokens} bucket={bucket} input_ids={input_ids.tolist()}",
                  flush=True)
        gv = self.verify_graph_vars
        context = get_context()

        gv["input_ids"][:num_tokens].copy_(input_ids)
        gv["positions"][:num_tokens].copy_(positions)
        if context.cu_seqlens_q is not None:
            n_seqs = context.cu_seqlens_q.numel()
            gv["cu_seqlens_q"][:n_seqs].copy_(context.cu_seqlens_q)
        if context.cu_seqlens_k is not None:
            n_seqs = context.cu_seqlens_k.numel()
            gv["cu_seqlens_k"][:n_seqs].copy_(context.cu_seqlens_k)
        gv["slot_mapping"].fill_(-1)
        if context.slot_mapping is not None:
            gv["slot_mapping"][:context.slot_mapping.numel()].copy_(context.slot_mapping)
        if context.block_tables is not None:
            bt = context.block_tables
            gv["block_tables"][:bt.shape[0], :bt.shape[1]].copy_(bt)

        n_seqs_actual = (context.cu_seqlens_q.numel() - 1) if context.cu_seqlens_q is not None else 1
        set_context(
            True,
            cu_seqlens_q=gv["cu_seqlens_q"][:n_seqs_actual + 1],
            cu_seqlens_k=gv["cu_seqlens_k"][:n_seqs_actual + 1],
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_k=context.max_seqlen_k,
            slot_mapping=gv["slot_mapping"][:bucket],
            block_tables=gv["block_tables"][:n_seqs_actual],
        )

        gv["hidden_states"][:num_tokens] = self.model.model.embed_tokens(gv["input_ids"][:num_tokens])

        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)

        def prefix_replay_fn(layer_idx, layer, hidden_states, position_ids, residual_buf,
                             selected_experts_buf, routing_weights_buf):
            key = (bucket, layer_idx)
            if key in self.verify_prefix_graphs:
                self.verify_prefix_graphs[key].replay()
                if self.profile_enabled and self.rank == 0:
                    self._profile["verify_prefix_graph_replay_count"] += 1
            else:
                h, se, rw = layer.forward_verify_prefix(
                    hidden_states[:num_tokens], position_ids[:num_tokens], residual_buf[:num_tokens],
                )
                selected_experts_buf[:num_tokens].copy_(se)
                routing_weights_buf[:num_tokens].copy_(rw)
                hidden_states[:num_tokens].copy_(h)
                if self.profile_enabled and self.rank == 0:
                    self._profile["verify_prefix_graph_fallback_count"] += 1

        def eager_gap_fn(layer_idx, layer, selected_experts_buf, routing_weights_buf):
            sel = selected_experts_buf[:num_tokens]
            rw = routing_weights_buf[:num_tokens]
            return self._verify_graph_eager_gap(
                layer_idx,
                layer,
                sel,
                rw,
                runtime_meta_recorder,
            )

        def suffix_fn(layer_idx, layer, hidden_states, selected_experts_buf,
                      routing_weights_buf, residual_buf, fallback):
            sel = selected_experts_buf[:num_tokens]
            rw = routing_weights_buf[:num_tokens]
            h = hidden_states[:num_tokens]
            res = residual_buf[:num_tokens]

            if not fallback:
                out = layer.forward_verify_suffix_gpu_only(h, sel, rw, res)
                hidden_states[:num_tokens] = out
            else:
                out = layer.mlp(h)
                hidden_states[:num_tokens] = res + out
            return hidden_states

        def dense_replay_fn(layer_idx, layer, hidden_states, position_ids):
            key = (bucket, layer_idx)
            if key in self.verify_dense_graphs:
                self.verify_dense_graphs[key].replay()
                if self.profile_enabled and self.rank == 0:
                    self._profile["verify_dense_graph_replay_count"] += 1
            else:
                hidden_states[:num_tokens] = layer(
                    hidden_states[:num_tokens], position_ids[:num_tokens],
                )
                if self.profile_enabled and self.rank == 0:
                    self._profile["verify_dense_graph_fallback_count"] += 1
            return hidden_states

        hidden = self.model.model.forward_verify_prefix_suffix(
            gv["hidden_states"],
            gv["positions"],
            gv["residual_buf"],
            gv["selected_experts_buf"],
            gv["routing_weights_buf"],
            prefix_replay_fn=prefix_replay_fn,
            eager_gap_fn=eager_gap_fn,
            suffix_fn=suffix_fn,
            dense_replay_fn=dense_replay_fn,
            apply_norm=True,
        )
        if self.profile_enabled and self.rank == 0:
            self._profile["verify_graph_call_count"] += 1
        return hidden[:num_tokens]

    def _run_verify_with_kt_hybrid_graph(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        step_id: int,
    ) -> torch.Tensor:
        """Execute verify forward using full-model CUDA graph with hybrid GPU + kt_direct."""
        num_tokens = input_ids.numel()
        bucket = self._select_verify_bucket(num_tokens)
        gv = self.verify_graph_vars
        context = get_context()

        gv["input_ids"][:num_tokens].copy_(input_ids)
        gv["positions"][:num_tokens].copy_(positions)
        if context.cu_seqlens_q is not None:
            n_seqs = context.cu_seqlens_q.numel()
            gv["cu_seqlens_q"][:n_seqs].copy_(context.cu_seqlens_q)
        if context.cu_seqlens_k is not None:
            n_seqs = context.cu_seqlens_k.numel()
            gv["cu_seqlens_k"][:n_seqs].copy_(context.cu_seqlens_k)
        gv["slot_mapping"].fill_(-1)
        if context.slot_mapping is not None:
            gv["slot_mapping"][:context.slot_mapping.numel()].copy_(context.slot_mapping)
        if context.block_tables is not None:
            bt = context.block_tables
            gv["block_tables"][:bt.shape[0], :bt.shape[1]].copy_(bt)

        n_seqs_actual = (context.cu_seqlens_q.numel() - 1) if context.cu_seqlens_q is not None else 1
        set_context(
            True,
            cu_seqlens_q=gv["cu_seqlens_q"][:n_seqs_actual + 1],
            cu_seqlens_k=gv["cu_seqlens_k"][:n_seqs_actual + 1],
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_k=context.max_seqlen_k,
            slot_mapping=gv["slot_mapping"][:bucket],
            block_tables=gv["block_tables"][:n_seqs_actual],
        )

        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        record_verify_metadata = (
            runtime_meta_recorder is not None
            and not self._skip_verify_metadata_offload()
        )
        max_bucket = max(self.verify_graph_bs)
        if record_verify_metadata:
            runtime_meta_recorder.arm(
                mode="verify_kt_hybrid",
                step_id=int(step_id),
                token_capacity=max_bucket,
                logical_token_count=num_tokens,
                execution_token_count=bucket,
            )

        graph = self.verify_kt_hybrid_graphs[bucket]
        graph.replay()
        segment_metadata_enqueued = self._enqueue_full_graph_verify_segment_metadata(
            step_id=int(step_id),
            token_capacity=max_bucket,
        )
        self._complete_full_graph_verify_round(
            metadata_enqueued=segment_metadata_enqueued,
            step_id=int(step_id),
        )
        legacy_op_event_profile = os.getenv(
            "NANOVLLM_VERIFY_OP_EVENT_TIMING", ""
        ).strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
        if legacy_op_event_profile:
            sync_t0 = perf_counter()
            ready = torch.cuda.Event(blocking=False)
            ready.record(torch.cuda.current_stream())
            ready.synchronize()
            sync_ms = (perf_counter() - sync_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_op_event_sync_count"] += 1.0
                    self._profile["verify_op_event_sync_ms"] += sync_ms
            self._collect_verify_op_event_timings(
                bucket=int(bucket),
                segment_id=-1,
                step_id=int(step_id),
                token_count=int(num_tokens),
            )
        elif self._latency_breakdown_enabled():
            self._latency_verify_op_pending.append(
                (
                    int(bucket),
                    (-1,),
                    int(step_id),
                    int(num_tokens),
                )
            )

        skip_sync_profile_readback = bool(
            os.getenv("NANOVLLM_VERIFY_SKIP_SYNC_METADATA_READBACK", "").strip()
        )
        sync_profile_readback = os.getenv(
            "NANOVLLM_VERIFY_SYNC_METADATA_PROFILE_READBACK",
            "",
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        if not record_verify_metadata:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_runtime_metadata_disabled_count"] += 1
        elif skip_sync_profile_readback:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_metadata_profile_readback_skipped_count"] = (
                        float(self._profile.get("verify_metadata_profile_readback_skipped_count", 0.0)) + 1.0
                    )
        elif not sync_profile_readback:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_metadata_profile_readback_async_default_count"] = (
                        float(self._profile.get("verify_metadata_profile_readback_async_default_count", 0.0)) + 1.0
                    )
        elif runtime_meta_recorder is not None:
            key = runtime_meta_recorder.active_key
            if key is not None:
                dev = runtime_meta_recorder.device_buffers.get(key)
                if dev is not None and "expert_status" in dev:
                    from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock
                    status_cpu = dev["expert_status"].cpu()
                    act_count_cpu = dev["activation_count"].cpu()
                    for decoder_layer in self.model.model.layers:
                        mlp = decoder_layer.mlp
                        if not isinstance(mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                            continue
                        lidx = mlp.layer_idx
                        s = status_cpu[lidx]
                        ac = act_count_cpu[lidx]
                        is_real_active = ac > 0
                        miss_routes = int(ac[s == 2].sum().item())
                        total_routes = int(ac.sum().item()) or int(num_tokens * mlp.num_selected)
                        miss_experts = int(((s == 2) & is_real_active).sum().item())
                        mlp._last_profile = {
                            "pre_transfer_cache_miss_sum": float(miss_routes),
                            "pre_transfer_active_count_sum": float(total_routes),
                            "moe_profile_count": 1.0,
                            "cpu_route_ratio_sum": float(miss_routes) / max(float(total_routes), 1.0),
                            "cpu_routes_sum": float(miss_routes),
                            "cpu_weight_mass_ratio_sum": 0.0,
                            "realized_cpu_expert_count_sum": float(miss_experts),
                            f"layer_{lidx}_realized_cpu_expert_count_sum": float(miss_experts),
                            f"layer_{lidx}_cpu_routes_sum": float(miss_routes),
                            f"layer_{lidx}_active_expert_count_sum": float(is_real_active.sum().item()),
                            f"layer_{lidx}_active_routes_sum": float(total_routes),
                            f"layer_{lidx}_moe_profile_count": 1.0,
                        }

        if self.profile_enabled and self.rank == 0:
            self._profile["verify_kt_hybrid_graph_replay_count"] = (
                float(self._profile.get("verify_kt_hybrid_graph_replay_count", 0.0)) + 1.0
            )
        return gv["hidden_states"][:num_tokens]

    def _enqueue_verify_segment_metadata(
        self,
        *,
        step_id: int,
        token_capacity: int,
        layer_start_idx: int,
        layer_end_idx: int,
        is_last_segment: bool,
    ) -> None:
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if prefetch_runtime is None or runtime_meta_recorder is None:
            return

        host_buffer_slot, _ = self._acquire_prefetch_host_buffer_slot(
            mode="verify_kt_hybrid",
            token_capacity=int(token_capacity),
        )
        if host_buffer_slot is None:
            return
        enqueue_t0 = perf_counter()
        handle = runtime_meta_recorder.offload_async(
            prefetch_runtime.metadata_stream,
            host_buffer_slot=host_buffer_slot,
            layer_start_idx=int(layer_start_idx),
            layer_end_idx=int(layer_end_idx),
        )
        enqueue_ms = (perf_counter() - enqueue_t0) * 1000.0
        if handle is None:
            return
        self._enqueue_prefetch_metadata(
            mode="verify_kt_hybrid",
            step_id=int(step_id),
            handle=handle,
            enqueue_ms=enqueue_ms,
            host_buffer_slot=host_buffer_slot,
            submit_after_phase=None,
            frontier_layer_idx=int(layer_end_idx) - 1,
            record_verify_consumed=bool(
                is_last_segment
                and getattr(
                    prefetch_runtime,
                    "_consumption_diagnostics_enabled",
                    False,
                )
                is True
            ),
        )
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_segment_metadata_enqueue_count"] = (
                    float(self._profile.get("verify_segment_metadata_enqueue_count", 0.0)) + 1.0
                )
                self._profile["verify_segment_metadata_enqueue_ms"] = (
                    float(self._profile.get("verify_segment_metadata_enqueue_ms", 0.0)) + enqueue_ms
                )
        if not getattr(self, "_prefetch_async_enabled", False):
            self._flush_pending_prefetch_metadata(block=False)

    def _enqueue_full_graph_verify_segment_metadata(
        self,
        *,
        step_id: int,
        token_capacity: int,
    ) -> bool:
        """Publish logical metadata segments after one full-model replay."""
        if not self._decoupled_verify_segments_enabled():
            return False
        if self._skip_verify_metadata_offload():
            return False
        if getattr(self, "prefetch_runtime", None) is None:
            return False
        if getattr(self, "runtime_meta_recorder", None) is None:
            return False
        if len(self._verify_segment_boundaries()) > 1:
            return False
        boundaries = self._verify_metadata_segment_boundaries()
        if len(boundaries) <= 1:
            return False
        for segment_idx, (layer_start, layer_end) in enumerate(boundaries):
            self._enqueue_verify_segment_metadata(
                step_id=int(step_id),
                token_capacity=int(token_capacity),
                layer_start_idx=int(layer_start),
                layer_end_idx=int(layer_end),
                is_last_segment=(segment_idx == len(boundaries) - 1),
            )
        self._verify_segment_metadata_enqueued_step_id = int(step_id)
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_full_graph_segment_metadata_count"] += 1.0
                self._profile["verify_full_graph_segment_metadata_segments"] += float(
                    len(boundaries)
                )
        return True

    @nvtx_range("nano:verify_segment_graph_total")
    def _run_verify_with_kt_hybrid_segment_graph(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        *,
        step_id: int,
    ) -> torch.Tensor:
        """Execute verify forward using per-segment CUDA graphs with inter-segment prefetching."""
        num_tokens = input_ids.numel()
        bucket = self._select_verify_bucket(num_tokens)
        graphs = self.verify_kt_hybrid_segment_graphs[bucket]
        boundaries = self.verify_kt_hybrid_segment_boundaries[bucket]
        gv = self.verify_graph_vars
        context = get_context()
        breakdown_sync = bool(os.getenv("NANOVLLM_VERIFY_BREAKDOWN_SYNC", "").strip())

        setup_t0 = perf_counter()
        gv["input_ids"][:num_tokens].copy_(input_ids)
        gv["positions"][:num_tokens].copy_(positions)
        if context.cu_seqlens_q is not None:
            n_seqs = context.cu_seqlens_q.numel()
            gv["cu_seqlens_q"][:n_seqs].copy_(context.cu_seqlens_q)
        if context.cu_seqlens_k is not None:
            n_seqs = context.cu_seqlens_k.numel()
            gv["cu_seqlens_k"][:n_seqs].copy_(context.cu_seqlens_k)
        gv["slot_mapping"].fill_(-1)
        if context.slot_mapping is not None:
            gv["slot_mapping"][:context.slot_mapping.numel()].copy_(context.slot_mapping)
        if context.block_tables is not None:
            bt = context.block_tables
            gv["block_tables"][:bt.shape[0], :bt.shape[1]].copy_(bt)

        n_seqs_actual = (context.cu_seqlens_q.numel() - 1) if context.cu_seqlens_q is not None else 1
        set_context(
            True,
            cu_seqlens_q=gv["cu_seqlens_q"][:n_seqs_actual + 1],
            cu_seqlens_k=gv["cu_seqlens_k"][:n_seqs_actual + 1],
            max_seqlen_q=context.max_seqlen_q,
            max_seqlen_k=context.max_seqlen_k,
            slot_mapping=gv["slot_mapping"][:bucket],
            block_tables=gv["block_tables"][:n_seqs_actual],
        )
        self._record_profile("verify_segment_graph_setup_enqueue_ms", perf_counter() - setup_t0)
        if breakdown_sync:
            setup_sync_t0 = perf_counter()
            torch.cuda.synchronize()
            self._record_profile("verify_segment_graph_setup_sync_ms", perf_counter() - setup_sync_t0)

        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        max_bucket = max(self.verify_graph_bs)
        step_id = int(step_id)
        deep_profile = bool(os.getenv("NANOVLLM_VERIFY_DEEP_PROFILE", "").strip())
        deep_profile_sync = bool(os.getenv("NANOVLLM_VERIFY_DEEP_PROFILE_SYNC", "").strip())
        op_event_profile = os.getenv("NANOVLLM_VERIFY_OP_EVENT_TIMING", "").strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
        latency_op_event_profile = self._latency_breakdown_enabled()
        # An explicit segmented config takes precedence over the legacy env.
        defer_segment_metadata = bool(getattr(
            self.config, "verify_defer_segment_metadata", True
        )) and os.getenv(
            "NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA",
            "1",
        ).strip().lower() not in {"0", "false", "no", "n", "off"}
        skip_sync_profile_readback = bool(
            os.getenv("NANOVLLM_VERIFY_SKIP_SYNC_METADATA_READBACK", "").strip()
        )
        sync_profile_readback = os.getenv(
            "NANOVLLM_VERIFY_SYNC_METADATA_PROFILE_READBACK",
            "",
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        record_verify_metadata = (
            runtime_meta_recorder is not None
            and not self._skip_verify_metadata_offload()
        )
        if record_verify_metadata:
            runtime_meta_recorder.arm(
                mode="verify_kt_hybrid",
                step_id=step_id,
                token_capacity=max_bucket,
                logical_token_count=num_tokens,
                execution_token_count=bucket,
            )

        num_segments = len(graphs)
        async_boundary_prefetch = (
            prefetch_runtime is not None
            and not self._dual_queue_prefetch_enabled()
            and not getattr(self.config, "predictive_next_segment", False)
            and self._verify_boundary_prefetch_async_enabled()
            and getattr(self, "_verify_boundary_worker_queue", None) is not None
        )
        dual_queue_submit_after_replay = (
            prefetch_runtime is not None
            and self._dual_queue_verify_submit_after_replay_enabled()
        )
        for seg_idx, (graph, (layer_start, layer_end)) in enumerate(
            zip(graphs, boundaries, strict=True)
        ):
            prefetch_hook_t0 = perf_counter()
            if prefetch_runtime is not None:
                self._nvtx_push(
                    f"nano:verify_segment_prefetch_start:{seg_idx}:"
                    f"{layer_start}-{layer_end}"
                )
                try:
                    with self._prefetch_runtime_lock:
                        if self._dual_queue_prefetch_enabled():
                            prefetch_runtime.on_verify_segment_start(
                                step_id=step_id,
                                segment_id=seg_idx,
                                boundaries=boundaries,
                            )
                            next_seg = (seg_idx + 1) % num_segments
                            next_start, next_end = boundaries[next_seg]
                            if not dual_queue_submit_after_replay:
                                prefetch_runtime.submit_verify_segment_prefetch(
                                    step_id=step_id,
                                    target_layer_start=int(next_start),
                                    target_layer_end=int(next_end),
                                    target_segment_id=next_seg,
                                )
                        else:
                            on_verify_layer_start = getattr(prefetch_runtime, "on_verify_layer_start", None)
                            if on_verify_layer_start is not None:
                                for layer_idx in range(int(layer_start), int(layer_end)):
                                    on_verify_layer_start(layer_idx)
                            if getattr(self.config, "predictive_target_wait", False):
                                prefetch_runtime.publish_direct_active_ready(
                                    step_id=step_id, wait_for_layer_range=(int(layer_start), int(layer_end)))
                            else:
                                prefetch_runtime.publish_direct_active_ready(step_id=step_id)
                            if getattr(self.config, "predictive_next_segment", False):
                                prepare = getattr(prefetch_runtime, "prepare_segment_prefetch", None)
                                if prepare is not None and (getattr(self.config, "predictive_segment_fence", False)
                                                            or getattr(self.config, "predictive_dynamic_budget", False)):
                                    prepare("verify", seg_idx, bucket)
                                next_start, next_end = boundaries[(seg_idx + 1) % num_segments]
                                if not getattr(self.config, "predictive_verify_submit_after_replay", False):
                                    prefetch_runtime.submit_verify_segment_prefetch(
                                        step_id=step_id, target_layer_start=int(next_start),
                                        target_layer_end=int(next_end),
                                        visible_budget_ms=float(self.config.verify_prefetch_visible_budget_ms),
                                    )
                            if async_boundary_prefetch:
                                next_seg = (seg_idx + 1) % num_segments
                                next_start, next_end = boundaries[next_seg]
                                self._enqueue_verify_boundary_prefetch(
                                    step_id=step_id,
                                    target_layer_start=int(next_start),
                                    target_layer_end=int(next_end),
                                    target_segment_id=int(next_seg),
                                )
                finally:
                    self._nvtx_pop()
            prefetch_hook_ms = (perf_counter() - prefetch_hook_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_segment_prefetch_hook_ms"] += prefetch_hook_ms
                    self._profile[f"verify_segment_{seg_idx}_prefetch_hook_ms"] += prefetch_hook_ms

            self._prefetch_cost_timing_bucket = bucket
            timing_start = self._start_dual_queue_segment_timing()
            replay_enqueue_t0 = perf_counter()
            self._nvtx_push(
                f"nano:verify_segment_graph_replay:{seg_idx}:"
                f"{layer_start}-{layer_end}"
            )
            try:
                if deep_profile:
                    from torch.profiler import record_function
                    with record_function(f"nanovllm::verify.segment_{seg_idx}.graph_replay_enqueue"):
                        graph.replay()
                else:
                    graph.replay()
            finally:
                self._nvtx_pop()
            replay_enqueue_ms = (perf_counter() - replay_enqueue_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_segment_graph_replay_enqueue_count"] = (
                        float(self._profile.get("verify_segment_graph_replay_enqueue_count", 0.0)) + 1.0
                    )
                    self._profile["verify_segment_graph_replay_enqueue_ms"] = (
                        float(self._profile.get("verify_segment_graph_replay_enqueue_ms", 0.0)) + replay_enqueue_ms
                    )
                    self._profile[f"verify_segment_{seg_idx}_graph_replay_enqueue_ms"] += replay_enqueue_ms
            if not op_event_profile and (deep_profile_sync or breakdown_sync):
                sync_t0 = perf_counter()
                torch.cuda.synchronize()
                sync_ms = (perf_counter() - sync_t0) * 1000.0
                if self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["verify_segment_graph_replay_sync_count"] = (
                            float(self._profile.get("verify_segment_graph_replay_sync_count", 0.0)) + 1.0
                        )
                        self._profile["verify_segment_graph_replay_sync_ms"] = (
                            float(self._profile.get("verify_segment_graph_replay_sync_ms", 0.0)) + sync_ms
                        )
                        self._profile[f"verify_segment_{seg_idx}_graph_replay_sync_ms"] += sync_ms
            self._end_dual_queue_segment_timing("verify", seg_idx, timing_start)

            if prefetch_runtime is not None and getattr(self.config, "predictive_verify_submit_after_replay", False):
                next_start, next_end = boundaries[(seg_idx + 1) % num_segments]
                with self._prefetch_runtime_lock:
                    prefetch_runtime.submit_verify_segment_prefetch(
                        step_id=step_id, target_layer_start=int(next_start),
                        target_layer_end=int(next_end),
                        visible_budget_ms=float(self.config.verify_prefetch_visible_budget_ms),
                    )

            if dual_queue_submit_after_replay:
                next_seg = (seg_idx + 1) % num_segments
                next_start, next_end = boundaries[next_seg]
                self._nvtx_push(
                    "nano:verify_segment_prefetch_submit_after_replay:"
                    f"{seg_idx}:{next_start}-{next_end}"
                )
                try:
                    with self._prefetch_runtime_lock:
                        submit_t0 = perf_counter()
                        prefetch_runtime.submit_verify_segment_prefetch(
                            step_id=step_id,
                            target_layer_start=int(next_start),
                            target_layer_end=int(next_end),
                            target_segment_id=next_seg,
                        )
                        submit_ms = (perf_counter() - submit_t0) * 1000.0
                    if self.profile_enabled and self.rank == 0:
                        with self._prefetch_profile_lock:
                            self._profile[
                                "verify_segment_prefetch_submit_after_replay_ms"
                            ] += submit_ms
                finally:
                    self._nvtx_pop()

            is_last = seg_idx == num_segments - 1
            if record_verify_metadata and not defer_segment_metadata:
                self._nvtx_push(
                    f"nano:verify_segment_metadata:{seg_idx}:"
                    f"{layer_start}-{layer_end}"
                )
                try:
                    self._enqueue_verify_segment_metadata(
                        step_id=step_id,
                        token_capacity=max_bucket,
                        layer_start_idx=int(layer_start),
                        layer_end_idx=int(layer_end),
                        is_last_segment=is_last,
                    )
                finally:
                    self._nvtx_pop()
            boundary_submit_t0 = perf_counter()
            if (
                prefetch_runtime is not None
                and not self._dual_queue_prefetch_enabled()
                and not async_boundary_prefetch
                and not getattr(self.config, "predictive_next_segment", False)
            ):
                next_seg = (seg_idx + 1) % num_segments
                next_start = boundaries[next_seg][0]
                next_end = boundaries[next_seg][1]
                with self._prefetch_runtime_lock:
                    prefetch_runtime.submit_verify_segment_prefetch(
                        step_id=step_id,
                        target_layer_start=int(next_start),
                        target_layer_end=int(next_end),
                        visible_budget_ms=float(getattr(
                            self.config, "verify_prefetch_visible_budget_ms", 12.0)),
                    )
            boundary_submit_ms = (perf_counter() - boundary_submit_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_segment_boundary_submit_ms"] += boundary_submit_ms
                    self._profile[f"verify_segment_{seg_idx}_boundary_submit_ms"] += boundary_submit_ms
            self._poll_dual_queue_segment_timings(block=False)

        if op_event_profile:
            sync_t0 = perf_counter()
            ready = torch.cuda.Event(blocking=False)
            ready.record(torch.cuda.current_stream())
            ready.synchronize()
            sync_ms = (perf_counter() - sync_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_op_event_sync_count"] += 1.0
                    self._profile["verify_op_event_sync_ms"] += sync_ms
            for seg_idx in range(num_segments):
                self._collect_verify_op_event_timings(
                    bucket=int(bucket),
                    segment_id=int(seg_idx),
                    step_id=int(step_id),
                    token_count=int(num_tokens),
                )
        elif latency_op_event_profile:
            self._latency_verify_op_pending.append(
                (
                    int(bucket),
                    tuple(range(num_segments)),
                    int(step_id),
                    int(num_tokens),
                )
            )

        if async_boundary_prefetch:
            self._wait_for_verify_boundary_prefetch_drain()

        if record_verify_metadata and defer_segment_metadata:
            metadata_t0 = perf_counter()
            self._enqueue_verify_segment_metadata(
                step_id=step_id,
                token_capacity=max_bucket,
                layer_start_idx=0,
                layer_end_idx=int(boundaries[-1][1]) if boundaries else 0,
                is_last_segment=True,
            )
            self._record_profile("verify_deferred_segment_metadata_enqueue_total_ms", perf_counter() - metadata_t0)

        if self._dual_queue_prefetch_enabled() and prefetch_runtime is not None:
            with self._prefetch_runtime_lock:
                prefetch_runtime.complete_verify_round(step_id=step_id)

        if not record_verify_metadata:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_runtime_metadata_disabled_count"] += 1
        elif skip_sync_profile_readback:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_metadata_profile_readback_skipped_count"] = (
                        float(self._profile.get("verify_metadata_profile_readback_skipped_count", 0.0)) + 1.0
                    )
        elif not sync_profile_readback:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["verify_metadata_profile_readback_async_default_count"] = (
                        float(self._profile.get("verify_metadata_profile_readback_async_default_count", 0.0)) + 1.0
                    )
        elif runtime_meta_recorder is not None:
            key = runtime_meta_recorder.active_key
            if key is not None:
                dev = runtime_meta_recorder.device_buffers.get(key)
                if dev is not None and "expert_status" in dev:
                    from nanovllm.models.qwen3_moe import Qwen3MoeHeterogeneousSparseMoeBlock
                    if deep_profile:
                        from torch.profiler import record_function
                    status_t0 = perf_counter()
                    if deep_profile:
                        with record_function("nanovllm::verify.metadata_status_cpu"):
                            status_cpu = dev["expert_status"].cpu()
                    else:
                        status_cpu = dev["expert_status"].cpu()
                    self._record_profile("verify_metadata_status_cpu_ms", perf_counter() - status_t0)

                    act_t0 = perf_counter()
                    if deep_profile:
                        with record_function("nanovllm::verify.metadata_activation_cpu"):
                            act_count_cpu = dev["activation_count"].cpu()
                    else:
                        act_count_cpu = dev["activation_count"].cpu()
                    self._record_profile("verify_metadata_activation_cpu_ms", perf_counter() - act_t0)

                    loop_t0 = perf_counter()
                    if deep_profile:
                        profile_loop_ctx = record_function("nanovllm::verify.metadata_profile_loop")
                    else:
                        profile_loop_ctx = None
                    if profile_loop_ctx is not None:
                        profile_loop_ctx.__enter__()
                    for decoder_layer in self.model.model.layers:
                        mlp = decoder_layer.mlp
                        if not isinstance(mlp, Qwen3MoeHeterogeneousSparseMoeBlock):
                            continue
                        lidx = mlp.layer_idx
                        s = status_cpu[lidx]
                        ac = act_count_cpu[lidx]
                        is_real_active = ac > 0
                        miss_routes = int(ac[s == 2].sum().item())
                        total_routes = int(ac.sum().item()) or int(num_tokens * mlp.num_selected)
                        miss_experts = int(((s == 2) & is_real_active).sum().item())
                        mlp._last_profile = {
                            "pre_transfer_cache_miss_sum": float(miss_routes),
                            "pre_transfer_active_count_sum": float(total_routes),
                            "moe_profile_count": 1.0,
                            "cpu_route_ratio_sum": float(miss_routes) / max(float(total_routes), 1.0),
                            "cpu_routes_sum": float(miss_routes),
                            "cpu_weight_mass_ratio_sum": 0.0,
                            "realized_cpu_expert_count_sum": float(miss_experts),
                            f"layer_{lidx}_realized_cpu_expert_count_sum": float(miss_experts),
                            f"layer_{lidx}_cpu_routes_sum": float(miss_routes),
                            f"layer_{lidx}_active_expert_count_sum": float(is_real_active.sum().item()),
                            f"layer_{lidx}_active_routes_sum": float(total_routes),
                            f"layer_{lidx}_moe_profile_count": 1.0,
                        }
                    if profile_loop_ctx is not None:
                        profile_loop_ctx.__exit__(None, None, None)
                    self._record_profile("verify_metadata_profile_loop_ms", perf_counter() - loop_t0)
                    if self.profile_enabled and self.rank == 0:
                        with self._prefetch_profile_lock:
                            self._profile["verify_metadata_profile_readback_count"] = (
                                float(self._profile.get("verify_metadata_profile_readback_count", 0.0)) + 1.0
                            )

        if self.profile_enabled and self.rank == 0:
            self._profile["verify_kt_hybrid_segment_graph_replay_count"] = (
                float(self._profile.get("verify_kt_hybrid_segment_graph_replay_count", 0.0)) + 1.0
            )
        return gv["hidden_states"][:num_tokens]
