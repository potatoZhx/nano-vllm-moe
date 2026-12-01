"""Draft-phase CUDA graph capture and replay (mixin for ModelRunner).

Extracted verbatim from engine/model_runner.py in the 2026-08 structural
refactor: flat draft-step graphs, segment graphs with tail replay, draft CPU
graph gating, and draft segment metadata enqueueing.
"""
from time import perf_counter

import torch

from nanovllm.engine.profiling import nvtx_range

from nanovllm.utils.context import set_context, get_context, reset_context


import os
class DraftGraphMixin:
    def _replay_draft_graph(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        if self._can_use_draft_segment_graph(input_ids.size(0)):
            return self._replay_draft_segment_graph(input_ids, positions)

        bs = input_ids.size(0)
        context = get_context()
        graph = self.draft_graphs[next(x for x in self.draft_graph_bs if x >= bs)]
        graph_vars = self.draft_graph_vars
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"].zero_()
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
        if self.profile_enabled and self.rank == 0:
            replay_t0 = perf_counter()
            graph.replay()
            if getattr(self, "profile_cuda_sync", True) and torch.cuda.is_available():
                torch.cuda.synchronize()
            replay_ms = (perf_counter() - replay_t0) * 1000.0
            self._profile["graph_replay_count"] += 1
            self._profile["graph_hit_count"] += 1
            self._profile["draft_graph_replay_count"] += 1
            self._profile["draft_graph_replay_ms"] += replay_ms
        else:
            graph.replay()
        return self.model.compute_logits(graph_vars["outputs"][:bs])

    def _can_use_draft_segment_graph(self, bs: int) -> bool:
        if not self._draft_segment_graph_enabled():
            return False
        if bs > getattr(getattr(self, "config", None), "draft_cuda_graph_max_bs", 512):
            return False
        graphs = getattr(self, "draft_segment_graphs", None)
        if not graphs:
            return False
        return any(bucket >= bs for bucket in self.draft_graph_bs)

    def _enqueue_draft_segment_metadata(
        self,
        *,
        step_id: int,
        token_capacity: int,
        layer_start_idx: int,
        layer_end_idx: int,
    ) -> None:
        defer_segment_metadata = os.getenv(
            "NANOVLLM_DRAFT_DEFER_SEGMENT_METADATA",
            "",
        ).strip().lower() in {"1", "true", "yes", "y", "on"}
        if defer_segment_metadata:
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["draft_segment_metadata_deferred_count"] += 1
            return

        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if prefetch_runtime is None or runtime_meta_recorder is None:
            return

        host_buffer_slot, _ = self._acquire_prefetch_host_buffer_slot(
            mode="draft",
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
        frontier = int(layer_end_idx) - 1
        self._enqueue_prefetch_metadata(
            mode="draft",
            step_id=int(step_id),
            handle=handle,
            enqueue_ms=enqueue_ms,
            host_buffer_slot=host_buffer_slot,
            submit_after_phase="after_draft_segment",
            frontier_layer_idx=frontier,
            record_model_free_route=bool(
                getattr(self, "_draft_acceptance_for_call", True)
                and getattr(
                    self.config,
                    "acceptance_model_free_route_discount",
                    True,
                )
                and str(
                    getattr(
                        self.config,
                        "acceptance_model_free_route_source",
                        "overlap",
                    )
                )
                == "runtime_cache"
            ),
        )
        self._draft_segment_metadata_enqueued_step_id = int(step_id)
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["draft_segment_metadata_enqueue_count"] += 1
                self._profile["draft_segment_metadata_enqueue_ms"] += enqueue_ms
                self._profile["draft_segment_frontier_sum"] += frontier
        if not getattr(self, "_prefetch_async_enabled", False):
            self._flush_pending_prefetch_metadata(block=True)

    @nvtx_range("nano:draft_segment_graph_total")
    def _replay_draft_segment_graph(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        from nanovllm.utils.verify_op_events import draft_op_event_enabled

        bs = input_ids.size(0)
        context = get_context()
        bucket = next(x for x in self.draft_graph_bs if x >= bs)
        graphs = self.draft_segment_graphs[bucket]
        boundaries = self.draft_segment_boundaries[bucket]
        graph_vars = self.draft_segment_graph_vars
        graph_vars["input_ids"][:bs] = input_ids
        graph_vars["positions"][:bs] = positions
        graph_vars["slot_mapping"].fill_(-1)
        graph_vars["slot_mapping"][:bs] = context.slot_mapping
        graph_vars["context_lens"].zero_()
        graph_vars["context_lens"][:bs] = context.context_lens
        graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables

        replay_t0 = perf_counter()
        step_id = int(getattr(self, "_active_draft_prefetch_step_id", -1))
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        dual_queue = self._dual_queue_prefetch_enabled()
        op_event_profile = draft_op_event_enabled()
        for segment_id, (graph, (layer_start, layer_end)) in enumerate(
            zip(graphs, boundaries, strict=True)
        ):
            if dual_queue and prefetch_runtime is not None:
                self._nvtx_push(f"nano:draft_segment_prefetch_start:{segment_id}")
                try:
                    with self._prefetch_runtime_lock:
                        prefetch_runtime.on_draft_segment_start(
                            step_id=step_id,
                            segment_id=segment_id,
                            boundaries=boundaries,
                        )
                finally:
                    self._nvtx_pop()
            elif prefetch_runtime is not None:
                # Deferred weights stay in staging until this compute-stream
                # boundary. Copy + LUT publication precede the next graph.
                lock_t0 = perf_counter()
                with self._prefetch_runtime_lock:
                    lock_acquired = perf_counter()
                    if getattr(self.config, "predictive_target_wait", False):
                        prefetch_runtime.publish_direct_active_ready(
                            step_id=step_id, wait_for_layer_range=(int(layer_start), int(layer_end)))
                    else:
                        prefetch_runtime.publish_direct_active_ready(step_id=step_id)
                    if getattr(self.config, "predictive_next_segment", False):
                        prepare = getattr(prefetch_runtime, "prepare_segment_prefetch", None)
                        if prepare is not None and (getattr(self.config, "predictive_segment_fence", False)
                                                    or getattr(self.config, "predictive_dynamic_budget", False)):
                            prepare("draft", segment_id, bucket)
                        prefetch_runtime.submit_draft_segment_indexed_prefetch(
                            step_id=step_id, phase="draft_segment_start",
                            frontier_layer_idx=int(layer_end) - 1,
                            visible_budget_ms=float(self.config.draft_prefetch_visible_budget_ms),
                        )
                if self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["draft_boundary_runtime_lock_wait_ms"] += (lock_acquired-lock_t0)*1000
            self._prefetch_cost_timing_bucket = bucket
            timing_start = self._start_dual_queue_segment_timing()
            segment_t0 = perf_counter()
            self._nvtx_push(
                f"nano:draft_segment_graph_replay:{segment_id}:"
                f"{layer_start}-{layer_end}"
            )
            try:
                graph.replay()
            finally:
                self._nvtx_pop()
            self._end_dual_queue_segment_timing("draft", segment_id, timing_start)
            segment_enqueue_ms = (perf_counter() - segment_t0) * 1000.0
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["draft_segment_graph_replay_count"] += 1
                    self._profile["draft_segment_graph_replay_enqueue_ms"] += segment_enqueue_ms
            if op_event_profile:
                sync_t0 = perf_counter()
                torch.cuda.synchronize()
                sync_ms = (perf_counter() - sync_t0) * 1000.0
                if self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["draft_op_event_sync_count"] += 1.0
                        self._profile["draft_op_event_sync_ms"] += sync_ms
                self._collect_draft_op_event_timings(
                    bucket=int(bucket),
                    segment_id=int(segment_id),
                    step_id=int(step_id),
                    token_count=int(bs),
                )
            if step_id >= 0:
                self._nvtx_push(
                    f"nano:draft_segment_metadata:{segment_id}:"
                    f"{layer_start}-{layer_end}"
                )
                try:
                    self._enqueue_draft_segment_metadata(
                        step_id=step_id,
                        token_capacity=int(bucket),
                        layer_start_idx=int(layer_start),
                        layer_end_idx=int(layer_end),
                    )
                finally:
                    self._nvtx_pop()
            self._poll_dual_queue_segment_timings(block=False)

        if self.profile_enabled and self.rank == 0:
            if getattr(self, "profile_cuda_sync", True) and torch.cuda.is_available():
                torch.cuda.synchronize()
            replay_ms = (perf_counter() - replay_t0) * 1000.0
            self._profile["graph_replay_count"] += 1
            self._profile["graph_hit_count"] += 1
            self._profile["draft_graph_replay_count"] += 1
            self._profile["draft_graph_replay_ms"] += replay_ms
            self._profile["draft_segment_graph_replay_ms"] += replay_ms

        final_hidden = graph_vars["outputs"][:bs]
        tail_timing = self._start_latency_cuda_timing()
        extractor = getattr(self, "_acceptance_extractor", None)
        if not bool(getattr(self, "_draft_acceptance_for_call", True)):
            extractor = None
        if extractor is not None:
            tail_graph = getattr(self, "draft_tail_graphs", {}).get(bucket)
            if tail_graph is not None:
                # Eager LM head -> eager token_features (stays on GPU) -> replay the
                # captured tail graph (route/history/predictor) -> alpha_buf/state_out.
                self._nvtx_push("nano:draft_lm_head")
                try:
                    logits = self.model.compute_logits(final_hidden)
                finally:
                    self._nvtx_pop()
                if bool(getattr(extractor, "consume_sampler_entropy", False)):
                    # The model-free estimator reuses the distribution that the
                    # sampler must compute anyway.  ModelRunner replays this
                    # tail after launching sampling and before its existing D2H
                    # token sync.
                    self._finish_latency_cuda_timing(
                        "draft_tail", tail_timing
                    )
                    return logits
                extractor.set_token_features_from_logits(logits)
                self._nvtx_push("nano:draft_acceptance_tail_graph")
                try:
                    tail_graph.replay()
                finally:
                    self._nvtx_pop()
                self._pending_acceptance = True
                self._finish_latency_cuda_timing(
                    "draft_tail", tail_timing
                )
                return logits
        self._nvtx_push("nano:draft_lm_head")
        try:
            logits = self.model.compute_logits(final_hidden)
        finally:
            self._nvtx_pop()
        self._finish_latency_cuda_timing("draft_tail", tail_timing)
        return logits

    def _complete_deferred_draft_acceptance(
        self,
        token_count: int,
        entropy: torch.Tensor,
    ) -> bool:
        """Replay a model-free tail using entropy produced by ``Sampler``."""
        extractor = getattr(self, "_acceptance_extractor", None)
        if not bool(getattr(extractor, "consume_sampler_entropy", False)):
            return False
        if not self._can_use_draft_segment_graph(int(token_count)):
            return False
        bucket = next(x for x in self.draft_graph_bs if x >= int(token_count))
        tail_graph = getattr(self, "draft_tail_graphs", {}).get(bucket)
        if tail_graph is None:
            return False
        extractor.set_entropy_from_sampler(entropy)
        self._nvtx_push("nano:draft_acceptance_tail_graph")
        try:
            tail_graph.replay()
        finally:
            self._nvtx_pop()
        self._pending_acceptance = True
        return True

    def _can_use_draft_cudagraph(self, bs: int) -> bool:
        if not getattr(self.config, "draft_cuda_graph_enabled", True):
            return False
        if getattr(self, "enforce_eager", False):
            return False
        if getattr(self.config, "draft_top_c", 0) != 0 and not self._can_use_draft_cpu_cudagraph():
            return False
        if bs > getattr(self.config, "draft_cuda_graph_max_bs", 512):
            return False
        if self._can_use_draft_segment_graph(bs):
            return True
        if not hasattr(self, "draft_graphs") or not self.draft_graphs:
            return False
        return any(bucket >= bs for bucket in self.draft_graph_bs)

    def _can_use_draft_cpu_cudagraph(self) -> bool:
        return (
            getattr(self.config, "draft_top_c", 0) > 0
            and getattr(self.config, "draft_cuda_graph_cpu_backend", "none") in {"fused", "fused_sync"}
            and getattr(self.config, "cpu_expert_backend", "torch") == "fused"
            and bool(getattr(self.config, "cpu_expert_execution_enabled", False))
        )


    @torch.inference_mode()
    def capture_draft_cudagraph(self):
        self.draft_graphs = {}
        self.draft_segment_graphs = {}
        self.draft_segment_boundaries = {}
        self.draft_segment_graph_vars = {}
        self.draft_tail_graphs = {}
        self.draft_graph_pool = None
        self.draft_graph_bs = []

        if not getattr(self.config, "draft_cuda_graph_enabled", True):
            return
        draft_cpu_graph = self._can_use_draft_cpu_cudagraph()
        if getattr(self.config, "draft_top_c", 0) != 0 and not draft_cpu_graph:
            # Default graph-safe subset: top_c>0 requires an explicit CPU graph bridge.
            return

        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, getattr(config, "draft_cuda_graph_max_bs", 512))
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)

        bucket_steps = sorted(set(int(x) for x in getattr(config, "draft_cuda_graph_bucket_steps", [1, 2, 4, 8]) if int(x) >= 1))
        self.draft_graph_bs = [x for x in bucket_steps if x <= max_bs]
        if max_bs >= 16:
            self.draft_graph_bs += list(range(16, max_bs + 1, 16))
        self.draft_graph_bs = sorted(set(self.draft_graph_bs))
        if self.draft_graph_bs and self.draft_graph_bs[-1] < max_bs:
            self.draft_graph_bs.append(max_bs)

        if not self.draft_graph_bs:
            return

        # DraftReroutePolicy.forward is compiled once at the Python code-object
        # level, while its lifted slot_to_expert_lut buffer is specialized for
        # every distinct per-layer slot width and every captured batch shape.
        # CUDA graph capture temporarily turns a Dynamo cache-limit fallback
        # into a hard error.  Batch-one happens to fit under PyTorch's default
        # limit of eight variants; true batches do not (for example, three
        # graph shapes x six slot widths on the 7.5% placement).  These are
        # intentional bounded specializations, so size the cache from the
        # shapes that this runner is about to capture.
        if getattr(self.config, "draft_reroute_policy", "round_robin") != "round_robin":
            slot_widths = {
                int(getattr(layer_cache, "num_slots", 0))
                for layer_cache in getattr(self, "layer_caches", {}).values()
                if int(getattr(layer_cache, "num_slots", 0)) > 0
            }
            expected_variants = len(self.draft_graph_bs) * max(1, len(slot_widths))
            required_limit = max(64, expected_variants + 8)
            torch._dynamo.config.recompile_limit = max(
                int(torch._dynamo.config.recompile_limit),
                required_limit,
            )
            torch._dynamo.config.accumulated_recompile_limit = max(
                int(torch._dynamo.config.accumulated_recompile_limit),
                required_limit * 4,
            )

        if self._draft_segment_graph_enabled():
            self._capture_draft_segment_cudagraph(
                input_ids=input_ids,
                positions=positions,
                slot_mapping=slot_mapping,
                context_lens=context_lens,
                block_tables=block_tables,
                outputs=outputs,
            )
            return

        self._set_speculative_execution_mode("draft")
        if hasattr(self.model, "set_draft_cpu_graph_mode"):
            self.model.set_draft_cpu_graph_mode(draft_cpu_graph)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        try:
            for bs in reversed(self.draft_graph_bs):
                graph = torch.cuda.CUDAGraph()
                set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
                if runtime_meta_recorder is not None:
                    runtime_meta_recorder.arm(
                        mode="draft",
                        step_id=-1,
                        token_capacity=bs,
                        logical_token_count=bs,
                    )
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                if draft_cpu_graph:
                    torch.cuda.synchronize()
                    if hasattr(self.model, "check_draft_cpu_graph_errors"):
                        self.model.check_draft_cpu_graph_errors()
                with torch.cuda.graph(graph, self.draft_graph_pool):
                    outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
                if self.draft_graph_pool is None:
                    self.draft_graph_pool = graph.pool()
                self.draft_graphs[bs] = graph
                torch.cuda.synchronize()
                if hasattr(self.model, "check_draft_cpu_graph_errors"):
                    self.model.check_draft_cpu_graph_errors()
                if runtime_meta_recorder is not None:
                    runtime_meta_recorder.reset()
                reset_context()
        finally:
            if hasattr(self.model, "set_draft_cpu_graph_mode"):
                self.model.set_draft_cpu_graph_mode(False)
            self._set_speculative_execution_mode("normal")

        self.draft_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )

    def _capture_draft_segment_cudagraph(
        self,
        *,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        slot_mapping: torch.Tensor,
        context_lens: torch.Tensor,
        block_tables: torch.Tensor,
        outputs: torch.Tensor,
    ) -> None:
        boundaries = self._draft_segment_boundaries()
        if not boundaries:
            return

        hidden_size = int(getattr(self.config.hf_config, "hidden_size"))
        segment_outputs = [
            torch.zeros(input_ids.size(0), hidden_size, dtype=outputs.dtype, device=outputs.device)
            for _ in boundaries
        ]
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        draft_cpu_graph = self._can_use_draft_cpu_cudagraph()
        from nanovllm.utils.verify_op_events import verify_op_capture_context

        self._set_speculative_execution_mode("draft")
        if hasattr(self.model, "set_draft_cpu_graph_mode"):
            self.model.set_draft_cpu_graph_mode(draft_cpu_graph)
        try:
            for bs in reversed(self.draft_graph_bs):
                graphs = []
                set_context(
                    False,
                    slot_mapping=slot_mapping[:bs],
                    context_lens=context_lens[:bs],
                    block_tables=block_tables[:bs],
                )
                if runtime_meta_recorder is not None:
                    runtime_meta_recorder.arm(
                        mode="draft",
                        step_id=-1,
                        token_capacity=bs,
                        logical_token_count=bs,
                    )
                for segment_idx, (layer_start, layer_end) in enumerate(boundaries):
                    graph = torch.cuda.CUDAGraph()
                    apply_norm = int(layer_end) >= int(getattr(self.config.hf_config, "num_hidden_layers"))
                    if segment_idx == 0:
                        segment_outputs[segment_idx][:bs] = self.model.forward_draft_segment(
                            input_ids[:bs],
                            None,
                            positions[:bs],
                            start_layer=int(layer_start),
                            end_layer=int(layer_end),
                            apply_norm=apply_norm,
                        )
                    else:
                        segment_outputs[segment_idx][:bs] = self.model.forward_draft_segment(
                            None,
                            segment_outputs[segment_idx - 1][:bs],
                            positions[:bs],
                            start_layer=int(layer_start),
                            end_layer=int(layer_end),
                            apply_norm=apply_norm,
                        )
                    if draft_cpu_graph:
                        torch.cuda.synchronize()
                        if hasattr(self.model, "check_draft_cpu_graph_errors"):
                            self.model.check_draft_cpu_graph_errors()
                    with verify_op_capture_context(bs, segment_idx, phase="draft"):
                        with torch.cuda.graph(graph, self.draft_graph_pool):
                            if segment_idx == 0:
                                segment_outputs[segment_idx][:bs] = self.model.forward_draft_segment(
                                    input_ids[:bs],
                                    None,
                                    positions[:bs],
                                    start_layer=int(layer_start),
                                    end_layer=int(layer_end),
                                    apply_norm=apply_norm,
                                )
                            else:
                                segment_outputs[segment_idx][:bs] = self.model.forward_draft_segment(
                                    None,
                                    segment_outputs[segment_idx - 1][:bs],
                                    positions[:bs],
                                    start_layer=int(layer_start),
                                    end_layer=int(layer_end),
                                    apply_norm=apply_norm,
                                )
                    if self.draft_graph_pool is None:
                        self.draft_graph_pool = graph.pool()
                    graphs.append(graph)
                self.draft_segment_graphs[bs] = graphs
                self.draft_segment_boundaries[bs] = list(boundaries)
                torch.cuda.synchronize()
                if hasattr(self.model, "check_draft_cpu_graph_errors"):
                    self.model.check_draft_cpu_graph_errors()
                # Acceptance-predictor tail graph: LM head stays eager, but the
                # route/token/history feature math + predictor MLP are captured.
                # The per-layer routing buffers were just filled by the (captured)
                # segment forward above, so they hold valid contents to record over.
                extractor = getattr(self, "_acceptance_extractor", None)
                if extractor is not None:
                    final_hidden = segment_outputs[-1][:bs]
                    logits = self.model.compute_logits(final_hidden)
                    extractor.set_token_features_from_logits(logits)
                    extractor.run_predictor(bs, final_hidden)  # eager warmup
                    torch.cuda.synchronize()
                    tail_graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(tail_graph, self.draft_graph_pool):
                        extractor.run_predictor(bs, final_hidden)
                    self.draft_tail_graphs[bs] = tail_graph
                    torch.cuda.synchronize()
                if runtime_meta_recorder is not None:
                    runtime_meta_recorder.reset()
                reset_context()
        finally:
            if hasattr(self.model, "set_draft_cpu_graph_mode"):
                self.model.set_draft_cpu_graph_mode(False)
            self._set_speculative_execution_mode("normal")

        self.draft_segment_graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=segment_outputs[-1],
            segment_outputs=segment_outputs,
        )
