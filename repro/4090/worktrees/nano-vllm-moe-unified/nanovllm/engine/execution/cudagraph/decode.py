"""Standard decode CUDA graph capture and replay (mixin for ModelRunner).

Extracted verbatim from engine/model_runner.py in the 2026-08 structural
refactor: the bucketed decode-step graph, its replay path, gating checks, and
the kt-hybrid standard-graph switch.
"""
from time import perf_counter

import torch

from nanovllm.utils.context import set_context, get_context, reset_context


class DecodeGraphMixin:
    def _replay_standard_graph(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        bs = input_ids.size(0)
        context = get_context()
        graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
        graph_vars = self.graph_vars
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
            self._profile["standard_graph_replay_count"] += 1
            self._profile["standard_graph_replay_ms"] += replay_ms
        else:
            graph.replay()
        if (
            self.profile_enabled
            and self.rank == 0
            and self._standard_graph_uses_kt_hybrid()
        ):
            prof = self.model.get_graph_kt_hybrid_profile()
            for key, value in prof.items():
                self._profile[key] = float(
                    self._profile.get(key, 0.0) + float(value)
                )
            self._profile["standard_kt_hybrid_graph_replay_count"] += 1
        return self.model.compute_logits(graph_vars["outputs"][:bs])


    def _can_use_standard_cudagraph(self, bs: int) -> bool:
        if self.enforce_eager:
            return False
        if not hasattr(self, "graphs") or not self.graphs:
            return False
        return any(bucket >= bs for bucket in self.graph_bs)


    @torch.inference_mode()
    def capture_cudagraph(self):
        config = self.config
        hf_config = config.hf_config
        max_bs = min(self.config.max_num_seqs, 512)
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        positions = torch.zeros(max_bs, dtype=torch.int64)
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        self.graph_bs = [
            batch_size
            for batch_size in [1, 2, 4, 8]
            if batch_size <= max_bs
        ] + list(range(16, max_bs + 1, 16))
        if self.graph_bs and self.graph_bs[-1] < max_bs:
            self.graph_bs.append(max_bs)
        self.graphs = {}
        self.graph_pool = None

        use_kt_hybrid = self._standard_graph_uses_kt_hybrid()
        if bool(getattr(config, "enable_heterogeneous", False)) and not use_kt_hybrid:
            raise RuntimeError(
                "standard CUDA graph for heterogeneous MoE requires exact "
                "KT-direct CPU miss execution "
                "(cpu_expert_execution_enabled=true, "
                "cpu_expert_backend=kt_direct, spec_verify_miss_policy=cpu)"
            )

        def forward_graph(
            graph_input_ids: torch.Tensor,
            graph_positions: torch.Tensor,
        ) -> torch.Tensor:
            if use_kt_hybrid:
                return self.model.forward_graph_kt_hybrid(
                    graph_input_ids,
                    graph_positions,
                )
            return self.model(graph_input_ids, graph_positions)

        for bs in reversed(self.graph_bs):
            graph = torch.cuda.CUDAGraph()
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            outputs[:bs] = forward_graph(input_ids[:bs], positions[:bs])
            with torch.cuda.graph(graph, self.graph_pool):
                outputs[:bs] = forward_graph(input_ids[:bs], positions[:bs])
            if self.graph_pool is None:
                self.graph_pool = graph.pool()
            self.graphs[bs] = graph
            torch.cuda.synchronize()
            reset_context()

        self.graph_vars = dict(
            input_ids=input_ids,
            positions=positions,
            slot_mapping=slot_mapping,
            context_lens=context_lens,
            block_tables=block_tables,
            outputs=outputs,
        )

    def _standard_graph_uses_kt_hybrid(self) -> bool:
        config = self.config
        return bool(
            getattr(config, "inference_mode", "") == "heter"
            and getattr(config, "enable_heterogeneous", False)
            and getattr(config, "cpu_expert_execution_enabled", False)
            and getattr(config, "cpu_expert_backend", "") == "kt_direct"
            and getattr(config, "spec_verify_miss_policy", "") == "cpu"
            and hasattr(self.model, "forward_graph_kt_hybrid")
            and hasattr(self.model, "get_graph_kt_hybrid_profile")
        )

