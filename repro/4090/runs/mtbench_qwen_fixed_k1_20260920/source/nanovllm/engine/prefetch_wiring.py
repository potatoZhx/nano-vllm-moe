"""Prefetch runtime wiring for ModelRunner (mixin).

Extracted verbatim from engine/model_runner.py in the 2026-08 structural
refactor: internal-state initialization, prefetch/verify-boundary worker
threads, metadata enqueue/flush, runtime-meta processing, and the
draft perfect-match tracing family.
"""
from collections import defaultdict
from operator import add
from queue import Queue
from time import perf_counter, sleep

import os
import threading
import torch

from nanovllm.expert.prefetcher import PrefetchRuntime
from nanovllm.expert.placement import apply_verify_cache_fill_policy
from nanovllm.expert.metadata_stats import histogram_statistics_numpy


def runtime_cached_route_features(runtime_meta, layer_caches) -> dict[str, float]:
    """Summarize cached draft routes from already-offloaded metadata.

    Runtime metadata is already copied asynchronously for prefetch. Reusing it
    provides a causal reroute-risk signal without adding any draft-graph route
    copies or a synchronous device readback. Weighted mass remains useful for
    acceptance quality, while activation counts and unique experts are closer
    proxies for verify CPU execution and transfer work respectively.
    """
    features = {
        "cached_mass": 0.0,
        "total_mass": 0.0,
        "cached_routes": 0.0,
        "total_routes": 0.0,
        "cached_unique": 0.0,
        "total_unique": 0.0,
    }
    if not runtime_meta or not layer_caches:
        return features
    for layer_idx, meta in runtime_meta.items():
        cache = layer_caches.get(int(layer_idx))
        if cache is None:
            continue
        expert_ids = getattr(meta, "aggregated_expert_ids", None)
        weights = getattr(meta, "aggregated_score_sum", None)
        counts = getattr(meta, "aggregated_activation_count", None)
        if expert_ids is None:
            expert_ids = getattr(meta, "selected_experts", None)
            weights = getattr(meta, "routing_weights", None)
            counts = None
        if expert_ids is None:
            continue

        # Production caches already maintain a CPU resident mask alongside the
        # device LUT. Runtime metadata is CPU-resident too, so use a vectorized
        # lookup rather than materializing Python lists and probing the cache
        # dictionary once per selected expert. Keep the scalar path for light
        # test doubles and alternate cache implementations.
        get_cached_mask = getattr(cache, "get_cached_expert_mask_host", None)
        if (
            callable(get_cached_mask)
            and isinstance(expert_ids, torch.Tensor)
            and expert_ids.device.type == "cpu"
            and (
                weights is None
                or (
                    isinstance(weights, torch.Tensor)
                    and weights.device.type == "cpu"
                    and weights.numel() == expert_ids.numel()
                )
            )
            and (
                counts is None
                or (
                    isinstance(counts, torch.Tensor)
                    and counts.device.type == "cpu"
                    and counts.numel() == expert_ids.numel()
                )
            )
        ):
            flat_ids_tensor = expert_ids.reshape(-1)
            if flat_ids_tensor.numel() <= 0:
                continue
            cached_mask = get_cached_mask()
            flat_ids = flat_ids_tensor.numpy()
            try:
                selected_cached = cached_mask[flat_ids]
            except (IndexError, TypeError):
                # Preserve compatibility with synthetic/alternate metadata;
                # model router output itself is always in the cache mask range.
                pass
            else:
                flat_counts = (
                    counts.reshape(-1).numpy().clip(0.0)
                    if counts is not None
                    else None
                )
                if weights is None:
                    flat_weights = (
                        flat_counts
                        if flat_counts is not None
                        else selected_cached.astype("float32") * 0.0 + 1.0
                    )
                else:
                    flat_weights = weights.reshape(-1).numpy().clip(0.0)
                features["total_mass"] += float(flat_weights.sum())
                features["cached_mass"] += float(
                    flat_weights[selected_cached].sum()
                )
                route_counts = (
                    flat_counts
                    if flat_counts is not None
                    else selected_cached.astype("float32") * 0.0 + 1.0
                )
                features["total_routes"] += float(route_counts.sum())
                features["cached_routes"] += float(
                    route_counts[selected_cached].sum()
                )
                features["total_unique"] += float(flat_ids.size)
                features["cached_unique"] += float(selected_cached.sum())
                continue

        flat_ids = expert_ids.reshape(-1).tolist()
        if weights is None:
            flat_weights = [1.0] * len(flat_ids)
        else:
            flat_weights = [
                max(0.0, float(value))
                for value in weights.reshape(-1).tolist()
            ]
        if (
            not isinstance(counts, torch.Tensor)
            or counts.numel() != len(flat_ids)
        ):
            flat_counts = [1.0] * len(flat_ids)
        else:
            flat_counts = [
                max(0.0, float(value))
                for value in counts.reshape(-1).tolist()
            ]
        for expert_idx, weight, count in zip(
            flat_ids, flat_weights, flat_counts, strict=True
        ):
            features["total_mass"] += weight
            features["total_routes"] += count
            features["total_unique"] += 1.0
            if cache.is_cached_cpu(int(expert_idx)):
                features["cached_mass"] += weight
                features["cached_routes"] += count
                features["cached_unique"] += 1.0
    return features


def runtime_cached_route_mass(runtime_meta, layer_caches) -> tuple[float, float]:
    """Return weighted cached and total route mass for compatibility."""
    features = runtime_cached_route_features(runtime_meta, layer_caches)
    return features["cached_mass"], features["total_mass"]


def runtime_cached_route_overlap(runtime_meta, layer_caches) -> float | None:
    cached_mass, total_mass = runtime_cached_route_mass(
        runtime_meta, layer_caches
    )
    if total_mass <= 1e-8:
        return None
    return min(1.0, max(0.0, cached_mass / total_mass))


class PrefetchWiringMixin:
    def _ensure_prefetch_internal_state(self) -> None:
        if not hasattr(self, "profile_enabled"):
            self.profile_enabled = False
        if not hasattr(self, "profile_cuda_sync"):
            self.profile_cuda_sync = False
        if not hasattr(self, "_nvtx_ranges_enabled"):
            self._nvtx_ranges_enabled = False
        if not hasattr(self, "rank"):
            self.rank = 0
        if not hasattr(self, "_profile"):
            self._profile = defaultdict(float)
        if not hasattr(self, "_prefetch_async_enabled"):
            self._prefetch_async_enabled = False
        if not hasattr(self, "_prefetch_runtime_lock"):
            self._prefetch_runtime_lock = threading.RLock()
        if not hasattr(self, "_prefetch_profile_lock"):
            self._prefetch_profile_lock = threading.RLock()
        if not hasattr(self, "_prefetch_worker_cv"):
            self._prefetch_worker_cv = threading.Condition()
        if not hasattr(self, "_prefetch_worker_outstanding"):
            self._prefetch_worker_outstanding = 0
        if not hasattr(self, "_prefetch_worker_key_counts"):
            self._prefetch_worker_key_counts = defaultdict(int)
        if not hasattr(self, "_prefetch_device_handles"):
            self._prefetch_device_handles = defaultdict(list)
        if not hasattr(self, "_prefetch_worker_error"):
            self._prefetch_worker_error = None
        if not hasattr(self, "_prefetch_worker_queue"):
            self._prefetch_worker_queue = None
        if not hasattr(self, "_prefetch_worker_thread"):
            self._prefetch_worker_thread = None
        if not hasattr(self, "_verify_boundary_worker_queue"):
            self._verify_boundary_worker_queue = None
        if not hasattr(self, "_verify_boundary_worker_cv"):
            self._verify_boundary_worker_cv = threading.Condition()
        if not hasattr(self, "_verify_boundary_worker_outstanding"):
            self._verify_boundary_worker_outstanding = 0
        if not hasattr(self, "_verify_boundary_worker_error"):
            self._verify_boundary_worker_error = None
        if not hasattr(self, "_verify_boundary_worker_thread"):
            self._verify_boundary_worker_thread = None
        if not hasattr(self, "_prefetch_trace_events"):
            self._prefetch_trace_events = []
        if not hasattr(self, "_verify_prefetch_active"):
            self._verify_prefetch_active = False
        if not hasattr(self, "_current_verify_prefetch_step_id"):
            self._current_verify_prefetch_step_id = -1
        if not hasattr(self, "_verify_layer_compute_ms_ema"):
            self._verify_layer_compute_ms_ema = {}
        if not hasattr(self, "_verify_layer_timing_events"):
            self._verify_layer_timing_events = []
        if not hasattr(self, "_verify_layer_active_timing"):
            self._verify_layer_active_timing = {}
        if not hasattr(self, "_verify_length_buckets"):
            self._verify_length_buckets = defaultdict(lambda: defaultdict(float))
        if not hasattr(self, "_dual_queue_segment_timing_events"):
            self._dual_queue_segment_timing_events = []
        if not hasattr(self, "_verify_op_event_records"):
            self._verify_op_event_records = []
        if not hasattr(self, "_draft_op_event_records"):
            self._draft_op_event_records = []
        if not hasattr(self, "_verify_call_records"):
            self._verify_call_records = []
        if not hasattr(self, "_verify_metadata_records_by_step"):
            self._verify_metadata_records_by_step = {}
        if not hasattr(self, "_verify_stream_timing_events"):
            self._verify_stream_timing_events = []
        if not hasattr(self, "_verify_stream_ms_by_step"):
            self._verify_stream_ms_by_step = {}
        if not hasattr(self, "_latency_cuda_timing_events"):
            self._latency_cuda_timing_events = []
        if not hasattr(self, "_latency_verify_op_pending"):
            self._latency_verify_op_pending = []
        if not hasattr(self, "_verify_cost_model"):
            self._verify_cost_model = None
        if not hasattr(self, "_verify_cost_proxy"):
            self._verify_cost_proxy = None
        if not hasattr(self, "_verify_cost_schema_version"):
            self._verify_cost_schema_version = 0
        if not hasattr(self, "_verify_cost_round_active"):
            self._verify_cost_round_active = False
        if not hasattr(self, "_verify_cost_latest_prediction"):
            self._verify_cost_latest_prediction = None
        if not hasattr(self, "_transfer_aware_profile_routes"):
            self._transfer_aware_profile_routes = []
        if not hasattr(self, "_draft_perfect_trace_enabled"):
            self._draft_perfect_trace_enabled = False
        if not hasattr(self, "_draft_perfect_refill_rejected"):
            self._draft_perfect_refill_rejected = False
        if not hasattr(self, "_draft_perfect_detail_limit"):
            self._draft_perfect_detail_limit = 256
        if not hasattr(self, "_draft_perfect_profile"):
            self._draft_perfect_profile = defaultdict(float)
        if not hasattr(self, "_draft_perfect_records"):
            self._draft_perfect_records = []
        if not hasattr(self, "_draft_perfect_last_verify_meta"):
            self._draft_perfect_last_verify_meta = None
        if not hasattr(self, "_draft_perfect_pending"):
            self._draft_perfect_pending = None
        if not hasattr(self, "_draft_perfect_draft_meta_by_step"):
            self._draft_perfect_draft_meta_by_step = {}
        if not hasattr(self, "_model_free_runtime_route_overlap"):
            self._model_free_runtime_route_overlap = 1.0
        if not hasattr(self, "_model_free_runtime_route_factor"):
            self._model_free_runtime_route_factor = 1.0
        if not hasattr(self, "_model_free_runtime_route_step"):
            self._model_free_runtime_route_step = -1
        if not hasattr(self, "_model_free_runtime_route_cached_mass"):
            self._model_free_runtime_route_cached_mass = 0.0
        if not hasattr(self, "_model_free_runtime_route_total_mass"):
            self._model_free_runtime_route_total_mass = 0.0
        if not hasattr(self, "_model_free_runtime_route_cached_routes"):
            self._model_free_runtime_route_cached_routes = 0.0
        if not hasattr(self, "_model_free_runtime_route_total_routes"):
            self._model_free_runtime_route_total_routes = 0.0
        if not hasattr(self, "_model_free_runtime_route_cached_unique"):
            self._model_free_runtime_route_cached_unique = 0.0
        if not hasattr(self, "_model_free_runtime_route_total_unique"):
            self._model_free_runtime_route_total_unique = 0.0

    def _get_model_free_runtime_route_signal(self) -> tuple[float, float, int]:
        self._ensure_prefetch_internal_state()
        with self._prefetch_runtime_lock:
            return (
                float(self._model_free_runtime_route_overlap),
                float(self._model_free_runtime_route_factor),
                int(self._model_free_runtime_route_step),
            )

    def _get_model_free_runtime_route_features(self) -> dict[str, float | int]:
        """Return the latest causal route snapshot without device work."""
        self._ensure_prefetch_internal_state()
        with self._prefetch_runtime_lock:
            total_routes = float(self._model_free_runtime_route_total_routes)
            cached_routes = float(self._model_free_runtime_route_cached_routes)
            total_unique = float(self._model_free_runtime_route_total_unique)
            cached_unique = float(self._model_free_runtime_route_cached_unique)
            return {
                "model_free_runtime_route_overlap": float(
                    self._model_free_runtime_route_overlap
                ),
                "model_free_runtime_route_factor": float(
                    self._model_free_runtime_route_factor
                ),
                "model_free_runtime_route_cpu_ratio": (
                    min(1.0, max(0.0, 1.0 - cached_routes / total_routes))
                    if total_routes > 1e-8
                    else 0.0
                ),
                "model_free_runtime_route_unique_miss_ratio": (
                    min(1.0, max(0.0, 1.0 - cached_unique / total_unique))
                    if total_unique > 1e-8
                    else 0.0
                ),
                "model_free_runtime_route_unique_miss_count": max(
                    0.0, total_unique - cached_unique
                ),
                "model_free_runtime_route_signal_step": int(
                    self._model_free_runtime_route_step
                ),
            }

    def _next_prefetch_step_id(self) -> int:
        self._prefetch_step_id += 1
        return self._prefetch_step_id

    def _prefetch_runtime_mode(self) -> str:
        return str(getattr(getattr(self, "config", None), "prefetch_runtime_mode", "baseline_staging"))

    def _dual_queue_prefetch_enabled(self) -> bool:
        return str(getattr(getattr(self, "config", None), "prefetch_runtime_kind", "legacy")) == "dual_queue"

    def _dual_queue_verify_submit_after_replay_enabled(self) -> bool:
        return self._dual_queue_prefetch_enabled() and bool(
            getattr(
                getattr(self, "config", None),
                "dual_queue_verify_submit_after_replay",
                False,
            )
        )

    def _verify_boundary_prefetch_async_enabled(self) -> bool:
        raw = os.getenv("NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC", "0").strip().lower()
        return raw not in {"0", "false", "no", "n", "off"}

    def _draft_prefetch_granularity(self) -> str:
        return str(getattr(getattr(self, "config", None), "draft_prefetch_frontier_granularity", "segment"))

    def _draft_segment_graph_enabled(self) -> bool:
        return (
            self._prefetch_runtime_mode() in {"draft_direct_active", "draft_segment_indexed"}
            and self._draft_prefetch_granularity() in {"segment", "layer"}
            and hasattr(self.model, "forward_draft_segment")
        )

    def _draft_segment_size(self) -> int:
        if self._draft_prefetch_granularity() == "layer":
            return 1
        return max(1, int(getattr(self.config, "draft_prefetch_segment_size", 12)))

    def _skip_verify_metadata_offload(self) -> bool:
        policy = str(getattr(getattr(self, "config", None), "spec_verify_miss_policy", "")).strip()
        env_skip = os.getenv("NANOVLLM_VERIFY_DISABLE_RUNTIME_METADATA", "").strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
        env_skip = env_skip or os.getenv("NANOVLLM_VERIFY_SKIP_METADATA_OFFLOAD", "").strip().lower() in {
            "1", "true", "yes", "y", "on"
        }
        return env_skip or policy == "cache_fill_no_cpu"

    def _draft_segment_boundaries(self) -> list[tuple[int, int]]:
        num_layers = int(getattr(getattr(self.config, "hf_config", None), "num_hidden_layers", 0))
        if num_layers <= 0:
            layer_caches = getattr(self, "layer_caches", None)
            if layer_caches:
                num_layers = max(int(layer_idx) for layer_idx in layer_caches.keys()) + 1
        if num_layers <= 0:
            return []
        segment_size = self._draft_segment_size()
        return [(start, min(start + segment_size, num_layers)) for start in range(0, num_layers, segment_size)]

    def _verify_segment_size(self) -> int:
        override = int(
            getattr(self.config, "verify_graph_segment_size_override", 0)
        )
        if override > 0:
            return override
        return max(1, int(getattr(self.config, "verify_prefetch_segment_size", 12)))

    def _verify_segment_boundaries(self) -> list[tuple[int, int]]:
        num_layers = int(getattr(getattr(self.config, "hf_config", None), "num_hidden_layers", 0))
        if num_layers <= 0:
            return []
        segment_size = self._verify_segment_size()
        return [(s, min(s + segment_size, num_layers)) for s in range(0, num_layers, segment_size)]

    def _verify_metadata_segment_boundaries(self) -> list[tuple[int, int]]:
        num_layers = int(
            getattr(getattr(self.config, "hf_config", None), "num_hidden_layers", 0)
        )
        if num_layers <= 0:
            return []
        configured = int(getattr(self.config, "verify_metadata_segment_size", 0))
        if configured <= 0:
            return self._verify_segment_boundaries()
        return [
            (start, min(start + configured, num_layers))
            for start in range(0, num_layers, configured)
        ]

    def _decoupled_verify_segments_enabled(self) -> bool:
        return (
            int(getattr(self.config, "verify_graph_segment_size_override", 0)) > 0
            and int(getattr(self.config, "verify_metadata_segment_size", 0)) > 0
        )

    def _complete_full_graph_verify_round(
        self,
        *,
        metadata_enqueued: bool,
        step_id: int,
    ) -> None:
        if not metadata_enqueued or not self._dual_queue_prefetch_enabled():
            return
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is None:
            return
        with self._prefetch_runtime_lock:
            prefetch_runtime.complete_verify_round(step_id=int(step_id))

    def _verify_segment_graph_enabled(self) -> bool:
        if not getattr(self.config, "verify_cuda_graph_kt_hybrid", False):
            return False
        return len(self._verify_segment_boundaries()) > 1

    def _draft_prefetch_frontier_layer_idx(self) -> int | None:
        layer_caches = getattr(self, "layer_caches", None)
        if not layer_caches:
            return None
        # Full-draft metadata is only submitted after replay, so every layer is
        # already behind the safety frontier. Segment metadata passes an
        # explicit frontier from _enqueue_draft_segment_metadata.
        return max(int(layer_idx) for layer_idx in layer_caches.keys())

    def _submit_prefetch_after_metadata(
        self,
        *,
        prefetch_runtime: PrefetchRuntime,
        mode: str,
        step_id: int,
        phase: str,
        frontier_layer_idx: int | None = None,
    ) -> int:
        if self._dual_queue_prefetch_enabled():
            frontier = (
                self._draft_prefetch_frontier_layer_idx()
                if frontier_layer_idx is None
                else int(frontier_layer_idx)
            )
            if frontier is None:
                return 0
            if mode == "draft":
                return prefetch_runtime.submit_deferred_draft_segment(
                    step_id=step_id,
                    frontier_layer_idx=frontier,
                    boundaries=self._draft_segment_boundaries(),
                )
            if mode in {"verify", "verify_kt_hybrid"}:
                return prefetch_runtime.submit_deferred_verify_segment(
                    step_id=step_id,
                    frontier_layer_idx=frontier,
                    boundaries=self._verify_segment_boundaries(),
                )
            return 0
        if getattr(self.config, "predictive_next_segment", False):
            # The worker publishes signal snapshots; compute boundaries own
            # submissions, independently of metadata readiness.
            return 0
        if mode == "draft" and self._prefetch_runtime_mode() == "draft_direct_active":
            return prefetch_runtime.submit_draft_direct_active_prefetch(
                step_id=step_id,
                phase=phase,
                frontier_layer_idx=(
                    self._draft_prefetch_frontier_layer_idx()
                    if frontier_layer_idx is None
                    else int(frontier_layer_idx)
                ),
                visible_budget_ms=float(getattr(self.config, "draft_prefetch_visible_budget_ms", 3.0)),
            )
        if mode == "draft" and self._prefetch_runtime_mode() == "draft_segment_indexed":
            return prefetch_runtime.submit_draft_segment_indexed_prefetch(
                step_id=step_id,
                phase=phase,
                frontier_layer_idx=(
                    self._draft_prefetch_frontier_layer_idx()
                    if frontier_layer_idx is None
                    else int(frontier_layer_idx)
                ),
                visible_budget_ms=float(getattr(self.config, "draft_prefetch_visible_budget_ms", 3.0)),
            )
        return prefetch_runtime.submit_from_global_queue(step_id=step_id, phase=phase)

    def _trace_prefetch_interval(
        self,
        *,
        name: str,
        start_ms: float,
        duration_ms: float,
        step_id: int,
        mode: str,
        tid: str,
    ) -> None:
        self._ensure_prefetch_internal_state()
        if not (self.profile_enabled and self.rank == 0):
            return
        if duration_ms <= 0.0:
            return
        with self._prefetch_profile_lock:
            self._prefetch_trace_events.append(
                {
                    "name": name,
                    "ph": "X",
                    "ts": float(start_ms) * 1000.0,
                    "dur": float(duration_ms) * 1000.0,
                    "pid": 1,
                    "tid": tid,
                    "args": {
                        "step_id": int(step_id),
                        "mode": str(mode),
                    },
                }
            )

    def _raise_prefetch_worker_error(self) -> None:
        self._ensure_prefetch_internal_state()
        error = getattr(self, "_prefetch_worker_error", None)
        if error is not None:
            raise RuntimeError("Background prefetch metadata worker failed") from error

    def _prefetch_worker_key(self, *, mode: str, handle) -> tuple[str, int]:
        return (str(mode), int(getattr(handle, "token_capacity", 0)))

    def _wait_for_prefetch_device_reuse(self, *, mode: str, token_capacity: int) -> float:
        self._ensure_prefetch_internal_state()
        if not getattr(self, "_prefetch_async_enabled", False):
            return 0.0
        wait_t0 = perf_counter()
        key = (str(mode), int(token_capacity))
        with self._prefetch_worker_cv:
            while True:
                pending_handles = []
                for handle in self._prefetch_device_handles.get(key, []):
                    event = getattr(handle, "event", None)
                    if event is not None and not event.query():
                        pending_handles.append(handle)
                if pending_handles:
                    self._prefetch_device_handles[key] = pending_handles
                else:
                    self._prefetch_device_handles.pop(key, None)
                    break
                self._raise_prefetch_worker_error()
                self._prefetch_worker_cv.wait(timeout=0.001)
            self._raise_prefetch_worker_error()
        wait_ms = (perf_counter() - wait_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            prefix = f"run_{mode}_metadata"
            with self._prefetch_profile_lock:
                self._profile["prefetch_async_buffer_reuse_wait_count"] += 1
                self._profile["prefetch_async_buffer_reuse_wait_ms"] += wait_ms
                self._profile["prefetch_async_device_reuse_wait_ms"] += wait_ms
                self._profile[f"{prefix}_buffer_reuse_wait_ms"] += wait_ms
                self._profile[f"{prefix}_buffer_device_reuse_wait_ms"] += wait_ms
            self._trace_prefetch_interval(
                name="prefetch_device_reuse_wait",
                start_ms=wait_t0 * 1000.0,
                duration_ms=wait_ms,
                step_id=-1,
                mode=mode,
                tid="main",
            )
        return wait_ms

    def _acquire_prefetch_host_buffer_slot(
        self,
        *,
        mode: str,
        token_capacity: int,
    ) -> tuple[int | None, float]:
        self._ensure_prefetch_internal_state()
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if runtime_meta_recorder is None:
            return 0, 0.0
        if not getattr(self, "_prefetch_async_enabled", False):
            return 0, 0.0
        wait_t0 = perf_counter()
        mode_key = str(mode)
        capacity = int(token_capacity)
        with self._prefetch_worker_cv:
            while True:
                pool_size = runtime_meta_recorder.get_host_buffer_pool_size(mode_key, capacity)
                for slot_idx in range(pool_size):
                    slot_key = (mode_key, capacity, slot_idx)
                    if self._prefetch_worker_key_counts.get(slot_key, 0) <= 0:
                        self._raise_prefetch_worker_error()
                        wait_ms = (perf_counter() - wait_t0) * 1000.0
                        if self.profile_enabled and self.rank == 0:
                            prefix = f"run_{mode}_metadata"
                            with self._prefetch_profile_lock:
                                self._profile["prefetch_async_buffer_reuse_wait_count"] += 1
                                self._profile["prefetch_async_buffer_reuse_wait_ms"] += wait_ms
                                self._profile["prefetch_async_host_reuse_wait_ms"] += wait_ms
                                self._profile[f"{prefix}_buffer_reuse_wait_ms"] += wait_ms
                                self._profile[f"{prefix}_buffer_host_reuse_wait_ms"] += wait_ms
                            self._trace_prefetch_interval(
                                name="prefetch_host_reuse_wait",
                                start_ms=wait_t0 * 1000.0,
                                duration_ms=wait_ms,
                                step_id=-1,
                                mode=mode,
                                tid="main",
                            )
                        return slot_idx, wait_ms
                if runtime_meta_recorder.maybe_grow_host_buffer_pool(mode_key, capacity):
                    continue
                if self._dual_queue_prefetch_enabled():
                    self._profile["dual_queue_metadata_host_buffer_drop_count"] += 1
                    return None, (perf_counter() - wait_t0) * 1000.0
                self._raise_prefetch_worker_error()
                self._prefetch_worker_cv.wait(timeout=0.001)
        return 0, 0.0

    def _wait_for_prefetch_async_drain(self) -> float:
        self._ensure_prefetch_internal_state()
        if not getattr(self, "_prefetch_async_enabled", False):
            return 0.0
        wait_t0 = perf_counter()
        with self._prefetch_worker_cv:
            while self._prefetch_worker_outstanding > 0:
                self._raise_prefetch_worker_error()
                self._prefetch_worker_cv.wait(timeout=0.001)
            self._raise_prefetch_worker_error()
        wait_ms = (perf_counter() - wait_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["prefetch_async_drain_count"] += 1
                self._profile["prefetch_async_drain_wait_ms"] += wait_ms
        return wait_ms

    def _raise_verify_boundary_worker_error(self) -> None:
        self._ensure_prefetch_internal_state()
        error = getattr(self, "_verify_boundary_worker_error", None)
        if error is not None:
            raise RuntimeError("Background verify boundary prefetch worker failed") from error

    def _enqueue_verify_boundary_prefetch(
        self,
        *,
        step_id: int,
        target_layer_start: int,
        target_layer_end: int,
        target_segment_id: int,
    ) -> bool:
        self._ensure_prefetch_internal_state()
        if not (
            getattr(self, "_prefetch_async_enabled", False)
            and self._verify_boundary_prefetch_async_enabled()
        ):
            return False
        queue_obj = getattr(self, "_verify_boundary_worker_queue", None)
        if queue_obj is None:
            return False
        self._raise_verify_boundary_worker_error()
        enqueue_t0 = perf_counter()
        item = {
            "step_id": int(step_id),
            "target_layer_start": int(target_layer_start),
            "target_layer_end": int(target_layer_end),
            "target_segment_id": int(target_segment_id),
            "enqueue_ts_ms": enqueue_t0 * 1000.0,
        }
        with self._verify_boundary_worker_cv:
            self._verify_boundary_worker_outstanding += 1
            queue_depth = self._verify_boundary_worker_outstanding
        queue_obj.put(item)
        enqueue_ms = (perf_counter() - enqueue_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_boundary_async_prefetch_enqueue_count"] += 1.0
                self._profile["verify_boundary_async_prefetch_enqueue_ms"] += enqueue_ms
                self._profile["verify_boundary_async_prefetch_queue_depth_sum"] += float(queue_depth)
                self._profile["verify_boundary_async_prefetch_queue_depth_max"] = max(
                    float(self._profile.get("verify_boundary_async_prefetch_queue_depth_max", 0.0)),
                    float(queue_depth),
                )
        return True

    def _wait_for_verify_boundary_prefetch_drain(self) -> float:
        self._ensure_prefetch_internal_state()
        if getattr(self, "_verify_boundary_worker_queue", None) is None:
            return 0.0
        wait_t0 = perf_counter()
        with self._verify_boundary_worker_cv:
            while self._verify_boundary_worker_outstanding > 0:
                self._raise_verify_boundary_worker_error()
                self._verify_boundary_worker_cv.wait(timeout=0.001)
            self._raise_verify_boundary_worker_error()
        wait_ms = (perf_counter() - wait_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_boundary_async_prefetch_drain_count"] += 1.0
                self._profile["verify_boundary_async_prefetch_drain_wait_ms"] += wait_ms
        return wait_ms

    def _process_verify_boundary_prefetch_item(self, item: dict[str, object]) -> None:
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is None:
            return
        queue_wait_ms = perf_counter() * 1000.0 - float(item.get("enqueue_ts_ms", 0.0))
        submit_t0 = perf_counter()
        with self._prefetch_runtime_lock:
            if self._dual_queue_prefetch_enabled():
                submitted = prefetch_runtime.submit_verify_segment_prefetch(
                    step_id=int(item["step_id"]),
                    target_layer_start=int(item["target_layer_start"]),
                    target_layer_end=int(item["target_layer_end"]),
                    target_segment_id=int(item["target_segment_id"]),
                )
            else:
                submitted = prefetch_runtime.submit_verify_segment_prefetch(
                    step_id=int(item["step_id"]),
                    target_layer_start=int(item["target_layer_start"]),
                    target_layer_end=int(item["target_layer_end"]),
                    visible_budget_ms=float(getattr(
                        self.config,
                        "verify_prefetch_visible_budget_ms",
                        12.0,
                    )),
                )
        submit_ms = (perf_counter() - submit_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_boundary_async_prefetch_worker_count"] += 1.0
                self._profile["verify_boundary_async_prefetch_worker_queue_wait_ms"] += queue_wait_ms
                self._profile["verify_boundary_async_prefetch_worker_submit_ms"] += submit_ms
                self._profile["verify_boundary_async_prefetch_worker_submitted_count"] += float(submitted)
            self._trace_prefetch_interval(
                name="verify_boundary_async_prefetch_submit",
                start_ms=float(item.get("enqueue_ts_ms", 0.0)) + queue_wait_ms,
                duration_ms=submit_ms,
                step_id=int(item["step_id"]),
                mode="verify",
                tid="verify-boundary-worker",
            )

    def _verify_boundary_worker_main(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.set_device(self.rank)
        while True:
            queue_obj = self._verify_boundary_worker_queue
            if queue_obj is None:
                return
            item = queue_obj.get()
            if item is None:
                return
            try:
                self._process_verify_boundary_prefetch_item(item)
            except BaseException as exc:
                with self._verify_boundary_worker_cv:
                    if self._verify_boundary_worker_error is None:
                        self._verify_boundary_worker_error = exc
            finally:
                with self._verify_boundary_worker_cv:
                    self._verify_boundary_worker_outstanding = max(
                        0,
                        self._verify_boundary_worker_outstanding - 1,
                    )
                    self._verify_boundary_worker_cv.notify_all()

    def _record_verify_metadata_profile_from_runtime_meta(
        self,
        runtime_meta,
        *,
        mode: str,
        step_id: int | None = None,
    ) -> None:
        self._ensure_prefetch_internal_state()
        if runtime_meta is None or str(mode) not in {"verify", "verify_kt_hybrid"}:
            return
        loop_t0 = perf_counter()
        top_k = int(
            getattr(
                getattr(self.config, "hf_config", None),
                "num_experts_per_tok",
                getattr(getattr(self.config, "hf_config", None), "top_k", 1),
            )
        )
        layer_count = 0
        total_routes_sum = 0.0
        miss_routes_sum = 0.0
        miss_experts_sum = 0.0
        active_experts_sum = 0.0
        route_ratio_sum = 0.0
        execution_layer_count = 0
        execution_total_routes_sum = 0.0
        execution_cpu_routes_sum = 0.0
        execution_cpu_experts_sum = 0.0
        layer_cpu_experts: dict[int, float] = {}
        layer_cpu_routes: dict[int, float] = {}
        layer_active_experts: dict[int, float] = {}
        layer_active_routes: dict[int, float] = {}
        layer_execution_cpu_experts: dict[int, float] = {}
        layer_execution_cpu_routes: dict[int, float] = {}
        layer_execution_cpu_route_counts: dict[int, list[int]] = {}
        layer_execution_route_counts: dict[int, list[int]] = {}
        layer_logical_route_rows: dict[int, list[list[int]]] = {}
        layer_execution_route_rows: dict[int, list[list[int]]] = {}
        layer_execution_route_status: dict[int, list[list[int]]] = {}
        fast_stats_enabled = (getattr(self.config, "prefetch_metadata_stats_backend", "torch") == "numpy"
                              and not getattr(self.config, "transfer_aware_profile", False))
        for _layer_idx, meta in runtime_meta.items():
            layer_idx = int(_layer_idx)
            layer_count += 1
            token_count = int(getattr(meta, "token_count", 0) or 0)
            total_routes = float(max(0, token_count * top_k))
            ids = getattr(meta, "aggregated_expert_ids", None)
            counts = getattr(meta, "aggregated_activation_count", None)
            status = getattr(meta, "expert_status", None)
            active_experts = 0.0
            miss_routes = 0.0
            miss_experts = 0.0
            fast_stats = (histogram_statistics_numpy(meta)
                          if fast_stats_enabled else None)
            if fast_stats is not None:
                total_routes, active_experts, miss_routes, miss_experts = fast_stats[0]
            else:
                if counts is not None:
                    if counts.device.type != "cpu":
                        counts = counts.to(device="cpu")
                    total_routes = float(counts.sum().item())
                    active_experts = float((counts > 0).sum().item())
                if status is not None and ids is not None and counts is not None:
                    if ids.device.type != "cpu" or ids.dtype != torch.int64:
                        ids = ids.to(device="cpu", dtype=torch.int64)
                    if status.device.type != "cpu":
                        status = status.to(device="cpu")
                    status_for_ids = status.index_select(0, ids)
                    miss_mask = status_for_ids == 2
                    if miss_mask.numel() > 0:
                        miss_routes = float(counts[miss_mask].sum().item())
                        miss_experts = float(miss_mask.sum().item())
                else:
                    miss_experts = float(getattr(meta, "miss_count", 0.0) or 0.0)
            execution_counts = getattr(meta, "execution_activation_count", None)
            execution_cpu_counts_override = None
            if bool(getattr(self.config, "transfer_aware_profile", False)):
                logical_rows = getattr(meta, "selected_experts", None)
                execution_rows = getattr(
                    meta, "execution_selected_experts", None
                )
                execution_status_rows = getattr(
                    meta, "execution_route_status", None
                )
                if logical_rows is not None:
                    layer_logical_route_rows[layer_idx] = [
                        [int(value) for value in row]
                        for row in logical_rows.tolist()
                    ]
                if execution_rows is not None:
                    layer_execution_route_rows[layer_idx] = [
                        [int(value) for value in row]
                        for row in execution_rows.tolist()
                    ]
                if execution_status_rows is not None:
                    layer_execution_route_status[layer_idx] = [
                        [int(value) for value in row]
                        for row in execution_status_rows.tolist()
                    ]
                if (
                    execution_counts is None
                    and execution_rows is not None
                    and execution_status_rows is not None
                ):
                    flat_execution_ids = execution_rows.reshape(-1).to(
                        dtype=torch.int64, device="cpu"
                    )
                    flat_execution_status = execution_status_rows.reshape(
                        -1
                    ).to(dtype=torch.int64, device="cpu")
                    num_experts = int(
                        getattr(
                            getattr(self.config, "hf_config", None),
                            "num_experts",
                            0,
                        )
                    )
                    execution_counts = torch.bincount(
                        flat_execution_ids, minlength=num_experts
                    )
                    execution_cpu_counts_override = torch.bincount(
                        flat_execution_ids[flat_execution_status == 2],
                        minlength=num_experts,
                    )
            if execution_counts is not None:
                if fast_stats is not None:
                    execution_counts, execution_cpu_counts = fast_stats[1:]
                else:
                    if execution_counts.device.type != "cpu":
                        execution_counts = execution_counts.to(device="cpu")
                    execution_counts = execution_counts.to(dtype=torch.int64)
                    if execution_cpu_counts_override is not None:
                        execution_cpu_counts = (
                            execution_cpu_counts_override.to(dtype=torch.int64)
                        )
                    elif status is not None:
                        status_cpu = status
                        if status_cpu.device.type != "cpu":
                            status_cpu = status_cpu.to(device="cpu")
                        execution_cpu_counts = torch.where(
                            status_cpu == 2,
                            execution_counts,
                            torch.zeros_like(execution_counts),
                        )
                    else:
                        execution_cpu_counts = torch.zeros_like(execution_counts)
                execution_layer_count += 1
                execution_total_routes = float(execution_counts.sum().item())
                execution_cpu_routes = float(execution_cpu_counts.sum().item())
                execution_cpu_experts = float(
                    (execution_cpu_counts > 0).sum().item()
                )
                execution_total_routes_sum += execution_total_routes
                execution_cpu_routes_sum += execution_cpu_routes
                execution_cpu_experts_sum += execution_cpu_experts
                layer_execution_cpu_routes[layer_idx] = execution_cpu_routes
                layer_execution_cpu_experts[layer_idx] = execution_cpu_experts
                if fast_stats is not None:
                    # int64 ndarray.tolist() already returns owned Python ints.
                    layer_execution_cpu_route_counts[layer_idx] = execution_cpu_counts.tolist()
                    layer_execution_route_counts[layer_idx] = execution_counts.tolist()
                else:
                    layer_execution_cpu_route_counts[layer_idx] = [
                        int(value) for value in execution_cpu_counts.tolist()
                    ]
                    layer_execution_route_counts[layer_idx] = [
                        int(value) for value in execution_counts.tolist()
                    ]
            total_routes = max(total_routes, 1.0)
            total_routes_sum += total_routes
            miss_routes_sum += miss_routes
            miss_experts_sum += miss_experts
            active_experts_sum += active_experts
            route_ratio_sum += miss_routes / total_routes
            layer_cpu_experts[layer_idx] = miss_experts
            layer_cpu_routes[layer_idx] = miss_routes
            layer_active_experts[layer_idx] = active_experts
            layer_active_routes[layer_idx] = total_routes

        loop_ms = (perf_counter() - loop_t0) * 1000.0
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                self._profile["verify_metadata_profile_async_count"] += 1.0
                self._profile["verify_metadata_profile_async_loop_ms"] += loop_ms
                self._profile["verify_metadata_profile_async_layer_count"] += float(layer_count)
                self._profile["verify_execution_profile_layer_count"] += float(
                    execution_layer_count
                )
                self._profile["verify_execution_active_routes_sum"] += float(
                    execution_total_routes_sum
                )
                self._profile["verify_execution_cpu_routes_sum"] += float(
                    execution_cpu_routes_sum
                )
                self._profile["verify_execution_cpu_experts_sum"] += float(
                    execution_cpu_experts_sum
                )
                for prefix in ("", "verify_"):
                    self._profile[f"{prefix}moe_profile_count"] += float(layer_count)
                    self._profile[f"{prefix}pre_transfer_cache_miss_sum"] += miss_routes_sum
                    self._profile[f"{prefix}pre_transfer_active_count_sum"] += total_routes_sum
                    self._profile[f"{prefix}cpu_route_ratio_sum"] += route_ratio_sum
                    self._profile[f"{prefix}cpu_routes_sum"] += miss_routes_sum
                    self._profile[f"{prefix}cpu_weight_mass_ratio_sum"] += 0.0
                    self._profile[f"{prefix}realized_cpu_expert_count_sum"] += miss_experts_sum
                    self._profile[f"{prefix}activated_expert_set_size_sum"] += active_experts_sum
                    for layer_idx, cpu_experts in layer_cpu_experts.items():
                        base = f"{prefix}layer_{layer_idx}_"
                        self._profile[f"{base}realized_cpu_expert_count_sum"] += cpu_experts
                        self._profile[f"{base}cpu_routes_sum"] += layer_cpu_routes.get(layer_idx, 0.0)
                        self._profile[f"{base}active_expert_count_sum"] += layer_active_experts.get(layer_idx, 0.0)
                        self._profile[f"{base}active_routes_sum"] += layer_active_routes.get(layer_idx, 0.0)
                        self._profile[f"{base}moe_profile_count"] += 1.0
                if step_id is not None:
                    step_rec = self._verify_metadata_records_by_step.setdefault(int(step_id), {})
                    step_rec["metadata_item_count"] = float(step_rec.get("metadata_item_count", 0.0)) + 1.0
                    step_rec["metadata_layer_count"] = (
                        float(step_rec.get("metadata_layer_count", 0.0)) + float(layer_count)
                    )
                    step_rec["metadata_cpu_routes_sum"] = (
                        float(step_rec.get("metadata_cpu_routes_sum", 0.0)) + miss_routes_sum
                    )
                    step_rec["metadata_realized_cpu_expert_count_sum"] = (
                        float(step_rec.get("metadata_realized_cpu_expert_count_sum", 0.0)) + miss_experts_sum
                    )
                    step_rec["metadata_pre_transfer_cache_miss_sum"] = (
                        float(step_rec.get("metadata_pre_transfer_cache_miss_sum", 0.0)) + miss_routes_sum
                    )
                    step_rec["metadata_pre_transfer_active_count_sum"] = (
                        float(step_rec.get("metadata_pre_transfer_active_count_sum", 0.0)) + total_routes_sum
                    )
                    step_rec["metadata_activated_expert_set_size_sum"] = (
                        float(step_rec.get("metadata_activated_expert_set_size_sum", 0.0)) + active_experts_sum
                    )
                    step_rec["metadata_cpu_route_ratio_sum"] = (
                        float(step_rec.get("metadata_cpu_route_ratio_sum", 0.0)) + route_ratio_sum
                    )
                    step_rec["metadata_execution_layer_count"] = (
                        float(step_rec.get("metadata_execution_layer_count", 0.0))
                        + float(execution_layer_count)
                    )
                    step_rec["metadata_execution_active_routes_sum"] = (
                        float(step_rec.get("metadata_execution_active_routes_sum", 0.0))
                        + execution_total_routes_sum
                    )
                    step_rec["metadata_execution_cpu_routes_sum"] = (
                        float(step_rec.get("metadata_execution_cpu_routes_sum", 0.0))
                        + execution_cpu_routes_sum
                    )
                    step_rec["metadata_execution_cpu_experts_sum"] = (
                        float(step_rec.get("metadata_execution_cpu_experts_sum", 0.0))
                        + execution_cpu_experts_sum
                    )
                    layer_cpu_experts_rec = step_rec.setdefault("metadata_layer_cpu_experts", {})
                    layer_cpu_routes_rec = step_rec.setdefault("metadata_layer_cpu_routes", {})
                    layer_active_experts_rec = step_rec.setdefault("metadata_layer_active_experts", {})
                    layer_active_routes_rec = step_rec.setdefault("metadata_layer_active_routes", {})
                    layer_execution_cpu_experts_rec = step_rec.setdefault(
                        "metadata_layer_execution_cpu_experts", {}
                    )
                    layer_execution_cpu_routes_rec = step_rec.setdefault(
                        "metadata_layer_execution_cpu_routes", {}
                    )
                    layer_execution_route_counts_rec = step_rec.setdefault(
                        "metadata_layer_execution_cpu_route_counts", {}
                    )
                    layer_execution_all_route_counts_rec = step_rec.setdefault(
                        "metadata_layer_execution_route_counts", {}
                    )
                    logical_route_rows_rec = step_rec.setdefault(
                        "metadata_layer_logical_route_rows", {}
                    )
                    execution_route_rows_rec = step_rec.setdefault(
                        "metadata_layer_execution_route_rows", {}
                    )
                    execution_route_status_rec = step_rec.setdefault(
                        "metadata_layer_execution_route_status", {}
                    )
                    logical_route_rows_rec.update(
                        {
                            str(layer_idx): rows
                            for layer_idx, rows in layer_logical_route_rows.items()
                        }
                    )
                    execution_route_rows_rec.update(
                        {
                            str(layer_idx): rows
                            for layer_idx, rows in layer_execution_route_rows.items()
                        }
                    )
                    execution_route_status_rec.update(
                        {
                            str(layer_idx): rows
                            for layer_idx, rows in layer_execution_route_status.items()
                        }
                    )
                    for layer_idx, cpu_experts in layer_cpu_experts.items():
                        key = str(int(layer_idx))
                        layer_cpu_experts_rec[key] = (
                            float(layer_cpu_experts_rec.get(key, 0.0)) + float(cpu_experts)
                        )
                        layer_cpu_routes_rec[key] = (
                            float(layer_cpu_routes_rec.get(key, 0.0))
                            + float(layer_cpu_routes.get(layer_idx, 0.0))
                        )
                        layer_active_experts_rec[key] = (
                            float(layer_active_experts_rec.get(key, 0.0))
                            + float(layer_active_experts.get(layer_idx, 0.0))
                        )
                        layer_active_routes_rec[key] = (
                            float(layer_active_routes_rec.get(key, 0.0))
                            + float(layer_active_routes.get(layer_idx, 0.0))
                        )
                    for layer_idx, cpu_routes in layer_execution_cpu_routes.items():
                        key = str(int(layer_idx))
                        layer_execution_cpu_routes_rec[key] = (
                            float(layer_execution_cpu_routes_rec.get(key, 0.0))
                            + float(cpu_routes)
                        )
                        layer_execution_cpu_experts_rec[key] = (
                            float(layer_execution_cpu_experts_rec.get(key, 0.0))
                            + float(layer_execution_cpu_experts.get(layer_idx, 0.0))
                        )
                        current = layer_execution_route_counts_rec.get(key)
                        incoming = layer_execution_cpu_route_counts[layer_idx]
                        if isinstance(current, list) and len(current) == len(incoming):
                            layer_execution_route_counts_rec[key] = list(map(add, current, incoming)) if fast_stats_enabled else [
                                int(left) + int(right)
                                for left, right in zip(current, incoming, strict=True)
                            ]
                        else:
                            layer_execution_route_counts_rec[key] = list(incoming)
                        current_all = layer_execution_all_route_counts_rec.get(key)
                        incoming_all = layer_execution_route_counts[layer_idx]
                        if isinstance(current_all, list) and len(current_all) == len(incoming_all):
                            layer_execution_all_route_counts_rec[key] = list(map(add, current_all, incoming_all)) if fast_stats_enabled else [
                                int(left) + int(right)
                                for left, right in zip(
                                    current_all, incoming_all, strict=True
                                )
                            ]
                        else:
                            layer_execution_all_route_counts_rec[key] = list(incoming_all)

    def _publish_prefetch_candidate_view(self, runtime_meta, *, mode, step_id):
        if not getattr(self.config, "predictive_candidate_snapshots", False):
            return
        from nanovllm.expert.prefetcher.candidate_snapshot import build_candidate_segments
        runtime = self.prefetch_runtime
        capture_t0 = perf_counter()
        with self._prefetch_runtime_lock:
            captured = runtime.capture_candidate_snapshot(runtime_meta, mode=mode, step_id=step_id)
        capture_ms = (perf_counter()-capture_t0)*1000
        if captured is None:
            return
        build_t0 = perf_counter()
        prepared = build_candidate_segments(captured, self.config)
        build_ms = (perf_counter()-build_t0)*1000
        swap_t0 = perf_counter()
        with self._prefetch_runtime_lock:
            runtime.install_candidate_snapshot(prepared)
        swap_ms = (perf_counter()-swap_t0)*1000
        if self.profile_enabled and self.rank == 0:
            with self._prefetch_profile_lock:
                prefix = f"run_{mode}_metadata_candidate_snapshot"
                self._profile[f"{prefix}_capture_ms"] += capture_ms
                self._profile[f"{prefix}_build_ms"] += build_ms
                self._profile[f"{prefix}_swap_ms"] += swap_ms
                self._profile[f"{prefix}_reused_candidates"] += prepared[1].snapshot_reused_candidates
                self._profile[f"{prefix}_cloned_candidates"] += prepared[1].snapshot_cloned_candidates

    def _process_prefetch_metadata_item(
        self,
        item: dict[str, object],
        *,
        block: bool,
        processing_origin: str,
    ) -> bool:
        self._ensure_prefetch_internal_state()
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if prefetch_runtime is None or runtime_meta_recorder is None:
            return True

        handle = item["handle"]
        event = getattr(handle, "event", None)
        if event is not None and not block and not event.query():
            return False

        worker_wait_t0 = perf_counter()
        transfer_wait_ms = 0.0
        if event is not None and block:
            event.synchronize()
            transfer_wait_ms = (perf_counter() - worker_wait_t0) * 1000.0

        collect_t0 = perf_counter()
        runtime_meta = runtime_meta_recorder.collect(handle, wait=False)
        collect_ms = (perf_counter() - collect_t0) * 1000.0
        history_publish_ms = 0.0
        # Candidate publication is independent of later diagnostic/controller
        # accounting, which still completes before the host lease is released.
        mode = str(item["mode"])
        early_all = bool(getattr(self.config, "predictive_metadata_early_publish", False))
        early_verify = bool(getattr(self.config, "predictive_verify_history_early_publish", False))
        publish = None
        early_draft_meta = None
        if not getattr(self, "_skip_metadata_observe", False):
            if mode in {"verify", "verify_kt_hybrid"} and (early_all or early_verify):
                publish = getattr(prefetch_runtime, "publish_verify_history", None)
            elif mode == "draft" and early_all:
                publish = getattr(prefetch_runtime, "publish_draft_snapshot", None)
        if publish is not None:
            publish_t0 = perf_counter()
            with self._prefetch_runtime_lock:
                published = publish(runtime_meta, step_id=int(item["step_id"]))
                if mode == "draft":
                    early_draft_meta = published
            history_publish_ms = (perf_counter() - publish_t0) * 1000.0
            self._publish_prefetch_candidate_view(runtime_meta, mode=mode, step_id=int(item["step_id"]))
        self._observe_perfect_match_metadata(
            mode=str(item["mode"]),
            step_id=int(item["step_id"]),
            runtime_meta=runtime_meta,
        )
        self._record_verify_metadata_profile_from_runtime_meta(
            runtime_meta,
            mode=str(item["mode"]),
            step_id=int(item["step_id"]),
        )

        observe_stats: dict[str, float] = {}
        submit_after_ms = 0.0
        observe_call_ms = 0.0
        record_consumed_ms = 0.0
        observe_t0 = perf_counter()
        with self._prefetch_runtime_lock:
            runtime_lock_entered = perf_counter()
            record_model_free_route = bool(
                item.get("record_model_free_route", False)
            )
            if (
                str(item["mode"]) == "draft"
                and record_model_free_route
                and str(
                    getattr(
                        self.config,
                        "acceptance_model_free_route_source",
                        "overlap",
                    )
                )
                == "runtime_cache"
            ):
                route_features = runtime_cached_route_features(
                    runtime_meta,
                    getattr(self, "layer_caches", None),
                )
                cached_mass = route_features["cached_mass"]
                total_mass = route_features["total_mass"]
                route_step = int(item["step_id"])
                if total_mass > 1e-8:
                    if route_step != self._model_free_runtime_route_step:
                        self._model_free_runtime_route_cached_mass = 0.0
                        self._model_free_runtime_route_total_mass = 0.0
                        self._model_free_runtime_route_cached_routes = 0.0
                        self._model_free_runtime_route_total_routes = 0.0
                        self._model_free_runtime_route_cached_unique = 0.0
                        self._model_free_runtime_route_total_unique = 0.0
                    self._model_free_runtime_route_cached_mass += cached_mass
                    self._model_free_runtime_route_total_mass += total_mass
                    self._model_free_runtime_route_cached_routes += (
                        route_features["cached_routes"]
                    )
                    self._model_free_runtime_route_total_routes += (
                        route_features["total_routes"]
                    )
                    self._model_free_runtime_route_cached_unique += (
                        route_features["cached_unique"]
                    )
                    self._model_free_runtime_route_total_unique += (
                        route_features["total_unique"]
                    )
                    overlap = (
                        self._model_free_runtime_route_cached_mass
                        / self._model_free_runtime_route_total_mass
                    )
                    floor = float(
                        getattr(
                            self.config,
                            "acceptance_model_free_route_floor",
                            0.5,
                        )
                    )
                    factor = overlap / floor if floor > 0.0 else 1.0
                    self._model_free_runtime_route_overlap = overlap
                    self._model_free_runtime_route_factor = min(
                        1.0, max(0.0, factor)
                    )
                    self._model_free_runtime_route_step = route_step
            if not getattr(self, "_skip_metadata_observe", False):
                mode = str(item["mode"])
                step_id = int(item["step_id"])
                if mode == "prefill":
                    observe_call_t0 = perf_counter()
                    observe_stats = prefetch_runtime.observe_prefill(runtime_meta, step_id=step_id)
                    observe_call_ms = (perf_counter() - observe_call_t0) * 1000.0
                elif mode == "draft":
                    observe_call_t0 = perf_counter()
                    if early_draft_meta is None:
                        observe_stats = prefetch_runtime.observe_draft(runtime_meta, step_id=step_id)
                    else:
                        observe_stats = prefetch_runtime.observe_draft(runtime_meta, step_id=step_id,
                            _published_runtime_meta=early_draft_meta)
                    observe_call_ms = (perf_counter() - observe_call_t0) * 1000.0
                elif mode in ("verify", "verify_kt_hybrid"):
                    observe_call_t0 = perf_counter()
                    observe_stats = prefetch_runtime.observe_verify(runtime_meta, step_id=step_id)
                    observe_call_ms = (perf_counter() - observe_call_t0) * 1000.0
                    if bool(item["record_verify_consumed"]):
                        consumed_t0 = perf_counter()
                        prefetch_runtime.record_verify_consumed(runtime_meta, step_id=step_id)
                        record_consumed_ms = (perf_counter() - consumed_t0) * 1000.0
            elif self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["metadata_observe_skipped_count"] += 1
            observe_ms = (perf_counter() - observe_t0) * 1000.0 + history_publish_ms

            submit_after_phase = item["submit_after_phase"]
            if submit_after_phase is not None:
                mode = str(item["mode"])
                stale_draft_submit = (
                    mode == "draft"
                    and (
                        (
                            self._prefetch_runtime_mode() == "draft_direct_active"
                            and int(item["step_id"]) != int(getattr(self, "_active_draft_prefetch_step_id", -1))
                        )
                        or (
                            self._prefetch_runtime_mode() == "draft_segment_indexed"
                            and (
                                not getattr(prefetch_runtime, "_draft_iteration_open", False)
                                or int(item["step_id"]) != int(getattr(
                                    self, "_active_draft_prefetch_step_id", -1
                                ))
                            )
                        )
                    )
                )
                if stale_draft_submit:
                    self._profile["run_draft_submit_after_stale_skip_count"] += 1
                    if self._prefetch_runtime_mode() == "draft_segment_indexed":
                        self._profile["run_draft_missed_prefetch_window_count"] += 1
                        prefetch_runtime._profile["draft_segment_indexed_missed_prefetch_window_count"] += 1
                else:
                    submit_after_t0 = perf_counter()
                    self._submit_prefetch_after_metadata(
                        prefetch_runtime=prefetch_runtime,
                        mode=mode,
                        step_id=int(item["step_id"]),
                        phase=str(submit_after_phase),
                        frontier_layer_idx=item.get("frontier_layer_idx"),
                    )
                    submit_after_ms = (perf_counter() - submit_after_t0) * 1000.0

            prefetch_runtime.record_metadata_offload(
                mode=str(item["mode"]),
                num_bytes=int(handle.buffer_bytes),
                enqueue_ms=float(item["enqueue_ms"]),
                transfer_wait_ms=transfer_wait_ms,
                collect_ms=collect_ms,
                observe_ms=observe_ms,
            )

        runtime_lock_done = perf_counter()
        if publish is None and not getattr(self, "_skip_metadata_observe", False):
            self._publish_prefetch_candidate_view(runtime_meta, mode=mode, step_id=int(item["step_id"]))
        if self.profile_enabled and self.rank == 0:
            prefix = f"run_{item['mode']}_metadata"
            turnaround_ms = (perf_counter() * 1000.0) - float(item["enqueue_ts_ms"])
            with self._prefetch_profile_lock:
                self._profile[f"{prefix}_enqueue_ms"] += float(item["enqueue_ms"])
                self._profile[f"{prefix}_wait_ms"] += transfer_wait_ms
                self._profile[f"{prefix}_collect_ms"] += collect_ms
                self._profile[f"{prefix}_history_publish_ms"] += history_publish_ms
                self._profile[f"{prefix}_runtime_lock_wait_ms"] += (runtime_lock_entered-observe_t0)*1000
                self._profile[f"{prefix}_runtime_lock_hold_ms"] += (runtime_lock_done-runtime_lock_entered)*1000
                self._profile[f"{prefix}_observe_ms"] += observe_ms
                self._profile[f"{prefix}_observe_call_ms"] += observe_call_ms
                self._profile[f"{prefix}_record_consumed_ms"] += record_consumed_ms
                self._profile[f"{prefix}_mark_access_ms"] += float(observe_stats.get("mark_access_ms", 0.0))
                self._profile[f"{prefix}_queue_update_ms"] += float(observe_stats.get("queue_update_ms", 0.0))
                self._profile[f"{prefix}_queue_aggregate_ms"] += float(observe_stats.get("queue_aggregate_ms", 0.0))
                self._profile[f"{prefix}_queue_filter_ms"] += float(observe_stats.get("queue_filter_ms", 0.0))
                self._profile[f"{prefix}_queue_entry_update_ms"] += float(observe_stats.get("queue_entry_update_ms", 0.0))
                self._profile[f"{prefix}_segment_index_aggregate_ms"] += float(observe_stats.get("segment_index_aggregate_ms", 0.0))
                self._profile[f"{prefix}_segment_index_filter_ms"] += float(observe_stats.get("segment_index_filter_ms", 0.0))
                self._profile[f"{prefix}_segment_index_entry_update_ms"] += float(observe_stats.get("segment_index_entry_update_ms", 0.0))
                self._profile[f"{prefix}_segment_index_rank_cache_rebuild_ms"] += float(
                    observe_stats.get("segment_index_rank_cache_rebuild_ms", 0.0)
                )
                self._profile[f"{prefix}_segment_index_rank_cache_rebuild_count"] += float(
                    observe_stats.get("segment_index_rank_cache_rebuild_count", 0.0)
                )
                self._profile[f"{prefix}_observe_verify_rank_guard_ms"] += float(observe_stats.get("observe_verify_rank_guard_ms", 0.0))
                self._profile[f"{prefix}_observe_verify_segment_index_ms"] += float(observe_stats.get("observe_verify_segment_index_ms", 0.0))
                self._profile[f"{prefix}_observe_verify_runtime_meta_call_ms"] += float(observe_stats.get("observe_verify_runtime_meta_call_ms", 0.0))
                self._profile[f"{prefix}_async_turnaround_ms"] += turnaround_ms
                if item["mode"] in {"draft", "verify", "verify_kt_hybrid"}:
                    self._profile[f"run_{item['mode']}_submit_after_ms"] += submit_after_ms
                if processing_origin == "worker":
                    self._profile["prefetch_async_worker_item_count"] += 1
                    self._profile["prefetch_async_worker_wait_ms"] += transfer_wait_ms
                    self._profile["prefetch_async_worker_collect_ms"] += collect_ms
                    self._profile["prefetch_async_worker_observe_ms"] += observe_ms
                    self._profile["prefetch_async_worker_submit_ms"] += submit_after_ms
                    self._profile["prefetch_async_worker_turnaround_ms"] += turnaround_ms

            process_start_ms = float(item["enqueue_ts_ms"]) + float(item["enqueue_ms"])
            self._trace_prefetch_interval(
                name=f"{item['mode']}_metadata_wait",
                start_ms=process_start_ms,
                duration_ms=transfer_wait_ms,
                step_id=int(item["step_id"]),
                mode=str(item["mode"]),
                tid=processing_origin,
            )
            self._trace_prefetch_interval(
                name=f"{item['mode']}_metadata_process",
                start_ms=process_start_ms + transfer_wait_ms,
                duration_ms=collect_ms + observe_ms + submit_after_ms,
                step_id=int(item["step_id"]),
                mode=str(item["mode"]),
                tid=processing_origin,
            )

        return True

    def _prefetch_worker_main(self) -> None:
        while True:
            queue_obj = self._prefetch_worker_queue
            if queue_obj is None:
                return
            item = queue_obj.get()
            if item is None:
                return
            yield_after_item = bool(getattr(self.config, "prefetch_metadata_worker_yield", False))
            try:
                self._process_prefetch_metadata_item(item, block=True, processing_origin="worker")
            except BaseException as exc:
                with self._prefetch_worker_cv:
                    if self._prefetch_worker_error is None:
                        self._prefetch_worker_error = exc
            finally:
                # Account before outstanding reaches zero, so profile reset at
                # a request boundary cannot move the count into the next one.
                if yield_after_item and self.profile_enabled and self.rank == 0:
                    with self._prefetch_profile_lock:
                        self._profile["prefetch_metadata_worker_yield_count"] += 1
                key = item.get("buffer_key")
                handle = item.get("handle")
                host_buffer_slot = int(item.get("host_buffer_slot", 0))
                with self._prefetch_worker_cv:
                    self._prefetch_worker_outstanding = max(0, self._prefetch_worker_outstanding - 1)
                    if isinstance(key, tuple):
                        slot_key = (*key, host_buffer_slot)
                        remaining = self._prefetch_worker_key_counts.get(slot_key, 0) - 1
                        if remaining > 0:
                            self._prefetch_worker_key_counts[slot_key] = remaining
                        else:
                            self._prefetch_worker_key_counts.pop(slot_key, None)
                        device_handles = [x for x in self._prefetch_device_handles.get(key, []) if x is not handle]
                        if device_handles:
                            self._prefetch_device_handles[key] = device_handles
                        else:
                            self._prefetch_device_handles.pop(key, None)
                    self._prefetch_worker_cv.notify_all()

            if yield_after_item:
                # Small NumPy calls can repeatedly reacquire the GIL while a
                # runnable model thread waits. Yield only after releasing both
                # the runtime lock and the host-buffer lease/condition lock.
                sleep(0)

    def _shutdown_prefetch_worker(self) -> None:
        self._ensure_prefetch_internal_state()
        if not getattr(self, "_prefetch_async_enabled", False):
            return
        queue_obj = getattr(self, "_prefetch_worker_queue", None)
        worker = getattr(self, "_prefetch_worker_thread", None)
        if queue_obj is not None:
            queue_obj.put(None)
        if worker is not None:
            worker.join(timeout=5.0)
        self._prefetch_worker_queue = None
        self._prefetch_worker_thread = None
        boundary_queue = getattr(self, "_verify_boundary_worker_queue", None)
        boundary_worker = getattr(self, "_verify_boundary_worker_thread", None)
        if boundary_queue is not None:
            boundary_queue.put(None)
        if boundary_worker is not None:
            boundary_worker.join(timeout=5.0)
        self._verify_boundary_worker_queue = None
        self._verify_boundary_worker_thread = None

    def _enqueue_prefetch_metadata(
        self,
        *,
        mode: str,
        step_id: int,
        handle,
        enqueue_ms: float,
        host_buffer_slot: int = 0,
        submit_after_phase: str | None = None,
        record_verify_consumed: bool = False,
        frontier_layer_idx: int | None = None,
        record_model_free_route: bool = False,
    ) -> None:
        self._ensure_prefetch_internal_state()
        if handle is None:
            return
        item = {
            "mode": mode,
            "step_id": int(step_id),
            "handle": handle,
            "enqueue_ms": float(enqueue_ms),
            "enqueue_ts_ms": perf_counter() * 1000.0,
            "submit_after_phase": submit_after_phase,
            "record_verify_consumed": bool(record_verify_consumed),
            "frontier_layer_idx": frontier_layer_idx,
            "record_model_free_route": bool(record_model_free_route),
            "buffer_key": self._prefetch_worker_key(mode=mode, handle=handle),
            "host_buffer_slot": int(host_buffer_slot),
        }
        if getattr(self, "_prefetch_async_enabled", False):
            self._raise_prefetch_worker_error()
            queue_obj = getattr(self, "_prefetch_worker_queue", None)
            if queue_obj is None:
                raise RuntimeError("Prefetch async worker queue is not initialized")
            with self._prefetch_worker_cv:
                self._prefetch_worker_outstanding += 1
                self._prefetch_worker_key_counts[
                    (*item["buffer_key"], int(item["host_buffer_slot"]))
                ] += 1
                self._prefetch_device_handles[item["buffer_key"]].append(handle)
                queue_depth = self._prefetch_worker_outstanding
            if self.profile_enabled and self.rank == 0:
                with self._prefetch_profile_lock:
                    self._profile["prefetch_async_enqueue_count"] += 1
                    self._profile["prefetch_async_queue_depth_sum"] += queue_depth
                    self._profile["prefetch_async_queue_depth_max"] = max(
                        float(self._profile.get("prefetch_async_queue_depth_max", 0.0)),
                        float(queue_depth),
                    )
            queue_obj.put(item)
            return
        pending = getattr(self, "_pending_prefetch_metadata", None)
        if pending is None:
            pending = []
            self._pending_prefetch_metadata = pending
        pending.append(item)

    def _flush_pending_prefetch_metadata(self, block: bool) -> None:
        self._ensure_prefetch_internal_state()
        self._raise_prefetch_worker_error()
        if getattr(self, "_prefetch_async_enabled", False):
            if block:
                self._wait_for_prefetch_async_drain()
            return
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        runtime_meta_recorder = getattr(self, "runtime_meta_recorder", None)
        if prefetch_runtime is None or runtime_meta_recorder is None:
            pending = getattr(self, "_pending_prefetch_metadata", None)
            if pending is not None:
                pending.clear()
            return

        pending: list[dict[str, object]] = []
        for item in getattr(self, "_pending_prefetch_metadata", []):
            if not self._process_prefetch_metadata_item(item, block=block, processing_origin="foreground"):
                pending.append(item)

        self._pending_prefetch_metadata = pending

    def _clone_perfect_match_meta(self, runtime_meta) -> dict[int, dict[str, torch.Tensor]]:
        out: dict[int, dict[str, torch.Tensor]] = {}
        if not runtime_meta:
            return out
        for layer_idx, meta in runtime_meta.items():
            selected = getattr(meta, "selected_experts", None)
            if selected is None:
                continue
            layer: dict[str, torch.Tensor] = {
                "selected_experts": selected.detach().to("cpu", dtype=torch.int64).clone(),
            }
            routing = getattr(meta, "routing_weights", None)
            if routing is not None:
                layer["routing_weights"] = routing.detach().to(
                    "cpu", dtype=torch.float32
                ).clone()
            route_status = getattr(meta, "route_status", None)
            if route_status is not None:
                layer["route_status"] = route_status.detach().to(
                    "cpu", dtype=torch.int8
                ).clone()
            out[int(layer_idx)] = layer
        return out

    def _observe_perfect_match_metadata(self, mode: str, step_id: int, runtime_meta) -> None:
        self._ensure_prefetch_internal_state()
        if not bool(getattr(self, "_draft_perfect_trace_enabled", False)):
            return
        if str(mode) in {"verify", "verify_kt_hybrid"}:
            cloned = self._clone_perfect_match_meta(runtime_meta)
            if cloned:
                self._draft_perfect_last_verify_meta = cloned
            return
        if str(mode) != "draft":
            return

        pending = getattr(self, "_draft_perfect_pending", None)
        if not pending:
            return
        min_step_id = int(pending.get("min_draft_step_id", -1))
        if int(step_id) < min_step_id:
            self._draft_perfect_profile["stale_draft_metadata_ignored_count"] += 1.0
            return
        cloned = self._clone_perfect_match_meta(runtime_meta)
        if not cloned:
            return
        step_key = int(step_id)
        pending_by_step = self._draft_perfect_draft_meta_by_step.setdefault(step_key, {})
        pending_by_step.update(cloned)
        expected_layers = len(getattr(self, "layer_caches", {}) or {})
        if expected_layers > 0 and len(pending_by_step) < expected_layers:
            return
        self._record_perfect_match_draft_token(pending, step_key, dict(pending_by_step))
        self._draft_perfect_draft_meta_by_step.pop(step_key, None)

    def _record_perfect_match_draft_token(
        self,
        pending: dict[str, object],
        step_id: int,
        draft_meta: dict[int, dict[str, torch.Tensor]],
    ) -> None:
        token_index = int(pending.get("checked_tokens", 0))
        max_check = int(pending.get("max_check_tokens", 0))
        if max_check > 0 and token_index >= max_check:
            return

        expected_layers = len(getattr(self, "layer_caches", {}) or {})
        present_layers = 0
        route_total = route_miss = route_hit = 0
        coverage_total = coverage_hit = 0
        pred_row_total = pred_row_hit = 0
        input_row_total = input_row_hit = 0
        pred_row_layer_exact_total = pred_row_layer_exact_hit = 0
        input_row_layer_exact_total = input_row_layer_exact_hit = 0

        verify_meta = pending.get("verify_meta")
        if not isinstance(verify_meta, dict):
            verify_meta = {}
        accepted = int(pending.get("accepted_draft_tokens", 0))
        rejected_start = int(pending.get("rejected_verify_row_start", accepted))

        for layer_idx, layer in draft_meta.items():
            selected = layer.get("selected_experts")
            if selected is None or selected.numel() == 0:
                continue
            draft_row = selected.reshape(selected.shape[0], -1)[0]
            present_layers += 1

            status = layer.get("route_status")
            if status is not None and status.numel() > 0:
                status_row = status.reshape(status.shape[0], -1)[0]
                route_total += int(status_row.numel())
                route_miss += int((status_row == 2).sum().item())
                route_hit += int((status_row == 1).sum().item())
            else:
                route_total += int(draft_row.numel())

            prev_layer = verify_meta.get(int(layer_idx))
            if not isinstance(prev_layer, dict):
                continue
            prev_selected = prev_layer.get("selected_experts")
            if prev_selected is None or prev_selected.numel() == 0:
                continue
            prev_selected = prev_selected.reshape(prev_selected.shape[0], -1)
            prev_rows = int(prev_selected.shape[0])

            if rejected_start < prev_rows:
                union_rows = prev_selected[rejected_start:prev_rows].reshape(-1)
                if union_rows.numel() > 0:
                    union = {int(x) for x in union_rows.tolist()}
                    coverage_total += int(draft_row.numel())
                    coverage_hit += sum(
                        1 for expert_id in draft_row.tolist() if int(expert_id) in union
                    )

            pred_row = accepted + token_index
            if 0 <= pred_row < prev_rows:
                prev_row = prev_selected[pred_row].reshape(-1)
                n = min(int(prev_row.numel()), int(draft_row.numel()))
                pred_row_total += n
                if n > 0:
                    pred_row_hit += int((draft_row[:n] == prev_row[:n]).sum().item())
                    pred_row_layer_exact_total += 1
                    pred_row_layer_exact_hit += int(
                        n == int(draft_row.numel())
                        and n == int(prev_row.numel())
                        and bool(torch.equal(draft_row, prev_row))
                    )

            input_row = accepted + 1 + token_index
            if 0 <= input_row < prev_rows:
                prev_row = prev_selected[input_row].reshape(-1)
                n = min(int(prev_row.numel()), int(draft_row.numel()))
                input_row_total += n
                if n > 0:
                    input_row_hit += int((draft_row[:n] == prev_row[:n]).sum().item())
                    input_row_layer_exact_total += 1
                    input_row_layer_exact_hit += int(
                        n == int(draft_row.numel())
                        and n == int(prev_row.numel())
                        and bool(torch.equal(draft_row, prev_row))
                    )

        token_perfect = (
            present_layers > 0
            and (expected_layers <= 0 or present_layers >= expected_layers)
            and route_total > 0
            and route_miss == 0
            and route_hit == route_total
        )
        pending["checked_tokens"] = token_index + 1
        for key, value in (
            ("route_total", route_total),
            ("route_miss", route_miss),
            ("coverage_total", coverage_total),
            ("coverage_hit", coverage_hit),
            ("pred_row_total", pred_row_total),
            ("pred_row_hit", pred_row_hit),
            ("input_row_total", input_row_total),
            ("input_row_hit", input_row_hit),
            ("pred_row_layer_exact_total", pred_row_layer_exact_total),
            ("pred_row_layer_exact_hit", pred_row_layer_exact_hit),
            ("input_row_layer_exact_total", input_row_layer_exact_total),
            ("input_row_layer_exact_hit", input_row_layer_exact_hit),
        ):
            pending[key] = int(pending.get(key, 0)) + int(value)

        if bool(pending.get("prefix_open", True)) and token_perfect:
            pending["perfect_prefix_len"] = int(pending.get("perfect_prefix_len", 0)) + 1
        else:
            pending["prefix_open"] = False
        if token_perfect:
            pending["perfect_tokens"] = int(pending.get("perfect_tokens", 0)) + 1

        oracle_covered = coverage_total > 0 and coverage_hit == coverage_total
        if bool(pending.get("oracle_prefix_open", True)) and oracle_covered:
            pending["oracle_prefix_len"] = int(pending.get("oracle_prefix_len", 0)) + 1
        else:
            pending["oracle_prefix_open"] = False
        if oracle_covered:
            pending["oracle_covered_tokens"] = int(pending.get("oracle_covered_tokens", 0)) + 1

        token_records = pending.setdefault("token_records", [])
        if isinstance(token_records, list) and len(token_records) < 32:
            token_records.append(
                {
                    "draft_step_id": int(step_id),
                    "token_index": int(token_index),
                    "perfect": bool(token_perfect),
                    "present_layers": int(present_layers),
                    "route_total": int(route_total),
                    "route_miss": int(route_miss),
                    "coverage_total": int(coverage_total),
                    "coverage_hit": int(coverage_hit),
                    "oracle_covered": bool(oracle_covered),
                    "pred_row_total": int(pred_row_total),
                    "pred_row_hit": int(pred_row_hit),
                    "input_row_total": int(input_row_total),
                    "input_row_hit": int(input_row_hit),
                }
            )

    def _finalize_perfect_match_pending(self) -> None:
        self._ensure_prefetch_internal_state()
        pending = getattr(self, "_draft_perfect_pending", None)
        if not pending:
            return
        checked = int(pending.get("checked_tokens", 0))
        prefix_len = int(pending.get("perfect_prefix_len", 0))
        perfect_tokens = int(pending.get("perfect_tokens", 0))
        oracle_prefix_len = int(pending.get("oracle_prefix_len", 0))
        oracle_covered_tokens = int(pending.get("oracle_covered_tokens", 0))
        route_total = int(pending.get("route_total", 0))
        route_miss = int(pending.get("route_miss", 0))
        coverage_total = int(pending.get("coverage_total", 0))
        coverage_hit = int(pending.get("coverage_hit", 0))
        profile = self._draft_perfect_profile
        if checked > 0:
            profile["followup_events"] += 1.0
            profile["checked_tokens"] += float(checked)
            profile["perfect_tokens"] += float(perfect_tokens)
            profile["perfect_prefix_token_sum"] += float(prefix_len)
            profile["oracle_covered_tokens"] += float(oracle_covered_tokens)
            profile["oracle_prefix_token_sum"] += float(oracle_prefix_len)
            profile["route_total"] += float(route_total)
            profile["route_miss"] += float(route_miss)
            profile["coverage_total"] += float(coverage_total)
            profile["coverage_hit"] += float(coverage_hit)
            for key in (
                "pred_row_total",
                "pred_row_hit",
                "input_row_total",
                "input_row_hit",
                "pred_row_layer_exact_total",
                "pred_row_layer_exact_hit",
                "input_row_layer_exact_total",
                "input_row_layer_exact_hit",
            ):
                profile[key] += float(int(pending.get(key, 0)))
            if prefix_len > 0:
                profile["prefix_ge1_events"] += 1.0
            if prefix_len >= checked:
                profile["prefix_full_checked_events"] += 1.0
            if oracle_prefix_len > 0:
                profile["oracle_prefix_ge1_events"] += 1.0
            if oracle_prefix_len >= checked:
                profile["oracle_prefix_full_checked_events"] += 1.0
        else:
            profile["no_followup_events"] += 1.0

        record = {
            "origin_step_index": int(pending.get("origin_step_index", -1)),
            "drafted_tokens": int(pending.get("drafted_tokens", 0)),
            "accepted_draft_tokens": int(pending.get("accepted_draft_tokens", 0)),
            "rejected_tokens": int(pending.get("rejected_tokens", 0)),
            "verify_trace_len": int(pending.get("verify_trace_len", 0)),
            "checked_tokens": checked,
            "perfect_tokens": perfect_tokens,
            "perfect_prefix_len": prefix_len,
            "oracle_covered_tokens": oracle_covered_tokens,
            "oracle_prefix_len": oracle_prefix_len,
            "route_total": route_total,
            "route_miss": route_miss,
            "coverage_total": coverage_total,
            "coverage_hit": coverage_hit,
            "pred_row_total": int(pending.get("pred_row_total", 0)),
            "pred_row_hit": int(pending.get("pred_row_hit", 0)),
            "input_row_total": int(pending.get("input_row_total", 0)),
            "input_row_hit": int(pending.get("input_row_hit", 0)),
            "refill_enabled": bool(pending.get("refill_enabled", False)),
            "refill_promoted": int(pending.get("refill_promoted", 0)),
            "refill_cpu_experts": int(pending.get("refill_cpu_experts", 0)),
            "refill_skipped_inflight": int(pending.get("refill_skipped_inflight", 0)),
            "token_records": list(pending.get("token_records", [])),
        }
        if len(self._draft_perfect_records) < int(getattr(self, "_draft_perfect_detail_limit", 256)):
            self._draft_perfect_records.append(record)
        self._draft_perfect_pending = None
        self._draft_perfect_draft_meta_by_step.clear()

    def _refill_rejected_verify_experts_for_perfect_match(
        self,
        pending: dict[str, object],
    ) -> None:
        if not bool(getattr(self, "_draft_perfect_refill_rejected", False)):
            return
        verify_meta = pending.get("verify_meta")
        if not isinstance(verify_meta, dict):
            return
        prefetch_runtime = getattr(self, "prefetch_runtime", None)
        if prefetch_runtime is not None:
            with self._prefetch_runtime_lock:
                publish_direct = getattr(prefetch_runtime, "publish_direct_active_ready", None)
                if publish_direct is not None:
                    publish_direct(step_id=int(getattr(self, "_prefetch_step_id", 0)))
                publish_ready = getattr(prefetch_runtime, "publish_ready", None)
                if publish_ready is not None:
                    publish_ready(step_id=int(getattr(self, "_prefetch_step_id", 0)))
                inflight_count = len(getattr(prefetch_runtime, "inflight", {}) or {})
            if inflight_count > 0:
                pending["refill_enabled"] = True
                pending["refill_skipped_inflight"] = int(inflight_count)
                self._draft_perfect_profile["refill_skipped_inflight_events"] += 1.0
                self._draft_perfect_profile["refill_skipped_inflight_count"] += float(inflight_count)
                return
        row_start = int(pending.get("rejected_verify_row_start", 0))
        profile = self._draft_perfect_profile
        promoted_total = cpu_total = evicted_total = skipped_total = 0
        transfer_ms_total = 0.0
        for layer_idx, layer in verify_meta.items():
            cache = getattr(self, "layer_caches", {}).get(int(layer_idx))
            if cache is None:
                continue
            selected = layer.get("selected_experts")
            if selected is None or selected.numel() == 0:
                continue
            selected = selected.reshape(selected.shape[0], -1)
            if row_start >= int(selected.shape[0]):
                continue
            rows = selected[row_start:]
            if rows.numel() == 0:
                continue
            routing = layer.get("routing_weights")
            if routing is None:
                routing_rows = torch.ones(rows.shape, dtype=torch.float32)
            else:
                routing = routing.reshape(routing.shape[0], -1)
                routing_rows = routing[row_start:].to(dtype=torch.float32)
            result = apply_verify_cache_fill_policy(
                layer_idx=int(layer_idx),
                selected_experts=rows,
                routing_weights=routing_rows,
                expert_cache=cache,
                step_id=int(getattr(self, "_prefetch_step_id", 0)),
                profile=None,
            )
            promoted_total += int(result.promoted_expert_count)
            cpu_total += int(result.cpu_expert_count)
            evicted_total += len(result.evicted_expert_ids)
            skipped_total += int(result.skipped_pending_count)
            transfer_ms_total += float(result.transfer_ms)
        if promoted_total > 0 and torch.cuda.is_available():
            torch.cuda.synchronize()
        pending["refill_enabled"] = True
        pending["refill_promoted"] = promoted_total
        pending["refill_cpu_experts"] = cpu_total
        pending["refill_evicted"] = evicted_total
        pending["refill_skipped_pending"] = skipped_total
        profile["refill_events"] += 1.0
        profile["refill_promoted"] += float(promoted_total)
        profile["refill_cpu_experts"] += float(cpu_total)
        profile["refill_evicted"] += float(evicted_total)
        profile["refill_skipped_pending"] += float(skipped_total)
        profile["refill_transfer_ms"] += transfer_ms_total

    def record_spec_acceptance_for_perfect_match(self, outcome: dict) -> None:
        self._ensure_prefetch_internal_state()
        if not bool(getattr(self, "_draft_perfect_trace_enabled", False)):
            return
        self._flush_pending_prefetch_metadata(block=True)
        self._finalize_perfect_match_pending()

        drafted = int(outcome.get("drafted_tokens", 0) or 0)
        accepted = int(outcome.get("accepted_draft_tokens", 0) or 0)
        rejected = int(outcome.get("rejected_tokens", max(0, drafted - accepted)) or 0)
        if drafted <= 0 or rejected <= 0:
            return
        verify_meta = self._draft_perfect_last_verify_meta
        if not verify_meta:
            self._draft_perfect_profile["reject_events_missing_verify_meta"] += 1.0
            return
        verify_trace_len = int(outcome.get("verify_trace_len", drafted + 1) or drafted + 1)
        max_check = int(
            os.getenv(
                "NANOVLLM_DRAFT_PERFECT_MATCH_MAX_CHECK_TOKENS",
                str(max(1, int(getattr(self.config, "max_draft_tokens", 1)))),
            )
            or "1"
        )
        pending: dict[str, object] = {
            "origin_step_index": int(outcome.get("step_index", -1) or -1),
            "drafted_tokens": drafted,
            "accepted_draft_tokens": accepted,
            "rejected_tokens": rejected,
            "verify_trace_len": verify_trace_len,
            "verify_meta": verify_meta,
            "rejected_verify_row_start": max(0, min(accepted, verify_trace_len)),
            "min_draft_step_id": int(getattr(self, "_prefetch_step_id", 0)) + 1,
            "max_check_tokens": max(1, max_check),
            "checked_tokens": 0,
            "perfect_tokens": 0,
            "perfect_prefix_len": 0,
            "prefix_open": True,
            "oracle_covered_tokens": 0,
            "oracle_prefix_len": 0,
            "oracle_prefix_open": True,
            "route_total": 0,
            "route_miss": 0,
            "coverage_total": 0,
            "coverage_hit": 0,
            "pred_row_total": 0,
            "pred_row_hit": 0,
            "input_row_total": 0,
            "input_row_hit": 0,
            "pred_row_layer_exact_total": 0,
            "pred_row_layer_exact_hit": 0,
            "input_row_layer_exact_total": 0,
            "input_row_layer_exact_hit": 0,
            "token_records": [],
        }
        self._draft_perfect_profile["reject_events"] += 1.0
        self._draft_perfect_profile["rejected_tokens"] += float(rejected)
        self._draft_perfect_pending = pending
        self._refill_rejected_verify_experts_for_perfect_match(pending)
