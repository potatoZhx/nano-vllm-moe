"""PrefetchRuntime: base implementation and legacy submission paths.

DEPRECATED(P1): the legacy submission paths (global-queue, direct-active)
are only reachable with prefetch_runtime_kind="legacy"; the mainline uses
PredictivePrefetchRuntime.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict
from dataclasses import dataclass
from math import isfinite

import torch

from nanovllm.config import Config
from nanovllm.expert.cache import ActiveReservation, LayerExpertCache, PublishedExpert, StagingReservation
from nanovllm.expert.cpu_weights import CpuExpertWeights, copy_expert_tensor
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU, ModelRuntimeMetaRecorder
from nanovllm.scheduling.cache_strategy import CacheStrategy, LFURankGuardStrategy
from nanovllm.scheduling.prefetch_strategy import PrefetchStrategy



from nanovllm.expert.prefetcher.indexes import (
    DualQueueSegmentIndex,
    GlobalWarmStartQueue,
    PrefetchCandidate,
    PrefetchTicket,
    SegmentCandidateIndex,
    compute_priority,
    select_predictive_victim_slot,
)

_NON_DEFERRED_SOURCES = frozenset({
    "draft_direct_active",
    "verify_layer_predict",
    "predictive_phase1",
})


class PrefetchRuntime:
    def __init__(
        self,
        config: Config,
        layer_caches: dict[int, LayerExpertCache],
        cpu_expert_pool: dict[int, dict[int, dict[str, torch.Tensor]]],
        cache_strategy: CacheStrategy,
        prefetch_strategy: PrefetchStrategy,
        runtime_meta_recorder: ModelRuntimeMetaRecorder,
    ):
        self.config = config
        self.layer_caches = layer_caches
        self.cpu_expert_pool = cpu_expert_pool
        self.cache_strategy = cache_strategy
        self.prefetch_strategy = prefetch_strategy
        self.runtime_meta_recorder = runtime_meta_recorder
        # Recent-publication residency and verify-consumption accounting are
        # diagnostic-only: they do not affect admission, ranking, eviction,
        # or speculative draft-length decisions.
        self._consumption_diagnostics_enabled = bool(
            getattr(config, "engine_profile", False)
            or getattr(config, "spec_profile", False)
            or getattr(config, "transfer_aware_profile", False)
        )

        self.global_queue = GlobalWarmStartQueue(config)
        self.long_term_segment_index = SegmentCandidateIndex(config)
        self.draft_segment_index = SegmentCandidateIndex(config)
        self.verify_segment_index = SegmentCandidateIndex(config)
        self.verify_segment_index.segment_size = max(1, int(getattr(config, "verify_prefetch_segment_size", 12)))
        self.transfer_streams: list[torch.cuda.Stream | None] = []
        self.transfer_stream: torch.cuda.Stream | None = None
        self._next_transfer_stream_idx = 0
        self._initialize_transfer_stream_pool()
        self.metadata_stream = torch.cuda.Stream() if torch.cuda.is_available() else None
        self.publish_stream = torch.cuda.Stream() if torch.cuda.is_available() else None

        self.inflight: dict[tuple[int, int], PrefetchTicket] = {}
        self._profile = defaultdict(float)
        self._fine_profile_enabled = bool(
            getattr(config, "engine_profile", False)
            and getattr(config, "perf_profile_level", "basic") == "detailed"
        ) or os.getenv("NANOVLLM_PREFETCH_FINE_PROFILE", "0").strip().lower() in {
            "1", "true", "yes", "on"
        }
        self._recent_published: dict[tuple[int, int], int] = {}
        self._recent_published_source: dict[tuple[int, int], str] = {}
        self._draft_direct_active_budget = self._initial_draft_direct_active_budget()
        self._draft_segment_indexed_budget = self._initial_draft_direct_active_budget()
        self._draft_iteration_open = False
        self._active_draft_iteration_steps: set[int] = set()
        self._draft_segment_indexed_submit_by_segment = defaultdict(int)
        self._draft_segment_indexed_ready_by_segment = defaultdict(int)
        self._draft_segment_indexed_success_by_segment = defaultdict(int)
        self._draft_segment_indexed_consumed_by_segment = defaultdict(int)
        self._prefetch_submit_count_by_source = defaultdict(int)
        self._prefetch_completed_count_by_source = defaultdict(int)
        self._prefetch_published_count_by_source = defaultdict(int)
        self._prefetch_late_count_by_source = defaultdict(int)
        self._prefetch_submitted_bytes_by_source = defaultdict(int)
        self._prefetch_completed_bytes_by_source = defaultdict(int)
        self._prefetch_published_bytes_by_source = defaultdict(int)
        self._prefetch_late_bytes_by_source = defaultdict(int)
        self._prefetch_transfer_enqueue_ms_by_source = defaultdict(float)
        self._prefetch_completion_latency_ms_by_source = defaultdict(float)
        self._prefetch_submit_count_by_stream = defaultdict(int)
        self._prefetch_submitted_bytes_by_stream = defaultdict(int)
        self._prefetch_transfer_enqueue_ms_by_stream = defaultdict(float)
        self._prefetch_completion_latency_ms_by_stream = defaultdict(float)
        self._transfer_lifecycle_events: list[dict[str, object]] = []
        self._draft_m3_layers_by_step: dict[int, dict[int, bool]] = {}
        self._draft_m3_step0_steps: set[int] = set()
        self._draft_m3_next_is_step0 = True

    def _initialize_transfer_stream_pool(self) -> None:
        stream_count = max(
            1,
            int(getattr(self.config, "prefetch_transfer_stream_count", 1)),
        )
        if torch.cuda.is_available():
            self.transfer_streams = [torch.cuda.Stream() for _ in range(stream_count)]
        else:
            self.transfer_streams = [None] * stream_count
        self.transfer_stream = self.transfer_streams[0]
        self._next_transfer_stream_idx = 0

    def _acquire_transfer_stream(self) -> tuple[int, torch.cuda.Stream | None]:
        stream_idx = self._next_transfer_stream_idx
        self._next_transfer_stream_idx = (stream_idx + 1) % len(self.transfer_streams)
        return stream_idx, self.transfer_streams[stream_idx]

    @staticmethod
    def _expert_weight_bytes(weights: dict[str, torch.Tensor]) -> int:
        return sum(
            int(weights[name].numel()) * int(weights[name].element_size())
            for name in ("gate_up", "down")
        )

    def _begin_prefetch_transfer(
        self,
        *,
        cache: LayerExpertCache,
        reservation: ActiveReservation | StagingReservation,
        weights: dict[str, torch.Tensor],
        source: str,
        direct_active: bool,
    ) -> tuple[object, float, float, int, int]:
        stream_idx, transfer_stream = self._acquire_transfer_stream()
        submit_ts_ms = time.perf_counter() * 1000.0
        enqueue_t0 = time.perf_counter()
        packed_kwargs = {}
        if getattr(self.config, "prefetch_packed_transfer", False):
            packed = weights.get("packed")
            # A backend may replace pool tensors with NUMA shards. Never use a
            # packed snapshot after that replacement; preserve its normal copy.
            if (isinstance(packed, CpuExpertWeights) and packed.flat is not None
                    and packed.gate_up is weights["gate_up"] and packed.down is weights["down"]):
                packed_kwargs["packed_cpu"] = packed.flat
        if direct_active:
            ready_event = cache.begin_async_put_to_active(
                reservation=reservation,
                gate_up_cpu=weights["gate_up"],
                down_cpu=weights["down"],
                stream=transfer_stream,
                **packed_kwargs,
            )
        else:
            ready_event = cache.begin_async_put_to_staging(
                reservation=reservation,
                gate_up_cpu=weights["gate_up"],
                down_cpu=weights["down"],
                stream=transfer_stream,
                **packed_kwargs,
            )
        enqueue_ms = (time.perf_counter() - enqueue_t0) * 1000.0
        num_bytes = self._expert_weight_bytes(weights)
        self._profile["prefetch_transfer_enqueue_ms"] += enqueue_ms
        self._profile[f"{source}_prefetch_transfer_enqueue_ms"] += enqueue_ms
        self._prefetch_transfer_enqueue_ms_by_source[source] += enqueue_ms
        self._prefetch_transfer_enqueue_ms_by_stream[stream_idx] += enqueue_ms
        return ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx

    def _reserve_predictive_segment_slot(
        self,
        *,
        cache: LayerExpertCache,
        layer_idx: int,
        active_slot_idx: int,
        expert_idx: int,
    ) -> tuple[ActiveReservation | None, bool]:
        """Choose deferred staging or a segment-safe direct active write."""
        mode = str(getattr(
            self.config, "predictive_segment_direct_active_mode", "off"
        ))
        previous = int(cache.slot_to_expert[active_slot_idx])
        segment_safe = mode == "all" or (mode == "empty" and previous < 0)
        if segment_safe:
            reservation = cache.reserve_active_slot_for_prefetch_segment_safe(
                layer_idx=layer_idx,
                active_slot_idx=active_slot_idx,
                expert_idx=expert_idx,
            )
        else:
            reservation = cache.reserve_active_slot_for_prefetch_deferred(
                layer_idx=layer_idx,
                active_slot_idx=active_slot_idx,
                expert_idx=expert_idx,
            )
        if reservation is not None:
            if segment_safe:
                self._profile["segment_safe_active_prefetch_submit_count"] += 1
                suffix = "empty" if previous < 0 else "occupied"
                self._profile[f"segment_safe_active_{suffix}_submit_count"] += 1
            else:
                self._profile["segment_deferred_prefetch_submit_count"] += 1
        return reservation, segment_safe

    def _record_prefetch_submitted(self, ticket: PrefetchTicket) -> None:
        source = str(ticket.source)
        num_bytes = int(ticket.num_bytes)
        self._profile["prefetch_submitted_bytes"] += num_bytes
        self._profile[f"{source}_prefetch_submitted_bytes"] += num_bytes
        self._prefetch_submit_count_by_source[source] += 1
        self._prefetch_submitted_bytes_by_source[source] += num_bytes
        self._prefetch_submit_count_by_stream[int(ticket.transfer_stream_idx)] += 1
        self._prefetch_submitted_bytes_by_stream[int(ticket.transfer_stream_idx)] += num_bytes
        self._profile["prefetch_max_inflight_observed"] = max(
            float(self._profile.get("prefetch_max_inflight_observed", 0.0)),
            float(len(self.inflight)),
        )
        self._record_transfer_lifecycle("submit", ticket)

    def _record_prefetch_completed(self, ticket: PrefetchTicket) -> None:
        source = str(ticket.source)
        num_bytes = int(ticket.num_bytes)
        latency_ms = max(0.0, time.perf_counter() * 1000.0 - float(ticket.submit_ts_ms))
        self._profile["prefetch_completed_bytes"] += num_bytes
        self._profile["prefetch_completion_latency_ms"] += latency_ms
        self._profile[f"{source}_prefetch_completed_bytes"] += num_bytes
        self._profile[f"{source}_prefetch_completion_latency_ms"] += latency_ms
        self._prefetch_completed_count_by_source[source] += 1
        self._prefetch_completed_bytes_by_source[source] += num_bytes
        self._prefetch_completion_latency_ms_by_source[source] += latency_ms
        self._prefetch_completion_latency_ms_by_stream[int(ticket.transfer_stream_idx)] += latency_ms
        self._record_transfer_lifecycle("ready", ticket)

    def _record_prefetch_published(self, ticket: PrefetchTicket) -> None:
        source = str(ticket.source)
        num_bytes = int(ticket.num_bytes)
        self._profile["prefetch_published_bytes"] += num_bytes
        self._profile[f"{source}_prefetch_published_bytes"] += num_bytes
        self._prefetch_published_count_by_source[source] += 1
        self._prefetch_published_bytes_by_source[source] += num_bytes
        self._record_transfer_lifecycle("publish", ticket)

    def _record_prefetch_residency_published(
        self,
        ticket: PrefetchTicket,
        *,
        step_id: int,
    ) -> None:
        if not bool(getattr(self, "_consumption_diagnostics_enabled", False)):
            return
        key = (int(ticket.layer_idx), int(ticket.expert_idx))
        self._recent_published[key] = int(step_id)
        self._recent_published_source[key] = str(ticket.source)

    def _record_prefetch_late(self, ticket: PrefetchTicket) -> None:
        source = str(ticket.source)
        num_bytes = int(ticket.num_bytes)
        self._profile["prefetch_late_bytes"] += num_bytes
        self._profile[f"{source}_prefetch_late_bytes"] += num_bytes
        self._prefetch_late_count_by_source[source] += 1
        self._prefetch_late_bytes_by_source[source] += num_bytes
        self._record_transfer_lifecycle("late", ticket)

    def _record_transfer_lifecycle(
        self,
        event: str,
        ticket: PrefetchTicket,
    ) -> None:
        if not bool(getattr(self.config, "transfer_aware_profile", False)):
            return
        now_ms = time.perf_counter() * 1000.0
        self._transfer_lifecycle_events.append(
            {
                "event": str(event),
                "timestamp_ms": float(now_ms),
                "latency_from_submit_ms": max(
                    0.0, now_ms - float(ticket.submit_ts_ms)
                ),
                "step_id": int(ticket.step_id),
                "layer_idx": int(ticket.layer_idx),
                "expert_idx": int(ticket.expert_idx),
                "source": str(ticket.source),
                "direct_active": bool(ticket.direct_active),
                "active_slot_idx": int(ticket.active_slot_idx),
                "active_slot_prev_expert": int(
                    ticket.active_slot_prev_expert
                ),
                "segment_id": int(ticket.segment_id),
                "num_bytes": int(ticket.num_bytes),
                "transfer_stream_idx": int(ticket.transfer_stream_idx),
            }
        )

    def _initial_draft_direct_active_budget(self) -> int:
        return max(
            0,
            int(getattr(self.config, "draft_prefetch_max_per_boundary", getattr(self.config, "prefetch_step_budget", 0))),
        )

    def _segment_indexed_enabled(self) -> bool:
        return str(getattr(self.config, "prefetch_runtime_mode", "baseline_staging")) == "draft_segment_indexed"

    def _segment_id_for_layer(self, layer_idx: int) -> int:
        return int(layer_idx) // int(self.draft_segment_index.segment_size)

    def _draft_segment_indexed_target_segment_id(self, frontier_layer_idx: int | None) -> int | None:
        frontier = None if frontier_layer_idx is None else int(frontier_layer_idx)
        if frontier is None:
            if not self.layer_caches:
                return None
            frontier = max(int(layer_idx) for layer_idx in self.layer_caches.keys())
        return self._segment_id_for_layer(int(frontier))

    def _rollback_round_loaded_prefetch(self, layer_idx: int, expert_idx: int) -> None:
        return None

    def _mark_draft_m3_step_start(self, step_id: int) -> None:
        sid = int(step_id)
        if self._draft_m3_next_is_step0:
            self._draft_m3_step0_steps.add(sid)
            self._draft_m3_next_is_step0 = False

    def _record_draft_m3_cache_hits(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        step_id: int,
    ) -> None:
        if not runtime_meta or not self.layer_caches:
            return
        sid = int(step_id)
        layer_hits = self._draft_m3_layers_by_step.setdefault(sid, {})
        for layer_idx, meta in runtime_meta.items():
            li = int(layer_idx)
            cache = self.layer_caches.get(li)
            if cache is None:
                continue
            if meta.aggregated_expert_ids is not None:
                expert_ids = meta.aggregated_expert_ids.reshape(-1)
            elif meta.selected_experts is not None:
                expert_ids = meta.selected_experts.reshape(-1)
            else:
                continue
            if expert_ids.numel() <= 0:
                continue
            if getattr(self.config, "prefetch_metadata_stats_backend", "torch") == "numpy" and expert_ids.device.type == "cpu":
                unique = set(expert_ids.to(dtype=torch.int64).tolist())
            else:
                unique = torch.unique(expert_ids.to(device=torch.device("cpu"), dtype=torch.int64)).tolist()
            layer_hits[li] = all(cache.is_cached_cpu(int(eid)) for eid in unique)

        expected_layers = len(self.layer_caches)
        if len(layer_hits) < expected_layers:
            return
        perfect = all(layer_hits.get(int(layer_idx), False) for layer_idx in self.layer_caches)
        self._profile["draft_m3_group_count"] += 1.0
        if perfect:
            self._profile["draft_m3_perfect_count"] += 1.0
        if sid in self._draft_m3_step0_steps:
            self._profile["draft_m3_step0_group_count"] += 1.0
            if perfect:
                self._profile["draft_m3_step0_perfect_count"] += 1.0
            self._draft_m3_step0_steps.discard(sid)
        self._draft_m3_layers_by_step.pop(sid, None)

    @staticmethod
    def _format_segment_counts(counts: defaultdict[int, int] | dict[int, int]) -> dict[str, int]:
        return {str(int(segment_id)): int(value) for segment_id, value in sorted(counts.items())}

    def begin_draft_iteration(self, step_id: int) -> None:
        if not self._segment_indexed_enabled():
            return
        if not self._draft_iteration_open:
            self.draft_segment_index.clear()
            self._active_draft_iteration_steps.clear()
            self._mark_draft_m3_step_start(step_id)
            self._draft_iteration_open = True
        self._active_draft_iteration_steps.add(int(step_id))

    def end_draft_iteration(self) -> None:
        if not self._segment_indexed_enabled():
            return
        self.draft_segment_index.clear()
        self._active_draft_iteration_steps.clear()
        self._draft_iteration_open = False

    def observe_runtime_meta(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        source: str,
        step_id: int,
        *,
        update_global_queue: bool = True,
        segment_index: SegmentCandidateIndex | None = None,
    ) -> dict[str, float]:
        if runtime_meta is None:
            return {}
        observe_t0 = time.perf_counter()
        mark_access_t0 = time.perf_counter()
        for layer_idx, meta in runtime_meta.items():
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                continue
            if meta.aggregated_expert_ids is not None:
                cache.mark_access_aggregated(
                    meta.aggregated_expert_ids,
                    meta.aggregated_activation_count,
                    meta.aggregated_score_sum,
                    step_id=step_id,
                )
            elif meta.selected_experts is not None:
                cache.mark_access(meta.selected_experts, meta.routing_weights, step_id=step_id)
        mark_access_ms = (time.perf_counter() - mark_access_t0) * 1000.0

        queue_update_t0 = time.perf_counter()
        queue_stats = defaultdict(float)
        if update_global_queue:
            queue_stats.update(
                self.global_queue.update_from_runtime_meta(
                    runtime_meta=runtime_meta,
                    source=source,
                    step_id=step_id,
                    layer_caches=self.layer_caches,
                )
            )
        if segment_index is not None:
            segment_stats = segment_index.update_from_runtime_meta(
                runtime_meta=runtime_meta,
                source=source,
                step_id=step_id,
                layer_caches=self.layer_caches,
            )
            for key, value in segment_stats.items():
                queue_stats[key] += float(value)
        queue_update_ms = (time.perf_counter() - queue_update_t0) * 1000.0
        self._profile["observe_runtime_meta_count"] += 1.0
        self._profile["observe_runtime_meta_ms"] += (time.perf_counter() - observe_t0) * 1000.0
        self._profile["observe_mark_access_ms"] += mark_access_ms
        self._profile["observe_queue_update_ms"] += queue_update_ms
        for key, value in queue_stats.items():
            self._profile[key] += float(value)
        out = {
            "mark_access_ms": mark_access_ms,
            "queue_update_ms": queue_update_ms,
            "queue_aggregate_ms": float(queue_stats.get("queue_aggregate_ms", 0.0)),
            "queue_filter_ms": float(queue_stats.get("queue_filter_ms", 0.0)),
            "queue_entry_update_ms": float(queue_stats.get("queue_entry_update_ms", 0.0)),
            "segment_index_aggregate_ms": float(queue_stats.get("segment_index_aggregate_ms", 0.0)),
            "segment_index_filter_ms": float(queue_stats.get("segment_index_filter_ms", 0.0)),
            "segment_index_entry_update_ms": float(queue_stats.get("segment_index_entry_update_ms", 0.0)),
            "segment_index_rank_cache_rebuild_ms": float(
                queue_stats.get("segment_index_rank_cache_rebuild_ms", 0.0)
            ),
            "segment_index_rank_cache_rebuild_count": float(
                queue_stats.get("segment_index_rank_cache_rebuild_count", 0.0)
            ),
        }
        return out

    def observe_prefill(self, runtime_meta: dict[int, LayerRuntimeMetaCPU] | None, step_id: int) -> dict[str, float]:
        if bool(self.config.prefetch_use_prefill_history):
            return self.observe_runtime_meta(
                runtime_meta,
                source="prefill_history",
                step_id=step_id,
                segment_index=self.long_term_segment_index if self._segment_indexed_enabled() else None,
            )
        return {}

    def observe_draft(self, runtime_meta: dict[int, LayerRuntimeMetaCPU] | None, step_id: int) -> dict[str, float]:
        if bool(self.config.prefetch_use_draft_live):
            if self._segment_indexed_enabled():
                active_steps = self._active_draft_iteration_steps
                is_active = not active_steps or int(step_id) in active_steps
                if not is_active:
                    self._profile["draft_segment_indexed_stale_metadata_observe_count"] += 1
                else:
                    self._record_draft_m3_cache_hits(runtime_meta, step_id)
                return self.observe_runtime_meta(
                    runtime_meta,
                    source="draft_live",
                    step_id=step_id,
                    update_global_queue=False,
                    segment_index=self.draft_segment_index if is_active else None,
                )
            return self.observe_runtime_meta(runtime_meta, source="draft_live", step_id=step_id)
        return {}

    def observe_verify(self, runtime_meta: dict[int, LayerRuntimeMetaCPU] | None, step_id: int) -> dict[str, float]:
        rank_guard_t0 = time.perf_counter()
        self._update_rank_guard_scores(runtime_meta)
        rank_guard_ms = (time.perf_counter() - rank_guard_t0) * 1000.0
        segment_index_ms = 0.0
        if runtime_meta is not None:
            segment_index_t0 = time.perf_counter()
            self.verify_segment_index.update_from_runtime_meta(
                runtime_meta, "verify_history", step_id, self.layer_caches,
            )
            segment_index_ms = (time.perf_counter() - segment_index_t0) * 1000.0
        self._profile["observe_verify_rank_guard_ms"] += rank_guard_ms
        self._profile["observe_verify_segment_index_ms"] += segment_index_ms
        if bool(self.config.prefetch_use_verify_history):
            runtime_t0 = time.perf_counter()
            out = self.observe_runtime_meta(
                runtime_meta,
                source="verify_history",
                step_id=step_id,
                segment_index=self.long_term_segment_index if self._segment_indexed_enabled() else None,
            )
            runtime_ms = (time.perf_counter() - runtime_t0) * 1000.0
            self._profile["observe_verify_runtime_meta_call_ms"] += runtime_ms
            out["observe_verify_rank_guard_ms"] = rank_guard_ms
            out["observe_verify_segment_index_ms"] = segment_index_ms
            out["observe_verify_runtime_meta_call_ms"] = runtime_ms
            return out
        return {}

    def _update_rank_guard_scores(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
    ) -> None:
        if not isinstance(self.cache_strategy, LFURankGuardStrategy):
            return
        if not runtime_meta:
            return
        for layer_idx, meta in runtime_meta.items():
            if meta.selected_experts is not None:
                self.cache_strategy.update_rank_scores_from_routing(
                    int(layer_idx), meta.selected_experts,
                )

    def submit_from_global_queue(self, step_id: int, phase: str) -> int:
        _ = phase
        if int(self.config.prefetch_step_budget) <= 0:
            return 0

        inflight_keys = set(self.inflight.keys())
        ranked = self.global_queue.ranked_candidates(
            step_id=step_id,
            layer_caches=self.layer_caches,
            inflight_keys=inflight_keys,
        )
        ranked = self.prefetch_strategy.rank(ranked, step_id=step_id)

        submitted = 0
        max_submit = max(0, int(self.config.prefetch_step_budget))
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        dispatch_budget = min(max_submit, inflight_budget)

        for candidate in ranked:
            if submitted >= dispatch_budget:
                break

            layer_idx = int(candidate.layer_idx)
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                continue
            if cache.is_cached_cpu(expert_idx):
                continue
            if key in self.inflight:
                continue

            reservation = cache.reserve_staging_slot(expert_idx)
            if reservation is None:
                continue
            reservation.layer_idx = layer_idx

            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                cache.cancel_staging_reservation(reservation)
                continue

            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache,
                reservation=reservation,
                weights=weights,
                source=str(candidate.source),
                direct_active=False,
            )

            ticket = PrefetchTicket(
                step_id=step_id,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source=candidate.source,
                staging_slot_idx=reservation.staging_slot_idx,
                staging_generation=reservation.generation,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                ready=False,
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            self._profile["prefetch_submit_count"] += 1
            self._profile["staging_prefetch_submit_count"] += 1
            if candidate.source == "prefill_history":
                self._profile["history_prefetch_submit_count"] += 1
            elif candidate.source == "verify_history":
                self._profile["verify_history_prefetch_submit_count"] += 1
            elif candidate.source == "draft_live":
                self._profile["draft_live_prefetch_submit_count"] += 1

        return submitted

    def _timed_candidate_iteration(self, candidates, *, phase):
        if not getattr(self.config, "predictive_candidate_streaming", False):
            yield from candidates
            return
        iterator = iter(candidates)
        count = 0
        while True:
            start = time.perf_counter()
            try:
                candidate = next(iterator)
            except StopIteration:
                if phase == "verify" and count == 0:
                    self._profile["verify_segment_prefetch_no_candidate_count"] += 1
                self._profile["predictive_candidate_cursor_ms"] += (time.perf_counter()-start)*1000
                return
            self._profile["predictive_candidate_cursor_ms"] += (time.perf_counter()-start)*1000
            self._profile["predictive_candidate_cursor_count"] += 1
            count += 1
            yield candidate

    def _record_source_submit(self, source: str, *, phase=None, candidate=None) -> None:
        if source == "prefill_history":
            self._profile["history_prefetch_submit_count"] += 1
        elif source == "verify_history":
            self._profile["verify_history_prefetch_submit_count"] += 1
        elif source == "draft_live":
            self._profile["draft_live_prefetch_submit_count"] += 1

    def _adjust_draft_direct_active_budget(self, visible_ms: float) -> None:
        min_budget = max(0, int(getattr(self.config, "draft_prefetch_min_per_boundary", 0)))
        max_budget = max(
            min_budget,
            int(getattr(self.config, "draft_prefetch_max_per_boundary", self.config.prefetch_step_budget)),
        )
        current = max(min_budget, min(max_budget, int(self._draft_direct_active_budget)))
        budget_ms = float(getattr(self.config, "draft_prefetch_visible_budget_ms", 3.0))
        if budget_ms <= 0.0:
            self._draft_direct_active_budget = current
            self._profile["draft_direct_active_prefetch_adaptive_budget"] = float(current)
            return

        if visible_ms > budget_ms and current > min_budget:
            current -= 1
            self._profile["draft_direct_active_prefetch_budget_decrease_count"] += 1
        elif visible_ms < budget_ms * 0.5 and current < max_budget:
            current += 1
            self._profile["draft_direct_active_prefetch_budget_increase_count"] += 1
        self._draft_direct_active_budget = current
        self._profile["draft_direct_active_prefetch_adaptive_budget"] = float(current)

    def submit_draft_direct_active_prefetch(
        self,
        *,
        step_id: int,
        phase: str,
        frontier_layer_idx: int | None,
        visible_budget_ms: float | None = None,
    ) -> int:
        _ = phase
        if int(self.config.prefetch_step_budget) <= 0:
            return 0

        submit_t0 = time.perf_counter()
        min_submit = max(0, int(getattr(self.config, "draft_prefetch_min_per_boundary", 0)))
        configured_max = max(
            min_submit,
            int(getattr(self.config, "draft_prefetch_max_per_boundary", self.config.prefetch_step_budget)),
        )
        adaptive_budget = max(min_submit, min(configured_max, int(self._draft_direct_active_budget)))
        max_submit = min(max(0, int(self.config.prefetch_step_budget)), adaptive_budget)
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        if max_submit <= 0:
            self._profile["draft_direct_active_prefetch_skipped_by_budget_count"] += 1
            self._adjust_draft_direct_active_budget(visible_ms=0.0)
            return 0
        if inflight_budget <= 0:
            self._profile["draft_direct_active_prefetch_skipped_by_pending_count"] += 1
            return 0
        dispatch_budget = min(max_submit, inflight_budget)

        frontier = None if frontier_layer_idx is None else int(frontier_layer_idx)
        transfer_budget_ms = (
            float(visible_budget_ms)
            if visible_budget_ms is not None
            else float(getattr(self.config, "draft_prefetch_visible_budget_ms", 3.0))
        )
        inflight_keys = set(self.inflight.keys())
        ranked = self.global_queue.ranked_candidates(
            step_id=step_id,
            layer_caches=self.layer_caches,
            inflight_keys=inflight_keys,
            max_layer_idx=frontier,
        )
        ranked = self.prefetch_strategy.rank(ranked, step_id=step_id)

        submitted = 0
        used_transfer_ms = 0.0

        for candidate in ranked:
            if submitted >= dispatch_budget:
                break

            layer_idx = int(candidate.layer_idx)
            expert_idx = int(candidate.expert_idx)
            if frontier is not None and layer_idx > frontier:
                self._profile["draft_direct_active_prefetch_skipped_by_frontier_count"] += 1
                continue

            key = (layer_idx, expert_idx)
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                continue
            if cache.is_cached_cpu(expert_idx):
                continue
            if key in self.inflight:
                self._profile["draft_direct_active_prefetch_skipped_by_pending_count"] += 1
                continue

            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                continue

            transfer_ms = self._estimated_expert_transfer_ms(weights)
            if not isfinite(transfer_ms):
                continue
            if (
                transfer_budget_ms > 0.0
                and submitted >= min_submit
                and used_transfer_ms + transfer_ms > transfer_budget_ms
            ):
                self._profile["draft_direct_active_prefetch_skipped_by_budget_count"] += 1
                break

            victim_slot = self._select_publish_slot(
                cache,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                step_id=step_id,
            )
            if victim_slot is None:
                self._profile["draft_direct_active_prefetch_skipped_by_pending_count"] += 1
                continue

            reservation = cache.reserve_active_slot_for_prefetch(
                layer_idx=layer_idx,
                active_slot_idx=victim_slot,
                expert_idx=expert_idx,
            )
            if reservation is None:
                self._profile["draft_direct_active_prefetch_skipped_by_pending_count"] += 1
                continue

            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache,
                reservation=reservation,
                weights=weights,
                source="draft_direct_active",
                direct_active=True,
            )

            ticket = PrefetchTicket(
                step_id=step_id,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source="draft_direct_active",
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                ready=False,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            used_transfer_ms += transfer_ms
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile["draft_direct_active_prefetch_submit_count"] += 1
            self._profile["draft_direct_active_prefetch_est_transfer_ms"] += transfer_ms
            self._record_source_submit(candidate.source, phase="draft", candidate=candidate)

        visible_ms = (time.perf_counter() - submit_t0) * 1000.0
        self._profile["draft_direct_active_prefetch_visible_overhead_ms"] += visible_ms
        self._profile["draft_direct_active_prefetch_used_transfer_budget_ms"] += used_transfer_ms
        self._adjust_draft_direct_active_budget(visible_ms)
        return submitted

    def submit_draft_segment_indexed_prefetch(
        self,
        *,
        step_id: int,
        phase: str,
        frontier_layer_idx: int | None,
        visible_budget_ms: float | None = None,
    ) -> int:
        _ = phase
        if int(self.config.prefetch_step_budget) <= 0:
            return 0

        submit_t0 = time.perf_counter()
        min_submit = max(0, int(getattr(self.config, "draft_prefetch_min_per_boundary", 0)))
        configured_max = max(
            min_submit,
            int(getattr(self.config, "draft_prefetch_max_per_boundary", self.config.prefetch_step_budget)),
        )
        adaptive_budget = max(min_submit, min(configured_max, int(self._draft_segment_indexed_budget)))
        max_submit = min(max(0, int(self.config.prefetch_step_budget)), adaptive_budget)
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        if max_submit <= 0:
            self._profile["draft_segment_indexed_prefetch_skipped_by_budget_count"] += 1
            self._adjust_draft_segment_indexed_budget(visible_ms=0.0)
            return 0
        if inflight_budget <= 0:
            self._profile["draft_segment_indexed_prefetch_skipped_by_pending_count"] += 1
            return 0
        dispatch_budget = min(max_submit, inflight_budget)

        segment_id = self._draft_segment_indexed_target_segment_id(frontier_layer_idx)
        if segment_id is None:
            return 0
        transfer_budget_ms = (
            float(visible_budget_ms)
            if visible_budget_ms is not None
            else float(getattr(self.config, "draft_prefetch_visible_budget_ms", 3.0))
        )
        if getattr(self.config, "predictive_dynamic_budget", False):
            transfer_budget_ms = self.segment_transfer_budget_ms("draft", transfer_budget_ms)
        inflight_keys = set(self.inflight.keys())
        rank_t0 = time.perf_counter()
        if getattr(self.config, "predictive_next_segment", False) and hasattr(self, "_cyclic_segment_candidates"):
            size = self.draft_segment_index.segment_size
            query = (self._iter_cyclic_segment_candidates if getattr(self.config, "predictive_candidate_streaming", False)
                     else self._cyclic_segment_candidates)
            ranked = query(
                layer_start=segment_id * size, layer_end=(segment_id + 1) * size,
                step_id=step_id, inflight_keys=inflight_keys,
            )
        else:
            ranked_by_key: dict[tuple[int, int], PrefetchCandidate] = {}
            for index in (self.long_term_segment_index, self.draft_segment_index):
                candidates = index.candidates(
                    segment_id=segment_id,
                    step_id=step_id,
                    layer_caches=self.layer_caches,
                    inflight_keys=inflight_keys,
                )
                self._profile["draft_segment_indexed_candidate_scan_count"] += 1
                self._profile["draft_segment_indexed_candidate_ranked_count"] += len(candidates)
                for candidate in candidates:
                    key = (int(candidate.layer_idx), int(candidate.expert_idx))
                    prev = ranked_by_key.get(key)
                    if prev is None or candidate.priority > prev.priority:
                        ranked_by_key[key] = candidate
            ranked = sorted(ranked_by_key.values(), key=lambda x: (-x.priority, x.layer_idx, x.expert_idx))
        if not getattr(self.config, "predictive_candidate_streaming", False):
            self._profile["draft_segment_indexed_candidate_merge_count"] += len(ranked)
        self._profile["draft_segment_indexed_rank_ms"] += (time.perf_counter() - rank_t0) * 1000.0

        submitted = 0
        used_transfer_ms = 0.0
        rejected_layers = set() if getattr(self.config, "predictive_admission_prune", False) else None
        for candidate in (self._timed_candidate_iteration(ranked, phase="draft")
                          if getattr(self.config, "predictive_candidate_streaming", False) else ranked):
            if submitted >= dispatch_budget:
                break

            layer_idx = int(candidate.layer_idx)
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                continue
            if cache.is_cached_cpu(expert_idx) or cache.is_pending_cpu(expert_idx):
                continue
            if key in self.inflight:
                self._profile["draft_segment_indexed_prefetch_skipped_by_pending_count"] += 1
                continue

            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                continue

            transfer_ms = self._estimated_expert_transfer_ms(weights)
            if not isfinite(transfer_ms):
                continue
            if (
                transfer_budget_ms > 0.0
                and submitted >= min_submit
                and used_transfer_ms + transfer_ms > transfer_budget_ms
            ):
                self._profile["draft_segment_indexed_prefetch_skipped_by_budget_count"] += 1
                break

            # Under the caller's runtime lock, a rejected layer's resident
            # threshold cannot change before another successful submission to
            # that layer. All its remaining candidates have no higher priority.
            # Keep the original transfer-budget stop check before this shortcut.
            if rejected_layers is not None and layer_idx in rejected_layers:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                self._profile["predictive_cyclic_draft_admission_pruned_candidate_count"] += 1
                continue
            victim_t0 = time.perf_counter()
            victim_slot = self._select_publish_slot_cpu(
                cache,
                expert_idx=expert_idx,
                step_id=step_id,
                layer_idx=layer_idx,
            )
            self._profile["draft_segment_indexed_victim_select_ms"] += (time.perf_counter() - victim_t0) * 1000.0
            if victim_slot is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                if rejected_layers is not None:
                    rejected_layers.add(layer_idx)
                self._profile["draft_segment_indexed_prefetch_skipped_by_pending_count"] += 1
                continue

            reservation_t0 = time.perf_counter()
            reservation, segment_safe_active = self._reserve_predictive_segment_slot(
                cache=cache,
                layer_idx=layer_idx,
                active_slot_idx=victim_slot,
                expert_idx=expert_idx,
            )
            self._profile["draft_segment_indexed_prefetch_reservation_ms"] += (
                time.perf_counter() - reservation_t0
            ) * 1000.0
            if reservation is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                self._profile["draft_segment_indexed_prefetch_skipped_by_pending_count"] += 1
                continue

            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache,
                reservation=reservation,
                weights=weights,
                source="draft_segment_indexed",
                direct_active=True,
            )

            ticket = PrefetchTicket(
                step_id=step_id,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source="draft_segment_indexed",
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                ready=False,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                segment_id=segment_id,
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
                segment_safe_active=segment_safe_active,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            used_transfer_ms += transfer_ms
            inflight_keys.add(key)
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile["draft_segment_indexed_prefetch_submit_count"] += 1
            self._profile["draft_segment_indexed_prefetch_est_transfer_ms"] += transfer_ms
            self._draft_segment_indexed_submit_by_segment[int(segment_id)] += 1
            self._record_source_submit(candidate.source, phase="draft", candidate=candidate)

        visible_ms = (time.perf_counter() - submit_t0) * 1000.0
        self._profile["draft_segment_indexed_prefetch_visible_overhead_ms"] += visible_ms
        self._profile["draft_segment_indexed_prefetch_used_transfer_budget_ms"] += used_transfer_ms
        self._adjust_draft_segment_indexed_budget(visible_ms)
        return submitted

    def _adjust_draft_segment_indexed_budget(self, visible_ms: float) -> None:
        min_budget = max(0, int(getattr(self.config, "draft_prefetch_min_per_boundary", 0)))
        max_budget = max(
            min_budget,
            int(getattr(self.config, "draft_prefetch_max_per_boundary", self.config.prefetch_step_budget)),
        )
        current = max(min_budget, min(max_budget, int(self._draft_segment_indexed_budget)))
        budget_ms = float(getattr(self.config, "draft_prefetch_visible_budget_ms", 3.0))
        if budget_ms <= 0.0:
            self._draft_segment_indexed_budget = current
            self._profile["draft_segment_indexed_prefetch_adaptive_budget"] = float(current)
            return

        if visible_ms > budget_ms and current > min_budget:
            current -= 1
            self._profile["draft_segment_indexed_prefetch_budget_decrease_count"] += 1
        elif visible_ms < budget_ms * 0.5 and current < max_budget:
            current += 1
            self._profile["draft_segment_indexed_prefetch_budget_increase_count"] += 1
        self._draft_segment_indexed_budget = current
        self._profile["draft_segment_indexed_prefetch_adaptive_budget"] = float(current)

    def submit_verify_segment_prefetch(
        self,
        *,
        step_id: int,
        target_layer_start: int,
        target_layer_end: int,
        visible_budget_ms: float | None = None,
    ) -> int:
        """Submit prefetch for a verify segment's layers. Reads from draft-prepared candidate index."""
        submit_t0 = time.perf_counter()
        self._profile["verify_segment_prefetch_call_count"] += 1
        adaptive_verify = bool(getattr(self.config, "predictive_adaptive_verify_budget", False))
        if int(self.config.prefetch_step_budget) <= 0:
            self._profile["verify_segment_prefetch_skipped_by_budget_count"] += 1
            return 0

        target_start = int(target_layer_start)
        target_end = int(target_layer_end)
        target_seg = self.verify_segment_index._segment_id(target_start)

        min_submit = max(0, int(getattr(self.config, "verify_prefetch_min_per_boundary", 0)))
        configured_max = max(
            min_submit,
            int(getattr(self.config, "verify_prefetch_max_per_boundary", 16)),
        )
        max_submit = min(max(0, int(self.config.prefetch_step_budget)), configured_max)
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        if max_submit <= 0:
            self._profile["verify_segment_prefetch_skipped_by_budget_count"] += 1
            return 0
        if inflight_budget <= 0:
            self._profile["verify_segment_prefetch_skipped_by_pending_count"] += 1
            return 0
        dispatch_budget = min(max_submit, inflight_budget)

        transfer_budget_ms = float(
            visible_budget_ms
            if visible_budget_ms is not None
            else getattr(self.config, "verify_prefetch_visible_budget_ms", 12.0)
        )
        if getattr(self.config, "predictive_dynamic_budget", False):
            transfer_budget_ms = self.segment_transfer_budget_ms("verify", transfer_budget_ms)
        inflight_keys = set(self.inflight.keys())
        self._profile["verify_segment_prefetch_dispatch_budget_sum"] += float(dispatch_budget)
        self._profile["verify_segment_prefetch_inflight_budget_sum"] += float(inflight_budget)
        rank_multiplier_raw = os.getenv("NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER", "1").strip()
        try:
            rank_multiplier = int(rank_multiplier_raw)
        except ValueError:
            rank_multiplier = 1
        rank_limit = None
        if rank_multiplier > 0 and not getattr(self.config, "predictive_dynamic_budget", False):
            rank_limit = max(dispatch_budget, dispatch_budget * rank_multiplier)
            self._profile["verify_segment_prefetch_rank_limited_count"] += 1
            self._profile["verify_segment_prefetch_rank_limit_sum"] += float(rank_limit)
        # Calibrated admission leaves the lazy iterator open for replacement
        # candidates after reservation failures; successful submissions stop it.

        rank_t0 = time.perf_counter()
        if getattr(self.config, "predictive_next_segment", False) and hasattr(self, "_cyclic_segment_candidates"):
            query = (self._iter_cyclic_segment_candidates if getattr(self.config, "predictive_candidate_streaming", False)
                     else self._cyclic_segment_candidates)
            ranked = query(
                layer_start=target_start, layer_end=target_end,
                step_id=step_id, inflight_keys=inflight_keys, max_candidates=rank_limit,
            )
        else:
            ranked_by_key: dict[tuple[int, int], PrefetchCandidate] = {}
            scan_t0 = time.perf_counter()
            for index in (self.draft_segment_index, self.verify_segment_index, self.long_term_segment_index):
                candidates = index.candidates_for_layer_range(
                    layer_start=target_start,
                    layer_end=target_end,
                    step_id=step_id,
                    layer_caches=self.layer_caches,
                    inflight_keys=inflight_keys,
                    max_candidates=rank_limit,
                )
                self._profile["verify_segment_prefetch_candidate_scan_count"] += 1
                self._profile["verify_segment_prefetch_candidate_ranked_count"] += len(candidates)
                for candidate in candidates:
                    key = (int(candidate.layer_idx), int(candidate.expert_idx))
                    prev = ranked_by_key.get(key)
                    if prev is None or candidate.priority > prev.priority:
                        ranked_by_key[key] = candidate
            self._profile["verify_segment_prefetch_rank_scan_ms"] += (time.perf_counter() - scan_t0) * 1000.0
            sort_t0 = time.perf_counter()
            ranked = sorted(ranked_by_key.values(), key=lambda x: (-x.priority, x.layer_idx, x.expert_idx))
            self._profile["verify_segment_prefetch_rank_sort_ms"] += (time.perf_counter() - sort_t0) * 1000.0
        if not getattr(self.config, "predictive_candidate_streaming", False):
            self._profile["verify_segment_prefetch_candidate_merge_count"] += len(ranked)
        self._profile["verify_segment_prefetch_rank_ms"] += (time.perf_counter() - rank_t0) * 1000.0
        if not ranked:
            self._profile["verify_segment_prefetch_no_candidate_count"] += 1

        submitted = 0
        used_transfer_ms = 0.0
        loop_t0 = time.perf_counter()
        rejected_layers = set() if getattr(self.config, "predictive_admission_prune", False) else None
        filter_ms = 0.0
        victim_select_ms = 0.0
        reservation_ms = 0.0
        transfer_call_ms = 0.0
        bookkeeping_ms = 0.0
        for candidate in (self._timed_candidate_iteration(ranked, phase="verify")
                          if getattr(self.config, "predictive_candidate_streaming", False) else ranked):
            if submitted >= dispatch_budget:
                break

            filter_t0 = time.perf_counter()
            layer_idx = int(candidate.layer_idx)
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                continue
            if cache.is_cached_cpu(expert_idx) or cache.is_pending_cpu(expert_idx):
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                continue
            if key in self.inflight:
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                continue

            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                self._profile["verify_segment_prefetch_missing_weights_count"] += 1
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                continue

            transfer_ms = self._estimated_expert_transfer_ms(weights)
            if not isfinite(transfer_ms):
                self._profile["verify_segment_prefetch_skipped_by_budget_count"] += 1
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                continue
            if adaptive_verify and not self.adaptive_verify_can_admit(submitted, used_transfer_ms, transfer_ms):
                self._profile["verify_segment_prefetch_skipped_by_budget_count"] += 1
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                break
            if (
                transfer_budget_ms > 0.0
                and submitted >= min_submit
                and used_transfer_ms + transfer_ms > transfer_budget_ms
            ):
                self._profile["verify_segment_prefetch_skipped_by_budget_count"] += 1
                filter_ms += (time.perf_counter() - filter_t0) * 1000.0
                break
            filter_ms += (time.perf_counter() - filter_t0) * 1000.0

            if rejected_layers is not None and layer_idx in rejected_layers:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                self._profile["predictive_cyclic_verify_admission_pruned_candidate_count"] += 1
                continue
            victim_t0 = time.perf_counter()
            victim_slot = self._select_publish_slot_cpu(
                cache, expert_idx=expert_idx, step_id=step_id, layer_idx=layer_idx,
            )
            victim_select_ms += (time.perf_counter() - victim_t0) * 1000.0
            if victim_slot is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                if rejected_layers is not None:
                    rejected_layers.add(layer_idx)
                self._profile["verify_segment_prefetch_skipped_by_pending_count"] += 1
                continue

            reservation_t0 = time.perf_counter()
            reservation, segment_safe_active = self._reserve_predictive_segment_slot(
                cache=cache,
                layer_idx=layer_idx,
                active_slot_idx=victim_slot,
                expert_idx=expert_idx,
            )
            reservation_ms += (time.perf_counter() - reservation_t0) * 1000.0
            if reservation is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                self._profile["verify_segment_prefetch_skipped_by_pending_count"] += 1
                continue

            transfer_call_t0 = time.perf_counter()
            if adaptive_verify:
                self.mark_adaptive_verify_transfer_start()
            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache, reservation=reservation, weights=weights,
                source="verify_segment", direct_active=True,
            )
            transfer_call_ms += (time.perf_counter() - transfer_call_t0) * 1000.0

            bookkeeping_t0 = time.perf_counter()
            ticket = PrefetchTicket(
                step_id=step_id,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source="verify_segment",
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                ready=False,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                segment_id=target_seg,
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
                segment_safe_active=segment_safe_active,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            used_transfer_ms += transfer_ms
            inflight_keys.add(key)
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile["verify_segment_prefetch_submit_count"] += 1
            self._profile["verify_segment_prefetch_est_transfer_ms"] += transfer_ms
            self._record_source_submit(candidate.source, phase="verify", candidate=candidate)
            bookkeeping_ms += (time.perf_counter() - bookkeeping_t0) * 1000.0

        self._profile["verify_segment_prefetch_loop_ms"] += (time.perf_counter() - loop_t0) * 1000.0
        if adaptive_verify:
            self.finish_adaptive_verify_batch(submitted)
        self._profile["verify_segment_prefetch_filter_ms"] += filter_ms
        self._profile["verify_segment_prefetch_victim_select_ms"] += victim_select_ms
        self._profile["verify_segment_prefetch_reservation_ms"] += reservation_ms
        self._profile["verify_segment_prefetch_begin_transfer_call_ms"] += transfer_call_ms
        self._profile["verify_segment_prefetch_bookkeeping_ms"] += bookkeeping_ms
        self._profile["verify_segment_prefetch_used_transfer_budget_ms"] += used_transfer_ms
        self._profile["verify_segment_prefetch_visible_overhead_ms"] += (
            time.perf_counter() - submit_t0
        ) * 1000.0
        return submitted

    def _estimated_expert_transfer_ms(self, weights: dict[str, torch.Tensor]) -> float:
        calibrated_rate = getattr(self, "_calibrated_bytes_per_ms", 0.0)
        if calibrated_rate > 0:
            return self._expert_weight_bytes(weights) / calibrated_rate
        bandwidth_gbps = float(getattr(self.config, "prefetch_verify_layer_transfer_bandwidth_gbps", 12.0))
        if bandwidth_gbps <= 0.0:
            return float("inf")
        gate_up = weights.get("gate_up")
        down = weights.get("down")
        if gate_up is None or down is None:
            return float("inf")
        num_bytes = int(gate_up.numel() * gate_up.element_size() + down.numel() * down.element_size())
        return (float(num_bytes) / (bandwidth_gbps * 1_000_000_000.0)) * 1000.0

    def _select_publish_slot_cpu(
        self,
        cache: LayerExpertCache,
        *,
        expert_idx: int,
        step_id: int,
        layer_idx: int | None = None,
    ) -> int | None:
        _ = expert_idx, step_id
        for slot_idx, slot_expert in enumerate(cache.slot_to_expert):
            if int(slot_expert) < 0 and not cache.is_active_slot_pending(slot_idx):
                return slot_idx

        strategy_name = str(getattr(self.config, "cache_strategy", "lru")).strip().lower()

        if (
            strategy_name == "lfu_rankguard"
            and isinstance(self.cache_strategy, LFURankGuardStrategy)
            and layer_idx is not None
        ):
            return self.cache_strategy.select_victim_slot_cpu(
                cache.slot_to_expert,
                cache.access_count,
                int(layer_idx),
                cache.is_active_slot_pending,
            )

        best_slot = None
        best_value = None
        for slot_idx, slot_expert in enumerate(cache.slot_to_expert):
            if cache.is_active_slot_pending(slot_idx):
                continue
            if int(slot_expert) < 0:
                return slot_idx
            expert = int(slot_expert)
            if strategy_name in ("lfu", "lfu_rankguard"):
                value = int(cache.access_count[expert])
            else:
                value = int(cache.last_access_step[expert])
            if best_value is None or value < best_value:
                best_value = value
                best_slot = slot_idx
        return best_slot

    def _select_publish_slot(
        self,
        cache: LayerExpertCache,
        *,
        layer_idx: int,
        expert_idx: int,
        step_id: int,
    ) -> int | None:
        snapshot = cache.snapshot(layer_idx=layer_idx)
        victim_slot = self.cache_strategy.select_victim_slot(
            snapshot=snapshot,
            incoming_expert_idx=expert_idx,
            step_id=step_id,
        )
        if victim_slot is not None and not cache.is_active_slot_pending(int(victim_slot)):
            return int(victim_slot)

        slot_to_expert = snapshot.slot_to_expert_lut.tolist()
        for slot_idx, slot_expert in enumerate(slot_to_expert):
            if slot_expert < 0 and not cache.is_active_slot_pending(slot_idx):
                return slot_idx
        for slot_idx, _ in enumerate(slot_to_expert):
            if not cache.is_active_slot_pending(slot_idx):
                return slot_idx
        return None

    def _select_empty_publish_slot(
        self,
        cache: LayerExpertCache,
    ) -> int | None:
        """Select an empty (expert=-1), non-pending slot without evicting.

        Used by verify-layer prefetch to avoid changing cache residency,
        which would break deterministic output between prefetch-ON and
        prefetch-OFF runs.
        """
        # Use live lookup, not snapshot, to match current GPU LUT state.
        slot_to_expert = cache.slot_to_expert_lut.tolist()
        for slot_idx, slot_expert in enumerate(slot_to_expert):
            if int(slot_expert) < 0 and not cache.is_active_slot_pending(slot_idx):
                return slot_idx
        return None

    def submit_verify_layer_prefetch(
        self,
        *,
        step_id: int,
        target_layer_idx: int,
        available_ms: float,
    ) -> int:
        # Debug instrumentation (activated by NANOVLLM_DEBUG_PREFETCH_SUBMIT=1)
        _dbg_enabled = int(os.environ.get("NANOVLLM_DEBUG_PREFETCH_SUBMIT", "0")) > 0
        _dbg = None
        if _dbg_enabled:
            _dbg = getattr(self, "_vls_dbg", None)
            if _dbg is None:
                self._vls_dbg = {
                    "call": 0, "disabled": 0, "budget_zero": 0, "avail_zero": 0,
                    "no_cache": 0, "inflight_full": 0, "no_candidates": 0,
                    "max_submit": 0, "slot_none": 0, "reserve_fail": 0,
                    "submitted": 0, "budget_stop": 0, "cached_cpu": 0,
                    "in_flight_skip": 0, "no_weights": 0,
                    "ranked_total": 0, "ranked_after_filter": 0,
                    "global_q_size": 0, "avail_ms_sum": 0.0,
                }
                _dbg = self._vls_dbg
            _dbg["call"] += 1
            _dbg["global_q_size"] = len(self.global_queue.entries)
            _dbg["avail_ms_sum"] += float(available_ms)

        if not bool(getattr(self.config, "prefetch_verify_layer_enabled", True)):
            if _dbg_enabled: _dbg["disabled"] += 1
            return 0
        if int(self.config.prefetch_step_budget) <= 0:
            if _dbg_enabled: _dbg["budget_zero"] += 1
            return 0
        if available_ms <= 0.0:
            if _dbg_enabled: _dbg["avail_zero"] += 1
            return 0

        layer_idx = int(target_layer_idx)
        cache = self.layer_caches.get(layer_idx)
        if cache is None:
            if _dbg_enabled: _dbg["no_cache"] += 1
            return 0

        self.publish_direct_active_ready(step_id=step_id)
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        if inflight_budget <= 0:
            if _dbg_enabled: _dbg["inflight_full"] += 1
            return 0

        inflight_keys = set(self.inflight.keys())
        ranked = self.global_queue.ranked_candidates(
            step_id=step_id,
            layer_caches=self.layer_caches,
            inflight_keys=inflight_keys,
        )
        if _dbg_enabled: _dbg["ranked_total"] += len(ranked)
        ranked = [c for c in self.prefetch_strategy.rank(ranked, step_id=step_id) if int(c.layer_idx) == layer_idx]
        if _dbg_enabled: _dbg["ranked_after_filter"] += len(ranked)
        if not ranked:
            if _dbg_enabled: _dbg["no_candidates"] += 1
            return 0

        max_submit = min(
            max(0, int(self.config.prefetch_step_budget)),
            max(0, int(getattr(self.config, "prefetch_verify_layer_max_budget", self.config.prefetch_step_budget))),
            inflight_budget,
        )
        if _dbg_enabled: _dbg["max_submit"] += max_submit
        submitted = 0
        used_budget_ms = 0.0

        for candidate in ranked:
            if submitted >= max_submit:
                break
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            if cache.is_cached_cpu(expert_idx):
                if _dbg_enabled: _dbg["cached_cpu"] += 1
                continue
            if key in self.inflight:
                if _dbg_enabled: _dbg["in_flight_skip"] += 1
                continue

            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                if _dbg_enabled: _dbg["no_weights"] += 1
                continue

            transfer_ms = self._estimated_expert_transfer_ms(weights)
            if not isfinite(transfer_ms):
                continue
            if used_budget_ms + transfer_ms > available_ms:
                self._profile["verify_layer_prefetch_budget_stop_count"] += 1
                if _dbg_enabled: _dbg["budget_stop"] += 1
                break

            victim_slot = self._select_publish_slot(
                cache,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                step_id=step_id,
            )
            if victim_slot is None:
                if _dbg_enabled: _dbg["slot_none"] += 1
                continue

            reservation = cache.reserve_active_slot_for_prefetch(
                layer_idx=layer_idx,
                active_slot_idx=victim_slot,
                expert_idx=expert_idx,
            )
            if reservation is None:
                if _dbg_enabled: _dbg["reserve_fail"] += 1
                continue

            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache,
                reservation=reservation,
                weights=weights,
                source="verify_layer_predict",
                direct_active=True,
            )

            ticket = PrefetchTicket(
                step_id=step_id,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source="verify_layer_predict",
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                ready=False,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            used_budget_ms += transfer_ms
            if _dbg_enabled: _dbg["submitted"] += 1
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile["verify_layer_prefetch_submit_count"] += 1
            self._profile["verify_layer_prefetch_est_transfer_ms"] += transfer_ms
            self._profile["verify_layer_prefetch_available_ms"] += float(available_ms)
            self._profile["verify_layer_prefetch_used_budget_ms"] += used_budget_ms

        return submitted

    def poll_ready_tickets(self) -> list[PrefetchTicket]:
        ready: list[PrefetchTicket] = []
        for key, ticket in list(self.inflight.items()):
            if ticket.direct_active:
                continue
            if ticket.ready:
                ready.append(ticket)
                continue
            if not bool(ticket.ready_event.query()):
                continue

            cache = self.layer_caches[ticket.layer_idx]
            reservation = StagingReservation(
                layer_idx=ticket.layer_idx,
                staging_slot_idx=ticket.staging_slot_idx,
                expert_idx=ticket.expert_idx,
                generation=ticket.staging_generation,
            )
            ok = cache.mark_staging_ready(reservation)
            if not ok:
                self.inflight.pop(key, None)
                self._profile["prefetch_late_count"] += 1
                self._record_prefetch_late(ticket)
                continue

            ticket.ready = True
            ready.append(ticket)
            self._profile["prefetch_completed_count"] += 1
            self._record_prefetch_completed(ticket)
        return ready

    def publish_ready(self, step_id: int, max_publish: int | None = None) -> int:
        t0 = time.perf_counter()
        ready = self.poll_ready_tickets()
        if not ready:
            return 0

        publish_budget = int(self.config.cache_eviction_budget_per_step)
        if max_publish is not None:
            publish_budget = min(publish_budget, int(max_publish))

        published = 0
        for ticket in ready:
            if publish_budget >= 0 and published >= publish_budget:
                break

            cache = self.layer_caches[ticket.layer_idx]
            victim_slot = self._select_publish_slot(
                cache,
                layer_idx=ticket.layer_idx,
                expert_idx=ticket.expert_idx,
                step_id=step_id,
            )
            if victim_slot is None:
                continue

            reservation = StagingReservation(
                layer_idx=ticket.layer_idx,
                staging_slot_idx=ticket.staging_slot_idx,
                expert_idx=ticket.expert_idx,
                generation=ticket.staging_generation,
            )
            published_item = cache.publish_ready_staging_to_active(
                reservation=reservation,
                active_slot_idx=victim_slot,
                stream=self.publish_stream,
            )
            if published_item is None:
                self.inflight.pop((ticket.layer_idx, ticket.expert_idx), None)
                self._profile["prefetch_late_count"] += 1
                self._record_prefetch_late(ticket)
                continue

            self._finalize_publish(cache, published_item)
            self.inflight.pop((ticket.layer_idx, ticket.expert_idx), None)
            self._record_prefetch_residency_published(ticket, step_id=step_id)
            published += 1
            self._profile["publish_count"] += 1
            self._profile["staging_prefetch_publish_count"] += 1
            self._record_prefetch_published(ticket)

        publish_ms = (time.perf_counter() - t0) * 1000.0
        self._profile["publish_ms"] += publish_ms
        self._profile["staging_prefetch_publish_ms"] += publish_ms
        return published

    def _record_direct_active_completion(self, ticket: PrefetchTicket) -> None:
        self._profile["direct_active_prefetch_ready_count"] += 1
        self._profile["prefetch_completed_count"] += 1
        self._record_prefetch_completed(ticket)
        if ticket.source == "draft_direct_active":
            self._profile["draft_direct_active_prefetch_ready_count"] += 1
        elif ticket.source == "draft_segment_indexed":
            self._profile["draft_segment_indexed_prefetch_ready_count"] += 1
            if int(ticket.segment_id) >= 0:
                self._draft_segment_indexed_ready_by_segment[int(ticket.segment_id)] += 1
        elif ticket.source == "verify_layer_predict":
            self._profile["verify_layer_prefetch_ready_count"] += 1

    def publish_direct_active_ready(
        self,
        step_id: int,
        *,
        layer_idx: int | None = None,
        source: str | None = None,
        wait_for_layer_range: tuple[int, int] | None = None,
    ) -> int:
        t0 = time.perf_counter()
        published = 0
        fine_profile = bool(getattr(self, "_fine_profile_enabled", False))
        query_ms = 0.0
        commit_ms = 0.0
        device_update_ms = 0.0
        device_update_count = 0
        if fine_profile:
            self._profile["direct_active_prefetch_publish_call_count"] += 1
        batch_deferred_publish = bool(
            getattr(self.config, "batch_deferred_publish", False)
        )
        deferred_device_updates: dict[
            int,
            list[tuple[int, int, int]],
        ] = defaultdict(list)
        for key, ticket in list(self.inflight.items()):
            if not ticket.direct_active:
                continue
            if layer_idx is not None and int(ticket.layer_idx) != int(layer_idx):
                continue
            if source is not None and str(ticket.source) != str(source):
                continue
            self._profile["direct_active_prefetch_ready_scan_count"] += 1
            query_t0 = time.perf_counter() if fine_profile else 0.0
            is_ready = bool(ticket.ready_event.query())
            if fine_profile:
                query_ms += (time.perf_counter() - query_t0) * 1000.0
            if getattr(ticket, "publication_queued", False):
                if is_ready:
                    self._record_direct_active_completion(ticket)
                    self.inflight.pop(key, None)
                continue
            queue_wait = (not is_ready and not batch_deferred_publish and wait_for_layer_range is not None
                          and wait_for_layer_range[0] <= ticket.layer_idx < wait_for_layer_range[1]
                          and ticket.source not in _NON_DEFERRED_SOURCES)
            if not is_ready and not queue_wait:
                continue
            if is_ready:
                self._record_direct_active_completion(ticket)
            cache = self.layer_caches.get(ticket.layer_idx)
            if cache is None:
                self.inflight.pop(key, None)
                self._profile["prefetch_late_count"] += 1
                self._record_prefetch_late(ticket)
                continue
            reservation = ActiveReservation(
                layer_idx=ticket.layer_idx,
                active_slot_idx=ticket.active_slot_idx,
                expert_idx=ticket.expert_idx,
                generation=ticket.active_generation,
                prev_expert=ticket.active_slot_prev_expert,
                segment_safe=bool(getattr(ticket, "segment_safe_active", False)),
            )
            _non_deferred = ticket.source in _NON_DEFERRED_SOURCES
            _segment_safe = bool(getattr(ticket, "segment_safe_active", False))
            commit_t0 = time.perf_counter() if fine_profile else 0.0
            if _segment_safe:
                published_item = cache.commit_segment_safe_active_prefetch(
                    reservation, wait_on_compute=queue_wait
                )
            elif _non_deferred:
                published_item = cache.commit_active_prefetch(reservation)
            else:
                commit = (cache.commit_deferred_active_prefetch_host_only if batch_deferred_publish
                          else cache.commit_deferred_active_prefetch)
                published_item = (commit(reservation, wait_on_compute=True) if queue_wait
                                  else commit(reservation))
            if fine_profile:
                commit_ms += (time.perf_counter() - commit_t0) * 1000.0
            if queue_wait and published_item is not None:
                # Keep the transfer in the global inflight budget until its
                # event completes. A queued publication must never commit twice.
                ticket.publication_queued = True
                self._profile["direct_active_prefetch_target_wait_enqueued_count"] += 1
            else:
                self.inflight.pop(key, None)
            if published_item is None:
                if _segment_safe:
                    cache.cancel_segment_safe_active_prefetch(reservation)
                elif not _non_deferred:
                    cache.cancel_deferred_active_prefetch(reservation)
                self._profile["prefetch_late_count"] += 1
                self._record_prefetch_late(ticket)
                continue
            if batch_deferred_publish and not _non_deferred and not _segment_safe:
                deferred_device_updates[int(ticket.layer_idx)].append(
                    (
                        int(ticket.active_slot_idx),
                        int(ticket.expert_idx),
                        int(ticket.active_slot_prev_expert),
                    )
                )
            self._record_prefetch_residency_published(ticket, step_id=step_id)
            published += 1
            self._profile["publish_count"] += 1
            self._profile["direct_active_prefetch_publish_count"] += 1
            self._record_prefetch_published(ticket)
            if ticket.source == "draft_direct_active":
                self._profile["draft_direct_active_prefetch_publish_count"] += 1
            elif ticket.source == "draft_segment_indexed":
                self._profile["draft_segment_indexed_prefetch_publish_count"] += 1
                if int(ticket.segment_id) >= 0:
                    self._draft_segment_indexed_success_by_segment[int(ticket.segment_id)] += 1
            elif ticket.source == "verify_layer_predict":
                self._profile["verify_layer_prefetch_publish_count"] += 1
        if batch_deferred_publish:
            for deferred_layer_idx, updates in deferred_device_updates.items():
                cache = self.layer_caches.get(int(deferred_layer_idx))
                if cache is None:
                    continue
                update_t0 = time.perf_counter() if fine_profile else 0.0
                cache.apply_deferred_active_prefetch_device_updates(updates)
                if fine_profile:
                    device_update_ms += (time.perf_counter() - update_t0) * 1000.0
                    device_update_count += len(updates)
        publish_ms = (time.perf_counter() - t0) * 1000.0
        self._profile["publish_ms"] += publish_ms
        self._profile["direct_active_prefetch_publish_ms"] += publish_ms
        if fine_profile:
            self._profile["direct_active_prefetch_ready_query_ms"] += query_ms
            self._profile["direct_active_prefetch_commit_ms"] += commit_ms
            if batch_deferred_publish:
                self._profile[
                    "direct_active_prefetch_device_update_ms"
                ] += device_update_ms
                self._profile[
                    "direct_active_prefetch_device_update_count"
                ] += device_update_count
        return published

    def drain_direct_active_ready(self, step_id: int, *, source: str | None = None) -> int:
        t0 = time.perf_counter()
        waited = 0
        draft_waited = 0
        indexed_waited = 0
        sync_wait_ms = 0.0
        for ticket in list(self.inflight.values()):
            if not ticket.direct_active:
                continue
            if source is not None and str(ticket.source) != str(source):
                continue
            sync_t0 = time.perf_counter()
            ticket.ready_event.synchronize()
            ticket_sync_ms = (time.perf_counter() - sync_t0) * 1000.0
            sync_wait_ms += ticket_sync_ms
            self._profile[
                f"{ticket.source}_prefetch_sync_wait_ms"
            ] += ticket_sync_ms
            waited += 1
            if ticket.source == "draft_direct_active":
                draft_waited += 1
            elif ticket.source == "draft_segment_indexed":
                indexed_waited += 1
        published = self.publish_direct_active_ready(step_id=step_id, source=source)
        drain_ms = (time.perf_counter() - t0) * 1000.0
        self._profile["direct_active_prefetch_drain_count"] += waited
        self._profile["direct_active_prefetch_drain_ms"] += drain_ms
        self._profile["direct_active_prefetch_sync_wait_ms"] += sync_wait_ms
        if source == "draft_direct_active" or source is None:
            self._profile["draft_direct_active_prefetch_drain_count"] += draft_waited
            self._profile["draft_direct_active_prefetch_drain_ms"] += drain_ms
        if source == "draft_segment_indexed" or source is None:
            self._profile["draft_segment_indexed_prefetch_drain_count"] += indexed_waited
            self._profile["draft_segment_indexed_prefetch_drain_ms"] += drain_ms
        return published

    def _finalize_publish(self, cache: LayerExpertCache, published_item: PublishedExpert) -> None:
        if self.publish_stream is not None:
            torch.cuda.current_stream().wait_stream(self.publish_stream)
        cache.commit_published_expert(published_item)

    def wait_for_verify(self, step_id: int, timeout_ms: float) -> None:
        t0 = time.perf_counter()
        self.publish_direct_active_ready(step_id=step_id)
        self.publish_ready(step_id=step_id)
        self._profile["verify_ready_before_wait_count"] += self._count_ready_relevant_experts()

        transfer_wait_ms = 0.0
        if timeout_ms > 0.0:
            deadline = t0 + timeout_ms / 1000.0
            transfer_wait_t0 = (
                time.perf_counter() if self.inflight else None
            )
            while time.perf_counter() < deadline:
                published = self.publish_direct_active_ready(step_id=step_id)
                if published > 0 or not self.inflight:
                    break
                published = self.publish_ready(step_id=step_id)
                if published > 0 or not self.inflight:
                    break
                time.sleep(0.0002)
            if self.inflight:
                self._profile["prefetch_timeout_count"] += 1
            if transfer_wait_t0 is not None:
                transfer_wait_ms = (
                    time.perf_counter() - transfer_wait_t0
                ) * 1000.0

        self._profile["prefetch_wait_ms"] += (time.perf_counter() - t0) * 1000.0
        self._profile["verify_prefetch_transfer_wait_ms"] += transfer_wait_ms
        self._profile["verify_ready_after_wait_count"] += self._count_ready_relevant_experts()

    def _count_ready_relevant_experts(self) -> int:
        count = 0
        for ticket in self.inflight.values():
            if ticket.ready or bool(ticket.ready_event.query()):
                count += 1
        return count

    def record_verify_consumed(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        step_id: int,
    ) -> None:
        if (
            not bool(getattr(self, "_consumption_diagnostics_enabled", False))
            or not runtime_meta
        ):
            return
        consumed = 0
        for layer_idx, meta in runtime_meta.items():
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                continue
            if meta.aggregated_expert_ids is not None:
                unique_ids_tensor = meta.aggregated_expert_ids
                if unique_ids_tensor.device.type != "cpu" or unique_ids_tensor.dtype != torch.int64:
                    unique_ids_tensor = unique_ids_tensor.to(device="cpu", dtype=torch.int64)
                unique_ids = unique_ids_tensor.tolist()
            elif meta.selected_experts is not None:
                flat_experts = meta.selected_experts.reshape(-1)
                if flat_experts.device.type != "cpu" or flat_experts.dtype != torch.int64:
                    flat_experts = flat_experts.to(device="cpu", dtype=torch.int64)
                unique_ids = torch.unique(flat_experts).tolist()
            else:
                continue
            for expert_idx in unique_ids:
                key = (int(layer_idx), int(expert_idx))
                if key not in self._recent_published:
                    continue
                if cache.is_cached_cpu(expert_idx):
                    consumed += 1
                    source = self._recent_published_source.get(key, "")
                    if source == "draft_direct_active":
                        self._profile["draft_direct_active_prefetch_consumed_count"] += 1
                    elif source == "draft_segment_indexed":
                        self._profile["draft_segment_indexed_prefetch_consumed_count"] += 1
                        self._draft_segment_indexed_consumed_by_segment[
                            self._segment_id_for_layer(int(layer_idx))
                        ] += 1
                    elif source == "verify_layer_predict":
                        self._profile["verify_layer_prefetch_consumed_count"] += 1
                    elif source == "dual_queue_draft_predict":
                        self._profile["dual_queue_draft_predict_consumed_count"] += 1
                    elif source == "dual_queue_ground_truth":
                        self._profile["dual_queue_ground_truth_consumed_count"] += 1
        self._profile["prefetch_consumed_count"] += consumed

        stale = []
        ttl = int(self.config.prefetch_history_ttl_steps)
        for key, published_step in self._recent_published.items():
            if int(step_id) - int(published_step) > ttl:
                stale.append(key)
        for key in stale:
            self._recent_published.pop(key, None)
            self._recent_published_source.pop(key, None)

    def record_metadata_offload(
        self,
        *,
        mode: str,
        num_bytes: int,
        enqueue_ms: float = 0.0,
        transfer_wait_ms: float = 0.0,
        collect_ms: float = 0.0,
        observe_ms: float = 0.0,
    ) -> None:
        mode_key = mode.strip().lower() if mode else "unknown"
        total_ms = float(enqueue_ms) + float(transfer_wait_ms) + float(collect_ms) + float(observe_ms)

        self._profile["metadata_offload_count"] += 1.0
        self._profile["metadata_offload_ms"] += total_ms
        self._profile["metadata_offload_bytes"] += float(num_bytes)
        self._profile["metadata_offload_enqueue_ms"] += float(enqueue_ms)
        self._profile["metadata_offload_transfer_wait_ms"] += float(transfer_wait_ms)
        self._profile["metadata_offload_collect_ms"] += float(collect_ms)
        self._profile["metadata_offload_observe_ms"] += float(observe_ms)

        self._profile[f"metadata_offload_{mode_key}_count"] += 1.0
        self._profile[f"metadata_offload_{mode_key}_ms"] += total_ms
        self._profile[f"metadata_offload_{mode_key}_bytes"] += float(num_bytes)

    def get_profile(self, reset: bool = False) -> dict:
        out = {
            "prefetch_submit_count": int(self._profile.get("prefetch_submit_count", 0.0)),
            "prefetch_completed_count": int(self._profile.get("prefetch_completed_count", 0.0)),
            "prefetch_late_count": int(self._profile.get("prefetch_late_count", 0.0)),
            "prefetch_submitted_bytes": int(self._profile.get("prefetch_submitted_bytes", 0.0)),
            "prefetch_completed_bytes": int(self._profile.get("prefetch_completed_bytes", 0.0)),
            "prefetch_published_bytes": int(self._profile.get("prefetch_published_bytes", 0.0)),
            "prefetch_late_bytes": int(self._profile.get("prefetch_late_bytes", 0.0)),
            "prefetch_transfer_enqueue_ms": float(self._profile.get("prefetch_transfer_enqueue_ms", 0.0)),
            "prefetch_completion_latency_ms": float(self._profile.get("prefetch_completion_latency_ms", 0.0)),
            "prefetch_max_inflight_observed": int(self._profile.get("prefetch_max_inflight_observed", 0.0)),
            "prefetch_transfer_stream_count": len(self.transfer_streams),
            "prefetch_submit_count_by_stream": {
                str(k): int(v) for k, v in self._prefetch_submit_count_by_stream.items()
            },
            "prefetch_submitted_bytes_by_stream": {
                str(k): int(v) for k, v in self._prefetch_submitted_bytes_by_stream.items()
            },
            "prefetch_transfer_enqueue_ms_by_stream": {
                str(k): float(v) for k, v in self._prefetch_transfer_enqueue_ms_by_stream.items()
            },
            "prefetch_completion_latency_ms_by_stream": {
                str(k): float(v) for k, v in self._prefetch_completion_latency_ms_by_stream.items()
            },
            "prefetch_submit_count_by_source": dict(self._prefetch_submit_count_by_source),
            "prefetch_completed_count_by_source": dict(self._prefetch_completed_count_by_source),
            "prefetch_published_count_by_source": dict(self._prefetch_published_count_by_source),
            "prefetch_late_count_by_source": dict(self._prefetch_late_count_by_source),
            "prefetch_submitted_bytes_by_source": dict(self._prefetch_submitted_bytes_by_source),
            "prefetch_completed_bytes_by_source": dict(self._prefetch_completed_bytes_by_source),
            "prefetch_published_bytes_by_source": dict(self._prefetch_published_bytes_by_source),
            "prefetch_late_bytes_by_source": dict(self._prefetch_late_bytes_by_source),
            "prefetch_transfer_enqueue_ms_by_source": dict(
                self._prefetch_transfer_enqueue_ms_by_source
            ),
            "prefetch_completion_latency_ms_by_source": dict(
                self._prefetch_completion_latency_ms_by_source
            ),
            "transfer_lifecycle_events": list(
                self._transfer_lifecycle_events
            ),
            "prefetch_wait_ms": float(self._profile.get("prefetch_wait_ms", 0.0)),
            "verify_prefetch_transfer_wait_ms": float(
                self._profile.get("verify_prefetch_transfer_wait_ms", 0.0)
            ),
            "prefetch_consumed_count": int(self._profile.get("prefetch_consumed_count", 0.0)),
            "prefetch_timeout_count": int(self._profile.get("prefetch_timeout_count", 0.0)),
            "publish_count": int(self._profile.get("publish_count", 0.0)),
            "publish_ms": float(self._profile.get("publish_ms", 0.0)),
            "observe_runtime_meta_count": int(self._profile.get("observe_runtime_meta_count", 0.0)),
            "observe_runtime_meta_ms": float(self._profile.get("observe_runtime_meta_ms", 0.0)),
            "observe_mark_access_ms": float(self._profile.get("observe_mark_access_ms", 0.0)),
            "observe_queue_update_ms": float(self._profile.get("observe_queue_update_ms", 0.0)),
            "observe_verify_rank_guard_ms": float(self._profile.get("observe_verify_rank_guard_ms", 0.0)),
            "observe_verify_segment_index_ms": float(self._profile.get("observe_verify_segment_index_ms", 0.0)),
            "observe_verify_runtime_meta_call_ms": float(
                self._profile.get("observe_verify_runtime_meta_call_ms", 0.0)
            ),
            "queue_layer_count": int(self._profile.get("queue_layer_count", 0.0)),
            "queue_aggregate_ms": float(self._profile.get("queue_aggregate_ms", 0.0)),
            "queue_filter_ms": float(self._profile.get("queue_filter_ms", 0.0)),
            "queue_entry_update_ms": float(self._profile.get("queue_entry_update_ms", 0.0)),
            "queue_uncached_candidate_count": float(self._profile.get("queue_uncached_candidate_count", 0.0)),
            "segment_index_aggregate_ms": float(self._profile.get("segment_index_aggregate_ms", 0.0)),
            "segment_index_filter_ms": float(self._profile.get("segment_index_filter_ms", 0.0)),
            "segment_index_entry_update_ms": float(self._profile.get("segment_index_entry_update_ms", 0.0)),
            "segment_index_candidate_count": float(self._profile.get("segment_index_candidate_count", 0.0)),
            "metadata_offload_count": int(self._profile.get("metadata_offload_count", 0.0)),
            "metadata_offload_ms": float(self._profile.get("metadata_offload_ms", 0.0)),
            "metadata_offload_bytes": float(self._profile.get("metadata_offload_bytes", 0.0)),
            "metadata_offload_enqueue_ms": float(self._profile.get("metadata_offload_enqueue_ms", 0.0)),
            "metadata_offload_transfer_wait_ms": float(self._profile.get("metadata_offload_transfer_wait_ms", 0.0)),
            "metadata_offload_collect_ms": float(self._profile.get("metadata_offload_collect_ms", 0.0)),
            "metadata_offload_observe_ms": float(self._profile.get("metadata_offload_observe_ms", 0.0)),
            "metadata_offload_prefill_count": int(self._profile.get("metadata_offload_prefill_count", 0.0)),
            "metadata_offload_prefill_ms": float(self._profile.get("metadata_offload_prefill_ms", 0.0)),
            "metadata_offload_prefill_bytes": float(self._profile.get("metadata_offload_prefill_bytes", 0.0)),
            "metadata_offload_draft_count": int(self._profile.get("metadata_offload_draft_count", 0.0)),
            "metadata_offload_draft_ms": float(self._profile.get("metadata_offload_draft_ms", 0.0)),
            "metadata_offload_draft_bytes": float(self._profile.get("metadata_offload_draft_bytes", 0.0)),
            "metadata_offload_verify_count": int(self._profile.get("metadata_offload_verify_count", 0.0)),
            "metadata_offload_verify_ms": float(self._profile.get("metadata_offload_verify_ms", 0.0)),
            "metadata_offload_verify_bytes": float(self._profile.get("metadata_offload_verify_bytes", 0.0)),
            "staging_prefetch_submit_count": int(self._profile.get("staging_prefetch_submit_count", 0.0)),
            "staging_prefetch_publish_count": int(self._profile.get("staging_prefetch_publish_count", 0.0)),
            "staging_prefetch_publish_ms": float(self._profile.get("staging_prefetch_publish_ms", 0.0)),
            "direct_active_prefetch_submit_count": int(self._profile.get("direct_active_prefetch_submit_count", 0.0)),
            "segment_safe_active_prefetch_submit_count": int(
                self._profile.get("segment_safe_active_prefetch_submit_count", 0.0)
            ),
            "segment_safe_active_empty_submit_count": int(
                self._profile.get("segment_safe_active_empty_submit_count", 0.0)
            ),
            "segment_safe_active_occupied_submit_count": int(
                self._profile.get("segment_safe_active_occupied_submit_count", 0.0)
            ),
            "segment_deferred_prefetch_submit_count": int(
                self._profile.get("segment_deferred_prefetch_submit_count", 0.0)
            ),
            "direct_active_prefetch_ready_scan_count": int(self._profile.get("direct_active_prefetch_ready_scan_count", 0.0)),
            "direct_active_prefetch_ready_count": int(self._profile.get("direct_active_prefetch_ready_count", 0.0)),
            "direct_active_prefetch_publish_count": int(self._profile.get("direct_active_prefetch_publish_count", 0.0)),
            "direct_active_prefetch_target_wait_enqueued_count": int(
                self._profile.get("direct_active_prefetch_target_wait_enqueued_count", 0.0)
            ),
            "direct_active_prefetch_publish_ms": float(self._profile.get("direct_active_prefetch_publish_ms", 0.0)),
            "direct_active_prefetch_publish_call_count": int(
                self._profile.get("direct_active_prefetch_publish_call_count", 0.0)
            ),
            "direct_active_prefetch_ready_query_ms": float(
                self._profile.get("direct_active_prefetch_ready_query_ms", 0.0)
            ),
            "direct_active_prefetch_commit_ms": float(
                self._profile.get("direct_active_prefetch_commit_ms", 0.0)
            ),
            "direct_active_prefetch_device_update_ms": float(
                self._profile.get("direct_active_prefetch_device_update_ms", 0.0)
            ),
            "direct_active_prefetch_device_update_count": int(
                self._profile.get("direct_active_prefetch_device_update_count", 0.0)
            ),
            "direct_active_prefetch_drain_count": int(self._profile.get("direct_active_prefetch_drain_count", 0.0)),
            "direct_active_prefetch_drain_ms": float(self._profile.get("direct_active_prefetch_drain_ms", 0.0)),
            "direct_active_prefetch_sync_wait_ms": float(
                self._profile.get("direct_active_prefetch_sync_wait_ms", 0.0)
            ),
            "history_prefetch_submit_count": int(self._profile.get("history_prefetch_submit_count", 0.0)),
            "verify_history_prefetch_submit_count": int(self._profile.get("verify_history_prefetch_submit_count", 0.0)),
            "draft_live_prefetch_submit_count": int(self._profile.get("draft_live_prefetch_submit_count", 0.0)),
            "verify_layer_prefetch_submit_count": int(self._profile.get("verify_layer_prefetch_submit_count", 0.0)),
            "verify_layer_prefetch_ready_count": int(self._profile.get("verify_layer_prefetch_ready_count", 0.0)),
            "verify_layer_prefetch_publish_count": int(self._profile.get("verify_layer_prefetch_publish_count", 0.0)),
            "verify_layer_prefetch_consumed_count": int(self._profile.get("verify_layer_prefetch_consumed_count", 0.0)),
            "verify_layer_prefetch_budget_stop_count": int(self._profile.get("verify_layer_prefetch_budget_stop_count", 0.0)),
            "verify_layer_prefetch_est_transfer_ms": float(self._profile.get("verify_layer_prefetch_est_transfer_ms", 0.0)),
            "verify_layer_prefetch_available_ms": float(self._profile.get("verify_layer_prefetch_available_ms", 0.0)),
            "verify_layer_prefetch_used_budget_ms": float(self._profile.get("verify_layer_prefetch_used_budget_ms", 0.0)),
            "verify_segment_prefetch_call_count": int(self._profile.get("verify_segment_prefetch_call_count", 0.0)),
            "verify_segment_prefetch_submit_count": int(self._profile.get("verify_segment_prefetch_submit_count", 0.0)),
            "verify_segment_prefetch_candidate_scan_count": int(
                self._profile.get("verify_segment_prefetch_candidate_scan_count", 0.0)
            ),
            "verify_segment_prefetch_candidate_ranked_count": int(
                self._profile.get("verify_segment_prefetch_candidate_ranked_count", 0.0)
            ),
            "verify_segment_prefetch_candidate_merge_count": int(
                self._profile.get("verify_segment_prefetch_candidate_merge_count", 0.0)
            ),
            "verify_segment_prefetch_rank_limited_count": int(
                self._profile.get("verify_segment_prefetch_rank_limited_count", 0.0)
            ),
            "verify_segment_prefetch_rank_limit_sum": float(
                self._profile.get("verify_segment_prefetch_rank_limit_sum", 0.0)
            ),
            "verify_segment_prefetch_no_candidate_count": int(
                self._profile.get("verify_segment_prefetch_no_candidate_count", 0.0)
            ),
            "verify_segment_prefetch_skipped_by_budget_count": int(
                self._profile.get("verify_segment_prefetch_skipped_by_budget_count", 0.0)
            ),
            "verify_segment_prefetch_skipped_by_pending_count": int(
                self._profile.get("verify_segment_prefetch_skipped_by_pending_count", 0.0)
            ),
            "verify_segment_prefetch_missing_weights_count": int(
                self._profile.get("verify_segment_prefetch_missing_weights_count", 0.0)
            ),
            "verify_segment_prefetch_rank_ms": float(
                self._profile.get("verify_segment_prefetch_rank_ms", 0.0)
            ),
            "verify_segment_prefetch_rank_scan_ms": float(
                self._profile.get("verify_segment_prefetch_rank_scan_ms", 0.0)
            ),
            "verify_segment_prefetch_rank_sort_ms": float(
                self._profile.get("verify_segment_prefetch_rank_sort_ms", 0.0)
            ),
            "verify_segment_prefetch_loop_ms": float(
                self._profile.get("verify_segment_prefetch_loop_ms", 0.0)
            ),
            "verify_segment_prefetch_filter_ms": float(
                self._profile.get("verify_segment_prefetch_filter_ms", 0.0)
            ),
            "verify_segment_prefetch_victim_select_ms": float(
                self._profile.get("verify_segment_prefetch_victim_select_ms", 0.0)
            ),
            "verify_segment_prefetch_reservation_ms": float(
                self._profile.get("verify_segment_prefetch_reservation_ms", 0.0)
            ),
            "verify_segment_prefetch_begin_transfer_call_ms": float(
                self._profile.get("verify_segment_prefetch_begin_transfer_call_ms", 0.0)
            ),
            "verify_segment_prefetch_bookkeeping_ms": float(
                self._profile.get("verify_segment_prefetch_bookkeeping_ms", 0.0)
            ),
            "verify_segment_prefetch_dispatch_budget_sum": float(
                self._profile.get("verify_segment_prefetch_dispatch_budget_sum", 0.0)
            ),
            "verify_segment_prefetch_inflight_budget_sum": float(
                self._profile.get("verify_segment_prefetch_inflight_budget_sum", 0.0)
            ),
            "verify_segment_prefetch_transfer_enqueue_ms": float(
                self._profile.get("verify_segment_prefetch_transfer_enqueue_ms", 0.0)
            ),
            "verify_segment_prefetch_visible_overhead_ms": float(
                self._profile.get("verify_segment_prefetch_visible_overhead_ms", 0.0)
            ),
            "verify_segment_prefetch_est_transfer_ms": float(
                self._profile.get("verify_segment_prefetch_est_transfer_ms", 0.0)
            ),
            "verify_segment_prefetch_used_transfer_budget_ms": float(
                self._profile.get("verify_segment_prefetch_used_transfer_budget_ms", 0.0)
            ),
            # Debug counters for submit_verify_layer_prefetch early-return reasons
            "_vls_dbg_call": int(self._vls_dbg.get("call", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_disabled": int(self._vls_dbg.get("disabled", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_budget_zero": int(self._vls_dbg.get("budget_zero", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_avail_zero": int(self._vls_dbg.get("avail_zero", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_no_cache": int(self._vls_dbg.get("no_cache", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_inflight_full": int(self._vls_dbg.get("inflight_full", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_no_candidates": int(self._vls_dbg.get("no_candidates", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_ranked_total_sum": int(self._vls_dbg.get("ranked_total", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_ranked_after_filter_sum": int(self._vls_dbg.get("ranked_after_filter", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_max_submit_sum": int(self._vls_dbg.get("max_submit", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_submitted": int(self._vls_dbg.get("submitted", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_budget_stop": int(self._vls_dbg.get("budget_stop", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_cached_cpu": int(self._vls_dbg.get("cached_cpu", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_in_flight_skip": int(self._vls_dbg.get("in_flight_skip", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_no_weights": int(self._vls_dbg.get("no_weights", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_slot_none": int(self._vls_dbg.get("slot_none", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_reserve_fail": int(self._vls_dbg.get("reserve_fail", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_global_q_size": int(self._vls_dbg.get("global_q_size", 0)) if hasattr(self, "_vls_dbg") else 0,
            "_vls_dbg_avail_ms_sum": float(self._vls_dbg.get("avail_ms_sum", 0.0)) if hasattr(self, "_vls_dbg") else 0.0,
            "draft_direct_active_prefetch_submit_count": int(self._profile.get("draft_direct_active_prefetch_submit_count", 0.0)),
            "draft_direct_active_prefetch_ready_count": int(self._profile.get("draft_direct_active_prefetch_ready_count", 0.0)),
            "draft_direct_active_prefetch_publish_count": int(self._profile.get("draft_direct_active_prefetch_publish_count", 0.0)),
            "draft_direct_active_prefetch_consumed_count": int(self._profile.get("draft_direct_active_prefetch_consumed_count", 0.0)),
            "draft_direct_active_prefetch_drain_count": int(self._profile.get("draft_direct_active_prefetch_drain_count", 0.0)),
            "draft_direct_active_prefetch_drain_ms": float(self._profile.get("draft_direct_active_prefetch_drain_ms", 0.0)),
            "draft_direct_active_prefetch_sync_wait_ms": float(
                self._profile.get("draft_direct_active_prefetch_sync_wait_ms", 0.0)
            ),
            "draft_direct_active_prefetch_skipped_by_frontier_count": int(self._profile.get("draft_direct_active_prefetch_skipped_by_frontier_count", 0.0)),
            "draft_direct_active_prefetch_skipped_by_budget_count": int(self._profile.get("draft_direct_active_prefetch_skipped_by_budget_count", 0.0)),
            "draft_direct_active_prefetch_skipped_by_pending_count": int(self._profile.get("draft_direct_active_prefetch_skipped_by_pending_count", 0.0)),
            "draft_direct_active_prefetch_adaptive_budget": int(
                self._profile.get("draft_direct_active_prefetch_adaptive_budget", float(self._draft_direct_active_budget))
            ),
            "draft_direct_active_prefetch_budget_increase_count": int(self._profile.get("draft_direct_active_prefetch_budget_increase_count", 0.0)),
            "draft_direct_active_prefetch_budget_decrease_count": int(self._profile.get("draft_direct_active_prefetch_budget_decrease_count", 0.0)),
            "draft_direct_active_prefetch_visible_overhead_ms": float(self._profile.get("draft_direct_active_prefetch_visible_overhead_ms", 0.0)),
            "draft_direct_active_prefetch_est_transfer_ms": float(self._profile.get("draft_direct_active_prefetch_est_transfer_ms", 0.0)),
            "draft_direct_active_prefetch_used_transfer_budget_ms": float(self._profile.get("draft_direct_active_prefetch_used_transfer_budget_ms", 0.0)),
            "draft_segment_indexed_prefetch_submit_count": int(self._profile.get("draft_segment_indexed_prefetch_submit_count", 0.0)),
            "draft_segment_indexed_prefetch_ready_count": int(self._profile.get("draft_segment_indexed_prefetch_ready_count", 0.0)),
            "draft_segment_indexed_prefetch_publish_count": int(self._profile.get("draft_segment_indexed_prefetch_publish_count", 0.0)),
            "draft_segment_indexed_prefetch_consumed_count": int(self._profile.get("draft_segment_indexed_prefetch_consumed_count", 0.0)),
            "draft_segment_indexed_prefetch_drain_count": int(self._profile.get("draft_segment_indexed_prefetch_drain_count", 0.0)),
            "draft_segment_indexed_prefetch_drain_ms": float(self._profile.get("draft_segment_indexed_prefetch_drain_ms", 0.0)),
            "draft_segment_indexed_prefetch_sync_wait_ms": float(
                self._profile.get("draft_segment_indexed_prefetch_sync_wait_ms", 0.0)
            ),
            "draft_segment_indexed_prefetch_skipped_by_budget_count": int(self._profile.get("draft_segment_indexed_prefetch_skipped_by_budget_count", 0.0)),
            "draft_segment_indexed_prefetch_skipped_by_pending_count": int(self._profile.get("draft_segment_indexed_prefetch_skipped_by_pending_count", 0.0)),
            "draft_segment_indexed_prefetch_adaptive_budget": int(
                self._profile.get("draft_segment_indexed_prefetch_adaptive_budget", float(self._draft_segment_indexed_budget))
            ),
            "draft_segment_indexed_prefetch_budget_increase_count": int(self._profile.get("draft_segment_indexed_prefetch_budget_increase_count", 0.0)),
            "draft_segment_indexed_prefetch_budget_decrease_count": int(self._profile.get("draft_segment_indexed_prefetch_budget_decrease_count", 0.0)),
            "draft_segment_indexed_prefetch_visible_overhead_ms": float(self._profile.get("draft_segment_indexed_prefetch_visible_overhead_ms", 0.0)),
            "draft_segment_indexed_prefetch_est_transfer_ms": float(self._profile.get("draft_segment_indexed_prefetch_est_transfer_ms", 0.0)),
            "draft_segment_indexed_prefetch_used_transfer_budget_ms": float(self._profile.get("draft_segment_indexed_prefetch_used_transfer_budget_ms", 0.0)),
            "draft_segment_indexed_rank_ms": float(self._profile.get("draft_segment_indexed_rank_ms", 0.0)),
            "draft_segment_indexed_victim_select_ms": float(self._profile.get("draft_segment_indexed_victim_select_ms", 0.0)),
            "draft_segment_indexed_prefetch_reservation_ms": float(
                self._profile.get("draft_segment_indexed_prefetch_reservation_ms", 0.0)
            ),
            "draft_segment_indexed_prefetch_transfer_enqueue_ms": float(
                self._profile.get("draft_segment_indexed_prefetch_transfer_enqueue_ms", 0.0)
            ),
            "draft_segment_indexed_prefetch_completion_latency_ms": float(
                self._profile.get("draft_segment_indexed_prefetch_completion_latency_ms", 0.0)
            ),
            "draft_segment_indexed_prefetch_submitted_bytes": int(
                self._profile.get("draft_segment_indexed_prefetch_submitted_bytes", 0.0)
            ),
            "draft_segment_indexed_prefetch_completed_bytes": int(
                self._profile.get("draft_segment_indexed_prefetch_completed_bytes", 0.0)
            ),
            "draft_segment_indexed_prefetch_published_bytes": int(
                self._profile.get("draft_segment_indexed_prefetch_published_bytes", 0.0)
            ),
            "draft_segment_indexed_prefetch_late_bytes": int(
                self._profile.get("draft_segment_indexed_prefetch_late_bytes", 0.0)
            ),
            "draft_segment_indexed_candidate_scan_count": int(self._profile.get("draft_segment_indexed_candidate_scan_count", 0.0)),
            "draft_segment_indexed_candidate_ranked_count": int(self._profile.get("draft_segment_indexed_candidate_ranked_count", 0.0)),
            "draft_segment_indexed_candidate_merge_count": int(self._profile.get("draft_segment_indexed_candidate_merge_count", 0.0)),
            "draft_segment_indexed_prefetch_submit_count_by_segment": self._format_segment_counts(
                self._draft_segment_indexed_submit_by_segment
            ),
            "draft_segment_indexed_prefetch_ready_count_by_segment": self._format_segment_counts(
                self._draft_segment_indexed_ready_by_segment
            ),
            "draft_segment_indexed_prefetch_success_count_by_segment": self._format_segment_counts(
                self._draft_segment_indexed_success_by_segment
            ),
            "draft_segment_indexed_prefetch_consumed_count_by_segment": self._format_segment_counts(
                self._draft_segment_indexed_consumed_by_segment
            ),
            "draft_segment_indexed_stale_metadata_observe_count": int(self._profile.get("draft_segment_indexed_stale_metadata_observe_count", 0.0)),
            "draft_segment_indexed_missed_prefetch_window_count": int(self._profile.get("draft_segment_indexed_missed_prefetch_window_count", 0.0)),
            "verify_ready_before_wait_count": int(self._profile.get("verify_ready_before_wait_count", 0.0)),
            "verify_ready_after_wait_count": int(self._profile.get("verify_ready_after_wait_count", 0.0)),
            "draft_m3_group_count": int(self._profile.get("draft_m3_group_count", 0.0)),
            "draft_m3_perfect_count": int(self._profile.get("draft_m3_perfect_count", 0.0)),
            "draft_m3_perfect_fraction": (
                float(self._profile.get("draft_m3_perfect_count", 0.0) / self._profile.get("draft_m3_group_count", 0.0))
                if self._profile.get("draft_m3_group_count", 0.0) > 0
                else 0.0
            ),
            "draft_m3_step0_group_count": int(self._profile.get("draft_m3_step0_group_count", 0.0)),
            "draft_m3_step0_perfect_count": int(self._profile.get("draft_m3_step0_perfect_count", 0.0)),
            "draft_m3_step0_perfect_fraction": (
                float(
                    self._profile.get("draft_m3_step0_perfect_count", 0.0)
                    / self._profile.get("draft_m3_step0_group_count", 0.0)
                )
                if self._profile.get("draft_m3_step0_group_count", 0.0) > 0
                else 0.0
            ),
        }
        if reset:
            self._profile.clear()
            self._draft_direct_active_budget = self._initial_draft_direct_active_budget()
            self._draft_segment_indexed_budget = self._initial_draft_direct_active_budget()
            self._draft_segment_indexed_submit_by_segment.clear()
            self._draft_segment_indexed_ready_by_segment.clear()
            self._draft_segment_indexed_success_by_segment.clear()
            self._draft_segment_indexed_consumed_by_segment.clear()
            self._prefetch_submit_count_by_source.clear()
            self._prefetch_completed_count_by_source.clear()
            self._prefetch_published_count_by_source.clear()
            self._prefetch_late_count_by_source.clear()
            self._prefetch_submitted_bytes_by_source.clear()
            self._prefetch_completed_bytes_by_source.clear()
            self._prefetch_published_bytes_by_source.clear()
            self._prefetch_late_bytes_by_source.clear()
            self._prefetch_transfer_enqueue_ms_by_source.clear()
            self._prefetch_completion_latency_ms_by_source.clear()
            self._prefetch_submit_count_by_stream.clear()
            self._prefetch_submitted_bytes_by_stream.clear()
            self._prefetch_transfer_enqueue_ms_by_stream.clear()
            self._prefetch_completion_latency_ms_by_stream.clear()
            self._transfer_lifecycle_events.clear()
            self._draft_m3_layers_by_step.clear()
            self._draft_m3_step0_steps.clear()
            self._draft_m3_next_is_step0 = True
        return out
