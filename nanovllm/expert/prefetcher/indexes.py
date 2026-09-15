"""Candidate indexes for the prefetch runtimes.

Extracted verbatim from expert/prefetcher.py in the 2026-08 structural
refactor: candidate/ticket dataclasses, priority + victim-slot helpers,
and the three queue implementations (global warm-start, segment, dual
queue). NOTE: the runtime-meta aggregation logic is still triplicated
across the three queue classes; unifying it is a tracked follow-up.
"""
from __future__ import annotations

import os
import heapq
import time
from collections import defaultdict
from dataclasses import dataclass, replace
from math import isfinite

import torch

from nanovllm.config import Config
from nanovllm.expert.cache import ActiveReservation, LayerExpertCache, PublishedExpert, StagingReservation
from nanovllm.expert.cpu_weights import copy_expert_tensor
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU, ModelRuntimeMetaRecorder
from nanovllm.scheduling.cache_strategy import CacheStrategy, LFURankGuardStrategy
from nanovllm.scheduling.prefetch_strategy import PrefetchStrategy



@dataclass
class PrefetchCandidate:
    layer_idx: int
    expert_idx: int
    source: str
    score_sum: float
    activation_count: int
    first_seen_step: int
    last_seen_step: int
    priority: float
    confidence: float = 1.0


@dataclass
class PrefetchTicket:
    step_id: int
    layer_idx: int
    expert_idx: int
    source: str
    staging_slot_idx: int
    staging_generation: int
    submit_ts_ms: float
    ready_event: object
    ready: bool = False
    direct_active: bool = False
    active_slot_idx: int = -1
    active_generation: int = -1
    active_slot_prev_expert: int = -1  # expert evicted by this prefetch (-1 if slot was empty)
    segment_id: int = -1
    num_bytes: int = 0
    transfer_enqueue_ms: float = 0.0
    transfer_stream_idx: int = 0
    publication_queued: bool = False  # GPU wait + D2D + LUT are ordered; H2D may still be pending.
    segment_safe_active: bool = False  # H2D targets the final active slot; no staging/D2D.


def compute_priority(
    source: str,
    score_sum: float,
    activation_count: int,
    age: int,
    config: Config,
    confidence: float = 1.0,
) -> float:
    source_weight = {
        "prefill_history": config.prefetch_source_weight_prefill,
        "verify_history": config.prefetch_source_weight_verify,
        "draft_live": config.prefetch_source_weight_draft,
    }.get(source, 1.0)
    return (
        min(1.0, max(0.0, float(confidence))) * (
            source_weight * float(score_sum)
            + float(config.prefetch_activation_count_weight) * float(activation_count)
        )
        - float(config.prefetch_age_penalty) * float(age)
    )


def select_predictive_victim_slot(
    *,
    slots: list[int] | tuple[int, ...],
    pending: list[int] | tuple[int, ...],
    access_values,
    protected_experts: set[int] | frozenset[int] = frozenset(),
    tie_values=None,
    allow_protected_fallback: bool = True,
) -> int | None:
    """Pure predictive victim rule shared by live and shadow runtimes.

    Empty slots win, pending slots are unavailable, then the least-accessed
    unprotected expert is selected.  If every usable expert is protected, the
    same least-accessed fallback keeps prefetch progressing unless the caller
    explicitly requires strict protection for optional history backfill.
    """
    selected: tuple | None = None
    fallback: tuple | None = None
    for slot_idx, raw_expert in enumerate(slots):
        if slot_idx < len(pending) and int(pending[slot_idx]) >= 0:
            continue
        expert_idx = int(raw_expert)
        if expert_idx < 0:
            return slot_idx
        value = (
            float(access_values[expert_idx])
            if 0 <= expert_idx < len(access_values)
            else 0.0
        )
        candidate = ((value, float(tie_values[expert_idx]), slot_idx)
                     if tie_values is not None else (value, slot_idx))
        if fallback is None or candidate < fallback:
            fallback = candidate
        if expert_idx in protected_experts:
            continue
        if selected is None or candidate < selected:
            selected = candidate
    chosen = selected if selected is not None else (fallback if allow_protected_fallback else None)
    return chosen[-1] if chosen is not None else None


class GlobalWarmStartQueue:
    def __init__(self, config: Config):
        self.config = config
        self.entries: dict[tuple[int, int], PrefetchCandidate] = {}

    def update_from_runtime_meta(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        source: str,
        step_id: int,
        layer_caches: dict[int, LayerExpertCache],
    ) -> dict[str, float]:
        stats = defaultdict(float)
        if not runtime_meta:
            return stats

        for layer_idx, meta in runtime_meta.items():
            cache = layer_caches.get(layer_idx)
            if cache is None:
                continue
            stats["queue_layer_count"] += 1.0
            aggregate_t0 = time.perf_counter()
            if meta.aggregated_expert_ids is None or meta.aggregated_score_sum is None or meta.aggregated_activation_count is None:
                if meta.selected_experts is None or meta.routing_weights is None:
                    continue
                flat_experts = meta.selected_experts.reshape(-1)
                if flat_experts.device.type != "cpu" or flat_experts.dtype != torch.int64:
                    flat_experts = flat_experts.to(device="cpu", dtype=torch.int64)
                if flat_experts.numel() == 0:
                    continue
                flat_weights = meta.routing_weights.reshape(-1)
                if flat_weights.device.type != "cpu" or flat_weights.dtype != torch.float32:
                    flat_weights = flat_weights.to(device="cpu", dtype=torch.float32)
                unique_ids, inverse = torch.unique(flat_experts, return_inverse=True)
                score_sum = torch.zeros((unique_ids.numel(),), dtype=torch.float32, device=torch.device("cpu"))
                score_sum.scatter_add_(0, inverse, flat_weights)
                counts = torch.zeros((unique_ids.numel(),), dtype=torch.int64, device=torch.device("cpu"))
                counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
            else:
                unique_ids = meta.aggregated_expert_ids
                if unique_ids.device.type != "cpu" or unique_ids.dtype != torch.int64:
                    unique_ids = unique_ids.to(device="cpu", dtype=torch.int64)
                score_sum = meta.aggregated_score_sum
                if score_sum.device.type != "cpu" or score_sum.dtype != torch.float32:
                    score_sum = score_sum.to(device="cpu", dtype=torch.float32)
                counts = meta.aggregated_activation_count
                if counts.device.type != "cpu" or counts.dtype != torch.int64:
                    counts = counts.to(device="cpu", dtype=torch.int64)
            stats["queue_aggregate_ms"] += (time.perf_counter() - aggregate_t0) * 1000.0
            if unique_ids.numel() == 0:
                continue
            filter_t0 = time.perf_counter()
            uncached_entries: list[tuple[int, float, int]] = []
            for expert_idx, new_score, new_count in zip(unique_ids.tolist(), score_sum.tolist(), counts.tolist()):
                expert_idx = int(expert_idx)
                if cache.is_cached_cpu(expert_idx):
                    continue
                uncached_entries.append((expert_idx, float(new_score), int(new_count)))
            stats["queue_filter_ms"] += (time.perf_counter() - filter_t0) * 1000.0
            stats["queue_uncached_candidate_count"] += float(len(uncached_entries))
            if not uncached_entries:
                continue

            update_t0 = time.perf_counter()
            for expert_idx, new_score, new_count in uncached_entries:
                key = (int(layer_idx), expert_idx)
                if key in self.entries:
                    entry = self.entries[key]
                    decay = float(self.config.prefetch_history_decay)
                    entry.score_sum = decay * entry.score_sum + new_score
                    entry.activation_count = int(round(decay * entry.activation_count)) + new_count
                    entry.last_seen_step = int(step_id)
                    entry.source = source
                else:
                    entry = PrefetchCandidate(
                        layer_idx=int(layer_idx),
                        expert_idx=int(expert_idx),
                        source=source,
                        score_sum=new_score,
                        activation_count=new_count,
                        first_seen_step=int(step_id),
                        last_seen_step=int(step_id),
                        priority=0.0,
                    )
                    self.entries[key] = entry

                age = max(0, int(step_id) - int(entry.last_seen_step))
                entry.priority = compute_priority(
                    source=entry.source,
                    score_sum=entry.score_sum,
                    activation_count=entry.activation_count,
                    age=age,
                    config=self.config,
                )
            stats["queue_entry_update_ms"] += (time.perf_counter() - update_t0) * 1000.0
        return stats

    def prune(self, step_id: int, layer_caches: dict[int, LayerExpertCache]) -> None:
        stale_keys = []
        ttl = int(self.config.prefetch_history_ttl_steps)
        for key, entry in self.entries.items():
            layer_idx, expert_idx = key
            cache = layer_caches.get(layer_idx)
            if cache is None:
                stale_keys.append(key)
                continue
            if int(step_id) - int(entry.last_seen_step) > ttl:
                stale_keys.append(key)
                continue
            if cache.is_cached_cpu(expert_idx):
                stale_keys.append(key)
                continue

        for key in stale_keys:
            self.entries.pop(key, None)

        cap = int(self.config.prefetch_global_queue_capacity)
        if cap > 0 and len(self.entries) > cap:
            ranked = sorted(self.entries.items(), key=lambda kv: kv[1].priority, reverse=True)
            self.entries = dict(ranked[:cap])

    def ranked_candidates(
        self,
        step_id: int,
        layer_caches: dict[int, LayerExpertCache],
        inflight_keys: set[tuple[int, int]],
        max_layer_idx: int | None = None,
    ) -> list[PrefetchCandidate]:
        self.prune(step_id, layer_caches)
        max_layer = None if max_layer_idx is None else int(max_layer_idx)
        ranked: list[PrefetchCandidate] = []
        for key, entry in self.entries.items():
            layer_idx, expert_idx = key
            if max_layer is not None and int(layer_idx) > max_layer:
                continue
            if key in inflight_keys:
                continue
            cache = layer_caches.get(layer_idx)
            if cache is None:
                continue
            if cache.is_cached_cpu(expert_idx):
                continue
            age = max(0, int(step_id) - int(entry.last_seen_step))
            entry.priority = compute_priority(
                source=entry.source,
                score_sum=entry.score_sum,
                activation_count=entry.activation_count,
                age=age,
                config=self.config,
            )
            ranked.append(entry)
        ranked.sort(key=lambda x: (-x.priority, x.layer_idx, x.expert_idx))
        return ranked


def select_signal_victim_slot(*, slots, pending, access_values, protected_experts,
                            signal_values, incoming_value, margin=0.0) -> int | None:
    """Admit only positive marginal prediction value; protection is strict.

    Missing resident prediction has value zero. Among unprotected, nonpending
    slots prefer empty, then minimum (predicted value, LRU/LFU value, slot ID).
    """
    if incoming_value <= 0:
        return None
    eligible = []
    for slot, expert in enumerate(slots):
        if int(pending[slot]) >= 0:
            continue
        expert = int(expert)
        if expert < 0:
            return slot
        if expert in protected_experts:
            continue
        value = max(0.0, float(signal_values.get(expert, 0.0)))
        eligible.append((value, float(access_values[expert]), slot))
    if not eligible:
        return None
    value, _, slot = min(eligible)
    return slot if float(incoming_value) > value * (1.0 + float(margin)) else None


class SegmentCandidateIndex:
    def __init__(self, config: Config):
        self.config = config
        granularity = str(getattr(config, "draft_prefetch_frontier_granularity", "segment"))
        self.segment_size = 1 if granularity == "layer" else max(1, int(getattr(config, "draft_prefetch_segment_size", 12)))
        self.entries_by_segment: dict[int, dict[tuple[int, int], PrefetchCandidate]] = defaultdict(dict)
        self._ranked_cache_by_segment: dict[int, list[PrefetchCandidate]] = {}
        self._dirty_segments: set[int] = set()
        self._latest_observation_step = -1

    def clear(self) -> None:
        self.entries_by_segment.clear()
        self._ranked_cache_by_segment.clear()
        self._dirty_segments.clear()
        self._latest_observation_step = -1

    def _segment_id(self, layer_idx: int) -> int:
        return int(layer_idx) // int(self.segment_size)

    def _mark_dirty(self, segment_id: int) -> None:
        self._dirty_segments.add(int(segment_id))

    def _ranked_entries_for_segment(self, segment_id: int) -> list[PrefetchCandidate]:
        segment_id = int(segment_id)
        if segment_id not in self._dirty_segments and segment_id in self._ranked_cache_by_segment:
            return self._ranked_cache_by_segment[segment_id]
        entries = self.entries_by_segment.get(segment_id)
        if not entries:
            self._ranked_cache_by_segment.pop(segment_id, None)
            self._dirty_segments.discard(segment_id)
            return []
        age_penalty = float(getattr(self.config, "prefetch_age_penalty", 0.0))

        def static_rank(entry: PrefetchCandidate) -> tuple[float, int, int]:
            base_priority = compute_priority(
                source=entry.source,
                score_sum=entry.score_sum,
                activation_count=entry.activation_count,
                age=0,
                config=self.config,
                confidence=entry.confidence,
            )
            age_adjusted = float(base_priority) + age_penalty * float(entry.last_seen_step)
            return (-age_adjusted, int(entry.layer_idx), int(entry.expert_idx))

        ranked = sorted(entries.values(), key=static_rank)
        self._ranked_cache_by_segment[segment_id] = ranked
        self._dirty_segments.discard(segment_id)
        return ranked

    def update_from_runtime_meta(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        source: str,
        step_id: int,
        layer_caches: dict[int, LayerExpertCache],
    ) -> dict[str, float]:
        stats = defaultdict(float)
        if not runtime_meta:
            return stats
        self._latest_observation_step = max(self._latest_observation_step, int(step_id))
        updated_segments: set[int] = set()

        if (getattr(self.config, "predictive_history_expire_on_observe", False)
                and source in {"verify_history", "prefill_history"}):
            # Make historical lifetime independent of whether a previous query
            # happened to visit/delete an expired entry. Clean observed layers
            # before accumulation, including empty/all-hit observations. Other
            # layers and all cache reservations remain untouched.
            layers = set(runtime_meta) & set(layer_caches)
            ttl = int(self.config.prefetch_history_ttl_steps)
            for segment in {self._segment_id(layer) for layer in layers}:
                entries = self.entries_by_segment.get(segment, {})
                expired = [key for key, entry in entries.items()
                           if key[0] in layers and int(step_id) - entry.last_seen_step > ttl]
                for key in expired:
                    del entries[key]
                if expired:
                    self._mark_dirty(segment)
                    updated_segments.add(segment)
                    stats["segment_index_expired_candidate_count"] += len(expired)

        for layer_idx, meta in runtime_meta.items():
            cache = layer_caches.get(layer_idx)
            if cache is None:
                continue
            aggregate_t0 = time.perf_counter()
            if meta.aggregated_expert_ids is None or meta.aggregated_score_sum is None or meta.aggregated_activation_count is None:
                if meta.selected_experts is None or meta.routing_weights is None:
                    continue
                flat_experts = meta.selected_experts.reshape(-1)
                if flat_experts.device.type != "cpu" or flat_experts.dtype != torch.int64:
                    flat_experts = flat_experts.to(device="cpu", dtype=torch.int64)
                if flat_experts.numel() == 0:
                    continue
                flat_weights = meta.routing_weights.reshape(-1)
                if flat_weights.device.type != "cpu" or flat_weights.dtype != torch.float32:
                    flat_weights = flat_weights.to(device="cpu", dtype=torch.float32)
                unique_ids, inverse = torch.unique(flat_experts, return_inverse=True)
                score_sum = torch.zeros((unique_ids.numel(),), dtype=torch.float32, device=torch.device("cpu"))
                score_sum.scatter_add_(0, inverse, flat_weights)
                counts = torch.zeros((unique_ids.numel(),), dtype=torch.int64, device=torch.device("cpu"))
                counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.int64))
            else:
                unique_ids = meta.aggregated_expert_ids
                if unique_ids.device.type != "cpu" or unique_ids.dtype != torch.int64:
                    unique_ids = unique_ids.to(device="cpu", dtype=torch.int64)
                score_sum = meta.aggregated_score_sum
                if score_sum.device.type != "cpu" or score_sum.dtype != torch.float32:
                    score_sum = score_sum.to(device="cpu", dtype=torch.float32)
                counts = meta.aggregated_activation_count
                if counts.device.type != "cpu" or counts.dtype != torch.int64:
                    counts = counts.to(device="cpu", dtype=torch.int64)
            stats["segment_index_aggregate_ms"] += (time.perf_counter() - aggregate_t0) * 1000.0
            if unique_ids.numel() == 0:
                continue

            filter_t0 = time.perf_counter()
            uncached_entries: list[tuple[int, float, int]] = []
            retain_residents = (getattr(self.config, "predictive_admission_policy", "lru") != "lru"
                                or (source == "draft_live" and getattr(self.config, "predictive_history_backfill", False))
                                or (source in {"verify_history", "prefill_history"}
                                    and getattr(self.config, "predictive_history_retain_residents", False)))
            pending = (set(cache.active_slot_pending_expert)
                       if getattr(self.config, "predictive_index_fast_path", False) and not retain_residents
                       else None)
            for expert_idx, new_score, new_count in zip(unique_ids.tolist(), score_sum.tolist(), counts.tolist()):
                expert_idx = int(expert_idx)
                if not retain_residents and (cache.is_cached_cpu(expert_idx) or
                        (expert_idx in pending if pending is not None else cache.is_pending_cpu(expert_idx))):
                    continue
                uncached_entries.append((expert_idx, float(new_score), int(new_count)))
            stats["segment_index_filter_ms"] += (time.perf_counter() - filter_t0) * 1000.0
            if not uncached_entries:
                continue

            update_t0 = time.perf_counter()
            segment_id = self._segment_id(int(layer_idx))
            segment_entries = self.entries_by_segment[segment_id]
            for expert_idx, new_score, new_count in uncached_entries:
                key = (int(layer_idx), int(expert_idx))
                if key in segment_entries:
                    entry = segment_entries[key]
                    decay = float(self.config.prefetch_history_decay)
                    entry.score_sum = decay * entry.score_sum + new_score
                    entry.activation_count = int(round(decay * entry.activation_count)) + new_count
                    entry.last_seen_step = int(step_id)
                    entry.source = source
                else:
                    entry = PrefetchCandidate(
                        layer_idx=int(layer_idx),
                        expert_idx=int(expert_idx),
                        source=source,
                        score_sum=new_score,
                        activation_count=new_count,
                        first_seen_step=int(step_id),
                        last_seen_step=int(step_id),
                        priority=0.0,
                    )
                    segment_entries[key] = entry
                entry.confidence = (
                    float(getattr(meta, "draft_route_confidence", 1.0))
                    if source == "draft_live" and getattr(self.config, "predictive_reroute_confidence", False)
                    else 1.0
                )
                age = max(0, int(step_id) - int(entry.last_seen_step))
                entry.priority = compute_priority(
                    source=entry.source,
                    score_sum=entry.score_sum,
                    activation_count=entry.activation_count,
                    age=age,
                    config=self.config,
                    confidence=entry.confidence,
                )
                stats["segment_index_candidate_count"] += 1.0
            self._mark_dirty(segment_id)
            updated_segments.add(segment_id)
            stats["segment_index_entry_update_ms"] += (time.perf_counter() - update_t0) * 1000.0
        if updated_segments and not getattr(self.config, "predictive_rank_cache_lazy", False):
            rebuild_t0 = time.perf_counter()
            for segment_id in updated_segments:
                self._ranked_entries_for_segment(segment_id)
            stats["segment_index_rank_cache_rebuild_count"] += float(len(updated_segments))
            stats["segment_index_rank_cache_rebuild_ms"] += (time.perf_counter() - rebuild_t0) * 1000.0
        return stats

    def ranked_candidates(
        self,
        *,
        segment_id: int,
        step_id: int,
        layer_caches: dict[int, LayerExpertCache],
        inflight_keys: set[tuple[int, int]],
    ) -> list[PrefetchCandidate]:
        segment_entries = self.entries_by_segment.get(int(segment_id))
        if not segment_entries:
            return []

        ttl = int(self.config.prefetch_history_ttl_steps)
        stale_keys = []
        ranked: list[PrefetchCandidate] = []
        for key, entry in segment_entries.items():
            layer_idx, expert_idx = key
            cache = layer_caches.get(layer_idx)
            if cache is None:
                stale_keys.append(key)
                continue
            if int(step_id) - int(entry.last_seen_step) > ttl:
                stale_keys.append(key)
                continue
            if key in inflight_keys or cache.is_cached_cpu(expert_idx) or cache.is_pending_cpu(expert_idx):
                continue
            age = max(0, int(step_id) - int(entry.last_seen_step))
            entry.priority = compute_priority(
                source=entry.source,
                score_sum=entry.score_sum,
                activation_count=entry.activation_count,
                age=age,
                config=self.config,
                confidence=entry.confidence,
            )
            ranked.append(entry)
        for key in stale_keys:
            segment_entries.pop(key, None)
        if stale_keys:
            self._mark_dirty(segment_id)
        ranked.sort(key=lambda x: (-x.priority, x.layer_idx, x.expert_idx))
        return ranked

    def candidates(
        self,
        *,
        segment_id: int,
        step_id: int,
        layer_caches: dict[int, LayerExpertCache],
        inflight_keys: set[tuple[int, int]],
        selected_layers: set[int] | None = None,
    ) -> list[PrefetchCandidate]:
        segment_entries = self.entries_by_segment.get(int(segment_id))
        if not segment_entries:
            return []

        pending_by_layer = ({layer: set(cache.active_slot_pending_expert)
                             for layer, cache in layer_caches.items()
                             if self._segment_id(layer) == int(segment_id)
                             and (selected_layers is None or layer in selected_layers)}
                            if getattr(self.config, "predictive_index_fast_path", False) else None)
        ttl = int(self.config.prefetch_history_ttl_steps)
        stale_keys = []
        out: list[PrefetchCandidate] = []
        for key, entry in segment_entries.items():
            layer_idx, expert_idx = key
            if selected_layers is not None and layer_idx not in selected_layers:
                continue
            cache = layer_caches.get(layer_idx)
            if cache is None:
                stale_keys.append(key)
                continue
            if int(step_id) - int(entry.last_seen_step) > ttl:
                stale_keys.append(key)
                continue
            if key in inflight_keys or cache.is_cached_cpu(expert_idx) or (
                expert_idx in pending_by_layer[layer_idx] if pending_by_layer is not None
                else cache.is_pending_cpu(expert_idx)
            ):
                continue
            age = max(0, int(step_id) - int(entry.last_seen_step))
            entry.priority = compute_priority(
                source=entry.source,
                score_sum=entry.score_sum,
                activation_count=entry.activation_count,
                age=age,
                config=self.config,
                confidence=entry.confidence,
            )
            out.append(entry)
        for key in stale_keys:
            segment_entries.pop(key, None)
        if stale_keys:
            self._mark_dirty(segment_id)
        return out

    def iter_ranked_candidates(
        self, *, layer_start, layer_end, step_id, layer_caches, inflight_keys,
        selected_layers=None,
    ):
        """Reuse metadata-published ordering without per-token full sorting.

        The common -age_penalty * step term does not affect order. This is a
        normal function returning an iterator, so snapshot capture happens now,
        before the first dispatch changes cache state. Entries are stable while
        the caller holds the runtime lock, including between iterator yields.
        """
        start, end = max(0, int(layer_start)), max(0, int(layer_end))
        allowed = {layer for layer in range(start, end)
                   if (selected_layers is None or layer in selected_layers)
                   and layer in layer_caches}
        excluded = {layer: set(layer_caches[layer].expert_to_slot) |
                          set(layer_caches[layer].active_slot_pending_expert)
                    for layer in allowed}
        ttl = int(self.config.prefetch_history_ttl_steps)
        streams = []
        for segment in range(self._segment_id(start), self._segment_id(max(start, end-1)) + 1):
            entries = self.entries_by_segment.get(segment, {})
            ordered = self._ranked_entries_for_segment(segment)
            # The static formula assumes observation_step <= query_step.
            # Keep exact clamped-age semantics for out-of-order diagnostic calls.
            if self._latest_observation_step > step_id:
                fallback = self.candidates_for_layer_range(
                    layer_start=start, layer_end=end, step_id=step_id,
                    layer_caches=layer_caches, inflight_keys=inflight_keys,
                    selected_layers=selected_layers)
                return iter(sorted(fallback, key=lambda c: (-c.priority, c.layer_idx, c.expert_idx)))

            def eligible(ordered=ordered, entries=entries):
                for entry in ordered:
                    layer, expert = entry.layer_idx, entry.expert_idx
                    key = (layer, expert)
                    if layer not in allowed or entries.get(key) is not entry:
                        continue
                    age = int(step_id) - int(entry.last_seen_step)
                    if age > ttl or expert in excluded[layer] or key in inflight_keys:
                        continue
                    yield replace(entry, priority=compute_priority(
                        entry.source, entry.score_sum, entry.activation_count,
                        age, self.config, confidence=entry.confidence))
            streams.append(eligible())
        return heapq.merge(*streams, key=lambda c: (-c.priority, c.layer_idx, c.expert_idx))

    def candidates_for_layer_range(
        self,
        *,
        layer_start: int,
        layer_end: int,
        step_id: int,
        layer_caches: dict[int, LayerExpertCache],
        inflight_keys: set[tuple[int, int]],
        max_candidates: int | None = None,
        selected_layers: set[int] | None = None,
    ) -> list[PrefetchCandidate]:
        start = max(0, int(layer_start))
        end = max(start, int(layer_end))
        if start >= end:
            return []

        first_segment = self._segment_id(start)
        last_segment = self._segment_id(end - 1)
        limit = None if max_candidates is None else max(1, int(max_candidates))
        if limit is not None:
            selected: list[PrefetchCandidate] = []
            ttl = int(self.config.prefetch_history_ttl_steps)
            for segment_id in range(first_segment, last_segment + 1):
                segment_entries = self.entries_by_segment.get(int(segment_id))
                if not segment_entries:
                    continue
                stale_keys = []
                segment_selected = 0
                for entry in self._ranked_entries_for_segment(segment_id):
                    layer_idx = int(entry.layer_idx)
                    expert_idx = int(entry.expert_idx)
                    key = (layer_idx, expert_idx)
                    if segment_entries.get(key) is not entry:
                        self._mark_dirty(segment_id)
                        continue
                    if not (start <= int(layer_idx) < end):
                        continue
                    if selected_layers is not None and layer_idx not in selected_layers:
                        continue
                    cache = layer_caches.get(layer_idx)
                    if cache is None:
                        stale_keys.append(key)
                        continue
                    age = max(0, int(step_id) - int(entry.last_seen_step))
                    if age > ttl:
                        stale_keys.append(key)
                        continue
                    if (
                        key in inflight_keys
                        or cache.is_cached_cpu(expert_idx)
                        or cache.is_pending_cpu(expert_idx)
                    ):
                        continue
                    priority = compute_priority(
                        source=entry.source,
                        score_sum=entry.score_sum,
                        activation_count=entry.activation_count,
                        age=age,
                        config=self.config,
                        confidence=entry.confidence,
                    )
                    selected.append(
                        PrefetchCandidate(
                            layer_idx=layer_idx,
                            expert_idx=expert_idx,
                            source=entry.source,
                            score_sum=entry.score_sum,
                            activation_count=entry.activation_count,
                            first_seen_step=entry.first_seen_step,
                            last_seen_step=entry.last_seen_step,
                            priority=priority,
                            confidence=entry.confidence,
                        )
                    )
                    segment_selected += 1
                    if segment_selected >= limit:
                        break
                for key in stale_keys:
                    segment_entries.pop(key, None)
                if stale_keys:
                    self._mark_dirty(segment_id)
            selected.sort(key=lambda candidate: (-candidate.priority, candidate.layer_idx, candidate.expert_idx))
            return selected[:limit]

        out: list[PrefetchCandidate] = []
        for segment_id in range(first_segment, last_segment + 1):
            candidates = self.candidates(
                segment_id=segment_id,
                step_id=step_id,
                layer_caches=layer_caches,
                inflight_keys=inflight_keys,
                selected_layers=selected_layers,
            )
            out.extend(
                candidate
                for candidate in candidates
                if start <= int(candidate.layer_idx) < end
            )
        return out


@dataclass
class DualQueueEntry:
    layer_idx: int
    expert_idx: int
    score_sum: float
    activation_count: float
    last_seen_round: int


class DualQueueSegmentIndex:
    """Segment index used only by the dual-queue runtime.

    Draft entries accumulate within one speculative round. Ground-truth
    entries retain normalized verify/prefill history with round-based decay.
    Cache residency is deliberately filtered at selection time, not update
    time, so a currently cached expert remains useful history after eviction.
    """

    def __init__(self, *, segment_size: int, history: bool, config: Config):
        self.segment_size = max(1, int(segment_size))
        self.history = bool(history)
        self.config = config
        self._decay = float(getattr(config, "dual_queue_ground_truth_decay", 0.9))
        self._count_weight = float(getattr(config, "dual_queue_ground_truth_count_weight", 0.1))
        self._ttl = int(getattr(config, "dual_queue_ground_truth_ttl_rounds", 64))
        self._decay_table = [self._decay ** i for i in range(self._ttl + 2)]
        self.entries_by_segment: dict[int, dict[tuple[int, int], DualQueueEntry]] = defaultdict(dict)

    def clear(self) -> None:
        self.entries_by_segment.clear()

    def _segment_id(self, layer_idx: int) -> int:
        return int(layer_idx) // self.segment_size

    @staticmethod
    def _aggregated(meta: LayerRuntimeMetaCPU) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if meta.aggregated_expert_ids is not None and meta.aggregated_score_sum is not None:
            expert_ids = meta.aggregated_expert_ids.to(device="cpu", dtype=torch.int64)
            counts = (
                meta.aggregated_activation_count.to(device="cpu", dtype=torch.float32)
                if meta.aggregated_activation_count is not None
                else torch.zeros(expert_ids.numel(), dtype=torch.float32)
            )
            return (
                expert_ids,
                meta.aggregated_score_sum.to(device="cpu", dtype=torch.float32),
                counts,
            )
        if meta.selected_experts is None or meta.routing_weights is None:
            return None
        flat_ids = meta.selected_experts.reshape(-1).to(device="cpu", dtype=torch.int64)
        if flat_ids.numel() == 0:
            return None
        flat_weights = meta.routing_weights.reshape(-1).to(device="cpu", dtype=torch.float32)
        unique_ids, inverse = torch.unique(flat_ids, return_inverse=True)
        score_sum = torch.zeros(unique_ids.numel(), dtype=torch.float32)
        score_sum.scatter_add_(0, inverse, flat_weights)
        counts = torch.zeros(unique_ids.numel(), dtype=torch.float32)
        counts.scatter_add_(0, inverse, torch.ones_like(inverse, dtype=torch.float32))
        return unique_ids, score_sum, counts

    def update(
        self,
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        *,
        round_id: int,
    ) -> set[tuple[int, int]]:
        activated: set[tuple[int, int]] = set()
        if not runtime_meta:
            return activated
        decay = self._decay
        for layer_idx, meta in runtime_meta.items():
            aggregated = self._aggregated(meta)
            if aggregated is None:
                continue
            expert_ids, score_sums, counts = aggregated
            token_count = max(1, int(meta.token_count))
            segment_entries = self.entries_by_segment[self._segment_id(int(layer_idx))]
            for expert_idx, score_sum, count in zip(
                expert_ids.tolist(), score_sums.tolist(), counts.tolist(), strict=True
            ):
                key = (int(layer_idx), int(expert_idx))
                activated.add(key)
                new_score = float(score_sum)
                new_count = float(count)
                if self.history:
                    new_score /= token_count
                    new_count /= token_count
                entry = segment_entries.get(key)
                if entry is None:
                    segment_entries[key] = DualQueueEntry(
                        layer_idx=key[0],
                        expert_idx=key[1],
                        score_sum=new_score,
                        activation_count=new_count,
                        last_seen_round=int(round_id),
                    )
                    continue
                if self.history and entry.last_seen_round != int(round_id):
                    gap = max(1, int(round_id) - int(entry.last_seen_round))
                    factor = decay ** gap
                    entry.score_sum *= factor
                    entry.activation_count *= factor
                entry.score_sum += new_score
                entry.activation_count += new_count
                entry.last_seen_round = int(round_id)
        return activated

    def _priority(self, entry: DualQueueEntry, round_id: int) -> float:
        if not self.history:
            return float(entry.score_sum)
        age = max(0, int(round_id) - int(entry.last_seen_round))
        decay = self._decay_table[min(age, self._ttl + 1)]
        return decay * (float(entry.score_sum) + self._count_weight * float(entry.activation_count))

    def ranked_for_range(
        self,
        *,
        layer_start: int,
        layer_end: int,
        round_id: int,
        layer_caches: dict[int, LayerExpertCache],
        inflight_keys: set[tuple[int, int]] | dict,
        source: str,
    ) -> list[PrefetchCandidate]:
        start = int(layer_start)
        end = int(layer_end)
        if start >= end:
            return []
        ttl = self._ttl
        first_segment = self._segment_id(start)
        last_segment = self._segment_id(end - 1)
        ranked: list[PrefetchCandidate] = []
        for segment_id in range(first_segment, last_segment + 1):
            entries = self.entries_by_segment.get(segment_id)
            if not entries:
                continue
            stale: list[tuple[int, int]] = []
            for key, entry in entries.items():
                layer_idx, expert_idx = key
                if not (start <= layer_idx < end):
                    continue
                age = max(0, int(round_id) - int(entry.last_seen_round))
                if self.history and age > ttl:
                    stale.append(key)
                    continue
                cache = layer_caches.get(layer_idx)
                if (
                    cache is None
                    or key in inflight_keys
                    or cache.is_cached_cpu(expert_idx)
                    or cache.is_pending_cpu(expert_idx)
                ):
                    continue
                ranked.append(
                    PrefetchCandidate(
                        layer_idx=layer_idx,
                        expert_idx=expert_idx,
                        source=source,
                        score_sum=float(entry.score_sum),
                        activation_count=int(round(entry.activation_count)),
                        first_seen_step=int(entry.last_seen_round),
                        last_seen_step=int(entry.last_seen_round),
                        priority=self._priority(entry, int(round_id)),
                    )
                )
            for key in stale:
                entries.pop(key, None)
        ranked.sort(key=lambda item: (-item.priority, item.layer_idx, item.expert_idx))
        return ranked

    def priority_for(self, layer_idx: int, expert_idx: int, round_id: int) -> float:
        entries = self.entries_by_segment.get(self._segment_id(int(layer_idx)))
        if not entries:
            return 0.0
        entry = entries.get((int(layer_idx), int(expert_idx)))
        return 0.0 if entry is None else self._priority(entry, int(round_id))
