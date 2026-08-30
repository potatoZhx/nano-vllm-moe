"""DualQueuePrefetchRuntime: dual-queue segment prefetcher.

DEPRECATED(P2-L): complete implementation with dedicated bench, superseded
on the TPOT mainline by PredictivePrefetchRuntime; kept for
reproducibility.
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
from nanovllm.expert.cpu_weights import copy_expert_tensor
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU, ModelRuntimeMetaRecorder
from nanovllm.scheduling.cache_strategy import CacheStrategy, LFURankGuardStrategy
from nanovllm.scheduling.prefetch_strategy import PrefetchStrategy



from nanovllm.expert.prefetcher.base import PrefetchRuntime
from nanovllm.expert.prefetcher.indexes import (
    DualQueueSegmentIndex,
    PrefetchCandidate,
    PrefetchTicket,
)


class DualQueuePrefetchRuntime(PrefetchRuntime):
    """Segment prefetcher with isolated draft-predict and ground-truth queues."""

    DRAFT_SOURCE = "dual_queue_draft_predict"
    GROUND_TRUTH_SOURCE = "dual_queue_ground_truth"

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        segment_size = max(1, int(getattr(self.config, "dual_queue_segment_size", 12)))
        self.draft_predict_index = DualQueueSegmentIndex(
            segment_size=segment_size,
            history=False,
            config=self.config,
        )
        self.ground_truth_index = DualQueueSegmentIndex(
            segment_size=segment_size,
            history=True,
            config=self.config,
        )
        self._round_id = 0
        self._round_active = False
        self._draft_forward_index = -1
        self._round_protected: dict[int, set[int]] = defaultdict(set)
        self._round_loaded: dict[int, set[int]] = defaultdict(set)
        self._calibrating = False
        self._calibrated = False
        self._segment_compute_ms: dict[str, dict[int, float]] = {
            "draft": {},
            "verify": {},
        }
        self._expired_tickets: set[tuple[int, int]] = set()
        self._expert_transfer_ms = self._estimated_representative_transfer_ms()
        self._ema_alpha = float(getattr(self.config, "dual_queue_segment_time_ema_alpha", 0.2))
        self._budget_recompute_interval = 8
        self._budget_recompute_counter = 0
        self._verify_segment_budgets: dict[int, int] = {}

    def _segment_indexed_enabled(self) -> bool:
        return True

    def begin_draft_iteration(self, step_id: int) -> None:
        if not self._round_active:
            self._round_id += 1
            self._round_active = True
            self._draft_forward_index = 0
            self._round_protected.clear()
            self.draft_predict_index.clear()
        else:
            self._draft_forward_index += 1
        self._draft_iteration_open = True
        self._active_draft_iteration_steps.add(int(step_id))

    def end_draft_iteration(self) -> None:
        self._active_draft_iteration_steps.clear()
        self._draft_iteration_open = False

    def is_first_draft_forward(self) -> bool:
        return self._draft_forward_index == 0

    def finish_verify_round(self) -> None:
        self.draft_predict_index.clear()
        self._round_protected.clear()
        self._round_loaded.clear()
        self._active_draft_iteration_steps.clear()
        self._draft_iteration_open = False
        self._round_active = False
        self._draft_forward_index = -1
        self._profile["dual_queue_round_clear_count"] += 1

    def _record_prefetch_published(self, ticket: PrefetchTicket) -> None:
        super()._record_prefetch_published(ticket)
        if ticket.source in (self.DRAFT_SOURCE, self.GROUND_TRUTH_SOURCE):
            self._round_loaded[int(ticket.layer_idx)].add(int(ticket.expert_idx))

    def set_calibrating(self, enabled: bool) -> None:
        self._calibrating = bool(enabled)
        if enabled:
            self._segment_compute_ms = {"draft": {}, "verify": {}}
            self._verify_segment_budgets = {}

    @staticmethod
    def _mark_cache_access(
        layer_caches: dict[int, LayerExpertCache],
        runtime_meta: dict[int, LayerRuntimeMetaCPU] | None,
        step_id: int,
    ) -> None:
        if not runtime_meta:
            return
        for layer_idx, meta in runtime_meta.items():
            cache = layer_caches.get(int(layer_idx))
            if cache is None:
                continue
            if meta.aggregated_expert_ids is not None:
                cache.mark_access_aggregated(
                    meta.aggregated_expert_ids,
                    meta.aggregated_activation_count,
                    meta.aggregated_score_sum,
                    step_id=int(step_id),
                )
            elif meta.selected_experts is not None:
                cache.mark_access(meta.selected_experts, meta.routing_weights, step_id=int(step_id))

    def observe_prefill(self, runtime_meta, step_id: int) -> dict[str, float]:
        t0 = time.perf_counter()
        self._mark_cache_access(self.layer_caches, runtime_meta, step_id)
        self.ground_truth_index.update(runtime_meta, round_id=self._round_id)
        return {"queue_update_ms": (time.perf_counter() - t0) * 1000.0}

    def observe_verify(self, runtime_meta, step_id: int) -> dict[str, float]:
        t0 = time.perf_counter()
        self._mark_cache_access(self.layer_caches, runtime_meta, step_id)
        self.ground_truth_index.update(runtime_meta, round_id=self._round_id)
        self._update_rank_guard_scores(runtime_meta)
        return {"queue_update_ms": (time.perf_counter() - t0) * 1000.0}

    def observe_draft(self, runtime_meta, step_id: int) -> dict[str, float]:
        if int(step_id) not in self._active_draft_iteration_steps:
            self._profile["dual_queue_stale_draft_metadata_count"] += 1
            return {}
        t0 = time.perf_counter()
        activated = self.draft_predict_index.update(runtime_meta, round_id=self._round_id)
        for layer_idx, expert_idx in activated:
            self._round_protected[int(layer_idx)].add(int(expert_idx))
        return {"queue_update_ms": (time.perf_counter() - t0) * 1000.0}

    def _estimated_representative_transfer_ms(self) -> float:
        for layer_pool in self.cpu_expert_pool.values():
            for weights in layer_pool.values():
                return max(1e-6, self._estimated_expert_transfer_ms(weights))
        return 1.0

    def calibrate_expert_transfer_ms(self, repeats: int = 3) -> float:
        representative = None
        for layer_pool in self.cpu_expert_pool.values():
            if layer_pool:
                representative = next(iter(layer_pool.values()))
                break
        if representative is None or not torch.cuda.is_available():
            return float(self._expert_transfer_ms)

        gate_up = representative["gate_up"]
        down = representative["down"]
        target_gate_up = torch.empty(tuple(gate_up.shape), dtype=gate_up.dtype, device="cuda")
        target_down = torch.empty(tuple(down.shape), dtype=down.dtype, device="cuda")
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            copy_expert_tensor(target_gate_up, gate_up, non_blocking=True)
            copy_expert_tensor(target_down, down, non_blocking=True)
        stream.synchronize()

        samples: list[float] = []
        for _ in range(max(1, int(repeats))):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                start.record(stream)
                copy_expert_tensor(target_gate_up, gate_up, non_blocking=True)
                copy_expert_tensor(target_down, down, non_blocking=True)
                end.record(stream)
            end.synchronize()
            samples.append(float(start.elapsed_time(end)))
        self._expert_transfer_ms = max(1e-6, max(samples))
        return float(self._expert_transfer_ms)

    def record_segment_compute_ms(self, phase: str, segment_id: int, compute_ms: float) -> None:
        phase_key = str(phase)
        if phase_key not in self._segment_compute_ms or compute_ms < 0.0:
            return
        values = self._segment_compute_ms[phase_key]
        previous = values.get(int(segment_id))
        alpha = self._ema_alpha
        values[int(segment_id)] = (
            float(compute_ms)
            if previous is None
            else (1.0 - alpha) * float(previous) + alpha * float(compute_ms)
        )
        if bool(getattr(self, "_fine_profile_enabled", False)):
            self._profile[f"dual_queue_{phase_key}_segment_compute_ms"] += float(
                compute_ms
            )
            self._profile[f"dual_queue_{phase_key}_segment_compute_count"] += 1
        if self._calibrated and not self._calibrating:
            self._budget_recompute_counter += 1
            if self._budget_recompute_counter >= self._budget_recompute_interval:
                self._budget_recompute_counter = 0
                self._recompute_prefetch_budgets()

    def _visible_budget_ms_for_segment(self, segment_id: int) -> float | None:
        seg_times = self._segment_compute_ms.get("verify", {})
        seg_time = seg_times.get(int(segment_id))
        if seg_time is not None and seg_time > 0.0:
            safety = float(getattr(self.config, "dual_queue_budget_safety_ratio", 0.8))
            return safety * float(seg_time)
        return None

    def _verify_budget_for_segment(self, segment_id: int) -> int:
        if self._verify_segment_budgets:
            return self._verify_segment_budgets.get(
                int(segment_id),
                int(getattr(self.config, "verify_prefetch_max_per_boundary", 0)),
            )
        return int(getattr(self.config, "verify_prefetch_max_per_boundary", 0))

    def _recompute_prefetch_budgets(self) -> tuple[int, int]:
        safety = float(getattr(self.config, "dual_queue_budget_safety_ratio", 0.8))
        max_inflight = max(0, int(getattr(self.config, "prefetch_max_inflight", 0)))

        def phase_budget(phase: str, fallback: int) -> int:
            samples = self._segment_compute_ms.get(phase, {})
            if not samples or self._expert_transfer_ms <= 0.0:
                return max(0, min(max_inflight, int(fallback)))
            capacity = int(safety * min(samples.values()) / self._expert_transfer_ms)
            return max(0, min(max_inflight, capacity))

        draft_budget = phase_budget(
            "draft", int(getattr(self.config, "draft_prefetch_max_per_boundary", 0))
        )
        verify_budget = phase_budget(
            "verify", int(getattr(self.config, "verify_prefetch_max_per_boundary", 0))
        )

        verify_samples = self._segment_compute_ms.get("verify", {})
        if verify_samples and self._expert_transfer_ms > 0.0:
            per_seg: dict[int, int] = {}
            for seg_id, compute_ms in verify_samples.items():
                capacity = int(safety * float(compute_ms) / self._expert_transfer_ms)
                per_seg[int(seg_id)] = max(0, min(max_inflight, capacity))
            self._verify_segment_budgets = per_seg
        else:
            self._verify_segment_budgets = {}

        self.config.draft_prefetch_max_per_boundary = draft_budget
        self.config.verify_prefetch_max_per_boundary = verify_budget
        self._profile["dual_queue_draft_budget"] = draft_budget
        self._profile["dual_queue_verify_budget"] = verify_budget
        return draft_budget, verify_budget

    def finalize_calibration(self) -> dict:
        self.calibrate_expert_transfer_ms()
        self._calibrated = True
        self._calibrating = False
        draft_budget, verify_budget = self._recompute_prefetch_budgets()
        result: dict = {
            "draft_prefetch_max_per_boundary": int(draft_budget),
            "verify_prefetch_max_per_boundary": int(verify_budget),
            "expert_transfer_ms": float(self._expert_transfer_ms),
            "draft_min_segment_ms": float(min(self._segment_compute_ms["draft"].values(), default=0.0)),
            "verify_min_segment_ms": float(min(self._segment_compute_ms["verify"].values(), default=0.0)),
        }
        if self._verify_segment_budgets:
            result["verify_segment_budgets"] = dict(self._verify_segment_budgets)
        return result

    def _select_dual_queue_victim(
        self,
        cache: LayerExpertCache,
        *,
        layer_idx: int,
        source: str,
        boundary_protected: set[int] | None = None,
    ) -> int | None:
        for slot_idx, slot_expert in enumerate(cache.slot_to_expert):
            if int(slot_expert) < 0 and not cache.is_active_slot_pending(slot_idx):
                return slot_idx

        protected = self._round_protected.get(int(layer_idx), frozenset())
        round_loaded = self._round_loaded.get(int(layer_idx), frozenset())
        protected_this_boundary = boundary_protected or frozenset()
        best: tuple[float, int, int] | None = None
        fallback: tuple[float, int, int] | None = None
        for slot_idx, slot_expert in enumerate(cache.slot_to_expert):
            if cache.is_active_slot_pending(slot_idx):
                continue
            expert_idx = int(slot_expert)
            score = self.ground_truth_index.priority_for(layer_idx, expert_idx, self._round_id)
            last_access = int(cache.last_access_step[expert_idx]) if expert_idx >= 0 else -1
            candidate = (float(score), last_access, int(slot_idx))
            if fallback is None or candidate < fallback:
                fallback = candidate
            if expert_idx in protected_this_boundary:
                continue
            if expert_idx in round_loaded:
                continue
            if expert_idx in protected:
                continue
            if best is None or candidate < best:
                best = candidate
        if best is not None:
            return int(best[2])
        if fallback is not None:
            self._profile["dual_queue_protection_safety_valve_count"] += 1
            return int(fallback[2])
        return None

    def submit_segment_prefetch(
        self,
        *,
        step_id: int,
        target_layer_start: int,
        target_layer_end: int,
        target_segment_id: int,
        source: str,
        phase: str,
    ) -> int:
        if self._calibrating:
            return 0
        if source == self.GROUND_TRUTH_SOURCE:
            primary_index = self.ground_truth_index
            secondary_index = self.draft_predict_index
            secondary_source = self.DRAFT_SOURCE
        elif source == self.DRAFT_SOURCE:
            primary_index = self.draft_predict_index
            secondary_index = self.ground_truth_index
            secondary_source = self.GROUND_TRUTH_SOURCE
        else:
            raise ValueError(f"unsupported dual-queue source: {source}")

        if phase == "draft":
            budget = int(getattr(self.config, "draft_prefetch_max_per_boundary", 0))
        else:
            budget = self._verify_budget_for_segment(target_segment_id)
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        dispatch_budget = min(max(0, budget), inflight_budget)
        if dispatch_budget <= 0:
            return 0

        range_kwargs = dict(
            layer_start=int(target_layer_start),
            layer_end=int(target_layer_end),
            round_id=self._round_id,
            layer_caches=self.layer_caches,
            inflight_keys=self.inflight,
        )
        ranked_by_key: dict[tuple[int, int], PrefetchCandidate] = {}
        for c in primary_index.ranked_for_range(**range_kwargs, source=source):
            ranked_by_key[(c.layer_idx, c.expert_idx)] = c

        secondary_weight = float(self.config.dual_queue_secondary_index_weight)
        if secondary_weight > 0.0:
            for c in secondary_index.ranked_for_range(**range_kwargs, source=secondary_source):
                key = (c.layer_idx, c.expert_idx)
                penalized_priority = c.priority * secondary_weight
                prev = ranked_by_key.get(key)
                if prev is None or penalized_priority > prev.priority:
                    ranked_by_key[key] = PrefetchCandidate(
                        layer_idx=c.layer_idx,
                        expert_idx=c.expert_idx,
                        source=secondary_source,
                        score_sum=c.score_sum,
                        activation_count=c.activation_count,
                        first_seen_step=c.first_seen_step,
                        last_seen_step=c.last_seen_step,
                        priority=penalized_priority,
                    )

        ranked = sorted(ranked_by_key.values(), key=lambda c: (-c.priority, c.layer_idx, c.expert_idx))
        submitted = 0
        for candidate in ranked:
            if submitted >= dispatch_budget:
                break
            layer_idx = int(candidate.layer_idx)
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            cache = self.layer_caches.get(layer_idx)
            if cache is None or key in self.inflight:
                continue
            if cache.is_cached_cpu(expert_idx) or cache.is_pending_cpu(expert_idx):
                continue
            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                continue
            victim_slot = self._select_dual_queue_victim(
                cache, layer_idx=layer_idx, source=source,
            )
            if victim_slot is None:
                self._profile["dual_queue_all_slots_protected_count"] += 1
                continue
            reservation = cache.reserve_active_slot_for_prefetch_deferred(
                layer_idx=layer_idx, active_slot_idx=victim_slot, expert_idx=expert_idx,
            )
            if reservation is None:
                continue
            candidate_source = candidate.source
            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache,
                reservation=reservation,
                weights=weights,
                source=candidate_source,
                direct_active=True,
            )
            ticket = PrefetchTicket(
                step_id=int(step_id),
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source=candidate_source,
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                segment_id=int(target_segment_id),
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile[f"{candidate_source}_submit_count"] += 1
        return submitted

    def _reap_expired_tickets(self) -> None:
        for key in list(self._expired_tickets):
            ticket = self.inflight.get(key)
            if ticket is None:
                self._expired_tickets.discard(key)
                continue
            if not bool(ticket.ready_event.query()):
                continue
            cache = self.layer_caches.get(ticket.layer_idx)
            if cache is not None:
                if ticket.direct_active:
                    cache.cancel_deferred_active_prefetch(
                        ActiveReservation(
                            layer_idx=ticket.layer_idx,
                            active_slot_idx=ticket.active_slot_idx,
                            expert_idx=ticket.expert_idx,
                            generation=ticket.active_generation,
                            prev_expert=ticket.active_slot_prev_expert,
                        )
                    )
                else:
                    cache.cancel_staging_reservation(
                        StagingReservation(
                            layer_idx=ticket.layer_idx,
                            staging_slot_idx=ticket.staging_slot_idx,
                            expert_idx=ticket.expert_idx,
                            generation=ticket.staging_generation,
                        )
                    )
            self.inflight.pop(key, None)
            self._expired_tickets.discard(key)
            self._profile["dual_queue_expired_transfer_count"] += 1
            self._profile["prefetch_late_count"] += 1
            self._record_prefetch_late(ticket)

    def _expire_unfinished_round_tickets(self) -> None:
        for key, ticket in self.inflight.items():
            if ticket.source not in {self.DRAFT_SOURCE, self.GROUND_TRUTH_SOURCE}:
                continue
            if key in self._expired_tickets:
                continue
            self._expired_tickets.add(key)
            self._profile["dual_queue_round_end_discard_count"] += 1

    def publish_segment_ready(self, *, step_id: int, segment_id: int) -> int:
        return self.publish_direct_active_ready(
            step_id=step_id,
            source=None,
        )

    def on_draft_segment_start(
        self,
        *,
        step_id: int,
        segment_id: int,
        boundaries: list[tuple[int, int]],
    ) -> int:
        return self.publish_direct_active_ready(step_id=step_id)

    def on_draft_segment_end(
        self,
        *,
        step_id: int,
        segment_id: int,
        boundaries: list[tuple[int, int]],
    ) -> int:
        return 0

    def on_verify_segment_start(
        self,
        *,
        step_id: int,
        segment_id: int,
        boundaries: list[tuple[int, int]],
    ) -> int:
        return self.publish_direct_active_ready(step_id=step_id)

    def submit_deferred_draft_segment(
        self,
        *,
        step_id: int,
        frontier_layer_idx: int,
        boundaries: list[tuple[int, int]],
    ) -> int:
        if self._calibrating:
            return 0
        num_segments = len(boundaries)
        if num_segments <= 1:
            return 0
        segment_id = self._segment_id_for_frontier(frontier_layer_idx, boundaries)
        submitted = 0
        if self.is_first_draft_forward():
            if segment_id == 0:
                target = 1
                start, end = boundaries[target]
                submitted += self.submit_segment_prefetch(
                    step_id=step_id, target_layer_start=start, target_layer_end=end,
                    target_segment_id=target, source=self.GROUND_TRUTH_SOURCE, phase="draft",
                )
            if segment_id <= num_segments - 3:
                target = segment_id + 2
                start, end = boundaries[target]
                submitted += self.submit_segment_prefetch(
                    step_id=step_id, target_layer_start=start, target_layer_end=end,
                    target_segment_id=target, source=self.GROUND_TRUTH_SOURCE, phase="draft",
                )
            elif segment_id == num_segments - 2:
                start, end = boundaries[0]
                submitted += self.submit_segment_prefetch(
                    step_id=step_id, target_layer_start=start, target_layer_end=end,
                    target_segment_id=0, source=self.DRAFT_SOURCE, phase="draft",
                )
            elif segment_id == num_segments - 1:
                start, end = boundaries[1]
                submitted += self.submit_segment_prefetch(
                    step_id=step_id, target_layer_start=start, target_layer_end=end,
                    target_segment_id=1, source=self.DRAFT_SOURCE, phase="draft",
                )
        else:
            target = (segment_id + 1) % num_segments
            start, end = boundaries[target]
            submitted += self.submit_segment_prefetch(
                step_id=step_id, target_layer_start=start, target_layer_end=end,
                target_segment_id=target, source=self.DRAFT_SOURCE, phase="draft",
            )
        self._profile["dual_queue_draft_phase_submit_count"] += submitted
        return submitted

    def submit_deferred_verify_segment(
        self,
        *,
        step_id: int,
        frontier_layer_idx: int,
        boundaries: list[tuple[int, int]],
    ) -> int:
        if self._calibrating or len(boundaries) <= 1:
            return 0
        num_segments = len(boundaries)
        segment_id = self._segment_id_for_frontier(frontier_layer_idx, boundaries)
        target = (segment_id + 1) % num_segments
        start, end = boundaries[target]
        source = (
            self.GROUND_TRUTH_SOURCE
            if segment_id == num_segments - 1
            else self.DRAFT_SOURCE
        )
        submitted = self.submit_segment_prefetch(
            step_id=step_id, target_layer_start=start, target_layer_end=end,
            target_segment_id=target, source=source, phase="verify",
        )
        self._profile["dual_queue_verify_phase_submit_count"] += submitted
        return submitted

    def submit_verify_segment_prefetch(
        self,
        *,
        step_id: int,
        target_layer_start: int,
        target_layer_end: int,
        target_segment_id: int,
        visible_budget_ms: float | None = None,
    ) -> int:
        """Synchronous verify prefetch merging both draft-predict and ground-truth indices."""
        fine_profile = bool(getattr(self, "_fine_profile_enabled", False))
        submit_t0 = time.perf_counter() if fine_profile else 0.0
        if fine_profile:
            self._profile["dual_queue_verify_submit_call_count"] += 1

        def finish(value: int) -> int:
            if fine_profile:
                self._profile["dual_queue_verify_submit_total_ms"] += (
                    time.perf_counter() - submit_t0
                ) * 1000.0
            return int(value)

        if self._calibrating:
            if fine_profile:
                self._profile["dual_queue_verify_submit_skipped_calibrating_count"] += 1
            return finish(0)
        budget = max(0, self._verify_budget_for_segment(target_segment_id))
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        dispatch_budget = min(budget, inflight_budget)
        if dispatch_budget <= 0:
            if fine_profile:
                self._profile["dual_queue_verify_submit_skipped_by_budget_count"] += 1
            return finish(0)

        if visible_budget_ms is None:
            visible_budget_ms = self._visible_budget_ms_for_segment(target_segment_id)
        transfer_budget_ms = float(
            visible_budget_ms
            if visible_budget_ms is not None
            else getattr(self.config, "verify_prefetch_visible_budget_ms", 12.0)
        )

        range_kwargs = dict(
            layer_start=int(target_layer_start),
            layer_end=int(target_layer_end),
            round_id=self._round_id,
            layer_caches=self.layer_caches,
            inflight_keys=self.inflight,
        )

        rank_t0 = time.perf_counter() if fine_profile else 0.0
        ranked_by_key: dict[tuple[int, int], PrefetchCandidate] = {}
        for c in self.draft_predict_index.ranked_for_range(**range_kwargs, source=self.DRAFT_SOURCE):
            ranked_by_key[(c.layer_idx, c.expert_idx)] = c
        for c in self.ground_truth_index.ranked_for_range(**range_kwargs, source=self.GROUND_TRUTH_SOURCE):
            key = (c.layer_idx, c.expert_idx)
            prev = ranked_by_key.get(key)
            if prev is None or c.priority > prev.priority:
                ranked_by_key[key] = c

        ranked = sorted(ranked_by_key.values(), key=lambda c: (-c.priority, c.layer_idx, c.expert_idx))
        if fine_profile:
            self._profile["dual_queue_verify_submit_rank_ms"] += (
                time.perf_counter() - rank_t0
            ) * 1000.0
            self._profile["dual_queue_verify_submit_candidate_count"] += len(ranked)

        submitted = 0
        used_transfer_ms = 0.0
        loop_t0 = time.perf_counter() if fine_profile else 0.0
        victim_select_ms = 0.0
        reservation_ms = 0.0
        transfer_call_ms = 0.0
        transfer_enqueue_ms = 0.0
        missing_weights = 0
        pending_skip = 0
        budget_stop = 0
        for candidate in ranked:
            if submitted >= dispatch_budget:
                break
            layer_idx = int(candidate.layer_idx)
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            cache = self.layer_caches.get(layer_idx)
            if cache is None or key in self.inflight:
                pending_skip += 1
                continue
            if cache.is_cached_cpu(expert_idx) or cache.is_pending_cpu(expert_idx):
                pending_skip += 1
                continue
            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                missing_weights += 1
                continue
            transfer_ms = self._estimated_expert_transfer_ms(weights)
            if isfinite(transfer_ms) and transfer_budget_ms > 0.0 and used_transfer_ms + transfer_ms > transfer_budget_ms:
                budget_stop += 1
                break
            victim_t0 = time.perf_counter() if fine_profile else 0.0
            victim_slot = self._select_dual_queue_victim(
                cache, layer_idx=layer_idx, source=candidate.source,
            )
            if fine_profile:
                victim_select_ms += (time.perf_counter() - victim_t0) * 1000.0
            if victim_slot is None:
                self._profile["dual_queue_all_slots_protected_count"] += 1
                continue
            reservation_t0 = time.perf_counter() if fine_profile else 0.0
            reservation = cache.reserve_active_slot_for_prefetch_deferred(
                layer_idx=layer_idx, active_slot_idx=victim_slot, expert_idx=expert_idx,
            )
            if fine_profile:
                reservation_ms += (time.perf_counter() - reservation_t0) * 1000.0
            if reservation is None:
                pending_skip += 1
                continue
            transfer_t0 = time.perf_counter() if fine_profile else 0.0
            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache, reservation=reservation, weights=weights,
                source=candidate.source, direct_active=True,
            )
            if fine_profile:
                transfer_call_ms += (time.perf_counter() - transfer_t0) * 1000.0
                transfer_enqueue_ms += float(enqueue_ms)
            ticket = PrefetchTicket(
                step_id=int(step_id),
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source=candidate.source,
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                segment_id=int(target_segment_id),
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            if isfinite(transfer_ms):
                used_transfer_ms += transfer_ms
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile[f"{candidate.source}_submit_count"] += 1
        if fine_profile:
            self._profile["dual_queue_verify_submit_loop_ms"] += (
                time.perf_counter() - loop_t0
            ) * 1000.0
            self._profile["dual_queue_verify_submit_victim_select_ms"] += victim_select_ms
            self._profile["dual_queue_verify_submit_reservation_ms"] += reservation_ms
            self._profile["dual_queue_verify_submit_transfer_call_ms"] += transfer_call_ms
            self._profile["dual_queue_verify_submit_transfer_enqueue_ms"] += transfer_enqueue_ms
            self._profile["dual_queue_verify_submit_missing_weights_count"] += missing_weights
            self._profile["dual_queue_verify_submit_pending_skip_count"] += pending_skip
            self._profile["dual_queue_verify_submit_budget_stop_count"] += budget_stop
            self._profile["dual_queue_verify_submit_used_transfer_budget_ms"] += used_transfer_ms
            self._profile["dual_queue_verify_submit_submitted_count"] += submitted
        self._profile["dual_queue_verify_phase_submit_count"] += submitted
        return finish(submitted)

    def _segment_id_for_frontier(self, frontier_layer_idx: int, boundaries: list[tuple[int, int]]) -> int:
        for seg_id, (start, end) in enumerate(boundaries):
            if start <= frontier_layer_idx < end:
                return seg_id
        return len(boundaries) - 1

    def complete_verify_round(self, *, step_id: int) -> None:
        # The final verify segment is the last overlap window for segment 0.
        self.publish_segment_ready(step_id=step_id, segment_id=0)
        self._expire_unfinished_round_tickets()
        self.finish_verify_round()
        self._reap_expired_tickets()

    def discard_verify_round(self) -> None:
        self._expire_unfinished_round_tickets()
        self.finish_verify_round()
        self._reap_expired_tickets()

    def drain_direct_active_ready(self, step_id: int, *, source: str | None = None) -> int:
        self._reap_expired_tickets()
        return self.publish_direct_active_ready(step_id=int(step_id), source=source)

    def wait_for_verify(self, step_id: int, timeout_ms: float) -> None:
        _ = timeout_ms
        self.publish_direct_active_ready(step_id=int(step_id))

    def get_profile(self, reset: bool = False) -> dict:
        extra = {
            "dual_queue_round_id": int(self._round_id),
            "dual_queue_draft_forward_index": int(self._draft_forward_index),
            "dual_queue_draft_budget": int(getattr(self.config, "draft_prefetch_max_per_boundary", 0)),
            "dual_queue_verify_budget": int(getattr(self.config, "verify_prefetch_max_per_boundary", 0)),
            "dual_queue_expert_transfer_ms": float(self._expert_transfer_ms),
            "dual_queue_target_miss_count": int(self._profile.get("dual_queue_target_miss_count", 0.0)),
            "dual_queue_round_end_discard_count": int(
                self._profile.get("dual_queue_round_end_discard_count", 0.0)
            ),
            "dual_queue_expired_transfer_count": int(
                self._profile.get("dual_queue_expired_transfer_count", 0.0)
            ),
            "dual_queue_stale_draft_metadata_count": int(
                self._profile.get("dual_queue_stale_draft_metadata_count", 0.0)
            ),
            "dual_queue_round_clear_count": int(
                self._profile.get("dual_queue_round_clear_count", 0.0)
            ),
            "dual_queue_all_slots_protected_count": int(
                self._profile.get("dual_queue_all_slots_protected_count", 0.0)
            ),
            "dual_queue_draft_phase_submit_count": int(
                self._profile.get("dual_queue_draft_phase_submit_count", 0.0)
            ),
            "dual_queue_verify_phase_submit_count": int(
                self._profile.get("dual_queue_verify_phase_submit_count", 0.0)
            ),
            "dual_queue_verify_submit_call_count": int(
                self._profile.get("dual_queue_verify_submit_call_count", 0.0)
            ),
            "dual_queue_verify_submit_total_ms": float(
                self._profile.get("dual_queue_verify_submit_total_ms", 0.0)
            ),
            "dual_queue_verify_submit_rank_ms": float(
                self._profile.get("dual_queue_verify_submit_rank_ms", 0.0)
            ),
            "dual_queue_verify_submit_loop_ms": float(
                self._profile.get("dual_queue_verify_submit_loop_ms", 0.0)
            ),
            "dual_queue_verify_submit_victim_select_ms": float(
                self._profile.get("dual_queue_verify_submit_victim_select_ms", 0.0)
            ),
            "dual_queue_verify_submit_reservation_ms": float(
                self._profile.get("dual_queue_verify_submit_reservation_ms", 0.0)
            ),
            "dual_queue_verify_submit_transfer_call_ms": float(
                self._profile.get("dual_queue_verify_submit_transfer_call_ms", 0.0)
            ),
            "dual_queue_verify_submit_transfer_enqueue_ms": float(
                self._profile.get("dual_queue_verify_submit_transfer_enqueue_ms", 0.0)
            ),
            "dual_queue_verify_submit_candidate_count": int(
                self._profile.get("dual_queue_verify_submit_candidate_count", 0.0)
            ),
            "dual_queue_verify_submit_submitted_count": int(
                self._profile.get("dual_queue_verify_submit_submitted_count", 0.0)
            ),
            "dual_queue_verify_submit_missing_weights_count": int(
                self._profile.get("dual_queue_verify_submit_missing_weights_count", 0.0)
            ),
            "dual_queue_verify_submit_pending_skip_count": int(
                self._profile.get("dual_queue_verify_submit_pending_skip_count", 0.0)
            ),
            "dual_queue_verify_submit_budget_stop_count": int(
                self._profile.get("dual_queue_verify_submit_budget_stop_count", 0.0)
            ),
            "dual_queue_verify_submit_skipped_by_budget_count": int(
                self._profile.get("dual_queue_verify_submit_skipped_by_budget_count", 0.0)
            ),
            "dual_queue_verify_submit_skipped_calibrating_count": int(
                self._profile.get("dual_queue_verify_submit_skipped_calibrating_count", 0.0)
            ),
            "dual_queue_verify_submit_used_transfer_budget_ms": float(
                self._profile.get("dual_queue_verify_submit_used_transfer_budget_ms", 0.0)
            ),
            "dual_queue_draft_predict_size": sum(
                len(entries) for entries in self.draft_predict_index.entries_by_segment.values()
            ),
            "dual_queue_ground_truth_size": sum(
                len(entries) for entries in self.ground_truth_index.entries_by_segment.values()
            ),
            "dual_queue_draft_predict_consumed_count": int(
                self._profile.get("dual_queue_draft_predict_consumed_count", 0.0)
            ),
            "dual_queue_ground_truth_consumed_count": int(
                self._profile.get("dual_queue_ground_truth_consumed_count", 0.0)
            ),
            "dual_queue_protection_safety_valve_count": int(
                self._profile.get("dual_queue_protection_safety_valve_count", 0.0)
            ),
            "dual_queue_draft_segment_compute_ms": float(
                self._profile.get("dual_queue_draft_segment_compute_ms", 0.0)
            ),
            "dual_queue_draft_segment_compute_count": int(
                self._profile.get("dual_queue_draft_segment_compute_count", 0.0)
            ),
            "dual_queue_verify_segment_compute_ms": float(
                self._profile.get("dual_queue_verify_segment_compute_ms", 0.0)
            ),
            "dual_queue_verify_segment_compute_count": int(
                self._profile.get("dual_queue_verify_segment_compute_count", 0.0)
            ),
            "dual_queue_draft_segment_compute_ema_by_segment": {
                str(key): float(value)
                for key, value in self._segment_compute_ms.get("draft", {}).items()
            },
            "dual_queue_verify_segment_compute_ema_by_segment": {
                str(key): float(value)
                for key, value in self._segment_compute_ms.get("verify", {}).items()
            },
        }
        if self._verify_segment_budgets:
            extra["dual_queue_verify_segment_budgets"] = dict(self._verify_segment_budgets)
            seg_vals = list(self._verify_segment_budgets.values())
            extra["dual_queue_verify_budget_min"] = min(seg_vals)
            extra["dual_queue_verify_budget_max"] = max(seg_vals)
        else:
            fallback = int(getattr(self.config, "verify_prefetch_max_per_boundary", 0))
            extra["dual_queue_verify_budget_min"] = fallback
            extra["dual_queue_verify_budget_max"] = fallback
        out = super().get_profile(reset=reset)
        out.update(extra)
        return out
