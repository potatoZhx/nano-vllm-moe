"""PredictivePrefetchRuntime: mainline predictive prefetcher.

Conservative redesign (docs/prefetch_redesign_plan.md): strict data-source
separation, phase-1 cold start, round-loaded eviction protection.
"""
from __future__ import annotations

import os
import heapq
import itertools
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



from nanovllm.expert.prefetcher.candidate_snapshot import CandidateBuildInput
from nanovllm.expert.prefetcher.base import PrefetchRuntime
from nanovllm.expert.prefetcher.calibration import CalibratedPrefetchMixin
from nanovllm.expert.prefetcher.indexes import (
    PrefetchCandidate,
    PrefetchTicket,
    SegmentCandidateIndex,
    select_predictive_victim_slot,
    select_signal_victim_slot,
    compute_priority,
)


class PredictivePrefetchRuntime(CalibratedPrefetchMixin, PrefetchRuntime):
    """Conservative-mode predictive prefetcher (see docs/prefetch_redesign_plan.md Part E).

    Data sources are split cleanly (B.2): the expert cache ``access_count`` records
    *only* prefill/verify ground-truth frequency, while the draft prediction queue
    (``draft_segment_index``) is fed *only* by draft routing.  Draft prefetch reuses
    the inherited segment-indexed submit (each completed segment is prefetched =
    conservative safety rule); the draft-only queue arises naturally by never
    feeding ``long_term_segment_index``.

    Single-round eviction protection (B.7) lives entirely in the victim selectors:
    the incoming expert is recorded into ``_round_loaded`` and round-loaded experts
    are skipped as victims (composed with rankguard protection, E.7-A), with a
    safety valve that ignores protection when every slot is protected (E.7-B).
    Protection spans draft+verify prefetch evictions and is released per layer at
    verify compute start (``on_verify_layer_start``).

    Selected as ``prefetch_runtime_kind == "predictive"`` (forces
    ``prefetch_runtime_mode == "draft_segment_indexed"`` so model_runner gates fire).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # layer_idx -> set of expert_idx prefetched this round (B.7).
        self._round_loaded: dict[int, set[int]] = defaultdict(set)
        self._valid_draft_iteration_steps: set[int] = set()
        # Phase-1 fires once per round; begin_draft_iteration arms this and
        # maybe_submit_phase1 (called after the run_draft drain) consumes it.
        self._phase1_pending: bool = False
        self._verify_history_step_by_layer: dict[int, int] = {}
        self._latest_verify_step: int = -1
        self._draft_signal_step_by_layer: dict[int, int] = {}
        self._current_draft_step = -1
        self._previous_draft_step = -1
        self._candidate_snapshot_epoch = 0
        self._candidate_snapshot_sequence = 0
        self._published_candidate_indexes = {source: SegmentCandidateIndex(self.config)
            for source in ("draft", "verify", "prefill")}
        self._published_candidate_versions = {source: {} for source in ("draft", "verify", "prefill")}
        self._published_candidate_sequences = {source: {} for source in ("draft", "verify", "prefill")}


    # Always use the segment-indexed plumbing regardless of the config string.
    def _segment_indexed_enabled(self) -> bool:
        return True

    # ----- data-source separation (B.2) -----------------------------------
    def observe_prefill(self, runtime_meta, step_id: int) -> dict[str, float]:
        # In cyclic mode prefill is the fallback until first verify history.
        if getattr(self.config, "predictive_next_segment", False):
            index_stats = self.long_term_segment_index.update_from_runtime_meta(
                runtime_meta, "prefill_history", step_id, self.layer_caches)
            self._profile["predictive_cyclic_history_observe_expired_candidate_count"] += index_stats.get(
                "segment_index_expired_candidate_count", 0)
        return self.observe_runtime_meta(
            runtime_meta,
            source="prefill_history",
            step_id=step_id,
            update_global_queue=False,
            segment_index=None,
        )

    def note_verify_step(self, step_id: int) -> None:
        # Written and read by the model-runner thread; does not touch the cache.
        self._latest_verify_step = int(step_id)

    def _record_source_submit(self, source: str, *, phase=None, candidate=None) -> None:
        super()._record_source_submit(source, phase=phase, candidate=candidate)
        if not getattr(self.config, "predictive_next_segment", False) or phase is None:
            return
        self._profile[f"predictive_cyclic_{phase}_submit_{source}_count"] += 1
        if phase == "draft" and source == "draft_live" and candidate is not None:
            generation = candidate.last_seen_step
            relation = ("previous_call" if generation == self._previous_draft_step else
                        "current_call" if generation == self._current_draft_step else
                        "older_call" if generation < self._current_draft_step else "future_call")
            self._profile[f"predictive_cyclic_draft_submit_draft_{relation}_count"] += 1
        if source == "verify_history" and candidate is not None:
            if (phase == "draft" and getattr(self.config, "predictive_history_backfill", False)
                    and candidate.layer_idx in self._draft_signal_step_by_layer):
                self._profile["predictive_cyclic_draft_submit_history_backfill_count"] += 1
            latest = self._latest_verify_step
            self._profile[f"predictive_cyclic_{phase}_submit_verify_latest_layer_count"] += int(
                latest >= 0 and (self._published_candidate_versions["verify"]
                    if getattr(self.config, "predictive_candidate_snapshots", False)
                    else self._verify_history_step_by_layer).get(candidate.layer_idx, -1) == latest)
            self._profile[f"predictive_cyclic_{phase}_submit_verify_latest_expert_count"] += int(
                latest >= 0 and candidate.last_seen_step == latest)

    def publish_verify_history(self, runtime_meta, step_id: int) -> None:
        """Publish once per layer/generation, under the caller's runtime lock.

        Segments can arrive separately. Re-observation must not apply history
        decay twice, and a delayed older segment must not roll history back.
        Ground-truth frequency and rank-guard updates remain in observe_verify.
        """
        fresh = {
            int(layer): meta for layer, meta in (runtime_meta or {}).items()
            if int(step_id) > self._verify_history_step_by_layer.get(int(layer), -1)
        }
        if fresh:
            if getattr(self.config, "predictive_verify_history_window", "decay") == "latest":
                # Replace only layers with a newer completed observation. Empty
                # and all-hit observations also invalidate older predictions;
                # delayed or duplicate segments never roll the window backward.
                replaced = defaultdict(set)
                for layer in fresh:
                    replaced[self.verify_segment_index._segment_id(layer)].add(layer)
                for segment, layers in replaced.items():
                    entries = self.verify_segment_index.entries_by_segment.get(segment, {})
                    for key in [key for key in entries if key[0] in layers]:
                        del entries[key]
                    self.verify_segment_index._mark_dirty(segment)
            index_stats = self.verify_segment_index.update_from_runtime_meta(
                fresh, "verify_history", step_id, self.layer_caches,
            )
            self._profile["predictive_cyclic_history_observe_expired_candidate_count"] += index_stats.get(
                "segment_index_expired_candidate_count", 0)
            for layer in fresh:
                self._verify_history_step_by_layer[layer] = int(step_id)

    def observe_verify(self, runtime_meta, step_id: int) -> dict[str, float]:
        self.publish_verify_history(runtime_meta, step_id)
        out = self.observe_runtime_meta(
            runtime_meta,
            source="verify_history",
            step_id=step_id,
            update_global_queue=False,
            segment_index=None,
        )
        self._update_rank_guard_scores(runtime_meta)
        return out

    def publish_draft_snapshot(self, runtime_meta, step_id: int) -> dict[str, float]:
        # Draft prediction queue only; no mark_access (no ground-truth pollution).
        if not runtime_meta:
            return {}
        if int(step_id) not in self._valid_draft_iteration_steps:
            self._profile["predictive_draft_stale_observe_count"] += 1.0
            return {}
        if getattr(self.config, "predictive_next_segment", False):
            # A layer can be ready with no misses. Track readiness separately,
            # and replace its snapshot so delayed older token metadata cannot
            # overwrite a newer confidence or accumulate stale candidates.
            runtime_meta = {
                int(layer): meta for layer, meta in runtime_meta.items()
                if int(step_id) > self._draft_signal_step_by_layer.get(int(layer), -1)
            }
            if getattr(self.config, "predictive_index_fast_path", False):
                replaced = defaultdict(set)
                for layer in runtime_meta:
                    replaced[self.draft_segment_index._segment_id(layer)].add(layer)
                # One scan per segment, not one scan per arriving layer. The
                # caller holds the runtime lock across snapshot replacement.
                for segment, layers in replaced.items():
                    entries = self.draft_segment_index.entries_by_segment.get(segment, {})
                    for key in [key for key in entries if key[0] in layers]:
                        del entries[key]
                    self.draft_segment_index._mark_dirty(segment)
            else:
                for layer in runtime_meta:
                    segment = self.draft_segment_index._segment_id(layer)
                    entries = self.draft_segment_index.entries_by_segment.get(segment, {})
                    for key in [key for key in entries if key[0] == layer]:
                        del entries[key]
                    self.draft_segment_index._mark_dirty(segment)
            for layer in runtime_meta:
                self._draft_signal_step_by_layer[layer] = int(step_id)
        if getattr(self.config, "predictive_reroute_confidence", False):
            for meta in runtime_meta.values():
                self._profile["predictive_cyclic_observed_layer_count"] += 1
                self._profile["predictive_cyclic_observed_confidence_sum"] += meta.draft_route_confidence
                self._profile["predictive_cyclic_observed_deviation_sum"] += meta.draft_reroute_deviation
        self.draft_segment_index.update_from_runtime_meta(
            runtime_meta=runtime_meta,
            source="draft_live",
            step_id=step_id,
            layer_caches=self.layer_caches,
        )
        return runtime_meta

    def observe_draft(self, runtime_meta, step_id: int, *, _published_runtime_meta=None) -> dict[str, float]:
        if not runtime_meta or int(step_id) not in self._valid_draft_iteration_steps:
            self.publish_draft_snapshot(runtime_meta, step_id)
            return {}
        fresh = (self.publish_draft_snapshot(runtime_meta, step_id)
                 if _published_runtime_meta is None else _published_runtime_meta)
        # Required statistics consume the same accepted layer snapshot once.
        self._record_draft_m3_cache_hits(fresh, step_id)
        return {}

    # ----- round lifecycle (queue lives draft->verify; E.3) ---------------
    def begin_draft_iteration(self, step_id: int) -> None:
        if getattr(self.config, "predictive_next_segment", False):
            for relation in ("previous_call", "current_call", "older_call", "future_call"):
                self._profile.setdefault(f"predictive_cyclic_draft_submit_draft_{relation}_count", 0.0)
            if getattr(self.config, "predictive_history_backfill", False):
                self._profile.setdefault("predictive_cyclic_draft_submit_history_backfill_count", 0.0)
        if int(step_id) != self._current_draft_step:
            self._previous_draft_step = self._current_draft_step
            self._current_draft_step = int(step_id)
        if not self._draft_iteration_open:
            # New round: clear draft queue + round protection.
            self.draft_segment_index.clear()
            self._candidate_snapshot_epoch += 1
            self._published_candidate_indexes["draft"].clear()
            self._published_candidate_versions["draft"].clear()
            self._published_candidate_sequences["draft"].clear()
            self._draft_signal_step_by_layer.clear()
            self._active_draft_iteration_steps.clear()
            self._valid_draft_iteration_steps.clear()
            self._round_loaded.clear()
            self._draft_iteration_open = True
            self._mark_draft_m3_step_start(step_id)
            self._active_draft_iteration_steps.add(int(step_id))
            self._valid_draft_iteration_steps.add(int(step_id))
            # Arm phase-1; it must be submitted AFTER the run_draft drain (E.9.1),
            # not here (this runs before the drain, which would synchronize on it).
            self._phase1_pending = True
        else:
            self._active_draft_iteration_steps.add(int(step_id))
            self._valid_draft_iteration_steps.add(int(step_id))

    def maybe_submit_phase1(self, step_id: int) -> int:
        """Submit phase-1 once per round, after the run_draft drain (E.9.1)."""
        if not self._phase1_pending:
            return 0
        self._phase1_pending = False
        if getattr(self.config, "predictive_next_segment", False):
            # S0's cyclic boundary submits S1 using history if draft is unready.
            return 0
        return self.submit_phase1_prefetch(step_id=int(step_id))

    def end_draft_iteration(self) -> None:
        # Keep draft queue + _round_loaded alive through verify; they are reset
        # at the next round's begin_draft_iteration.
        self._active_draft_iteration_steps.clear()
        self._draft_iteration_open = False

    def on_verify_layer_start(self, layer_idx: int) -> None:
        # Release this layer's round protection as verify reaches it (hygiene;
        # cache_fill does not consult it anyway, E.7-C).
        self._round_loaded.pop(int(layer_idx), None)

    # ----- round-protected victim selection (B.7 + E.7-A/B) ---------------
    def _round_protected(self, layer_idx: int, expert_idx: int) -> bool:
        s = self._round_loaded.get(int(layer_idx))
        return s is not None and int(expert_idx) in s

    def _draft_segment_indexed_target_segment_id(self, frontier_layer_idx: int | None) -> int | None:
        segment_id = super()._draft_segment_indexed_target_segment_id(frontier_layer_idx)
        if segment_id is None:
            return None
        if getattr(self.config, "predictive_next_segment", False) and self.layer_caches:
            num_segments = 1 + max(self._segment_id_for_layer(int(layer)) for layer in self.layer_caches)
            return (segment_id + 1) % num_segments
        if segment_id == 0 and self.layer_caches:
            return max(self._segment_id_for_layer(int(layer_idx)) for layer_idx in self.layer_caches)
        return segment_id

    def _cyclic_segment_candidates(
        self, *, layer_start, layer_end, step_id, inflight_keys, max_candidates=None,
    ) -> list[PrefetchCandidate]:
        """Newest draft layer snapshot, or ground-truth history until it arrives."""
        # Select sources before ranking, including partially ready segments.
        # Each source index is scanned at most once, and nonselected layers are
        # filtered before computing priorities or consuming a rank-limit slot.
        source_layers = {}
        backfill_enabled = (getattr(self.config, "predictive_history_backfill", False)
                            and self._draft_iteration_open and self._latest_verify_step >= 0)
        for layer in range(layer_start, layer_end):
            if layer in self._draft_signal_step_by_layer:
                index = self.draft_segment_index
            elif layer in self._verify_history_step_by_layer:
                index = self.verify_segment_index
            else:
                index = self.long_term_segment_index
            source_layers.setdefault(index, set()).add(layer)
        selected = []
        for index, layers in source_layers.items():
            candidates = index.candidates_for_layer_range(
                layer_start=layer_start, layer_end=layer_end, step_id=step_id,
                layer_caches=self.layer_caches, inflight_keys=inflight_keys,
                max_candidates=None if backfill_enabled and index is self.draft_segment_index else max_candidates,
                selected_layers=layers,
            )
            selected.extend(candidate for candidate in candidates if candidate.priority > 0)
        selected.sort(key=lambda candidate: (-candidate.priority, candidate.layer_idx, candidate.expert_idx))
        if backfill_enabled and (max_candidates is None or len(selected) < max_candidates):
            # An all-hit/fully pending draft layer supplies no transferable
            # prediction. Backfill only after every primary candidate, using
            # experts actually seen in the latest completed layer observation.
            # This changes candidate choice, never the transfer/lease protocol.
            nonempty = {candidate.layer_idx for candidate in selected}
            layers = {layer for layer in source_layers.get(self.draft_segment_index, ())
                      if layer not in nonempty and
                      self._verify_history_step_by_layer.get(layer) == self._latest_verify_step}
            if layers:
                confidence = {}
                for layer in layers:
                    entries = self.draft_segment_index.entries_by_segment.get(
                        self.draft_segment_index._segment_id(layer), {})
                    confidence[layer] = next((entry.confidence for (li, _), entry in entries.items()
                                              if li == layer), 0.0)
                backfill = self.verify_segment_index.candidates_for_layer_range(
                    layer_start=layer_start, layer_end=layer_end, step_id=step_id,
                    layer_caches=self.layer_caches, inflight_keys=inflight_keys,
                    max_candidates=None, selected_layers=layers)
                backfill = [candidate for candidate in backfill if candidate.priority > 0
                            and candidate.last_seen_step == self._latest_verify_step]
                # Apply the latest observed draft snapshot's confidence to history;
                # an empty/zero-confidence draft must not bypass the C gate.
                backfill = [replace(candidate, confidence=confidence[candidate.layer_idx] * candidate.confidence,
                                    priority=compute_priority(candidate.source, candidate.score_sum,
                                        candidate.activation_count, max(0, step_id-candidate.last_seen_step),
                                        self.config, confidence=confidence[candidate.layer_idx] * candidate.confidence))
                            for candidate in backfill]
                backfill = [candidate for candidate in backfill if candidate.priority > 0]
                backfill.sort(key=lambda candidate: (-candidate.priority, candidate.layer_idx, candidate.expert_idx))
                selected.extend(backfill)
                self._profile["predictive_cyclic_history_backfill_candidate_count"] += len(backfill)
        if max_candidates is not None:
            selected = selected[:max_candidates]
        for candidate in selected:
            self._profile[f"predictive_cyclic_{candidate.source}_candidate_count"] += 1
            self._profile["predictive_cyclic_confidence_sum"] += candidate.confidence
        return selected

    def capture_candidate_snapshot(self, runtime_meta, *, mode, step_id):
        """Copy small maps under the runtime lock, retaining the last ready view."""
        source = "verify" if mode in {"verify", "verify_kt_hybrid"} else mode
        if source not in self._published_candidate_indexes:
            return None
        if source == "draft" and step_id not in self._valid_draft_iteration_steps:
            return None
        canonical = {"draft": self.draft_segment_index, "verify": self.verify_segment_index,
                     "prefill": self.long_term_segment_index}[source]
        segments = {canonical._segment_id(layer) for layer in runtime_meta or {}}
        versions = ({"draft": self._draft_signal_step_by_layer,
                     "verify": self._verify_history_step_by_layer}.get(source)
                    or {layer: step_id for layer in runtime_meta or {}})
        versions = {layer: generation for layer, generation in versions.items()
                    if canonical._segment_id(layer) in segments}
        if not segments:
            return None
        self._candidate_snapshot_sequence += 1
        return CandidateBuildInput(source=source, epoch=self._candidate_snapshot_epoch,
            sequence=self._candidate_snapshot_sequence, step_id=int(step_id),
            entries={segment: dict(canonical.entries_by_segment.get(segment, {})) for segment in segments},
            versions=versions, previous=({segment: dict(self._published_candidate_indexes[source].entries_by_segment.get(segment, {}))
                                         for segment in segments}
                                        if getattr(self.config, "predictive_snapshot_reuse_unchanged", False) else {}),
            previous_order=({segment: self._published_candidate_indexes[source]._ranked_cache_by_segment.get(segment, ())
                             for segment in segments}
                            if getattr(self.config, "predictive_snapshot_incremental_order", False) else {}),
            previous_ranks=({segment: getattr(self._published_candidate_indexes[source], "snapshot_static_ranks", {}).get(segment, {})
                             for segment in segments}
                            if getattr(self.config, "predictive_snapshot_incremental_order", False) else {}))

    def install_candidate_snapshot(self, prepared):
        """Atomically install complete segment versions under the runtime lock."""
        captured, built = prepared
        source = captured.source
        if source == "draft" and captured.epoch != self._candidate_snapshot_epoch:
            self._profile["predictive_candidate_snapshot_stale_round_count"] += 1
            return False
        destination = self._published_candidate_indexes[source]
        installed = False
        for segment in captured.entries:
            if captured.sequence <= self._published_candidate_sequences[source].get(segment, -1):
                continue
            destination.entries_by_segment[segment] = built.entries_by_segment[segment]
            destination._ranked_cache_by_segment[segment] = built._ranked_cache_by_segment.get(segment, [])
            if getattr(self.config, "predictive_snapshot_incremental_order", False):
                if not hasattr(destination, "snapshot_static_ranks"):
                    destination.snapshot_static_ranks = {}
                destination.snapshot_static_ranks[segment] = built.snapshot_static_ranks[segment]
            destination._dirty_segments.discard(segment)
            self._published_candidate_sequences[source][segment] = captured.sequence
            # Empty snapshots also advance layer readiness and suppress old draft/history.
            self._published_candidate_versions[source].update({layer: generation
                for layer, generation in captured.versions.items()
                if destination._segment_id(layer) == segment})
            installed = True
        destination._latest_observation_step = max(
            self._published_candidate_versions[source].values(), default=-1)
        self._profile["predictive_candidate_snapshot_install_count"] += int(installed)
        return installed

    def _iter_cyclic_segment_candidates(
        self, *, layer_start, layer_end, step_id, inflight_keys, max_candidates=None,
    ):
        """Merge published static orders; eligibility is frozen at query entry.

        A dispatch can evict an expert while iterating. It must not introduce
        a candidate that the old eager query excluded as resident. The submit
        loop still rechecks live eligibility before reserving a slot.
        """
        source_layers = {}
        snapshots = getattr(self.config, "predictive_candidate_snapshots", False)
        draft_steps = self._published_candidate_versions["draft"] if snapshots else self._draft_signal_step_by_layer
        verify_steps = self._published_candidate_versions["verify"] if snapshots else self._verify_history_step_by_layer
        draft_index = self._published_candidate_indexes["draft"] if snapshots else self.draft_segment_index
        verify_index = self._published_candidate_indexes["verify"] if snapshots else self.verify_segment_index
        prefill_index = self._published_candidate_indexes["prefill"] if snapshots else self.long_term_segment_index
        for layer in range(layer_start, layer_end):
            index = (draft_index if layer in draft_steps else
                     verify_index if layer in verify_steps else prefill_index)
            source_layers.setdefault(index, set()).add(layer)
        streams = [index.iter_ranked_candidates(
            layer_start=layer_start, layer_end=layer_end, step_id=step_id,
            layer_caches=self.layer_caches, inflight_keys=inflight_keys,
            selected_layers=layers) for index, layers in source_layers.items()]
        merged = heapq.merge(*streams, key=lambda c: (-c.priority, c.layer_idx, c.expert_idx))
        positive = itertools.takewhile(lambda candidate: candidate.priority > 0, merged)
        return positive if max_candidates is None else itertools.islice(positive, max_candidates)

    def _rollback_round_loaded_prefetch(self, layer_idx: int, expert_idx: int) -> None:
        loaded = self._round_loaded.get(int(layer_idx))
        if loaded is None:
            return
        loaded.discard(int(expert_idx))
        if not loaded:
            self._round_loaded.pop(int(layer_idx), None)

    def _select_protected_victim(
        self,
        cache,
        layer_idx,
        incoming_expert_idx,
        step_id=None,
    ) -> int | None:
        if layer_idx is not None:
            self._round_loaded[int(layer_idx)].add(int(incoming_expert_idx))
        strategy_name = str(getattr(self.config, "cache_strategy", "lru")).strip().lower()
        use_lfu = strategy_name in ("lfu", "lfu_rankguard", "lfu_rankguard_online")
        rankguard = self.cache_strategy if isinstance(self.cache_strategy, LFURankGuardStrategy) else None
        li = None if layer_idx is None else int(layer_idx)

        protected = set(self._round_loaded.get(li, ())) if li is not None else set()
        backfill_victim = False
        if (getattr(self.config, "predictive_history_backfill", False)
                and self._draft_iteration_open and li in self._draft_signal_step_by_layer):
            draft_entries = self.draft_segment_index.entries_by_segment.get(
                self.draft_segment_index._segment_id(li), {})
            backfill_victim = (li, int(incoming_expert_idx)) not in draft_entries
            if backfill_victim:
                # Filling spare budget must not evict the current draft's
                # known routed experts, even if all available slots are hot.
                protected.update(expert for (layer, expert) in draft_entries if layer == li)
        if rankguard is not None and li is not None:
            protected.update(
                int(expert_idx)
                for expert_idx in cache.slot_to_expert
                if int(expert_idx) >= 0
                and rankguard.is_protected(li, int(expert_idx))
            )
        access_values = (
            cache.access_count if use_lfu else cache.last_access_step
        )
        tie_values = (cache.access_count if not use_lfu and
                      getattr(self.config, "predictive_lru_frequency_tiebreak", False) else None)
        policy = getattr(self.config, "predictive_admission_policy", "lru")
        if policy != "lru" and li is not None:
            if li in self._draft_signal_step_by_layer:
                index = self.draft_segment_index
            elif li in self._verify_history_step_by_layer:
                index = self.verify_segment_index
            else:
                index = self.long_term_segment_index
            entries = index.entries_by_segment.get(index._segment_id(li), {})
            values = {}
            margin = float(getattr(self.config, "predictive_admission_margin", 0.0))
            victim = None
            experts_to_score = (*cache.slot_to_expert, int(incoming_expert_idx))
            if policy == "lru_margin":
                # Preserve the original eviction decision, then gate admission.
                # Only these two scores affect that decision; no full-slot scan.
                victim = select_predictive_victim_slot(
                    slots=cache.slot_to_expert, pending=cache.active_slot_pending_expert,
                    access_values=access_values, protected_experts=protected, tie_values=tie_values)
                experts_to_score = ((cache.slot_to_expert[victim], int(incoming_expert_idx))
                                    if victim is not None else ())
            # The victim selector only reads resident and incoming values.
            # Direct lookup avoids rescoring every expert of the entire segment
            # for each admission attempt, while preserving the exact policy.
            for expert in experts_to_score:
                expert = int(expert)
                entry = entries.get((li, expert))
                if entry is None:
                    continue
                age = max(0, int(step_id) - entry.last_seen_step)
                if age > int(self.config.prefetch_history_ttl_steps):
                    continue
                values[expert] = compute_priority(
                    entry.source, entry.score_sum, entry.activation_count, age,
                    self.config, confidence=entry.confidence)
            if policy == "lru_margin":
                incoming = values.get(int(incoming_expert_idx), 0.0)
                resident = (max(0.0, values.get(cache.slot_to_expert[victim], 0.0))
                            if victim is not None else 0.0)
                selected = victim if incoming > resident * (1.0 + margin) else None
            else:
                selected = select_signal_victim_slot(
                    slots=cache.slot_to_expert, pending=cache.active_slot_pending_expert,
                    access_values=access_values, protected_experts=protected,
                    signal_values=values, incoming_value=values.get(int(incoming_expert_idx), 0.0),
                    margin=margin,
                )
            self._profile["predictive_cyclic_signal_admission_checks"] += 1
            if selected is None:
                self._profile["predictive_cyclic_signal_admission_rejects"] += 1
            return selected
        return select_predictive_victim_slot(
            slots=cache.slot_to_expert,
            pending=cache.active_slot_pending_expert,
            access_values=access_values,
            protected_experts=protected,
            tie_values=tie_values,
            allow_protected_fallback=not backfill_victim,
        )

    def _select_publish_slot_cpu(self, cache, *, expert_idx, step_id, layer_idx=None) -> int | None:
        return self._select_protected_victim(cache, layer_idx, expert_idx, step_id)

    def _select_publish_slot(self, cache, *, layer_idx, expert_idx, step_id) -> int | None:
        return self._select_protected_victim(cache, layer_idx, expert_idx, step_id)

    # ----- phase-1 cold start (E.9) ---------------------------------------
    def submit_phase1_prefetch(self, *, step_id: int) -> int:
        budget = int(getattr(self.config, "predictive_phase1_budget", 4))
        if budget <= 0 or not self.layer_caches:
            return 0
        if int(self.config.prefetch_step_budget) <= 0:
            return 0
        last_segment_id = max(self._segment_id_for_layer(int(l)) for l in self.layer_caches)

        target_layers = [
            int(layer_idx)
            for layer_idx in self.layer_caches
            if self._segment_id_for_layer(int(layer_idx)) == last_segment_id
        ]
        if not target_layers:
            return 0

        if self._latest_verify_step >= 0:
            fresh_layers = sum(
                self._verify_history_step_by_layer.get(layer, -1) == self._latest_verify_step
                for layer in target_layers
            )
            self._profile["predictive_phase1_history_target_layer_count"] += len(target_layers)
            self._profile["predictive_phase1_history_fresh_layer_count"] += fresh_layers
            self._profile["predictive_phase1_history_checked_round_count"] += 1
            self._profile["predictive_phase1_history_fresh_round_count"] += int(
                fresh_layers == len(target_layers))

        candidates: list[tuple[float, int, int]] = []
        history_generations: dict[tuple[int, int], int] = {}
        use_recent_verify = bool(
            getattr(self.config, "predictive_phase1_recent_verify", False)
        )
        if use_recent_verify:
            recent = self.verify_segment_index.candidates_for_layer_range(
                layer_start=min(target_layers),
                layer_end=max(target_layers) + 1,
                step_id=int(step_id),
                layer_caches=self.layer_caches,
                inflight_keys=set(self.inflight),
                max_candidates=budget,
            )
            history_generations = {
                (int(candidate.layer_idx), int(candidate.expert_idx)): int(candidate.last_seen_step)
                for candidate in recent
            }
            candidates = [
                (
                    float(candidate.priority),
                    int(candidate.layer_idx),
                    int(candidate.expert_idx),
                )
                for candidate in recent
            ]
            self._profile["predictive_phase1_recent_verify_candidate_count"] += len(
                candidates
            )
            if candidates:
                self._profile["predictive_phase1_recent_verify_round_count"] += 1

        if not candidates:
            if use_recent_verify:
                self._profile["predictive_phase1_frequency_fallback_round_count"] += 1
            for layer_idx in target_layers:
                cache = self.layer_caches[layer_idx]
                pool = self.cpu_expert_pool.get(layer_idx)
                if not pool:
                    continue
                ac = cache.access_count
                for expert_idx in pool.keys():
                    eid = int(expert_idx)
                    if cache.is_cached_cpu(eid) or cache.is_pending_cpu(eid):
                        continue
                    candidates.append((float(ac[eid]), int(layer_idx), eid))
        if not candidates:
            return 0
        candidates.sort(
            key=lambda candidate: (-candidate[0], candidate[1], candidate[2])
        )

        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        max_submit = min(budget, inflight_budget)
        submitted = 0
        for _priority, layer_idx, expert_idx in candidates:
            if submitted >= max_submit:
                break
            key = (layer_idx, expert_idx)
            if key in self.inflight:
                continue
            cache = self.layer_caches.get(layer_idx)
            if cache is None:
                continue
            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                continue
            victim_slot = self._select_publish_slot_cpu(
                cache, expert_idx=expert_idx, step_id=step_id, layer_idx=layer_idx,
            )
            if victim_slot is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                continue
            # Non-deferred reserve (E.9.2): segment n-1 is still computed this
            # forward, so the slot must be unmapped immediately (LUT cleared) to
            # avoid a buffer race with the segment n-1 read. Pairs with the
            # commit_active path (source != "draft_segment_indexed").
            reservation = cache.reserve_active_slot_for_prefetch(
                layer_idx=layer_idx, active_slot_idx=victim_slot, expert_idx=expert_idx,
            )
            if reservation is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                continue
            ready_event, submit_ts_ms, enqueue_ms, num_bytes, stream_idx = self._begin_prefetch_transfer(
                cache=cache,
                reservation=reservation,
                weights=weights,
                source="predictive_phase1",
                direct_active=True,
            )
            ticket = PrefetchTicket(
                step_id=step_id,
                layer_idx=layer_idx,
                expert_idx=expert_idx,
                source="predictive_phase1",
                staging_slot_idx=-1,
                staging_generation=-1,
                submit_ts_ms=submit_ts_ms,
                ready_event=ready_event,
                ready=False,
                direct_active=True,
                active_slot_idx=reservation.active_slot_idx,
                active_generation=reservation.generation,
                active_slot_prev_expert=int(getattr(reservation, "prev_expert", -1)),
                segment_id=int(last_segment_id),
                num_bytes=num_bytes,
                transfer_enqueue_ms=enqueue_ms,
                transfer_stream_idx=stream_idx,
            )
            self.inflight[key] = ticket
            self._record_prefetch_submitted(ticket)
            submitted += 1
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile["predictive_phase1_prefetch_submit_count"] += 1
            if key in history_generations:
                self._profile["predictive_phase1_history_submit_count"] += 1
                if history_generations[key] == self._latest_verify_step:
                    self._profile["predictive_phase1_history_fresh_submit_count"] += 1
        return submitted

    # ----- verify prefetch from draft queue, attention-window budget (B.4/E.13)
    def submit_verify_layer_prefetch(self, *, step_id: int, target_layer_idx: int, available_ms: float) -> int:
        if not bool(getattr(self.config, "prefetch_verify_layer_enabled", True)):
            return 0
        if int(self.config.prefetch_step_budget) <= 0:
            return 0
        # E.13 (approach A): confine prefetch to ~attention window.
        available_ms = float(available_ms) * float(getattr(self.config, "prefetch_verify_attention_ratio", 0.3))
        if available_ms <= 0.0:
            return 0
        layer_idx = int(target_layer_idx)
        cache = self.layer_caches.get(layer_idx)
        if cache is None:
            return 0
        self.publish_direct_active_ready(step_id=step_id)
        inflight_budget = max(0, int(self.config.prefetch_max_inflight) - len(self.inflight))
        if inflight_budget <= 0:
            return 0

        segment_id = self._segment_id_for_layer(layer_idx)
        inflight_keys = set(self.inflight.keys())
        ranked = self.draft_segment_index.candidates(
            segment_id=segment_id,
            step_id=step_id,
            layer_caches=self.layer_caches,
            inflight_keys=inflight_keys,
        )
        ranked = [c for c in ranked if int(c.layer_idx) == layer_idx]
        if not ranked:
            return 0
        ranked.sort(key=lambda x: (-x.priority, x.layer_idx, x.expert_idx))

        max_submit = min(
            max(0, int(self.config.prefetch_step_budget)),
            max(0, int(getattr(self.config, "prefetch_verify_layer_max_budget", self.config.prefetch_step_budget))),
            inflight_budget,
        )
        submitted = 0
        used_budget_ms = 0.0
        for candidate in ranked:
            if submitted >= max_submit:
                break
            expert_idx = int(candidate.expert_idx)
            key = (layer_idx, expert_idx)
            if cache.is_cached_cpu(expert_idx) or key in self.inflight:
                continue
            weights = self.cpu_expert_pool.get(layer_idx, {}).get(expert_idx)
            if not weights or "gate_up" not in weights or "down" not in weights:
                continue
            transfer_ms = self._estimated_expert_transfer_ms(weights)
            if not isfinite(transfer_ms):
                continue
            if used_budget_ms + transfer_ms > available_ms:
                self._profile["verify_layer_prefetch_budget_stop_count"] += 1
                break
            victim_slot = self._select_publish_slot(
                cache, layer_idx=layer_idx, expert_idx=expert_idx, step_id=step_id,
            )
            if victim_slot is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
                continue
            reservation = cache.reserve_active_slot_for_prefetch(
                layer_idx=layer_idx, active_slot_idx=victim_slot, expert_idx=expert_idx,
            )
            if reservation is None:
                self._rollback_round_loaded_prefetch(layer_idx, expert_idx)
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
            self._profile["prefetch_submit_count"] += 1
            self._profile["direct_active_prefetch_submit_count"] += 1
            self._profile["verify_layer_prefetch_submit_count"] += 1
            self._profile["verify_layer_prefetch_est_transfer_ms"] += transfer_ms
        return submitted

    def get_profile(self, reset: bool = False) -> dict:
        extra = {
            "predictive_phase1_prefetch_submit_count": int(
                self._profile.get("predictive_phase1_prefetch_submit_count", 0.0)
            ),
            "predictive_draft_stale_observe_count": int(
                self._profile.get("predictive_draft_stale_observe_count", 0.0)
            ),
            "predictive_phase1_recent_verify_candidate_count": int(
                self._profile.get(
                    "predictive_phase1_recent_verify_candidate_count", 0.0
                )
            ),
            "predictive_phase1_recent_verify_round_count": int(
                self._profile.get(
                    "predictive_phase1_recent_verify_round_count", 0.0
                )
            ),
            "predictive_phase1_frequency_fallback_round_count": int(
                self._profile.get(
                    "predictive_phase1_frequency_fallback_round_count", 0.0
                )
            ),
        }
        for suffix in ("target_layer_count", "fresh_layer_count",
                       "checked_round_count", "fresh_round_count",
                       "submit_count", "fresh_submit_count"):
            key = f"predictive_phase1_history_{suffix}"
            extra[key] = int(self._profile.get(key, 0))
        extra.update({key: value for key, value in self._profile.items()
                      if key.startswith(("predictive_cyclic_", "predictive_candidate_", "predictive_adaptive_verify_"))})
        out = super().get_profile(reset=reset)
        out.update(extra)
        return out
