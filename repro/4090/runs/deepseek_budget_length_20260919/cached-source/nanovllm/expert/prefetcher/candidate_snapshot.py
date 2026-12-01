"""Owned candidate snapshots prepared outside the runtime/cache mutation lock."""
from dataclasses import dataclass, field, replace
import heapq

from nanovllm.expert.prefetcher.indexes import SegmentCandidateIndex, compute_priority


@dataclass(frozen=True)
class CandidateBuildInput:
    source: str
    epoch: int
    sequence: int
    step_id: int
    entries: dict
    versions: dict
    previous: dict
    previous_order: dict = field(default_factory=dict)
    previous_ranks: dict = field(default_factory=dict)


def build_candidate_segments(captured: CandidateBuildInput, config):
    # Entry scores/counts/confidence are written only by the metadata worker.
    # Capture copied dictionaries under its runtime lock; decode may clear an
    # old canonical index but cannot mutate these owned dictionaries. Clone
    # candidate values before exposing them to the query index.
    index = SegmentCandidateIndex(config)
    incremental = getattr(config, "predictive_snapshot_incremental_order", False)
    index.snapshot_static_ranks = {}
    reused = cloned = 0
    for segment, entries in captured.entries.items():
        if getattr(config, "predictive_snapshot_reuse_unchanged", False):
            previous = captured.previous.get(segment, {})
            owned = {}
            for key, entry in entries.items():
                old = previous.get(key)
                # Every canonical score/count/source/confidence write also sets
                # last_seen_step to this observation step. Older matching values
                # are already privately owned and immutable in published views.
                if (old is not None and old.last_seen_step == entry.last_seen_step
                        and entry.last_seen_step < captured.step_id):
                    owned[key] = old
                    reused += 1
                else:
                    owned[key] = replace(entry)
                    cloned += 1
            index.entries_by_segment[segment] = owned
        else:
            index.entries_by_segment[segment] = {key: replace(entry) for key, entry in entries.items()}
            cloned += len(entries)
        if incremental:
            # A uniform linear age penalty leaves the relative order of
            # unchanged observations intact. Published rank keys are immutable
            # and use the same formula and tie breakers as the full index sort.
            owned = index.entries_by_segment[segment]
            old_ranks = captured.previous_ranks.get(segment, {})
            previous = captured.previous.get(segment, {})
            age_penalty = float(getattr(config, "prefetch_age_penalty", 0.0))
            ranks, changed = {}, []
            for key, entry in owned.items():
                if previous.get(key) is entry and key in old_ranks:
                    ranks[key] = old_ranks[key]
                else:
                    base = compute_priority(entry.source, entry.score_sum,
                        entry.activation_count, 0, config, confidence=entry.confidence)
                    ranks[key] = (-(float(base) + age_penalty * float(entry.last_seen_step)),
                                  int(entry.layer_idx), int(entry.expert_idx))
                    changed.append(entry)
            unchanged = [entry for entry in captured.previous_order.get(segment, ())
                         if owned.get((entry.layer_idx, entry.expert_idx)) is entry
                         and (entry.layer_idx, entry.expert_idx) in old_ranks]
            rank = lambda entry: ranks[(entry.layer_idx, entry.expert_idx)]
            changed.sort(key=rank)
            index._ranked_cache_by_segment[segment] = list(heapq.merge(unchanged, changed, key=rank))
            index.snapshot_static_ranks[segment] = ranks
        else:
            index._mark_dirty(segment)
            index._ranked_entries_for_segment(segment)
    index._latest_observation_step = max(captured.versions.values(), default=-1)
    index.snapshot_reused_candidates = reused
    index.snapshot_cloned_candidates = cloned
    return captured, index
