"""Owned candidate snapshots prepared outside the runtime/cache mutation lock."""
from dataclasses import dataclass, replace

from nanovllm.expert.prefetcher.indexes import SegmentCandidateIndex


@dataclass(frozen=True)
class CandidateBuildInput:
    source: str
    epoch: int
    sequence: int
    step_id: int
    entries: dict
    versions: dict
    previous: dict


def build_candidate_segments(captured: CandidateBuildInput, config):
    # Entry scores/counts/confidence are written only by the metadata worker.
    # Capture copied dictionaries under its runtime lock; decode may clear an
    # old canonical index but cannot mutate these owned dictionaries. Clone
    # candidate values before exposing them to the query index.
    index = SegmentCandidateIndex(config)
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
        index._mark_dirty(segment)
        index._ranked_entries_for_segment(segment)
    index._latest_observation_step = max(captured.versions.values(), default=-1)
    index.snapshot_reused_candidates = reused
    index.snapshot_cloned_candidates = cloned
    return captured, index
