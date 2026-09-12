"""Owned candidate snapshots prepared outside the runtime/cache mutation lock."""
from dataclasses import dataclass, replace

from nanovllm.expert.prefetcher.indexes import SegmentCandidateIndex


@dataclass(frozen=True)
class CandidateBuildInput:
    source: str
    epoch: int
    sequence: int
    entries: dict
    versions: dict


def build_candidate_segments(captured: CandidateBuildInput, config):
    # Entry scores/counts/confidence are written only by the metadata worker.
    # Capture copied dictionaries under its runtime lock; decode may clear an
    # old canonical index but cannot mutate these owned dictionaries. Clone
    # candidate values before exposing them to the query index.
    index = SegmentCandidateIndex(config)
    for segment, entries in captured.entries.items():
        index.entries_by_segment[segment] = {key: replace(entry) for key, entry in entries.items()}
        index._mark_dirty(segment)
        index._ranked_entries_for_segment(segment)
    index._latest_observation_step = max(captured.versions.values(), default=-1)
    return captured, index
