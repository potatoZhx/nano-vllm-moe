"""Expert prefetch runtimes (package split of the former prefetcher.py).

Import surface is unchanged: every name previously importable from
``nanovllm.expert.prefetcher`` is re-exported here.
"""
from nanovllm.expert.prefetcher.indexes import (
    DualQueueEntry,
    DualQueueSegmentIndex,
    GlobalWarmStartQueue,
    PrefetchCandidate,
    PrefetchTicket,
    SegmentCandidateIndex,
    compute_priority,
    select_predictive_victim_slot,
)
from nanovllm.expert.prefetcher.base import PrefetchRuntime
from nanovllm.expert.prefetcher.predictive import PredictivePrefetchRuntime
from nanovllm.expert.prefetcher.dual_queue import DualQueuePrefetchRuntime

__all__ = [
    'PrefetchCandidate', 'PrefetchTicket', 'compute_priority',
    'select_predictive_victim_slot', 'GlobalWarmStartQueue',
    'SegmentCandidateIndex', 'DualQueueEntry', 'DualQueueSegmentIndex',
    'PrefetchRuntime', 'PredictivePrefetchRuntime', 'DualQueuePrefetchRuntime',
]
