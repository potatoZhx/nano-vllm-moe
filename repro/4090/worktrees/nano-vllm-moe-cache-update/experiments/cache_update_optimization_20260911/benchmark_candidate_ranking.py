"""CPU-only selection benchmark; does not estimate end-to-end TPOT."""
import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from test_predictive_prefetch import _build_runtime, _config, _make_cache
from nanovllm.expert.prefetcher.indexes import PrefetchCandidate


def full_scan(rt, *, layer_start, layer_end, step_id, inflight_keys, max_candidates=None):
    selected = []
    for index in (rt.draft_segment_index, rt.verify_segment_index, rt.long_term_segment_index):
        for candidate in index.candidates_for_layer_range(
            layer_start=layer_start, layer_end=layer_end, step_id=step_id,
            layer_caches=rt.layer_caches, inflight_keys=inflight_keys,
        ):
            layer = candidate.layer_idx
            chosen = (rt.draft_segment_index if layer in rt._draft_signal_step_by_layer
                      else rt.verify_segment_index if layer in rt._verify_history_step_by_layer
                      else rt.long_term_segment_index)
            if chosen is index and candidate.priority > 0:
                selected.append(candidate)
    selected.sort(key=lambda c: (-c.priority, c.layer_idx, c.expert_idx))
    return selected[:max_candidates]


def build():
    cfg = _config(draft_prefetch_segment_size=12, verify_prefetch_segment_size=12,
                  predictive_next_segment=True, predictive_reroute_confidence=True,
                  predictive_admission_policy='signal')
    caches = {l: _make_cache(num_experts=128, slots=40) for l in range(48)}
    # Timing covers dictionary resident checks rather than tensor initialisation.
    for cache in caches.values():
        cache.expert_to_slot.update({e: e for e in range(40)})
    rt = _build_runtime(caches, {}, cfg)
    rng = random.Random(20260911)
    for index, source in [(rt.draft_segment_index, 'draft_live'),
                          (rt.verify_segment_index, 'verify_history'),
                          (rt.long_term_segment_index, 'prefill_history')]:
        for layer in range(48):
            segment = index._segment_id(layer)
            for expert in range(128):
                entry = PrefetchCandidate(layer, expert, source, rng.uniform(0.1, 5),
                                          rng.randrange(1, 20), 1, 10, 0,
                                          confidence=0.75 if source == 'draft_live' else 1)
                index.entries_by_segment[segment][(layer, expert)] = entry
            index._mark_dirty(segment)
        for segment in range(4):
            index._ranked_entries_for_segment(segment)
    rt._verify_history_step_by_layer = dict.fromkeys(range(48), 9)
    return rt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--iterations', type=int, default=500)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rt = build()
    results = []
    for pattern in ['history', 'draft', 'mixed']:
        rt._draft_signal_step_by_layer = dict.fromkeys(
            range(48) if pattern == 'draft' else range(0, 48, 3) if pattern == 'mixed' else [], 10)
        for limit in [None, 4]:
            kwargs = dict(layer_start=12, layer_end=24, step_id=11,
                          inflight_keys={(12, 45), (13, 70)}, max_candidates=limit)
            signature = lambda xs: [(c.layer_idx, c.expert_idx, c.priority, c.confidence) for c in xs]
            assert signature(full_scan(rt, **kwargs)) == signature(rt._cyclic_segment_candidates(**kwargs))
            timings = {'full_scan': [], 'source_partition': []}
            for repeat in range(5):
                methods = [('full_scan', lambda: full_scan(rt, **kwargs)),
                           ('source_partition', lambda: rt._cyclic_segment_candidates(**kwargs))]
                if repeat % 2:
                    methods.reverse()
                for name, method in methods:
                    start = time.perf_counter_ns()
                    for _ in range(args.iterations):
                        method()
                    timings[name].append((time.perf_counter_ns() - start) / args.iterations / 1000)
            median = {k: statistics.median(v) for k, v in timings.items()}
            results.append(dict(pattern=pattern, rank_limit=limit, microseconds=timings,
                                median_us=median, speedup=median['full_scan']/median['source_partition']))
    report = dict(seed=20260911, layers=48, experts=128, resident_experts=40,
                  target_layers=12, iterations_per_repeat=args.iterations, repeats=5,
                  scope='Synthetic CPU candidate selection only; not TPOT', results=results)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    for row in results:
        print(row['pattern'], row['rank_limit'], row['median_us'], row['speedup'])


if __name__ == '__main__':
    main()
