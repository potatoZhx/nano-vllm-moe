"""CPU-only index microbenchmark; end-to-end results require separate GPU runs."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimization', choices=['index', 'lazy', 'both'], default='index')
    parser.add_argument('--bounded-every', type=int, default=0,
                        help='Also query bounded rankings for all three indexes every N iterations; 0 disables')
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--format', choices=['raw', 'histogram'], default='raw')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(20260912)
    pool = {layer: {expert: _weights() for expert in range(128)} for layer in range(12)}
    metadata = {}
    for layer in pool:
        # A dense verify segment, then a single-token draft snapshot.
        metadata.update(_meta(layer, rng.sample(range(128), 96), 0,
                              weights=[rng.random() for _ in range(96)]))
    draft = {}
    for layer in pool:
        draft.update(_meta(layer, rng.sample(range(128), 8), 0,
                           weights=[rng.random() for _ in range(8)]))
    if args.format == 'histogram':
        for meta in [*metadata.values(), *draft.values()]:
            ids, order = meta.selected_experts.flatten().sort()
            meta.aggregated_expert_ids = ids
            meta.aggregated_score_sum = meta.routing_weights.flatten()[order]
            meta.aggregated_activation_count = torch.ones_like(ids)
            meta.selected_experts = meta.routing_weights = None
    results = []
    for policy in ['lru', 'signal', 'lru_margin']:
        runtimes = []
        for fast in [False, True]:
            caches = {layer: _make_cache(num_experts=128, slots=40, cpu_pool=weights)
                      for layer, weights in pool.items()}
            for cache in caches.values():
                for slot in range(40):
                    cache.put_to_slot(slot, slot, _weights()['gate_up'], _weights()['down'])
                cache.active_slot_pending_expert[:4] = [100, 101, 102, 103]
            cfg = _config(predictive_next_segment=True, predictive_reroute_confidence=True,
                          predictive_index_fast_path=fast and args.optimization in {'index', 'both'},
                          predictive_rank_cache_lazy=fast and args.optimization in {'lazy', 'both'},
                          predictive_admission_policy=policy,
                          draft_prefetch_segment_size=12, verify_prefetch_segment_size=12)
            runtimes.append(_build_runtime(caches, pool, cfg))
        timings = defaultdict(list)
        for repeat in range(6):
            for index in ([0, 1] if repeat % 2 == 0 else [1, 0]):
                rt = runtimes[index]
                start = time.perf_counter()
                for offset in range(args.iterations):
                    step = repeat * args.iterations + offset + 1
                    rt.begin_draft_iteration(step)
                    rt.publish_verify_history(metadata, step)
                    rt.observe_draft(draft, step)
                    candidates = rt._cyclic_segment_candidates(
                        layer_start=0, layer_end=12, step_id=step, inflight_keys=set())
                    if args.bounded_every and (offset+1) % args.bounded_every == 0:
                        for name in ('draft_segment_index', 'verify_segment_index', 'long_term_segment_index'):
                            getattr(rt, name).candidates_for_layer_range(
                                layer_start=0, layer_end=12, step_id=step,
                                layer_caches=rt.layer_caches, inflight_keys=set(), max_candidates=4)
                timings['fast' if index else 'reference'].append(
                    (time.perf_counter() - start) * 1e6 / args.iterations)
            # Equal algorithm state after every AB/BA pair, not just equal counts.
            for name in ['verify_segment_index', 'draft_segment_index']:
                snapshots = [{key: asdict(value) for key, value in getattr(rt, name).entries_by_segment[0].items()}
                             for rt in runtimes]
                assert snapshots[0] == snapshots[1]
        medians = {key: statistics.median(values) for key, values in timings.items()}
        results.append(dict(policy=policy, timings_us=dict(timings), median_us=medians,
                            speedup=medians['reference']/medians['fast']))
    result = dict(optimization=args.optimization, bounded_every=args.bounded_every,
                  iterations=args.iterations, metadata_format=args.format, layers=12, slots=40, experts=128,
                  verify_unique_per_layer=96, draft_unique_per_layer=8,
                  source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in ['nanovllm/expert/prefetcher/indexes.py',
                                              'nanovllm/expert/prefetcher/predictive.py']},
                  results=results, caution='CPU synthetic metadata only; this is not a TPOT gain.')
    rendered = json.dumps(result, indent=2)+'\n'
    args.output.write_text(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
