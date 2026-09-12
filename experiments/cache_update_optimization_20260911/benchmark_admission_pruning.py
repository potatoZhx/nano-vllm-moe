"""CPU rejection-heavy boundary benchmark; this is not end-to-end TPOT."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'tests')]
from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=80)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    results = []
    pool = {layer: {expert: _weights() for expert in range(128)} for layer in range(12)}
    for policy in ('lru_margin', 'signal'):
        runtimes = []
        for prune in (False, True):
            caches = {layer: _make_cache(num_experts=128, slots=40, cpu_pool=weights)
                      for layer, weights in pool.items()}
            for cache in caches.values():
                for expert in range(40):
                    cache.put_to_slot(expert, expert, _weights()['gate_up'], _weights()['down'])
            rt = _build_runtime(caches, pool, _config(
                predictive_next_segment=True, predictive_reroute_confidence=True,
                predictive_admission_policy=policy, predictive_admission_margin=.25,
                predictive_admission_prune=prune, cache_strategy='lru',
                draft_prefetch_segment_size=12, verify_prefetch_segment_size=12,
                draft_prefetch_min_per_boundary=3, draft_prefetch_max_per_boundary=3))
            rt.begin_draft_iteration(10)
            for layer in pool:
                rt.observe_draft(_meta(layer, list(range(128)), 10,
                                      weights=[1.] * 40 + [.2] * 88), 10)
            runtimes.append(rt)
        timings = defaultdict(list)
        for repeat in range(4):
            for idx in ([0, 1] if repeat % 2 == 0 else [1, 0]):
                rt = runtimes[idx]
                start = time.perf_counter()
                for _ in range(args.iterations):
                    assert rt.submit_draft_segment_indexed_prefetch(
                        step_id=10, phase='start', frontier_layer_idx=0) == 0
                timings['pruned' if idx else 'original'].append(
                    (time.perf_counter() - start) * 1e3 / args.iterations)
                assert not rt.inflight and not any(rt._round_loaded.values())
        medians = {k: statistics.median(v) for k, v in timings.items()}
        results.append(dict(policy=policy, timings_ms=dict(timings), median_ms=medians,
                            speedup=medians['original']/medians['pruned'],
                            admission_checks=[rt._profile['predictive_cyclic_signal_admission_checks']
                                              for rt in runtimes],
                            skipped=[rt._profile['predictive_cyclic_draft_admission_pruned_candidate_count']
                                     for rt in runtimes]))
    result = dict(caution='Synthetic all-rejected boundary, 12 layers x 88 candidates with 40 resident slots. No real H2D or model. This measures a costly admission case, not its frequency in real workloads.',
                  iterations=args.iterations, cpus=sorted(os.sched_getaffinity(0)),
                  source_sha256={p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
                                 for p in ('nanovllm/expert/prefetcher/base.py', 'nanovllm/expert/prefetcher/predictive.py')},
                  results=results)
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
