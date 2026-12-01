"""CPU candidate selection, including observation cost and bounded consumption."""
import argparse
import hashlib
import heapq
import itertools
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_predictive_prefetch import _build_runtime, _config, _make_cache, _meta, _weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=80)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(20260912)
    pool = {layer: {e: _weights() for e in range(128)} for layer in range(12)}
    metadata = {}
    for layer in pool:
        n = 8 if layer % 2 else 96
        metadata.update(_meta(layer, rng.sample(range(128), n), 10,
                              weights=[rng.random() for _ in range(n)]))
        meta = metadata[layer]
        ids, order = meta.selected_experts.flatten().sort()
        meta.aggregated_expert_ids = ids
        meta.aggregated_score_sum = meta.routing_weights.flatten()[order]
        meta.aggregated_activation_count = torch.ones_like(ids)
        meta.selected_experts = meta.routing_weights = None
    pair = []
    for fast in [False, True]:
        caches = {layer: _make_cache(num_experts=128, slots=40, cpu_pool=weights)
                  for layer, weights in pool.items()}
        for cache in caches.values():
            for slot in range(40):
                cache.put_to_slot(slot, slot, _weights()["gate_up"], _weights()["down"])
        pair.append(_build_runtime(caches, pool, _config(
            predictive_next_segment=True, predictive_reroute_confidence=True,
            predictive_candidate_streaming=fast, draft_prefetch_segment_size=12)))
    timings = {name: [] for name in ["reference", "streaming"]}
    query_timings = {name: [] for name in timings}
    for repeat in range(6):
        for fast in ([False, True] if repeat % 2 == 0 else [True, False]):
            rt = pair[int(fast)]
            name = "streaming" if fast else "reference"
            start = time.perf_counter()
            query_total = 0
            for offset in range(args.iterations):
                step = 10 + repeat * args.iterations + offset
                rt.begin_draft_iteration(step)
                rt.publish_verify_history({l: m for l, m in metadata.items() if not l % 2}, step)
                rt.observe_draft({l: m for l, m in metadata.items() if l % 2}, step)
                query = rt._iter_cyclic_segment_candidates if fast else rt._cyclic_segment_candidates
                qstart = time.perf_counter()
                result = list(itertools.islice(query(layer_start=0, layer_end=12,
                    step_id=step, inflight_keys=set()), 3))
                query_total += time.perf_counter() - qstart
                assert len(result) == 3
            timings[name].append((time.perf_counter()-start)*1e6/args.iterations)
            query_timings[name].append(query_total*1e6/args.iterations)
    # Independent method comparison: include conversion when arrays are not
    # already owned by the index. Scores/IDs are identical and ties deterministic.
    methods = []
    for n in [128, 1536]:
        rows = [(rng.random(), i//128, i%128) for i in range(n)]
        array = np.asarray(rows, dtype=np.float64)
        reference = sorted(rows, key=lambda x: (-x[0], x[1], x[2]))[:4]
        def arrays(data):
            order = np.lexsort((data[:, 2], data[:, 1], -data[:, 0]))[:4]
            return [tuple(row) for row in data[order]]
        actions = {
            "python_sort": lambda: sorted(rows, key=lambda x: (-x[0], x[1], x[2]))[:4],
            "python_heap_top4": lambda: heapq.nsmallest(4, rows, key=lambda x: (-x[0], x[1], x[2])),
            "numpy_owned_array": lambda: arrays(array),
            "numpy_convert_and_select": lambda: arrays(np.asarray(rows, dtype=np.float64)),
        }
        for name, action in actions.items():
            assert action() == reference
            repeats = []
            for _ in range(6):
                start = time.perf_counter()
                for _ in range(args.iterations):
                    action()
                repeats.append((time.perf_counter()-start)*1e6/args.iterations)
            methods.append(dict(n=n, method=name, median_us=statistics.median(repeats), samples_us=repeats))
    out = dict(iterations=args.iterations, update_and_query_us=timings, query_us=query_timings,
               median_update_and_query_us={k: statistics.median(v) for k,v in timings.items()},
               median_query_us={k: statistics.median(v) for k,v in query_timings.items()},
               methods=methods, source_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in [ROOT/"nanovllm/expert/prefetcher/indexes.py", ROOT/"nanovllm/expert/prefetcher/predictive.py"]},
               caution="Synthetic CPU work only, including one update per query; no TPOT conclusion.")
    args.output.write_text(json.dumps(out, indent=2)+"\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
