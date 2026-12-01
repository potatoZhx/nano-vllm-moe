"""Measure the complete CPU routing-statistics method with equivalent outputs."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'tests')]
import torch
from nanovllm.expert.runtime_meta import LayerRuntimeMetaCPU
from test_metadata_stats import runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iterations', type=int, default=150)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    gen = torch.Generator().manual_seed(20260912)
    metadata = {}
    for layer in range(48):
        logical = torch.randint(0, 128, (35, 8), generator=gen)
        counts = torch.bincount(logical.flatten(), minlength=128)
        ids = torch.nonzero(counts).flatten()
        padded = torch.randint(0, 128, (13, 8), generator=gen)
        execution = counts + torch.bincount(padded.flatten(), minlength=128)
        metadata[layer] = LayerRuntimeMetaCPU(1, 'verify_kt_hybrid', layer, 35,
            aggregated_expert_ids=ids, aggregated_activation_count=counts[ids],
            expert_status=torch.randint(0, 3, (128,), generator=gen, dtype=torch.int8),
            execution_activation_count=execution)
    timings = defaultdict(list)
    for repeat in range(6):
        snapshots = []
        for backend in (['torch', 'numpy'] if repeat % 2 == 0 else ['numpy', 'torch']):
            obj = runner(backend)
            start = time.perf_counter()
            for _ in range(args.iterations):
                obj._record_verify_metadata_profile_from_runtime_meta(metadata, mode='verify_kt_hybrid', step_id=1)
            timings[backend].append((time.perf_counter()-start)*1e6/args.iterations)
            snapshots.append(({k: v for k, v in obj._profile.items() if not k.endswith('_ms')},
                              obj._verify_metadata_records_by_step))
        assert snapshots[0] == snapshots[1]
    medians = {k: statistics.median(v) for k, v in timings.items()}
    result = dict(iterations=args.iterations, layers=48, logical_tokens=35, execution_tokens=48,
                  timings_us=dict(timings), median_us=medians, speedup=medians['torch']/medians['numpy'],
                  source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                                 for name in ['nanovllm/engine/prefetch_wiring.py', 'nanovllm/expert/metadata_stats.py']},
                  caution='CPU statistics only; this is not a TPOT gain.')
    rendered = json.dumps(result, indent=2)+'\n'
    args.output.write_text(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
