#!/usr/bin/env python3
"""Instrument one ordinary HybriMoE benchmark request; timings are diagnostic only."""
import collections
import functools
import json
import sys
from pathlib import Path
import bench_hybrimoe_tpot as bench

counts = collections.Counter()
original_build = bench.build_model
original_run = bench.run_sample

def build(args):
    bundle = original_build(args)
    import ktransformers.operators.experts as experts
    from ktransformers.util.cuda_graph_runner import CUDAGraphRunner
    targets = [(experts.KExpertsCPU, ['forward', 'submit', 'submit_for_one_decode', 'sync_for_one_decode']),
               (experts.KExpertsMarlin, ['forward']), (experts.KExpertsTorch, ['forward']),
               (experts.KExpertsCache, ['calc_experts', 'prefetch_expert']),
               (experts.KScoreAwareCache, ['update_priority_scores']),
               (CUDAGraphRunner, ['capture', 'forward'])]
    for cls, methods in targets:
        for method in methods:
            original = getattr(cls, method)
            key = cls.__name__ + '.' + method
            counts[key] = 0
            def wrap(fn, label):
                @functools.wraps(fn)
                def called(*a, **kw):
                    counts[label] += 1
                    return fn(*a, **kw)
                return called
            setattr(cls, method, wrap(original, key))
    model = bundle['model']
    bundle['audit'] = dict(
        load_size=model.config.load_size, prefetch_size=model.config.prefetch_size,
        torch_threads=bundle['torch'].get_num_threads(),
        layers=[dict(name=name, generate_backend=type(mod.generate_experts).__name__,
                     prefill_backend=type(mod.prefill_experts).__name__, mode=str(mod.mode))
                for name, mod in model.named_modules() if isinstance(mod, experts.KTransformersExperts)],
        expert_cache_created=experts.KExpertsCache._instance is not None)
    return bundle

def run(args, bundle, sample, out_dir, ordinal):
    counts_before = dict(counts)
    record = original_run(args, bundle, sample, out_dir, ordinal)
    import ktransformers.operators.experts as experts
    audit = dict(bundle['audit'], calls={k:v-counts_before[k] for k,v in counts.items()},
                 expert_cache_created_after=experts.KExpertsCache._instance is not None,
                 hybrid_scheduler_observed=counts['KExpertsCache.calc_experts'] > counts_before['KExpertsCache.calc_experts'],
                 counter_scope='Python calls during request, including graph capture/warmup. Graph replay does not re-enter Python expert methods; these are not per-token C++ kernel counts.',
                 timing_scope='Instrumented diagnostic run; not a replacement performance result.')
    (out_dir / 'path_audit.json').write_text(json.dumps(audit, indent=2)+'\n')
    return record

if __name__ == '__main__':
    bench.build_model = build
    bench.run_sample = run
    sys.exit(bench.main())
