"""Compare exact old/new victim methods on a dense Qwen segment, without CUDA."""
import argparse
import ast
import hashlib
from collections import defaultdict
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import nanovllm.expert.prefetcher.predictive as module
from nanovllm.expert.prefetcher.indexes import PrefetchCandidate, SegmentCandidateIndex


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference', default='c835f6c')
    parser.add_argument('--iterations', type=int, default=2000)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    source = subprocess.check_output(['git', 'show', f'{args.reference}:nanovllm/expert/prefetcher/predictive.py'],
                                     cwd=ROOT, text=True)
    old_class = next(node for node in ast.parse(source).body
                     if isinstance(node, ast.ClassDef) and node.name == 'PredictivePrefetchRuntime')
    old_method = next(node for node in old_class.body
                      if isinstance(node, ast.FunctionDef) and node.name == '_select_protected_victim')
    namespace = dict(vars(module))
    exec(compile(ast.Module(body=[old_method], type_ignores=[]), '<reference-victim>', 'exec'), namespace)
    old = namespace['_select_protected_victim']
    new = module.PredictivePrefetchRuntime._select_protected_victim
    config = SimpleNamespace(
        draft_prefetch_frontier_granularity='segment', draft_prefetch_segment_size=12,
        cache_strategy='lru', predictive_admission_policy='signal',
        prefetch_history_ttl_steps=64, prefetch_source_weight_prefill=1.,
        prefetch_source_weight_verify=1., prefetch_source_weight_draft=1.5,
        prefetch_activation_count_weight=.1, prefetch_age_penalty=.02)
    index = SegmentCandidateIndex(config)
    rng = random.Random(20260911)
    for layer in range(12):
        for expert in range(128):
            index.entries_by_segment[0][layer, expert] = PrefetchCandidate(
                layer_idx=layer, expert_idx=expert, source='draft_live',
                score_sum=rng.random(), activation_count=rng.randrange(1, 8),
                first_seen_step=0, last_seen_step=100-rng.randrange(72), priority=0.,
                confidence=.4+.6*rng.random())
    index.entries_by_segment[0][0, 127].score_sum = 2.
    runtime = object.__new__(module.PredictivePrefetchRuntime)
    runtime.config, runtime.cache_strategy = config, SimpleNamespace()
    runtime._round_loaded, runtime._profile = defaultdict(set), defaultdict(float)
    runtime._draft_signal_step_by_layer, runtime._verify_history_step_by_layer = {0: 100}, {}
    runtime.draft_segment_index = index
    cache = SimpleNamespace(slot_to_expert=list(range(40)), active_slot_pending_expert=[-1]*40,
                            last_access_step=list(range(128)), access_count=list(range(128)))
    expected = old(runtime, cache, 0, 127, 100)
    assert new(runtime, cache, 0, 127, 100) == expected
    measurements = defaultdict(list)
    for repeat in range(6):
        methods = [('full_segment', old), ('direct_lookup', new)]
        for name, method in methods if repeat % 2 == 0 else methods[::-1]:
            start = time.perf_counter()
            for _ in range(args.iterations):
                assert method(runtime, cache, 0, 127, 100) == expected
            measurements[name].append((time.perf_counter()-start)*1e6/args.iterations)
    medians = {k: statistics.median(v) for k, v in measurements.items()}
    result = dict(reference=args.reference, segment_layers=12, experts_per_layer=128,
                  implementation_sha256=hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest(),
                  resident_slots=40, iterations=args.iterations, victim=expected,
                  microseconds_per_call=dict(measurements), median_us=medians,
                  speedup=medians['full_segment']/medians['direct_lookup'],
                  caution='CPU victim method only; not an end-to-end TPOT speedup.')
    rendered = json.dumps(result, indent=2)+'\n'
    if args.output:
        args.output.write_text(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
