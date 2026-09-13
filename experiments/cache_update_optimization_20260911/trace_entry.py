"""Independent Nsight entry; never used for uninstrumented TPOT comparisons."""
from collections import defaultdict
from functools import wraps
import json
import os
from pathlib import Path
import runpy
import sys
from time import perf_counter

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
os.environ['NANOVLLM_NVTX_RANGES'] = '1'
import torch
from benchmarks.eval_tpot import runner
from nanovllm.engine.model_runner import ModelRunner
from nanovllm.engine.prefetch_wiring import PrefetchWiringMixin
from nanovllm.engine.speculative.spec_engine import SpeculativeEngine
from nanovllm.expert.cache import LayerExpertCache
from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder
from nanovllm.expert.prefetcher.base import PrefetchRuntime
from nanovllm.expert.prefetcher.predictive import PredictivePrefetchRuntime

active = False
counts, elapsed = defaultdict(int), defaultdict(float)
unsupported_annotations = []


def annotate(cls, method):
    original = getattr(cls, method)
    label = f'cache_audit:{method}'

    @wraps(original)
    def wrapped(*args, **kwargs):
        if not active:
            return original(*args, **kwargs)
        start = perf_counter()
        try:
            with torch.cuda.nvtx.range(label):
                return original(*args, **kwargs)
        finally:
            counts[method] += 1
            elapsed[method] += (perf_counter()-start)*1000.
    setattr(cls, method, wrapped)


for cls, methods in [
    (SpeculativeEngine, ['speculative_step']),
    (ModelRunner, ['run_draft', 'run_verify']),
    (PrefetchWiringMixin, ['_process_prefetch_metadata_item', '_record_verify_metadata_profile_from_runtime_meta']),
    (LayerExpertCache, ['_commit_deferred_weights']),
    (ModelRuntimeMetaRecorder, ['offload_async', 'collect']),
    (PrefetchRuntime, ['publish_direct_active_ready', 'drain_direct_active_ready', '_begin_prefetch_transfer']),
    (PredictivePrefetchRuntime, ['observe_draft', 'observe_verify', 'submit_draft_segment_indexed_prefetch']),
]:
    for name in methods:
        if name == '_commit_deferred_weights' and not hasattr(cls, name):
            # The historical direct-write implementation predates this helper.
            unsupported_annotations.append(f'{cls.__name__}.{name}')
            continue
        annotate(cls, name)

warmup = runner.warmup_llm


def warmup_and_start(*args, **kwargs):
    global active
    result = warmup(*args, **kwargs)
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    active = True
    return result


runner.warmup_llm = warmup_and_start
out = Path(sys.argv[sys.argv.index('--output-dir') + 1])
try:
    runpy.run_path(str(Path(__file__).with_name('benchmark_entry.py')), run_name='__main__')
finally:
    if active:
        torch.cuda.synchronize()
        torch.cuda.cudart().cudaProfilerStop()
        active = False
    out.mkdir(parents=True, exist_ok=True)
    (out/'trace_probe.json').write_text(json.dumps(dict(counts=dict(counts), host_ms=dict(elapsed),
        unsupported_annotations=unsupported_annotations,
        caution='Diagnostic NVTX/CUPTI run, includes measured-request prefill and final drain. Host ranges overlap; not a TPOT measurement.'), indent=2)+'\n')
