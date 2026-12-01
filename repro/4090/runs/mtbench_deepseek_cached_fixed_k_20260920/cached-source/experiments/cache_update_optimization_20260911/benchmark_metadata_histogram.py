"""CUDA-graph microbenchmark of 48-layer metadata recording, without model compute."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nanovllm.expert.runtime_meta import ModelRuntimeMetaRecorder


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--replays', type=int, default=100)
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.replays < 1 or args.repeats < 2:
        raise ValueError('Use positive replays and at least two repeats')
    os.environ['NANOVLLM_VERIFY_COST_MODEL_PROFILE'] = '0'
    rows = []
    for mode, tokens, logical in [('draft', 1, 1), ('verify_kt_hybrid', 8, 5), ('verify_kt_hybrid', 10, 7)]:
        selected = torch.randint(128, (tokens, 8), device='cuda', dtype=torch.int64)
        weights = torch.rand(tokens, 8, device='cuda')
        misses = (selected.reshape(-1) % 3 == 0)
        runners = {}
        for backend in ('torch', 'triton'):
            recorder = ModelRuntimeMetaRecorder(
                SimpleNamespace(prefetch_runtime_mode='draft_segment_indexed', prefetch_metadata_gpu_backend=backend),
                SimpleNamespace(num_hidden_layers=48, num_experts_per_tok=8, num_experts=128))
            recorder.arm(mode, 1, tokens, logical)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for layer in range(48):
                    recorder.record_layer(layer, selected, weights, misses)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                for layer in range(48):
                    recorder.record_layer(layer, selected, weights, misses)
            runners[backend] = (recorder, graph)
        for repeat in range(args.repeats):
            for backend in (['torch', 'triton'] if repeat % 2 == 0 else ['triton', 'torch']):
                recorder, graph = runners[backend]
                graph.replay()
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(args.replays):
                    graph.replay()
                end.record()
                end.synchronize()
                rows.append(dict(mode=mode, tokens=tokens, logical=logical, backend=backend, repeat=repeat,
                                 gpu_ms_per_48_layers=start.elapsed_time(end)/args.replays))
        a, b = [r.device_buffers[r.active_key] for r, _ in runners.values()]
        for key in ('activation_count', 'score_sum', 'expert_status', 'token_count'):
            if key in a:
                torch.testing.assert_close(a[key], b[key], rtol=5e-6, atol=3e-6)
    medians = []
    for mode, tokens in dict.fromkeys((r['mode'], r['tokens']) for r in rows):
        vals = {b: statistics.median(r['gpu_ms_per_48_layers'] for r in rows
                                     if (r['mode'], r['tokens'], r['backend']) == (mode, tokens, b))
                for b in ('torch', 'triton')}
        medians.append(dict(mode=mode, tokens=tokens, **vals, speedup=vals['torch']/vals['triton']))
    result = dict(caution='Metadata-only graph, not model TPOT. No CPU execution counts; logical padding and status retained.',
                  torch_version=torch.__version__, torch_cuda=torch.version.cuda,
                  cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'), cpus=sorted(os.sched_getaffinity(0)),
                  commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
                          for name in ['nanovllm/expert/metadata_histogram.py', 'nanovllm/expert/runtime_meta.py']},
                  replays=args.replays, rows=rows, medians=medians)
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(medians, indent=2))


if __name__ == '__main__':
    main()
