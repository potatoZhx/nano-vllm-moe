"""Isolate one vs two H2D calls with identical pinned sources and destinations.

This measures transfer/API overhead without model compute, not end-to-end TPOT.
Run only between formal batches on the selected idle GPU.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--copies', type=int, default=256)
    parser.add_argument('--repeats', type=int, default=4)
    args = parser.parse_args()
    if args.copies < 2 or args.copies % 2 or args.repeats < 2 or args.repeats % 2:
        raise ValueError('Use even copies/repeats >= 2')
    torch.set_num_threads(1)
    gate_count, down_count, experts = 3145728, 1572864, 64
    total = gate_count + down_count
    sources = torch.empty((experts, total), dtype=torch.bfloat16, pin_memory=True)
    for expert in range(experts):
        sources[expert, :gate_count].fill_(expert)
        sources[expert, gate_count:].fill_(37-expert)
    targets = torch.empty((2, total), dtype=torch.bfloat16, device='cuda')
    source_views = [(row[:gate_count], row[gate_count:]) for row in sources]
    target_views = [(row[:gate_count], row[gate_count:]) for row in targets]
    source_rows, target_rows = list(sources), list(targets)
    stream = torch.cuda.Stream()

    def submit(packed, count):
        for idx in range(count):
            src, dst = idx % experts, idx % 2
            if packed:
                target_rows[dst].copy_(source_rows[src], non_blocking=True)
            else:
                target_views[dst][0].copy_(source_views[src][0], non_blocking=True)
                target_views[dst][1].copy_(source_views[src][1], non_blocking=True)

    with torch.cuda.stream(stream):
        submit(False, experts)
        submit(True, experts)
    stream.synchronize()
    rows = []
    for repeat in range(args.repeats):
        for packed in ([False, True] if repeat % 2 == 0 else [True, False]):
            torch.cuda.synchronize()
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(stream):
                start.record(stream)
                host_start = time.perf_counter()
                submit(packed, args.copies)
                host_ms = (time.perf_counter() - host_start) * 1000
                end.record(stream)
            end.synchronize()
            device_ms = start.elapsed_time(end)
            for slot in range(2):
                expected = source_rows[(args.copies-2+slot) % experts]
                assert torch.equal(target_rows[slot].cpu(), expected)
            rows.append(dict(packed=packed, repeat=repeat, copies=args.copies,
                             host_enqueue_ms=host_ms, gpu_stream_ms=device_ms,
                             logical_gbps=args.copies * total * 2 / (device_ms * 1e6)))
    result = dict(
        caution='No model compute. Identical packed source/target layout isolates API count; GPU stream time includes gaps while the host enqueues.',
        torch_version=torch.__version__, torch_cuda=torch.version.cuda,
        gpu=subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,name,clocks.sm', '--format=csv,noheader'], text=True),
        cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'), cpus=sorted(os.sched_getaffinity(0)),
        source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        source_bytes=sources.numel()*sources.element_size(),
        rows=rows,
        medians={name: {key: statistics.median(row[key] for row in rows if row['packed'] == packed)
                        for key in ('host_enqueue_ms', 'gpu_stream_ms', 'logical_gbps')}
                 for name, packed in [('split', False), ('packed', True)]})
    with args.output.open('x') as output:
        json.dump(result, output, indent=2)
        output.write('\n')
    print(json.dumps(result['medians'], indent=2))


if __name__ == '__main__':
    main()
