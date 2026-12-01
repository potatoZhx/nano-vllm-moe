"""Measure actual pinned allocator rounding and verify Qwen-shaped H2D views."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from nanovllm.expert.cpu_weights import CpuExpertWeights, CpuExpertSlabPacker, pack_cpu_expert_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['all', 'split', 'packed', 'slab'], default='all')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    if args.mode == 'all':
        results, commands = [], []
        for mode in ('split', 'packed', 'slab'):
            path = args.output.with_name(args.output.stem+'.'+mode+'.json')
            command = [sys.executable, str(Path(__file__).resolve()), '--mode', mode, '--output', str(path)]
            subprocess.run(command, check=True)
            results.append(json.loads(path.read_text()))
            commands.append(command)
        result = dict(caution='Separate child process per mode; actual pinned allocator bytes, not model TPOT.',
                      commands=commands, modes=results)
    else:
        torch.set_num_threads(1)
        torch.cuda.init()
        before = torch.cuda.memory.host_memory_stats()
        gate_count, down_count, count = 3145728, 1572864, 14
        total = gate_count + down_count
        rows = []
        packer = CpuExpertSlabPacker(7, pin_memory=True) if args.mode == 'slab' else None
        for expert in range(count):
            if args.mode == 'split':
                gate = torch.empty(gate_count, dtype=torch.bfloat16, pin_memory=True).fill_(expert)
                down = torch.empty(down_count, dtype=torch.bfloat16, pin_memory=True).fill_(37-expert)
                row = CpuExpertWeights(expert, gate, down, torch.bfloat16)
            else:
                gate = torch.full((gate_count,), expert, dtype=torch.bfloat16)
                down = torch.full((down_count,), 37-expert, dtype=torch.bfloat16)
                row = (packer.pack(expert, gate, down) if packer is not None
                       else pack_cpu_expert_weights(expert, gate, down, pin_memory=True))
            rows.append(row)
        after = torch.cuda.memory.host_memory_stats()
        allocated = after['allocated_bytes.current']-before['allocated_bytes.current']
        expected_mib = {'split': 168, 'packed': 224, 'slab': 128}[args.mode]
        assert allocated == expected_mib * 2**20, (args.mode, allocated, expected_mib)
        target = torch.empty(total, dtype=torch.bfloat16, device='cuda')
        for row in rows:
            if row.flat is not None:
                target.copy_(row.flat, non_blocking=True)
            else:
                target[:gate_count].copy_(row.gate_up, non_blocking=True)
                target[gate_count:].copy_(row.down, non_blocking=True)
            actual = target.cpu()
            assert torch.equal(actual[:gate_count], row.gate_up)
            assert torch.equal(actual[gate_count:], row.down)
        result = dict(mode=args.mode, experts=count, logical_bytes=count*total*2,
                      allocated_delta_bytes=allocated, expected_mib=expected_mib,
                      all_h2d_views_equal=True, host_stats_before=before, host_stats_after=after,
                      torch_version=torch.__version__, cuda_visible_devices=os.getenv('CUDA_VISIBLE_DEVICES'),
                      cpus=sorted(os.sched_getaffinity(0)),
                      source_sha256=hashlib.sha256((ROOT/'nanovllm/expert/cpu_weights.py').read_bytes()).hexdigest())
        print(args.mode, dict(logical_mib=count*9, allocated_mib=allocated/2**20, h2d_equal=True))
    with args.output.open('x') as out:
        json.dump(result, out, indent=2)
        out.write('\n')


if __name__ == '__main__':
    main()
