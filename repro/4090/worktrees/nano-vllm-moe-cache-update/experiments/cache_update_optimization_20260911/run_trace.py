"""Capture short Qwen CUDA/NVTX diagnostics separately from performance runs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_comparison import HERE, PROFILES, run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=2)
    parser.add_argument('--cpu-list', default='64-96')
    parser.add_argument('--kv-block-cap', type=int, default=0)
    parser.add_argument('--profiles', nargs='+', choices=PROFILES, required=True)
    parser.add_argument('--output-tokens', type=int, choices=[64, 128], default=64)
    parser.add_argument('--sample-offset', type=int, default=16)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    commands = json.loads(subprocess.check_output([
        sys.executable, str(HERE/'run_comparison.py'), '--dry-run', '--repeats', '1',
        '--gpu', str(args.gpu), '--cpu-list', args.cpu_list, '--kv-block-cap', str(args.kv_block_cap),
        '--sample-offset', str(args.sample_offset),
        '--profiles', *args.profiles, '--output', str(args.output)], text=True))
    for item in commands:
        cmd = item['argv']
        cmd[4] = str(HERE/'trace_entry.py')
        for flag, value in [('--num-samples', '1'), ('--output-lens', str(args.output_tokens))]:
            cmd[cmd.index(flag)+1] = value
        report = Path(item['output'])/'trace'
        item['argv'] = ['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                       '--cuda-graph-trace=node', '--capture-range=cudaProfilerApi',
                       '--capture-range-end=stop', '--force-overwrite=false', '--output', str(report), *cmd]
        item['diagnostic_only'] = True
    if args.dry_run:
        print(json.dumps(commands, indent=2))
        return
    run_batch(args, commands, args.output, None)
    for item in commands:
        report = Path(item['output'])/'trace'
        with report.with_suffix('.export.log').open('w') as log:
            subprocess.run(['taskset', '-c', '0', 'nsys', 'export', '--type=sqlite', '--output',
                            str(report.with_suffix('.sqlite')), str(report.with_suffix('.nsys-rep'))],
                           stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
