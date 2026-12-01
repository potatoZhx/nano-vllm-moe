"""Run diagnostic Qwen weight/LUT probes with the same GPU reservation protocol."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from run_comparison import HERE, PROFILES, lease_guard, run_batch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profiles', nargs='+', choices=[p for p in PROFILES if p not in {'baseline', 'historical_best'}], required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--cpu-list', default='0-32')
    parser.add_argument('--kv-block-cap', type=int, default=0)
    parser.add_argument('--lease-socket', help='Optional reservation socket; omit on an idle GPU')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    commands = json.loads(subprocess.check_output([
        sys.executable, str(HERE/'run_comparison.py'), '--dry-run', '--repeats', '1',
        '--gpu', str(args.gpu), '--cpu-list', args.cpu_list, '--kv-block-cap', str(args.kv_block_cap),
        '--profiles', *args.profiles, '--output', str(args.output)], text=True))
    for item in commands:
        for flag, value in [('--num-samples', '2'), ('--output-lens', '32')]:
            item['argv'][item['argv'].index(flag)+1] = value
        item['argv'].append('--audit-weights')
        item['diagnostic_only'] = True
    with lease_guard(args) as lease:
        run_batch(args, commands, args.output, lease)
    for item in commands:
        report = json.loads((Path(item['output'])/'result/weight_probe.json').read_text())
        assert report['sampled_words'] > 0 and report['mismatched_words'] == 0
        assert report['checked_lut_entries'] > 0 and report['inconsistent_lut_entries'] == 0
        print(item['profile'], {k: v for k, v in report.items() if not isinstance(v, (list, dict))})


if __name__ == '__main__':
    main()
