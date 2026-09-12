"""Run a finite, serial probe/ABBA plan and archive every completed batch."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('plan', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    steps = []
    names = set()
    for group in plan['groups']:
        name = group['batch']
        if Path(name).name != name or name in names:
            raise ValueError(f'Invalid or repeated batch name: {name}')
        names.add(name)
        kind = group.get('kind', 'comparison')
        if kind not in {'comparison', 'probe'}:
            raise ValueError(f'Unknown batch kind: {kind}')
        batch = HERE / name
        if batch.exists():
            raise FileExistsError(batch)
        command = [sys.executable, str(HERE / ('run_probes.py' if kind == 'probe' else 'run_comparison.py')),
                   '--gpu', str(plan['gpu']), '--cpu-list', plan['cpu_list'],
                   '--kv-block-cap', str(plan['kv_block_cap']), '--profiles', *group['profiles'],
                   '--output', str(batch)]
        if kind == 'comparison':
            command += ['--control', group['control'], '--repeats', str(plan['repeats']),
                        '--num-samples', str(plan['num_samples']), '--sample-offset', str(plan['sample_offset'])]
        steps.append(dict(group=group, batch=str(batch), command=command))
    if args.dry_run:
        print(json.dumps(steps, indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    (args.output / 'commands.json').write_text(json.dumps(steps, indent=2) + '\n')
    status = dict(started_utc=time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime()), completed=[])

    def save_status():
        (args.output / 'status.json').write_text(json.dumps(status, indent=2) + '\n')

    for step in steps:
        group, batch = step['group'], Path(step['batch'])
        name = group['batch']
        status['running'] = name
        save_status()
        print('Starting', name, flush=True)
        try:
            with (args.output / (name + '.log')).open('w') as log:
                subprocess.run(step['command'], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
            if group.get('kind', 'comparison') == 'comparison':
                for tool, output, extra in [('analyze_comparison.py', 'comparison.json', ['--control', group['control']]),
                                             ('summarize_profiles.py', 'profile_summary.json', [])]:
                    with (args.output / (name + '.' + tool + '.log')).open('w') as log:
                        subprocess.run([sys.executable, str(HERE / tool), str(batch), '--output', str(batch / output), *extra],
                                       cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
                for row in json.loads((batch / 'comparison.json').read_text())['comparisons']:
                    print(row['profile'], row['control_tpot_ms'], row['variant_tpot_ms'],
                          row['reduction'], row['prompt_bootstrap_95_reduction'],
                          'eligible', row['eligible_for_performance_claim'], flush=True)
            subprocess.run([sys.executable, str(HERE / 'archive_comparison.py'), str(batch),
                            '--output', str(HERE / 'archives' / (name + '.tar.gz'))], cwd=ROOT, check=True)
        except BaseException as error:
            status['failure'] = repr(error)
            save_status()
            raise
        status['completed'].append(name)
        save_status()
    status['running'] = None
    status['finished_utc'] = time.strftime('%Y-%m-%d %H:%M:%S UTC', time.gmtime())
    save_status()


if __name__ == '__main__':
    main()
