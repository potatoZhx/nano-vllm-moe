"""Collect verified comparisons and descriptive counters without pooling controls."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics


def flatten(value, prefix=''):
    result = {}
    for key, item in value.items():
        name = f'{prefix}.{key}' if prefix else key
        if isinstance(item, dict):
            result.update(flatten(item, name))
        elif item is None or isinstance(item, (int, float)):
            result[name] = item
    return result


def summarize(batch, runs, counters):
    selected = [counters[Path(run['output']).name] for run in runs]
    flat = [flatten(row) for row in selected]
    keys = sorted(set().union(*(row.keys() for row in flat)))
    means = {key: (statistics.mean(row[key] for row in flat)
                   if all(row.get(key) is not None for row in flat) else None)
             for key in keys}
    memory = []
    for run in runs:
        path = batch / Path(run['output']).name / 'result/runtime_memory.json'
        if not path.exists():
            memory.append(None)
            continue
        value = json.loads(path.read_text())['after_bucket_warmup']
        pinned = value['pinned_allocator']
        memory.append(dict(pinned_allocated_gib=pinned['allocated_bytes.current']/2**30,
                           pinned_reserved_gib=pinned['reserved_bytes.current']/2**30,
                           rss_gib=int(value['process_status']['VmRSS'].split()[0])/2**20))
    memory_means = ({key: statistics.mean(row[key] for row in memory) for key in memory[0]}
                    if memory and all(row is not None for row in memory) else None)
    return dict(run_names=[Path(run['output']).name for run in runs],
                source_commits=sorted({run['source_commit'] for run in runs}),
                mean_descriptive_counters=means, mean_after_bucket_warmup_memory=memory_means)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('comparisons', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rows, sources = [], []
    for path in args.comparisons:
        data = json.loads(path.read_text())
        legacy_workloads = []
        for run in data['runs']:
            if 'workload' not in run:
                invocation = path.parent / Path(run['output']).name / 'invocation.json'
                argv = json.loads(invocation.read_text())['argv']
                run['workload'] = {key: int(argv[argv.index(flag)+1]) for key, flag in
                                   [('samples', '--num-samples'), ('offset', '--sample-offset'),
                                    ('tokens', '--output-lens')]}
                legacy_workloads.append(dict(path=str(invocation),
                    sha256=hashlib.sha256(invocation.read_bytes()).hexdigest()))
        summary_path = path.parent / 'profile_summary.json'
        counters = ({row['run']: row for row in json.loads(summary_path.read_text())['runs']}
                    if summary_path.exists() else None)
        sources.append(dict(path=str(path), sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            legacy_workload_invocations=legacy_workloads,
                            profile_summary_sha256=(hashlib.sha256(summary_path.read_bytes()).hexdigest()
                                                    if summary_path.exists() else None)))
        for result in data['comparisons']:
            group = [run for run in data['runs'] if run.get('comparison_variant') == result['profile']]
            if not group:
                group = data['runs']  # Historical two-profile ABBA predates group tagging.
            controls = [run for run in group if run['profile'] == result['control']]
            variants = [run for run in group if run['profile'] == result['profile']]
            assert len(controls) == result['control_runs'] and len(variants) == result['variant_runs']
            assert len({json.dumps(run['workload'], sort_keys=True) for run in group}) == 1
            row = dict(batch=path.parent.name, workload=controls[0]['workload'], **result)
            if counters and all(Path(run['output']).name in counters for run in controls+variants):
                row['control_summary'] = summarize(path.parent, controls, counters)
                row['variant_summary'] = summarize(path.parent, variants, counters)
            rows.append(row)
    caution = ('Each effect uses its own fresh controls. Never add effects or infer critical-path time '
               'from overlapping counters. Invalid groups remain in this catalog but support no effect '
               'claim. Prompt bootstrap intervals do not remove shared-host noise or multiple-selection '
               'bias. Memory is measured after bucket warmup while model storage is still alive.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(dict(caution=caution, sources=sources, comparisons=rows), indent=2)+'\n')
    print(f'Collected {len(rows)} comparisons; {sum(row["eligible_for_performance_claim"] for row in rows)} eligible.')


if __name__ == '__main__':
    main()
