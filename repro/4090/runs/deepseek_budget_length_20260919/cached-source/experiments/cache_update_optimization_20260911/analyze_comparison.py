"""Audit paired TPOT results; require fresh controls under the same host load."""
import argparse
import csv
import json
import random
import statistics
import subprocess
import tomllib
from pathlib import Path


CONFIG_ALLOWED = {
    # The cap is a benchmark wrapper setting absent from frozen entry points.
    # Actual KV allocation is validated independently for every comparison.
    'dist_port', 'num_kvcache_blocks', 'benchmark_kv_block_cap',
    'predictive_next_segment', 'predictive_reroute_confidence',
    'predictive_admission_policy', 'predictive_draft_drain',
    'predictive_history_expire_on_observe', 'predictive_history_retain_residents', 'predictive_snapshot_incremental_order', 'predictive_snapshot_reuse_unchanged', 'predictive_metadata_early_publish', 'predictive_candidate_streaming', 'predictive_candidate_snapshots',
    'predictive_target_wait', 'predictive_history_backfill', 'predictive_rank_cache_lazy', 'prefetch_packed_transfer', 'prefetch_packed_host_slab_experts', 'predictive_lru_frequency_tiebreak', 'predictive_verify_history_window', 'prefetch_metadata_gpu_backend', 'predictive_admission_prune',
    'prefetch_metadata_cpu_backend', 'draft_prefetch_max_per_boundary',
    'deferred_weight_copy', 'predictive_index_fast_path',
    'predictive_admission_margin', 'cache_strategy',
    'prefetch_metadata_stats_backend',
    'draft_prefetch_visible_budget_ms',
    'prefetch_metadata_worker_yield', 'predictive_verify_history_early_publish',
}
CONFIG_DEFAULTS = dict(predictive_next_segment=False, predictive_reroute_confidence=False,
                       predictive_history_expire_on_observe=False, predictive_history_retain_residents=False, predictive_snapshot_incremental_order=False, predictive_snapshot_reuse_unchanged=False, predictive_metadata_early_publish=False, predictive_candidate_streaming=False, predictive_candidate_snapshots=False,
                       predictive_target_wait=False, predictive_history_backfill=False, predictive_rank_cache_lazy=False,
                       predictive_admission_policy='lru', predictive_draft_drain=True,
                       deferred_weight_copy='torch', predictive_index_fast_path=False,
                       predictive_admission_margin=0.0, prefetch_metadata_stats_backend='torch',
                       prefetch_metadata_worker_yield=False, prefetch_packed_transfer=False, prefetch_packed_host_slab_experts=0, predictive_lru_frequency_tiebreak=False, predictive_verify_history_window='decay', prefetch_metadata_gpu_backend='torch', predictive_admission_prune=False)


def load_run(item):
    path = Path(item['output'])
    if not (path/'exit.json').exists():
        return None
    status = json.loads((path/'exit.json').read_text())
    if not status['valid_performance_run']:
        raise ValueError(f'Invalid run: {path}: {status}')
    summary = json.loads((path/'result/summary.json').read_text())
    invocation = json.loads((path/'invocation.json').read_text())
    assert not invocation.get('diagnostic_only', False), 'Diagnostics are not performance comparisons'
    argv = invocation['argv']
    workload = dict(samples=int(argv[argv.index('--num-samples')+1]),
                    offset=int(argv[argv.index('--sample-offset')+1]),
                    tokens=int(argv[argv.index('--output-lens')+1]))
    assert workload['samples'] >= 8 and workload['tokens'] == 128, workload
    rows = list(csv.DictReader((path/'result/rows.csv').open()))
    assert len(rows) == workload['samples'] and not summary['failures'], path
    for row in rows:
        assert row['status'] == 'ok' and row['output_fixed_length_ok'].lower() == 'true', (path, row)
        assert int(row['generated_output_tokens']) == 128, path
    assert sorted(int(row['source_index']) for row in rows) == list(
        range(workload['offset'], workload['offset'] + workload['samples'])), path
    tpot = {int(row['source_index']): float(row['tpot_ms']) for row in rows}
    config = {**CONFIG_DEFAULTS, **json.loads((path/'result/resolved_config.json').read_text())}
    priors = json.loads((path/'result/warmup_cost_prior.json').read_text())
    assert all(str(i) in priors['verify_ms_by_len'] for i in range(2, 11)), path
    other_gpu_jobs = None
    resource_path = path/'resources.jsonl'
    if resource_path.exists():
        other_gpu_jobs = set()
        for line in resource_path.read_text().splitlines():
            for process in json.loads(line)['gpu_processes'].splitlines():
                uuid, pid, _ = (part.strip() for part in process.split(','))
                if uuid != invocation['gpu_before']['uuid']:
                    other_gpu_jobs.add((uuid, int(pid)))
        other_gpu_jobs = sorted(other_gpu_jobs)
    intended = invocation.get('intended_config')
    if intended is None:
        name = 'qwen_best_20260911' if item['profile'] == 'baseline' else item['profile']
        source = subprocess.check_output(['git', 'show', f"{invocation['commit']}:configs/experiments/{name}.toml"],
                                         cwd=Path(__file__).resolve().parents[2], text=True)
        intended = tomllib.loads(source)['values']
    config_errors = {k: [v, config.get(k)] for k, v in intended.items() if v != config.get(k)}
    return dict(profile=item['profile'], repeat=item['repeat'], output=str(path),
                comparison_variant=item.get('comparison_variant'),
                configuration_errors=config_errors,
                tpot_by_prompt=tpot, tpot_ms=statistics.mean(tpot.values()), config=config,
                warmup=priors, gpu=invocation['gpu_before']['uuid'],
                controlled_reservation=invocation.get('controlled_reservation'),
                kv_blocks=config['num_kvcache_blocks'],
                cpu_list=invocation['argv'][invocation['argv'].index('--cpu-list')+1],
                workload=workload, other_gpu_jobs=other_gpu_jobs,
                source_snapshot=invocation.get('source_snapshot'),
                source_commit=invocation['commit'])


def paired_statistics(controls, variants):
    prompts = sorted(controls[0]['tpot_by_prompt'])
    a = [statistics.mean(row['tpot_by_prompt'][p] for row in controls) for p in prompts]
    b = [statistics.mean(row['tpot_by_prompt'][p] for row in variants) for p in prompts]
    rng = random.Random(20260911)
    samples = []
    for _ in range(4000):
        indices = [rng.randrange(len(prompts)) for _ in prompts]
        samples.append(1-sum(b[i] for i in indices)/sum(a[i] for i in indices))
    samples.sort()
    control_means = [row['tpot_ms'] for row in controls]
    drift = (max(control_means)-min(control_means))/statistics.mean(control_means)
    return dict(control_tpot_ms=statistics.mean(a), variant_tpot_ms=statistics.mean(b),
                reduction=1-statistics.mean(b)/statistics.mean(a),
                prompt_bootstrap_95_reduction=[samples[100], samples[3899]],
                control_drift=drift,
                caution='Bootstrap resamples prompts; it does not establish independence of shared-host noise.')


def analyze(batch, control, drift_limit, profiles=None):
    commands = json.loads((batch/'commands.json').read_text())
    # Invocation retains the original absolute path. Read actual payloads from
    # this batch so a verified archive can be extracted on another machine.
    commands = [{**item, 'output': str(batch / Path(item['output']).name)} for item in commands]
    unselected = []
    if profiles:
        # Select whole ABBA groups, including their fresh controls. Never silently
        # drop a failed run inside a selected comparison.
        unselected = [item['output'] for item in commands
                      if item.get('comparison_variant') not in profiles]
        commands = [item for item in commands if item.get('comparison_variant') in profiles]
        if not commands:
            raise ValueError('No ABBA groups match --profiles')
    exclusion_path = batch/'protocol_exclusions.json'
    exclusions = json.loads(exclusion_path.read_text()) if exclusion_path.exists() else {}
    runs, pending = [], []
    for item in commands:
        row = load_run(item)
        if row is None:
            pending.append(item['output'])
        else:
            runs.append(row)
    if not runs:
        return dict(pending=pending, unselected=unselected, runs=[], comparisons=[])
    reference = runs[0]
    differences = []
    for row in runs[1:]:
        assert (row['gpu'], row['cpu_list']) == (reference['gpu'], reference['cpu_list'])
        assert row['workload'] == reference['workload'], 'Measured workloads differ'
        assert row['controlled_reservation'] == reference['controlled_reservation'], 'GPU reservation state differs'
        diff = {k: [reference['config'].get(k), row['config'].get(k)]
                for k in reference['config'].keys() | row['config'].keys()
                if reference['config'].get(k) != row['config'].get(k)}
        unexpected = diff.keys() - CONFIG_ALLOWED
        assert not unexpected, f'Unexpected configuration mismatch: {unexpected}'
        differences.append(dict(output=row['output'], values=diff))
    comparisons = []
    for profile in dict.fromkeys(item['profile'] for item in commands if item['profile'] != control):
        variants = [r for r in runs if r['profile'] == profile]
        controls = [r for r in runs if r['profile'] == control
                    and r.get('comparison_variant') in (None, profile)]
        group_pending = [item for item in commands if item['output'] in pending
                         and item.get('comparison_variant') in (None, profile)]
        if len(controls) < 2 or len(variants) < 2 or group_pending:
            continue
        stats = paired_statistics(controls, variants)
        kv_blocks = sorted({r['kv_blocks'] for r in controls + variants})
        configuration_valid = not any(r['configuration_errors'] for r in controls + variants)
        resources_recorded = all(r['other_gpu_jobs'] is not None for r in controls + variants)
        same_external_gpu_jobs = len({json.dumps(r['other_gpu_jobs']) for r in controls + variants}) == 1
        source_consistent = all(len({json.dumps(r['source_snapshot'] or r['source_commit'], sort_keys=True)
                                    for r in group}) == 1 for group in (controls, variants))
        protocol_exclusions = exclusions.get(profile, [])
        stats.update(profile=profile, control=control, control_runs=len(controls), variant_runs=len(variants),
                     source_consistent=source_consistent, protocol_exclusions=protocol_exclusions,
                     configuration_valid=configuration_valid,
                     resources_recorded=resources_recorded, same_external_gpu_jobs=same_external_gpu_jobs,
                     eligible_for_performance_claim=configuration_valid and len(kv_blocks) == 1
                     and stats['control_drift'] <= drift_limit and source_consistent and not protocol_exclusions
                     and same_external_gpu_jobs,
                     kv_blocks=kv_blocks, same_kv_capacity=len(kv_blocks) == 1,
                     fresh_control_stable=stats['control_drift'] <= drift_limit)
        comparisons.append(stats)
    return dict(protocol=f"MMLU-Pro offset{reference['workload']['offset']} {reference['workload']['samples']}x128, fresh same-GPU controls",
                drift_limit=drift_limit, pending=pending, unselected=unselected,
                runs=[{k:v for k,v in row.items() if k != 'config'} for row in runs],
                config_differences=differences, comparisons=comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--control', default='baseline')
    parser.add_argument('--max-control-drift', type=float, default=0.05)
    parser.add_argument('--profiles', nargs='+', help='Explicitly select complete ABBA groups from a stopped batch')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = analyze(args.batch, args.control, args.max_control_drift, args.profiles)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2)+'\n')
    for row in result['runs']:
        print(row['profile'], row['repeat'], f"{row['tpot_ms']:.4f} ms/token")
    for comparison in result['comparisons']:
        print(json.dumps(comparison, indent=2))
    if result['pending']:
        print('Pending runs:', len(result['pending']))


if __name__ == '__main__':
    main()
