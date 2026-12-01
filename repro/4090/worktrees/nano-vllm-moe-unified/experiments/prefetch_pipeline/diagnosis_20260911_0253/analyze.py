"""Compare fixed-K latency and separately measured verify CPU-route workload."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics


def summarize(case):
    cfg = case['config']
    assert cfg['max_draft_tokens'] == 4 and cfg['draft_stop_policy'] == 'none'
    assert cfg['acceptance_predictor_enabled'] is False
    assert cfg['cpu_expert_execution_enabled'] is True
    assert cfg['gpu_memory_utilization'] == .99
    assert cfg['engine_profile'] is False and cfg['spec_profile'] is False
    assert cfg['spec_enable_prefetch'] == (case['mode'] == 'on')
    rows = case['latency_requests']
    assert len(rows) == 3
    for r in rows:
        assert r['generated_output_tokens'] == 64 and r['decode_token_intervals'] == 63
        assert not r['output_validation_error']
        assert math.isfinite(r['tpot_ms']) and r['tpot_ms'] > 0
    probe = case['route_probe']
    assert len(probe) == case['route_probe_request']['decode_steps']
    full = [r for r in probe if not r['output_budget_limited']]
    assert full and all(r['draft_count'] == 4 and r['verify_tokens'] == 5 and r['bucket'] == 5 for r in full)
    for r in probe:
        assert len(r['layer_counts']) == 48
        assert all(0 <= cpu <= total == r['bucket']*8 for cpu, total in r['layer_counts'])
        assert r['cpu_routes'] == sum(c for c, t in r['layer_counts'])
    total_cpu = sum(r['cpu_routes'] for r in full)
    total_routes = sum(r['active_routes'] for r in full)
    phase = {}
    for name, key in [('draft','run_draft_infer_ms_total'), ('verify','run_verify_infer_ms_total')]:
        values = [r['spec_profile_delta'].get(key) for r in rows]
        if all(v is not None for v in values):
            phase[name+'_per_request_mean_ms'] = statistics.mean(values)
            count_key = 'run_'+name+'_calls'
            calls = [r['spec_profile_delta'].get(count_key, 0) for r in rows]
            phase[name+'_calls_per_request'] = calls
            phase[name+'_per_call_ms'] = sum(values)/sum(calls) if sum(calls) else None
    return dict(mode=case['mode'], tpot_ms=[r['tpot_ms'] for r in rows],
        tpot_mean_ms=statistics.mean(r['tpot_ms'] for r in rows),
        tpot_warm_mean_ms=statistics.mean(r['tpot_ms'] for r in rows[1:]),
        decode_ms=[r['decode_sec']*1000 for r in rows],
        rounds=[r['decode_steps'] for r in rows],
        output_tokens_per_round=[63/r['decode_steps'] for r in rows],
        phase=phase,
        full_k4_probe_rounds=len(full), tail_probe_rounds=len(probe)-len(full),
        full_k4_cpu_route_fraction=total_cpu/total_routes,
        full_k4_cpu_routes_per_verify=total_cpu/len(full),
        full_k4_cpu_routes_per_verified_token=total_cpu/(5*len(full)),
        probe_counter_readback_ms=sum(r['counter_readback_ms'] for r in probe))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory', type=Path)
    args = p.parse_args()
    cases = [json.loads((args.directory/f'{mode}.json').read_text()) for mode in ('off','on')]
    off, on = map(summarize, cases)
    assert cases[0]['prompt_tokens'] == cases[1]['prompt_tokens']
    assert cases[0]['git_commit'] == cases[1]['git_commit']
    differences = {k: {'off': v, 'on': cases[1]['config'].get(k)}
                   for k, v in cases[0]['config'].items() if v != cases[1]['config'].get(k)}
    assert set(differences) == {'spec_enable_prefetch','num_kvcache_blocks'}, differences
    def match_key(row):
        return (tuple(row['context_token_ids']), row['bucket'])
    off_by_context = {match_key(r): r for r in cases[0]['route_probe'] if not r['output_budget_limited']}
    matched = []
    for r in cases[1]['route_probe']:
        other = off_by_context.get(match_key(r))
        if other and not r['output_budget_limited']:
            matched.append(dict(context_length=len(r['context_token_ids']),
                                off_cpu_routes=other['cpu_routes'], on_cpu_routes=r['cpu_routes']))
    summary = dict(cases=[off,on], config_differences=differences,
        tpot_reduction_percent=100*(1-on['tpot_mean_ms']/off['tpot_mean_ms']),
        tpot_warm_reduction_percent=100*(1-on['tpot_warm_mean_ms']/off['tpot_warm_mean_ms']),
        cpu_routes_per_full_verify_reduction_percent=100*(1-on['full_k4_cpu_routes_per_verify']/off['full_k4_cpu_routes_per_verify']),
        same_outputs_by_request=[a['generated_token_ids']==b['generated_token_ids']
                                 for a,b in zip(cases[0]['latency_requests'],cases[1]['latency_requests'])],
        matching_full_verify_contexts=matched,
        limitations='Single prompt, 3 sequential requests per mode, OFF then ON. Requests 1/2 reuse evolving caches. '
                    'CPU-route probe is a fourth request with readback synchronization; it is not a CPU-time measurement or latency benchmark. '
                    'Matching K does not freeze expert routes or cache state. Tail rounds are excluded from full-K route comparison.')
    (args.directory/'comparison.json').write_text(json.dumps(summary,indent=2)+'\n')
    with (args.directory/'latency.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['mode','request_index','tpot_ms','decode_ms','spec_rounds','output_tokens'])
        for case in cases:
            for r in case['latency_requests']:
                writer.writerow([case['mode'],r['request_index'],r['tpot_ms'],r['decode_sec']*1000,r['decode_steps'],64])
    print(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
