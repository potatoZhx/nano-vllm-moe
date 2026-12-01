"""Join per-call metadata and complete verify latency from an existing ABBA.

No GPU execution. Totals are per eight-request run; conditional bucket summaries
are descriptive, because generated routes and Dynamic K are not held constant.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import random
import statistics


FIELDS = {
    'draft_calls': 'spec_run_draft_calls',
    'verify_calls': 'spec_run_verify_calls',
    'accepted_draft_tokens': 'spec_accepted_tokens_total',
    'draft_total_ms': 'spec_draft_total_ms',
    'draft_infer_ms': 'spec_run_draft_infer_ms_total',
    'verify_model_host_ms': 'spec_verify_ms',
    'accept_ms': 'spec_accept_ms',
    'verify_ready_ms': 'spec_verify_accept_ready_ms',
    'spec_step_ms': 'spec_spec_step_ms',
    'cpu_experts': 'model_verify_realized_cpu_expert_count_sum',
    'cpu_routes': 'model_verify_cpu_routes_sum',
    'total_routes': 'model_verify_pre_transfer_active_count_sum',
    'publish_host_ms': 'model_direct_active_prefetch_publish_ms',
    'entry_drain_ms': 'model_direct_active_prefetch_drain_ms',
    'h2d_ready_event_host_wait_ms': 'model_direct_active_prefetch_sync_wait_ms',
    'transfer_enqueue_host_ms': 'model_prefetch_transfer_enqueue_ms',
    'published_bytes': 'model_prefetch_published_bytes',
    'draft_buffer_reuse_wait_ms': 'model_run_draft_metadata_buffer_host_reuse_wait_ms',
    'draft_collect_ms': 'model_run_draft_metadata_collect_ms',
    'verify_collect_ms': 'model_run_verify_kt_hybrid_metadata_collect_ms',
    'draft_observe_ms': 'model_run_draft_metadata_observe_ms',
    'verify_observe_ms': 'model_run_verify_kt_hybrid_metadata_observe_ms',
    'draft_rank_ms': 'model_draft_segment_indexed_rank_ms',
    'verify_rank_ms': 'model_verify_segment_prefetch_rank_ms',
}


def derived(sums):
    out = dict(sums)
    out['logical_verify_tokens'] = sums['total_routes'] / (48 * 8)
    out['cpu_route_fraction'] = sums['cpu_routes'] / sums['total_routes']
    out['cpu_experts_per_verify'] = sums['cpu_experts'] / sums['verify_calls']
    out['cpu_experts_per_logical_token'] = sums['cpu_experts'] / out['logical_verify_tokens']
    out['verify_ready_ms_per_call'] = sums['verify_ready_ms'] / sums['verify_calls']
    out['verify_ready_ms_per_logical_token'] = sums['verify_ready_ms'] / out['logical_verify_tokens']
    out['draft_infer_ms_per_call'] = sums['draft_infer_ms'] / sums['draft_calls']
    out['draft_calls_per_verify'] = sums['draft_calls'] / sums['verify_calls']
    out['accepted_per_draft_call'] = sums['accepted_draft_tokens'] / sums['draft_calls']
    out['step_remainder_ms'] = sums['spec_step_ms'] - sums['draft_total_ms'] - sums['verify_ready_ms']
    out['published_gib'] = sums['published_bytes'] / 2**30
    return out


def sum_metrics(rows):
    return {key: sum(r['metrics'][key] for r in rows) for key in FIELDS}


def bucket_summary(calls):
    if not calls:
        return None
    return dict(calls=len(calls),
                ready_ms=statistics.mean(c['ready_ms'] for c in calls),
                cpu_experts=statistics.mean(c['cpu_experts'] for c in calls),
                cpu_route_fraction=sum(c['cpu_routes'] for c in calls) / sum(c['total_routes'] for c in calls),
                logical_tokens=statistics.mean(c['logical_tokens'] for c in calls),
                padded_calls=sum(bool(c['padding']) for c in calls))


def analyze(batch):
    comparison = json.loads((batch / 'comparison.json').read_text())
    comparison_stats = comparison['comparisons'][0]
    assert comparison_stats['eligible_for_performance_claim'] and not comparison['pending']
    control = comparison_stats['control']
    requests, sources, calls = [], [], []
    for run in comparison['runs']:
        path = batch / Path(run['output']).name
        rows = list(csv.DictReader((path / 'result/rows.csv').open()))
        for row in rows:
            profile_path, = (path / 'result').glob(f"*_profiles/sample{int(row['sample_index']):04d}.json")
            raw = profile_path.read_bytes()
            profile = json.loads(raw)
            sources.append(dict(path=str(profile_path.relative_to(batch)), sha256=hashlib.sha256(raw).hexdigest()))
            group = 'historical' if run['profile'] == control else 'incremental'
            request = dict(group=group, run=path.name, source_index=int(row['source_index']),
                           tpot_ms=float(row['tpot_ms']), intervals=int(row['decode_token_intervals']),
                           metrics={key: float(profile[field]) for key, field in FIELDS.items()})
            requests.append(request)
            model_calls = {int(c['call_index']): c for c in profile['model_verify_call_records']}
            assert len(model_calls) == len(profile['spec_step_traces']) == request['metrics']['verify_calls']
            request_calls = []
            for step in profile['spec_step_traces']:
                call = model_calls[int(step['verify_call_index'])]
                assert call['metadata_available'] and call['metadata_layer_count'] == 48
                assert call['token_count'] == step['verify_token_count']
                request_calls.append(dict(group=group, run=path.name, source_index=request['source_index'],
                    call_index=call['call_index'], bucket=call['bucket'], logical_tokens=call['token_count'],
                    padding=call['padding_tokens'], ready_ms=step['verify_accept_ready_ms'],
                    model_host_ms=step['verify_model_call_ms'],
                    cpu_experts=call['metadata_realized_cpu_expert_count_sum'],
                    cpu_routes=call['metadata_cpu_routes_sum'],
                    total_routes=call['metadata_pre_transfer_active_count_sum']))
            assert sum(c['cpu_experts'] for c in request_calls) == request['metrics']['cpu_experts']
            assert sum(c['cpu_routes'] for c in request_calls) == request['metrics']['cpu_routes']
            assert sum(c['logical_tokens'] for c in request_calls) * 48 * 8 == request['metrics']['total_routes']
            assert abs(sum(c['ready_ms'] for c in request_calls) - request['metrics']['verify_ready_ms']) < 1e-6
            assert request['metrics']['spec_step_ms'] >= request['metrics']['draft_total_ms'] + request['metrics']['verify_ready_ms']
            calls.extend(request_calls)
    grouped = {g: [r for r in requests if r['group'] == g] for g in ['historical', 'incremental']}
    groups = {}
    for g, rows in grouped.items():
        repeats = len({r['run'] for r in rows})
        means = {key: value / repeats for key, value in sum_metrics(rows).items()}
        groups[g] = dict(mean_per_run=derived(means), tpot_ms=statistics.mean(r['tpot_ms'] for r in rows),
                         mean_intervals=sum(r['intervals'] for r in rows) / repeats,
                         repeat_count=repeats, unique_prompts=len({r['source_index'] for r in rows}))
    a, b = [groups[g]['mean_per_run'] for g in ['historical', 'incremental']]
    changes = {k: dict(a=a[k], b=b[k], delta=b[k]-a[k], relative_change=b[k]/a[k]-1 if a[k] else None)
               for k in a}
    # Pair prompts and preserve both repeats within each bootstrap draw.
    prompts = sorted({r['source_index'] for r in requests})
    prompt_means = {g: {p: {k: statistics.mean(r['metrics'][k] for r in rows if r['source_index'] == p)
                            for k in FIELDS} for p in prompts} for g, rows in grouped.items()}
    interval_keys = ['cpu_experts', 'cpu_route_fraction', 'verify_ready_ms', 'draft_total_ms',
                     'cpu_experts_per_verify', 'cpu_experts_per_logical_token',
                     'verify_ready_ms_per_call', 'draft_infer_ms_per_call']
    draws = defaultdict(list)
    rng = random.Random(20260913)
    for _ in range(4000):
        sample = [rng.choice(prompts) for _ in prompts]
        sa, sb = [derived({k: sum(prompt_means[g][p][k] for p in sample) for k in FIELDS})
                  for g in ['historical', 'incremental']]
        for k in interval_keys:
            draws[k].append(sb[k]/sa[k]-1)
    for key, samples in draws.items():
        samples.sort()
        changes[key]['prompt_bootstrap_95_change'] = [samples[100], samples[3899]]
    buckets = {}
    for size in sorted({c['bucket'] for c in calls}):
        buckets[size] = {g: bucket_summary([c for c in calls if c['group'] == g and c['bucket'] == size])
                         for g in groups}
    # Descriptive comparison within the same prompt and bucket, using the common
    # call count as weight. Routes/cache state/step position still differ.
    strata = []
    for prompt in prompts:
        for size in buckets:
            aa, bb = [[c for c in calls if c['group'] == g and c['source_index'] == prompt
                       and c['bucket'] == size and not c['padding']] for g in groups]
            if aa and bb:
                strata.append(dict(prompt=prompt, bucket=size, weight=min(len(aa),len(bb)),
                                   historical=bucket_summary(aa), incremental=bucket_summary(bb)))
    weight = sum(s['weight'] for s in strata)
    standardized = {g: {k: sum(s['weight']*s[g][k] for s in strata)/weight
                         for k in ['ready_ms','cpu_experts','cpu_route_fraction']} for g in groups}
    return dict(comparison=comparison_stats, source_batch=str(batch), source_profiles=sources,
        groups=groups, changes=changes, buckets=buckets,
        descriptive_prompt_bucket_standardization=dict(common_weight=weight, groups=standardized, strata=strata),
        requests=requests, calls=calls,
        cautions=[
            'CPU experts counts logical routed expert activations summed across layers and calls, not distinct model experts or CPU kernel time.',
            'verify_ready includes acceptance/readback; model host forward can return before GPU completion.',
            'draft_total and verify_ready are sequential wall phases; other publication/metadata timers overlap these phases and each other.',
            'Bucket/route/acceptance changes are consequences of asynchronous scheduling and generation. Standardization is descriptive, not a fixed-route causal experiment.',
            'Prompt bootstrap retains repeats but does not eliminate shared-host noise; intervals are post-hoc and not corrected for multiple metrics.'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('batch', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.batch)
    args.output.write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k: result[k] for k in ['groups','changes','buckets']}, indent=2))


if __name__ == '__main__':
    main()
