"""Compare control-relative effects on a fixed common window for design selection."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics


TARGET='qwen_cache_update_packed_slab_lazy_target_wait'
INCREMENTAL='qwen_cache_update_packed_slab_snapshots_incremental'


def cohort(data, profile, indices):
    result=next(row for row in data['comparisons'] if row['profile']==profile)
    runs=[r for r in data['runs'] if r['comparison_variant']==profile]
    controls=[r for r in runs if r['profile']==result['control']]
    variants=[r for r in runs if r['profile']==profile]
    values=lambda group: [statistics.mean(r['tpot_by_prompt'][str(i)] for r in group) for i in indices]
    a,b=values(controls),values(variants)
    control_means=[statistics.mean(r['tpot_by_prompt'][str(i)] for i in indices) for r in controls]
    drift=(max(control_means)-min(control_means))/statistics.mean(control_means)
    return dict(result=result, a=a,b=b, common_control_drift=drift,
                eligible=result['eligible_for_performance_claim'] and drift<=data['drift_limit'])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('full',type=Path)
    parser.add_argument('short',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    full,short=[json.loads(p.read_text()) for p in (args.full,args.short)]
    indices=list(range(24,32))
    target=cohort(full,TARGET,indices)
    incremental=cohort(short,INCREMENTAL,indices)
    effect=lambda c,ix: 1-sum(c['b'][i] for i in ix)/sum(c['a'][i] for i in ix)
    rng=random.Random(20260911)
    samples=[]
    for _ in range(4000):
        ix=[rng.randrange(len(indices)) for _ in indices]
        samples.append(effect(target,ix)-effect(incremental,ix))
    samples.sort()
    interval=[samples[100],samples[3899]]
    if not target['eligible']:
        raise ValueError('Expected the already confirmed target-wait common window to pass guards')
    if not incremental['eligible']:
        selected,reason=TARGET,'Incremental group fails comparison guards; comparable performance is not established.'
    elif interval[0]>0:
        selected,reason=TARGET,'Target wait has a positive common-window control-relative advantage interval; use the observed performance advantage.'
    else:
        selected,reason=INCREMENTAL,'No clear target-wait advantage on the common window, or incremental is faster; prefer the coherent published-view design per user instruction.'
    args.output.write_text(json.dumps(dict(
        analysis='Exploratory comparison of control-relative effects, not a direct head-to-head ABBA or another independent confirmation.',
        sources=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in (args.full,args.short)],
        indices=indices, target=target, incremental=incremental,
        target_minus_incremental_reduction=effect(target,list(range(8)))-effect(incremental,list(range(8))),
        prompt_bootstrap_95_difference=interval,selected_profile=selected,selection_reason=reason,
        caution='Each cohort has fresh controls, but prompt bootstrap does not remove run-level/shared-host noise. Full 32-prompt results remain primary evidence for target wait. Small-window uncertainty and observed raw TPOT must be reported.'),indent=2)+'\n')
    print(selected,reason,'difference interval',interval)


if __name__=='__main__':
    main()
