"""Describe a fixed prefix of completed comparisons without altering raw runs."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

from analyze_comparison import paired_statistics


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('comparison',type=Path)
    p.add_argument('--offset',type=int,required=True)
    p.add_argument('--samples',type=int,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    data=json.loads(args.comparison.read_text())
    indices=list(range(args.offset,args.offset+args.samples))
    rows=[]
    for result in data['comparisons']:
        group=[run for run in data['runs'] if run['comparison_variant']==result['profile']]
        subset=[]
        for run in group:
            values={i:run['tpot_by_prompt'][str(i)] for i in indices}
            subset.append(dict(run, tpot_by_prompt=values,tpot_ms=statistics.mean(values.values())))
        controls=[run for run in subset if run['profile']==result['control']]
        variants=[run for run in subset if run['profile']==result['profile']]
        estimate=paired_statistics(controls,variants)
        rows.append(dict(profile=result['profile'],control=result['control'],
                         full_workload=group[0]['workload'],full_result=result,
                         subset_statistics=estimate,
                         subset_controls_stable=estimate['control_drift']<=data['drift_limit'],
                         underlying_full_group_eligible=result['eligible_for_performance_claim']))
    args.output.write_text(json.dumps(dict(
        analysis='Post-hoc common window; this is not another independent confirmation.',
        reason='User shortened the unstarted incremental comparison to 8 prompts. Use the fixed first 8 indices24..31 of the already completed groups for context; never replace their complete 32-prompt results.',
        source=str(args.comparison),source_sha256=hashlib.sha256(args.comparison.read_bytes()).hexdigest(),
        indices=indices,comparisons=rows),indent=2)+'\n')
    for row in rows:print(row['profile'],row['subset_statistics'],'stable',row['subset_controls_stable'])


if __name__=='__main__':
    main()
