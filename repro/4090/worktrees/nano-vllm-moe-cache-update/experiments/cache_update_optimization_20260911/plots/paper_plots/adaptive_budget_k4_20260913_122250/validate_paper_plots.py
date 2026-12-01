#!/usr/bin/env python3
"""Validate self-contained paper data without reading the source experiment."""
import csv
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    segments=list(csv.DictReader((HERE/'pipeline_segments.csv').open()))
    intervals=list(csv.DictReader((HERE/'pipeline_intervals.csv').open()))
    selection=json.loads((HERE/'selection.json').read_text())
    report={}
    for mode in ('off','on'):
        rows=[r for r in segments if r['mode']==mode]
        keys=Counter((r['phase'],int(r['draft']),int(r['segment'])) for r in rows)
        expected={("draft",draft,segment) for draft in range(1,5) for segment in range(4)}
        expected|={("verify",0,segment) for segment in range(4)}
        assert len(rows)==20 and set(keys)==expected and all(v==1 for v in keys.values())
        resources=Counter(r['resource'] for r in intervals if r['mode']==mode)
        assert set(resources)=={'GPU kernels','CPU experts','H2D','D2H'}
        report[mode]=dict(segments=len(rows),resource_event_counts=dict(resources),
                          full_round_ms=selection['windows'][mode]['duration_ms'])
    pair=selection['source_pair']
    assert pair['off_accepted']==pair['on_accepted']==4
    assert pair['off_new_tokens']==pair['on_new_tokens']==5
    report['selection']=dict(equal_acceptance=True,full_k4=True,
                             independent_contexts=not pair['identical_start_context'])
    acceptance=list(csv.DictReader((HERE/'round_acceptance.csv').open()))
    expected={'off':(21,19,79,42),'on':(15,14,58,48)}
    report['acceptance']={}
    for mode,(rounds,full_rounds,drafted,accepted) in expected.items():
        rows=[r for r in acceptance if r['mode']==mode]
        assert len(rows)==rounds
        assert sum(int(r['draft_count'])==4 for r in rows)==full_rounds
        assert sum(int(r['draft_count']) for r in rows)==drafted
        assert sum(int(r['accepted_draft_tokens']) for r in rows)==accepted
        assert all(int(r['new_output_tokens'])==int(r['accepted_draft_tokens'])+1 for r in rows)
        assert all(0<=int(r['accepted_draft_tokens'])<=int(r['draft_count']) for r in rows)
        report['acceptance'][mode]=dict(rounds=rounds,full_k4_rounds=full_rounds,
            drafted_tokens=drafted,accepted_draft_tokens=accepted)
    (HERE/'validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
