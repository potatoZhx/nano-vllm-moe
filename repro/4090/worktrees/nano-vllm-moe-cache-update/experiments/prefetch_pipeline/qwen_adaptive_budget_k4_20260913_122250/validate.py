"""Verify trace structure and preserved repository state after profiling."""
from collections import defaultdict,Counter
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]


def main():
    initial=json.loads((HERE/'initial_state.json').read_text())
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()==initial['git_commit']
    for name,expected in initial['existing_docs'].items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==expected,name
    assert subprocess.check_output(['git','diff','--binary'],cwd=ROOT,text=True)==(HERE/'initial_tracked_changes.patch').read_text()
    report=dict(existing_docs_unchanged=True,tracked_changes_unchanged=True,modes={})
    for mode in ('off','on'):
        raw=json.load(gzip.open(HERE/'profile'/f'{mode}.timeline.json.gz','rt'))['traceEvents']
        segs={r['name']:r for r in raw if r.get('cat')=='Segments'}
        counts=defaultdict(Counter)
        for r in raw:
            uid=r.get('args',{}).get('uid')
            if r.get('ph')=='X' and uid in segs and r['cat']!='Segments':counts[uid][r['cat']]+=1
        structure=defaultdict(set)
        for uid,s in segs.items():
            a=s['args'];c=counts[uid]
            if a['phase']=='verify':assert c['CPU']+c['CPU empty']==c['CPU queue']==c['CPU result sync']==12,(uid,c)
            else:assert c['CPU']==c['CPU empty']==c['CPU queue']==c['CPU result sync']==0
            structure[(a['phase'],a['bucket'],a['segment'])].add(tuple((k,c[k]) for k in ('GPU','H2D','D2H','D2D','memset')))
        assert all(len(v)==1 for v in structure.values()),structure
        raw_result=json.loads((HERE/'profile'/f'{mode}.json').read_text())
        assert len(segs)==4*sum(r['draft_count']+1 for r in raw_result['rounds'])
        report['modes'][mode]=dict(segments=len(segs),native_cpu_layer_queue_sync_counts_match=True,
            draft_cpu_expert_calls_zero=True,graph_node_counts_constant=True,
            graph_structure={str(k):list(next(iter(v))) for k,v in structure.items()})
    (HERE/'validation.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))


if __name__=='__main__':main()
