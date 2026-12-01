"""Disjoint foreground ownership of nested host and compute-stream windows."""
from collections import defaultdict
import statistics

AUX='transfer_stream_span'
GROUPS={
    'decision':['decision'],
    'control_support':['request_state','round_setup','step_prepare','signal_processing','cost_feedback','acceptance_readback'],
    'acceptance_gpu':['entropy_gpu','estimator_input','acceptance_gpu'],
    'draft_submit':['draft_submit'],
    'verify_submit':['verify_submit'],
    'cache_maintenance':['publication','budget_prepare','host_drain','verify_entry_wait'],
    'metadata':['metadata_enqueue','metadata_flush','metadata_reuse_wait','metadata_drain_wait','metadata_lock_wait'],
    'weight_wait':['weight_wait','other_stream_wait'],
}
LABELS={
    'decision':'K decision', 'control_support':'Signals / host support',
    'acceptance_gpu':'Entropy / estimator', 'draft_submit':'Draft prefetch submit',
    'verify_submit':'Verify prefetch submit', 'cache_maintenance':'Cache management',
    'metadata':'Metadata / foreground waits', 'weight_wait':'Weight-ready dependencies',
    'total':'Measured subtotal',
}
LOOKUP={name:g for g,names in GROUPS.items() for name in names}


def union(intervals):
    out=[]
    for start,end in sorted(intervals):
        assert end>=start
        if out and start<=out[-1][1]:out[-1]=(out[-1][0],max(end,out[-1][1]))
        else:out.append((start,end))
    return out


def length(intervals):return sum(b-a for a,b in union(intervals))


def overlap(intervals,other):
    a,b=union(intervals),union(other)
    i=j=0
    total=0.
    while i<len(a) and j<len(b):
        total+=max(0,min(a[i][1],b[j][1])-max(a[i][0],b[j][0]))
        if a[i][1]<b[j][1]:i+=1
        else:j+=1
    return total


def exclusive(entries):
    ids={e['id']:e for e in entries}
    assert len(ids)==len(entries)
    children=defaultdict(list)
    for e in entries:
        assert e['outer_start_ns']<=e['start_ns']<=e['end_ns']<=e['outer_end_ns']
        if e['parent'] is not None:
            assert e['parent'] in ids
            p=ids[e['parent']]
            assert p['start_ns']<=e['outer_start_ns']<=e['outer_end_ns']<=p['end_ns']
        children[e['parent']].append(e)
    # Main-thread siblings cannot overlap on the host. CUDA siblings are also
    # ordered, but anchor-relative timestamps have ~1 us quantization at 10 s.
    for siblings in children.values():
        ss=sorted(siblings,key=lambda e:e['outer_start_ns'])
        assert all(a['outer_end_ns']<=b['outer_start_ns'] for a,b in zip(ss,ss[1:]))
    out=[]
    for e in entries:
        if e['name']==AUX:continue
        assert e['name'] in LOOKUP,e['name']
        cs=[c for c in children[e['id']] if c['name']!=AUX]
        assert all(c['stream']==e['stream'] for c in cs)
        # Transfer-stream enqueue work belongs to its foreground caller. Its
        # asynchronous device interval is resource occupancy, not exposure.
        host=e['host_ms']-sum(c['instrumented_host_ms'] for c in cs)
        gpu=e['gpu_span_ms']-sum(c['gpu_span_ms'] for c in cs)
        assert host>=-1e-8,(e['name'],host)
        assert gpu>=-1e-5,(e['name'],gpu)
        assert all(c['gpu_start_ms']>=e['gpu_start_ms']-.004 and c['gpu_end_ms']<=e['gpu_end_ms']+.004 for c in cs)
        out.append(dict(e,group=LOOKUP[e['name']],host_exclusive_ms=max(host,0),exposed_raw_ms=max(gpu,0)))
    roots=[e for e in entries if e['parent'] is None and e['name']!=AUX]
    assert abs(sum(e['gpu_span_ms'] for e in roots)-sum(e['exposed_raw_ms'] for e in out))<.01
    # This is the instrumented event-window sum; it contains marker/API costs
    # and is deliberately not corrected into a causal native-runtime estimate.
    return out


def percentiles(values):
    v=sorted(values)
    def q(f):
        p=(len(v)-1)*f;i=int(p)
        return v[i]+(v[min(i+1,len(v)-1)]-v[i])*(p-i)
    return dict(count=len(v),mean=statistics.mean(v),p50=q(.5),p95=q(.95),p99=q(.99),maximum=max(v)) if v else dict(count=0)
