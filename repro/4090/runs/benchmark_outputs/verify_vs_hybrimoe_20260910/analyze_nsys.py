import sqlite3,json,pathlib
root=pathlib.Path(__file__).parent;c=sqlite3.connect(root/'unified_nsys/trace.sqlite');c.row_factory=sqlite3.Row
ks=[dict(r) for r in c.execute('select k.*,s.value name from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName')];cs=[dict(r) for r in c.execute('select * from CUPTI_ACTIVITY_KIND_MEMCPY')]
a=min(r['start'] for r in ks+cs);b=max(r['end'] for r in ks+cs)
def union(rs):
 spans=sorted((r['start'],r['end']) for r in rs);n=0;end=-10**30
 for s,e in spans:n+=max(0,e-max(s,end));end=max(end,e)
 return n/1e6
weights=[r for r in cs if r['copyKind']==1 and r['bytes']>=5767168];outputs=[r for r in cs if r['copyKind']==1 and r['graphNodeId'] is not None and r['bytes']==36864]
out=dict(device_span_ms=(b-a)/1e6,kernel_sum_ms=sum(r['end']-r['start'] for r in ks)/1e6,kernel_union_ms=union(ks),kernel_and_copy_union_ms=union(ks+cs),no_kernel_or_copy_ms=(b-a)/1e6-union(ks+cs),expert_gemm_ms=sum(r['end']-r['start'] for r in ks if r['name']=='_grouped_gemm_forward_kernel')/1e6,weight_bytes=sum(r['bytes'] for r in weights),weight_dma_ms=sum(r['end']-r['start'] for r in weights)/1e6,weight_overlap_with_kernels_ms=union(weights)+union(ks)-union(weights+ks),cpu_output_copy_ms=sum(r['end']-r['start'] for r in outputs)/1e6,cpu_output_copy_count=len(outputs))
(root/'nsys_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
