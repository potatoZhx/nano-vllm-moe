import pathlib,json,statistics,collections
root=pathlib.Path(__file__).parent;keep=set(json.load(open(root/'actual_trace_indices.json')));routes=json.load(open(root/'routes.json'));out={}
out['route_counts']={'layers':len(keep),'cpu_experts':statistics.mean(len(set(i for row,st in zip(routes[k]['ids'],routes[k]['status']) for i,s in zip(row,st) if s==2)) for k in keep),'cpu_routes':statistics.mean(sum(s==2 for row in routes[k]['status'] for s in row) for k in keep),'gpu_experts':statistics.mean(len(set(i for row,st in zip(routes[k]['ids'],routes[k]['status']) for i,s in zip(row,st) if s==1)) for k in keep)}
for b in ['unified','hyb']:
 out['cpu_'+b]={r['workload']:statistics.mean(v['ms'] for v in r['rows'] if v['trace'] in keep) for r in json.load(open(root/f'cpu_replay_{b}.json'))}
out['gpu']={}
x=json.load(open(root/'gpu_replay.json'))
for c in [False,True]:
 r=[i for i in x if i['compact']==c];out['gpu'][str(c)]={k:statistics.mean(i[k] for i in r) for k in ['mean_ms','routes_computed','active_experts']}
for c in ['hyb_plain','hyb_plain_n1','hyb_trace_v2','hyb_trace_n1']:
 if not (root/c/'results.jsonl').exists():continue
 rs=[json.loads(l) for l in open(root/c/'results.jsonl')];out[c]={'tpot_ms':statistics.mean(r['tpot_ms'] for r in rs if r.get('ok'))}
for c in ['unified_trace_v4','unified_local']:
 if not (root/c/'summary.json').exists():continue
 s=json.load(open(root/c/'summary.json'));traces=[]
 for r in s['rows']:traces+=json.load(open(r['profile_json']))['spec_step_traces']
 out[c]={'tpot_ms':s['summaries'][0]['tpot_ms_mean'],'verify_round_ms':statistics.mean(t['verify_accept_ready_ms'] for t in traces),'rounds':len(traces)}
(root/'evidence_summary.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
