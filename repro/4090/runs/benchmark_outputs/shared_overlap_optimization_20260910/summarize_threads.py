import json,pathlib,statistics
root=pathlib.Path(__file__).parent
result={}
for name in ['auto_control_r0','auto_candidate_r0','auto_candidate_r1','auto_control_r1','cpu16_r0','cpu32_r0','cpu32_r1','cpu16_r1','sampling_cpu16','sampling_default']:
 path=root/name/'summary.json'
 if not path.exists():continue
 d=json.loads(path.read_text());rows=d['rows'];profiles=[json.loads(pathlib.Path(r['profile_json']).read_text()) for r in rows]
 def total(k):return sum(float(r.get(k,0)) for r in rows)
 nv=total('profile_spec_run_verify_calls');nd=total('profile_spec_run_draft_calls')
 result[name]={'tpot_ms':d['summaries'][0]['tpot_ms_mean'],'valid':d['summaries'][0]['ok_count'],'verify_calls':nv,'draft_calls':nd,'accepted':total('profile_spec_accepted_tokens_total'),'draft_tokens':total('profile_spec_draft_tokens_total'),'verify_ready_ms_per_call':sum(p.get('spec_verify_accept_ready_ms',0) for p in profiles)/nv,'draft_ms_per_call':total('profile_spec_run_draft_infer_ms_total')/nd,'verify_bucket_rows_per_call':total('profile_spec_verify_trace_tokens_total')/nv,'output_digests':[r['outputs_digest'] for r in rows]}
for pair in [('cpu16_r0','cpu32_r0'),('cpu16_r1','cpu32_r1'),('cpu16_r0','cpu16_r1'),('cpu32_r0','cpu32_r1')]:
 if all(k in result for k in pair):print('Output exact matches',pair,sum(a==b for a,b in zip(*(result[k]['output_digests'] for k in pair))))
(root/'aggregate.json').write_text(json.dumps(result,indent=2))
for k,v in result.items():print(k,{a:round(b,4) if isinstance(b,float) else b for a,b in v.items() if a!='output_digests'})
