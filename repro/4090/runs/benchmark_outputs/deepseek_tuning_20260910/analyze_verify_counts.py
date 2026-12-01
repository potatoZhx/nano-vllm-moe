import json,pathlib,collections,sys
root=pathlib.Path(__file__).parent
out={}
for case in sys.argv[1:]:
 s=json.loads((root/case/'summary.json').read_text()); rows=s['rows']; sums=collections.Counter(); traces=[]; records=[]
 for row in rows:
  p=json.loads(pathlib.Path(row['profile_json']).read_text())
  for k,v in p.items():
   if isinstance(v,(float,int)):sums[k]+=v
  traces+=p['spec_step_traces']; records+=p.get('model_verify_call_records',[])
 rounds=sum(r['profile_spec_run_verify_calls'] for r in rows)
 drafts=sum(r['profile_spec_run_draft_calls'] for r in rows)
 dm=sum(t['draft_total_ms'] for t in traces);vm=sum(t['verify_accept_ready_ms'] for t in traces)
 accepted=sum(r['profile_spec_accepted_tokens_total'] for r in rows)
 drafted=sum(r['profile_spec_draft_tokens_total'] for r in rows)
 o=dict(tpot_ms=s['summaries'][0]['tpot_ms_mean'],rounds=rounds,draft_calls=drafts,draft_ms=dm,verify_accept_ms=vm,draft_call_ms=dm/drafts,verify_round_ms=vm/rounds,accepted=accepted,drafted=drafted,acceptance=accepted/drafted,logical_cpu_experts=sums['model_verify_realized_cpu_expert_count_sum'],logical_cpu_routes=sums['model_verify_cpu_routes_sum'],logical_all_routes=sums['model_verify_pre_transfer_active_count_sum'],execution_layers=sums['model_verify_execution_profile_layer_count'],execution_cpu_experts=sums['model_verify_execution_cpu_experts_sum'],execution_cpu_routes=sums['model_verify_execution_cpu_routes_sum'],execution_all_routes=sums['model_verify_execution_active_routes_sum'])
 o['logical_experts_per_layer_round']=o['logical_cpu_experts']/26/rounds
 o['logical_routes_per_layer_round']=o['logical_cpu_routes']/26/rounds
 o['logical_cpu_fraction']=o['logical_cpu_routes']/o['logical_all_routes']
 o['execution_experts_per_layer_round']=o['execution_cpu_experts']/o['execution_layers'] if o['execution_layers'] else None
 o['execution_routes_per_layer_round']=o['execution_cpu_routes']/o['execution_layers'] if o['execution_layers'] else None
 counts=[float(v) for r in records for v in r.get('metadata_layer_execution_cpu_experts',{}).values()]
 o['execution_experts_min_max']=[min(counts),max(counts)] if counts else None
 o['padding_tokens']=sum(r.get('padding_tokens',0) for r in records)
 o['execution_rounds']=[{k:r.get(k) for k in ['call_index','token_count','padding_tokens','metadata_execution_cpu_experts_sum','metadata_execution_cpu_routes_sum','metadata_execution_cpu_experts_per_layer']} for r in records]
 o['layers']=[dict(layer=i,experts=sums[f'model_verify_layer_{i}_realized_cpu_expert_count_sum']/rounds,routes=sums[f'model_verify_layer_{i}_cpu_routes_sum']/rounds) for i in range(1,27)]
 out[case]=o
(root/'verify_counts_analysis.json').write_text(json.dumps(out,indent=2))
for c,o in out.items():print(c,json.dumps({k:v for k,v in o.items() if k not in ['layers','execution_rounds']},indent=2))
