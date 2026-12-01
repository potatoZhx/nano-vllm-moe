import pathlib,json,collections
root=pathlib.Path(__file__).parent
out={}
for name in ['full_model_op_profile','full_model_verify_profile']:
 ps=list((root/name).rglob('sample0000.json'))
 if not ps:continue
 d=json.load(ps[0].open());v={}
 for phase in ['draft','verify']:
  count=d.get('model_run_'+phase+'_count',0);s=collections.defaultdict(float)
  for r in d.get('model_'+phase+'_op_event_records',[]):s[r['label']]+=r['elapsed_ms']
  v[phase]={'calls':count,'op_ms_per_call':{k:n/count for k,n in sorted(s.items())}}
 v['draft_forward_ms']=d.get('draft_forward_ms');v['verify_forward_ms']=d.get('verify_forward_ms');v['spec_steps']=d.get('spec_step_count');out[name]=v
json.dump(out,open(root/'op_summary.json','w'),indent=2)
print(json.dumps(out,indent=2))
