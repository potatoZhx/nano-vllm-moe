import json,pathlib,sys,statistics
r=pathlib.Path(__file__).parent
a=json.load((r/sys.argv[1]/'summary.json').open());b=json.load((r/sys.argv[2]/'summary.json').open())
ra,rb=a['rows'],b['rows'];same=sum(x['generated_token_ids']==y['generated_token_ids'] for x,y in zip(ra,rb))
x=a['summaries'][0]['tpot_ms_mean'];y=b['summaries'][0]['tpot_ms_mean']
print(json.dumps({'control':sys.argv[1],'candidate':sys.argv[2],'control_tpot':x,'candidate_tpot':y,'delta_pct':(y/x-1)*100,'identical_greedy_requests':same,'requests':len(ra),'ok':b['summaries'][0]['ok_count'],'per_request_delta_pct':[(v['tpot_ms']/u['tpot_ms']-1)*100 for u,v in zip(ra,rb)]},indent=2))
