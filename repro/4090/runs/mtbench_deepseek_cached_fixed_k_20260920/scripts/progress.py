from common import *
r=json.loads((ROOT/'status.json').read_text());p=Path(r.get('path',ROOT));print({k:v for k,v in r.items() if k in ['state','budget','k','slots','error']})
print('current_requests',len(list(p.glob('*/result.json'))),'accepted_budgets',len(list((ROOT/'accepted').glob('B*.json'))))
log=p/'worker.log'
if log.exists():print('\n'.join(log.read_text().splitlines()[-2:]))
