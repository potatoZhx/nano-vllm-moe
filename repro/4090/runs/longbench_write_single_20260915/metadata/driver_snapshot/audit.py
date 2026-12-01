import json
import math
from common import *

requests={r['request_id']:r for r in json.loads((ROOT/'metadata/requests.json').read_text()) if r['request_id'].startswith('lbw_')}
expected={(s,b,r) for s in REPOS for b in (1024,2048,4096,8192) for r in requests}
rows=[json.loads(p.read_text()) for p in (ROOT/'main').glob('*/*/*/result.json')]
seen=set()
issues=[]
observations=[]
for r in rows:
    key=(r['system'],r['max_new_tokens'],r['request_id'])
    if key in seen or key not in expected:
        issues.append(f'duplicate/unexpected {key}')
    seen.add(key)
    if r['status']!='ok':
        observations.append(dict(key=key,status=r['status'],error=r.get('error')))
        continue
    directory=Path(r['raw_output_path'])
    prompt=json.loads((directory/'prompt_token_ids.json').read_text())
    if prompt!=requests[r['request_id']]['prompt_token_ids']:
        issues.append(f'prompt mismatch {key}')
    if not r['actual_input_verified']:
        issues.append(f'input unverified {key}')
    n=r['generated_tokens']
    if r['system']=='CACHED':
        tokens=json.loads((directory/'output_token_ids.json').read_text())
        if len(tokens)!=n:
            issues.append(f'output token count mismatch {key}')
        cfg=json.loads((directory/'resolved_config.json').read_text())
        if cfg['predictive_segment_direct_active_mode']!='all' or cfg['prefetch_staging_slots_per_layer']!=0:
            issues.append(f'CACHED mode/staging drift {key}')
        if cfg['num_kvcache_blocks']<34:
            issues.append(f'CACHED KV capacity insufficient {key}')
    den=r['decode_token_count']
    if den>0 and not math.isclose(r['tpot_ms'],r['decode_time_ms']/den,rel_tol=1e-7,abs_tol=1e-7):
        issues.append(f'native TPOT aggregation mismatch {key}')
    if r.get('post_eos_committed_tokens',0) or n>r['max_new_tokens']:
        observations.append(dict(key=key,post_eos_tokens=r.get('post_eos_committed_tokens'),exceeded_by=max(0,n-r['max_new_tokens'])))
cached_slots={r['slots_per_layer'] for r in rows if r['system']=='CACHED' and r['status']=='ok'}
if len(cached_slots)>1:
    issues.append(f'mixed CACHED slots: {cached_slots}')
changed=[]
for system,repo in REPOS.items():
    snapshot=json.loads((ROOT/'metadata'/system/'source_hashes.json').read_text())
    for name,sha in snapshot.items():
        p=repo/name
        if not p.exists() or file_hash(p)!=sha:
            changed.append(str(p))
for name,sha in json.loads((ROOT/'metadata/native_entrypoint_hashes.json').read_text()).items():
    if file_hash(name)!=sha:
        changed.append(name)
if changed:
    issues.append('original source or binary changed; inspect source_changed field')
out=dict(recorded=len(rows),expected=48,ok=sum(r['status']=='ok' for r in rows),missing=sorted(expected-seen),
         integrity_issues=issues,native_behavior_observations=observations,source_changed=changed,
         complete=len(rows)==48 and not issues,strict_document_contract=False,
         reason='User chose native EOS, native tail budget and native timing without engine source changes')
write(ROOT/'audit.json',out)
print(json.dumps(out,ensure_ascii=False,indent=2))
