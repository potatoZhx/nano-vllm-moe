"""Verify completeness, protocol, arithmetic, capacity and source immutability."""
import math,subprocess
from common import *
checks=[]
def check(condition,message):
    checks.append(dict(ok=bool(condition),check=message))

def main():
    accepted=list((ROOT/'accepted').glob('**/*.json'))
    check(len(accepted)==8,'Exactly 4 HBM groups + 4 length groups for taskset-only MoE-SpAc')
    counts={};length_slots={s:set() for s in REPOS}
    for p in accepted:
        a=json.loads(p.read_text());s=a['system'];e=a['experiment']
        if a['status']!='ok':
            check(a['status']=='oom' and bool(a.get('oom_kind')),'OOM explicitly classified: '+str(p.relative_to(ROOT)))
            continue
        d=Path(a['path']);job=json.loads((d/'job.json').read_text());records=[json.loads(x.read_text()) for x in d.glob('*/result.json')]
        check(len(records)==(80 if e=='hbm' else 4),'Request count '+str(p.relative_to(ROOT)))
        check(len({r['request_id'] for r in records})==len(records),'Unique requests '+str(p.relative_to(ROOT)))
        check(a['peak_bytes']<=min(a['budget']*GIB,24564*2**20),'Accepted memory budget '+str(p.relative_to(ROOT)))
        if s in ('CACHED','KTransformers'):check((d/'thread_affinity_after_load.json').exists(),'Native thread affinity audited after load: '+str(d.relative_to(ROOT)))
        for evidence in d.glob('thread_affinity_*.json'):
            check(all(set(t['cpus'])<=set(range(32,64)) for t in json.loads(evidence.read_text())),'Every native Python worker thread within CPU 32-63: '+str(evidence.relative_to(ROOT)))
        alloc=json.loads((d/'actual_cache_allocation.json').read_text())
        check(alloc['total']==job['slots'],'Actual cache matches requested '+str(p.relative_to(ROOT)))
        if e=='length':length_slots[s].add(job['slots'])
        for r in records:
            check(r['expert_cache_ratio']==r['expert_cache_slots']/1664,'DeepSeek ratio '+str(p.relative_to(ROOT))+'/'+r['request_id'])
            check(r['max_new_tokens']==(512 if e=='hbm' else a['output']) and r['ignore_eos'] is False,'Generation cap/EOS '+r['request_id'])
            check(r['context']==(8704 if e=='length' else 4096 if s=='KTransformers' else 8192),'Context '+r['request_id'])
            if s!='KTransformers' and r.get('tpot_ms') is not None:
                check(math.isclose(r['tpot_ms'],r['decode_time_ms']/r['decode_token_count'],rel_tol=.005,abs_tol=.002),'TPOT arithmetic '+r['request_id'])
            if s=='MoE-SpAc':
                cmd=json.loads((d/r['request_id']/'command.json').read_text())
                check(not any(k in cmd for k in ('-t','-tb','-td','-tbd')) and cmd[:3]==['taskset','-c','32-63'],'Taskset only; four native thread flags omitted '+r['request_id'])
                affinity=json.loads((d/r['request_id']/'native_initial_affinity.json').read_text())
                check(set(affinity['cpus'])<=set(range(32,64)),'Native child affinity '+r['request_id'])
                native=cmd[3:]
                check(native[native.index('-c')+1]==native[native.index('-cd')+1]==str(r['context']),'Target and draft context '+r['request_id'])
                for snapshot in (d/r['request_id']).glob('native_thread_affinity_*.json'):
                    check(all(set(t['cpus'])<=set(range(32,64)) for t in json.loads(snapshot.read_text())['threads']),'All observed native threads in affinity mask '+str(snapshot))
            if s=='CACHED':check(r['kv_blocks']==(25 if e=='hbm' else 34),'KV blocks '+r['request_id'])
            if s=='KTransformers':check('including_capture_tpot_ms' in r and 'graph_replay_only_tpot_ms' in r,'Both KT metrics '+r['request_id'])
        counts[s+'/'+e]=counts.get(s+'/'+e,0)+len(records)
    check('PASS: actual kt_kernel CPUInfer 16 workers all pinned within 32-63' in (ROOT/'cpuinfer_affinity_test.log').read_text(),'Real CPUInfer affinity guard validation')
    check(all(len(v)<=1 for v in length_slots.values()),'Length capacities frozen across four caps')
    for s,repo in REPOS.items():
        start=json.loads((ROOT/'metadata'/f'{s}_source_hashes.json').read_text())
        changed=[p for p,h in start.items() if not (repo/p).is_file() or file_hash(repo/p)!=h]
        check(not changed,'Framework source hashes unchanged: '+s)
        write(ROOT/'metadata'/f'{s}_end_hash_check.json',dict(changed=changed,files=len(start)))
    model_hashes=json.loads((ROOT/'metadata/model_binary_hashes.json').read_text())
    final_model_hashes={p:file_hash(p) for p in model_hashes}
    write(ROOT/'metadata/model_binary_end_hashes.json',final_model_hashes)
    check(final_model_hashes==model_hashes,'All original model weights, tokenizer metadata and DeepSeek binary unchanged')
    defaults=json.loads((ROOT/'metadata/native_thread_defaults.json').read_text())
    check(defaults['helper_sha256']==file_hash(ROOT/'native_thread_defaults'),'Native parser helper unchanged')
    check(defaults['common_library_sha256']==file_hash(REPOS['MoE-SpAc']/'build-deepseek/common/libcommon.a'),'Native parser library unchanged')
    provenance=json.loads((ROOT/'metadata/runtime_provenance.json').read_text())
    for p,h in provenance['native_libraries'].items():check(file_hash(p)==h,'Native shared library unchanged: '+p)
    for p,h in provenance['private_libraries'].items():check(file_hash(p)==h,'Private compatibility library unchanged: '+p)
    zero_meta=json.loads((ROOT/'metadata/zero_cache_library.json').read_text())
    check(file_hash(zero_meta['path'])==zero_meta['sha256'],'Zero-cache CPU compatibility library unchanged')
    check((ROOT/'zero_cache_test.log').read_text().count('PASS: 96 exact outputs')==3,'Zero-cache and native CPU routing arithmetic: 288 exact outputs')
    rows=json.loads((ROOT/'results.json').read_text())
    check(len(rows)==336,'Exactly 320 HBM + 16 length rows including explicit OOM records')
    check(all(r.get('tpot_ms') is None for r in rows if r['status']=='oom'),'No OOM latency imputation')
    write(ROOT/'audit.json',dict(ok=all(c['ok'] for c in checks),checks=checks,measured_requests=counts))
    print(json.dumps(dict(ok=all(c['ok'] for c in checks),failed=[c for c in checks if not c['ok']],counts=counts),indent=2))
    return 0 if all(c['ok'] for c in checks) else 1
if __name__=='__main__':sys.exit(main())
