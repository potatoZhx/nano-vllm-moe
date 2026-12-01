import subprocess,shutil
from common import *
sys.path.insert(0,str(REPOS['CACHED']))
from transformers import AutoTokenizer
from benchmarks.eval_tpot.data import load_mt_bench
from nanovllm.config.file_config import resolve_config
os.sched_setaffinity(0,set(range(32,64)))
tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True,trust_remote_code=True)
values,res,hf=resolve_config(str(MODEL),'auto')
assert values['heterogeneous_slots_per_layer']==42 and values['kt_num_threads']==16
assert values['predictive_segment_direct_active_mode']=='all' and values['max_draft_tokens']==6 and values['draft_tpot_min_steps']==3
write(ROOT/'metadata/cached_auto_values.json',values)
write(ROOT/'metadata/cached_auto_resolution.json',res.as_dict())
raw={str(x['question_id']):x for x in map(json.loads,DATA.read_text().splitlines())}
rows=[]
for s in load_mt_bench(DATA):
    rows.append(dict(request_id=s.sample_id,source_index=s.source_index,cached_prompt=s.text,raw_prompt=raw[s.sample_id]['turns'][0],cached_ids=tok.encode(s.text),raw_ids=tok.encode(raw[s.sample_id]['turns'][0])))
assert len(rows)==80
write(ROOT/'metadata/hbm_requests.json',rows)
long=[]
for i,r in enumerate(map(json.loads,LONG_DATA.read_text().splitlines())):
    p=r['messages'][0]['content'];long.append(dict(r,source_index=i,cached_prompt=p,raw_prompt=p,cached_ids=tok.encode(p),raw_ids=tok.encode(p)))
assert len(long)==4 and all(len(r['raw_ids'])+8192+8<=8704 for r in long)
write(ROOT/'metadata/length_requests.json',long)
# Same tokenizer implementation as the native binary; validate BOS and every input ID.
checks={}
env=environment();env['CUDA_VISIBLE_DEVICES']=''
for r in rows+long:
    p=subprocess.run([str(REPOS['MoE-SpAc']/'build-deepseek/bin/llama-tokenize'),'-m',str(TARGET),'--ids','--log-disable','-p',r['raw_prompt']],capture_output=True,text=True,env=env,check=True)
    ids=json.loads(p.stdout);assert ids==r['raw_ids'] or ids==[tok.bos_token_id]+r['raw_ids'],r['request_id']
    r['spac_ids']=ids
    checks[r['request_id']]=ids
write(ROOT/'metadata/tokenizer_verification.json',checks)
write(ROOT/'metadata/hbm_requests.json',rows)
write(ROOT/'metadata/length_requests.json',long)
subprocess.run([str(PYTHONS['KTransformers']),str(ROOT/'scripts/verify_kt_tokenizer.py')],env=env,check=True)
for name,repo in REPOS.items():
    tracked=subprocess.check_output(['git','-C',str(repo),'ls-files','-z']).decode().split('\0')
    hashes={p:file_hash(repo/p) for p in tracked if p and (repo/p).is_file() and Path(p).suffix in ('.py','.cpp','.cu','.h','.cuh','.c','.yaml','.toml')}
    write(ROOT/'metadata'/f'{name}_source_hashes.json',hashes)
    write(ROOT/'metadata'/f'{name}_git.json',dict(commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD']).decode().strip(),diff=subprocess.check_output(['git','-C',str(repo),'diff']).decode()))
paths=[BINARY,TARGET,DRAFTER,*MODEL.glob('*.json'),*MODEL.glob('*.safetensors')]
write(ROOT/'metadata/model_binary_hashes.json',{str(p):file_hash(p) for p in paths})
write(ROOT/'metadata/prepared.json',dict(model=str(MODEL),commit='45bf1da',gpu=1,cpu_affinity='32-63',threads=16,expert_bytes=EXPERT_BYTES,total_experts=1664,hbm_budgets=BUDGETS,output_budgets=LENGTHS,guard_bytes=GUARD,dataset_hashes={str(p):file_hash(p) for p in (DATA,LONG_DATA)},tokenizer_verified_requests=len(checks)))
print('Prepared and verified 80 MT-Bench + 4 raw LongBench requests',flush=True)
