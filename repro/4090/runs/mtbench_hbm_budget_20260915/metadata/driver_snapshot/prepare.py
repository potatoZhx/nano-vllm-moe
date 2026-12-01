import sys, json, shutil, subprocess
from common import *
sys.path.insert(0,str(REPOS['CACHED']))
from transformers import AutoTokenizer
from benchmarks.eval_tpot.data import load_mt_bench
from nanovllm.config.file_config import resolve_config
from nanovllm.expert.slot_allocation import allocate_slots_per_layer,compute_layer_demand_from_csv

assert not (ROOT/'metadata/prepared.json').exists()
tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
requests=[]
for sample in load_mt_bench(DATA):
    ids=tok.encode(sample.text)
    assert len(ids)+512+16<=CONTEXT
    requests.append(dict(request_id=sample.sample_id,rendered_prompt=sample.text,prompt_token_ids=ids,
                         source_index=sample.source_index,metadata=sample.metadata))
assert len(requests)==80
write(ROOT/'metadata/requests.json',requests)
shutil.copy2(DATA,ROOT/'metadata/requests.original.jsonl')
warm='User: Explain how expert caching reduces inference latency.\nAssistant:'
write(ROOT/'metadata/warmup.json',dict(rendered_prompt=warm,prompt_token_ids=tok.encode(warm)))
values,res,hf=resolve_config(str(MODEL),'auto')
assert values['predictive_segment_direct_active_mode']=='all' and values['prefetch_staging_slots_per_layer']==0
write(ROOT/'metadata/cached_auto_values.json',values)
write(ROOT/'metadata/cached_auto_resolution.json',res.as_dict())
demand=compute_layer_demand_from_csv(str(REPOS['CACHED']/values['heterogeneous_slot_profile_csv']))
allocs={}
for n in range(8,49):
    a=allocate_slots_per_layer(demand,n*48,128,values['heterogeneous_slot_buckets'],values['heterogeneous_slot_max_bucket_ratio'])
    allocs[n]=dict(slots=a,total=sum(a),weight_bytes=sum(a)*9437184,ratio=sum(a)/6144)
write(ROOT/'metadata/slot_candidates.json',allocs)
for name,repo in REPOS.items():
    src=HOME/'MoE-SpAc' if name=='MoE-SpAc' else repo
    paths=subprocess.check_output(['git','-C',str(src),'ls-files','-z']).decode().split('\0')
    hashes={p:file_hash(src/p) for p in paths if p and (src/p).is_file() and Path(p).suffix in ('.py','.c','.h','.cpp','.cu','.cuh','.toml','.yaml')}
    write(ROOT/'metadata'/f'{name}_original_source_hashes.json',hashes)
write(ROOT/'metadata/prepared.json',dict(dataset_sha256=file_hash(DATA),requests=80,budgets_gib=[12,15,18,21],
    context=CONTEXT,output_budget=512,temperature=0,ignore_eos=False,seed=SEED,threads=16,cpu_affinity='32-63',gpu=1,
    expert_bytes=9437184,total_experts=6144,target_kv_bytes=CONTEXT*2*48*4*128*2,
    draft_kv_bytes=CONTEXT*2*36*8*128*2,primary_metric='arithmetic mean of per-request native TPOT',
    formal_runs=720,kt_repeated_across_budgets=False,prompt_format='unchanged legacy MT-Bench User:/Assistant: first-turn format'))
print('Prepared',len(requests),'requests; longest',max(len(r['prompt_token_ids']) for r in requests),flush=True)
