import shutil,subprocess
from common import *
sys.path.insert(0,str(REPOS['CACHED']))
from transformers import AutoTokenizer
from benchmarks.eval_tpot.data import load_mt_bench
from nanovllm.config.file_config import resolve_config
from nanovllm.expert.slot_allocation import allocate_slots_per_layer,compute_layer_demand_from_csv
assert not (ROOT/'metadata/prepared.json').exists()
tok=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
raw={str(r['question_id']):r for r in map(json.loads,DATA.read_text().splitlines())}
cached=[];spac=[];checks={}
env=environment();env['CUDA_VISIBLE_DEVICES']=''
for sample in load_mt_bench(DATA):
    row=dict(request_id=sample.sample_id,rendered_prompt=sample.text,prompt_token_ids=tok.encode(sample.text),source_index=sample.source_index,metadata=sample.metadata)
    assert len(row['prompt_token_ids'])+528<25*256
    cached.append(row)
    prompt=raw[sample.sample_id]['turns'][0].strip()
    p=subprocess.run([str(REPOS['MoE-SpAc']/'build/bin/llama-tokenize'),'-m','/data1/models/Qwen3-30B-A3B-gguf.gguf','--ids','--no-bos','--log-disable','-p',prompt],capture_output=True,text=True,env=env,check=True)
    ids=json.loads(p.stdout);assert len(ids)+528<4096
    checks[sample.sample_id]=ids
    spac.append(dict(row,rendered_prompt=prompt,prompt_token_ids=ids))
assert len(cached)==len(spac)==80
write(ROOT/'metadata/requests_cached.json',cached);write(ROOT/'metadata/requests_spac.json',spac)
write(ROOT/'metadata/spac_tokenizer_verification.json',checks)
shutil.copy2(DATA,ROOT/'metadata/requests.original.jsonl')
values,res,hf=resolve_config(str(MODEL),'auto')
assert values['predictive_segment_direct_active_mode']=='all' and values['prefetch_staging_slots_per_layer']==0
write(ROOT/'metadata/cached_auto_values.json',values);write(ROOT/'metadata/cached_auto_resolution.json',res.as_dict())
demand=compute_layer_demand_from_csv(str(REPOS['CACHED']/values['heterogeneous_slot_profile_csv']))
allocs={}
for n in range(8,49):
    a=allocate_slots_per_layer(demand,n*48,128,values['heterogeneous_slot_buckets'],values['heterogeneous_slot_max_bucket_ratio'])
    allocs[n]=dict(slots=a,total=sum(a),weight_bytes=sum(a)*EXPERT_BYTES,ratio=sum(a)/6144)
write(ROOT/'metadata/slot_candidates.json',allocs)
for name,repo in {**REPOS,'MoE-SpAc-original':HOME/'MoE-SpAc'}.items():
    original=HOME/'MoE-SpAc' if name=='MoE-SpAc' else repo
    paths=subprocess.check_output(['git','-C',str(original),'ls-files','-z']).decode().split('\0')
    hashes={p:file_hash(repo/p) for p in paths if p and (repo/p).is_file() and Path(p).suffix in ('.py','.c','.h','.cpp','.cu','.cuh','.toml','.yaml')}
    write(ROOT/'metadata'/f'{name}_source_hashes.json',hashes)
write(ROOT/'metadata/spac_binary_hash.json',dict(path=str(REPOS['MoE-SpAc']/'build/bin/llama-speculative'),sha256=file_hash(REPOS['MoE-SpAc']/'build/bin/llama-speculative')))
old=HOME/'MoE-SpAc/bench-results/tpot-suite-rerun-20260916-155202/mt_bench/run_config.json'
shutil.copy2(old,ROOT/'metadata/spac_legacy_run_config.json')
kt=HOME/'ktransformers/benchmark_outputs/ktransformers_qwen3_cpu_experts_tpot_suite_rerun_20260916-140806'
shutil.copy2(kt/'tpot_summary.csv',ROOT/'metadata/kt_reused_summary.csv')
shutil.copy2(kt/'mt_bench/run_config.json',ROOT/'metadata/kt_reused_run_config.json')
write(ROOT/'metadata/prepared.json',dict(dataset_sha256=file_hash(DATA),requests=80,budgets_gib=BUDGETS,formal_runs=800,
    cached_context=8192,cached_kv_blocks=25,spac_context=4096,max_new_tokens=512,ignore_eos=False,
    sampling_common=dict(temperature=.8,top_k=40,top_p=.95),spac_min_p=.05,sampling_order='native, different',
    cached_seed='20260719 + original source index',spac_seed=8,cpu_affinity='32-63',threads_env=16,gpu=1,
    anchors=dict(CACHED=2016,MoE_SpAc=1106),guard_bytes=256*2**20,primary_metric='arithmetic mean of per-request native TPOT',
    ratio_policy='anchor * (budget - measured non-cache overhead - guard) / (24 GiB - measured non-cache overhead - guard), round down to slot granularity',
    ktransformers='reuse 20260916 three-dataset MT-Bench baseline, no new run'))
print('Prepared 80 prompts per system and current default snapshot',flush=True)
