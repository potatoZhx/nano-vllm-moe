import json
import shutil
import subprocess
import sys
from common import *

sys.path.insert(0, str(REPOS['CACHED']))
from transformers import AutoTokenizer
from nanovllm.config.file_config import resolve_config
from nanovllm.expert.slot_allocation import allocate_slots_per_layer, compute_layer_demand_from_csv

if (ROOT/'metadata/prepared.json').exists():
    raise SystemExit('Already prepared; refusing to replace frozen configuration')
tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
requests = [json.loads(line) for line in DATA.read_text().splitlines() if line.strip()]
requests += [dict(request_id='smoke_eos', messages=[dict(role='user',content='Reply with only the word OK.')])]
requests += [dict(request_id='warmup', messages=[dict(role='user',content='Briefly describe how a computer works.')])]
for r in requests:
    prompt = tokenizer.apply_chat_template(r['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    r.update(rendered_prompt=prompt, prompt_token_ids=ids)
write(ROOT/'metadata/requests.json', requests)
shutil.copy2(DATA, ROOT/'metadata/requests.original.jsonl')

values, resolution, hf = resolve_config(str(MODEL), 'auto')
assert values['predictive_segment_direct_active_mode'] == 'all'
assert values['prefetch_staging_slots_per_layer'] == 0
write(ROOT/'metadata/cached_auto_values.json', values)
write(ROOT/'metadata/cached_auto_resolution.json', resolution.as_dict())
demand = compute_layer_demand_from_csv(str(REPOS['CACHED']/values['heterogeneous_slot_profile_csv']))
allocs = {}
for base in range(1, values['heterogeneous_slots_per_layer']+1):
    slots = allocate_slots_per_layer(demand, base*48, 128, values['heterogeneous_slot_buckets'], values['heterogeneous_slot_max_bucket_ratio'])
    allocs[str(base)] = dict(slots=slots, total=sum(slots), weight_bytes=sum(slots)*9437184, ratio=sum(slots)/(48*128))
write(ROOT/'metadata/slot_candidates.json', allocs)
write(ROOT/'metadata/memory_theory.json',dict(expert_bytes=9437184, target_kv_block_bytes=25165824,
      target_context=CONTEXT, target_kv_required_blocks=34, target_kv_required_bytes=855638016,
      cached_default=allocs[str(values['heterogeneous_slots_per_layer'])],
      spac_cache_bytes=1024*9437184, spac_drafter_kv_estimated_bytes=CONTEXT*2*36*8*128*2,
      note='Weights/KV only; graph, workspace, non-expert weights and measured allocator overhead are additional. Direct-active all has zero deferred-private-copy reserve.'))

for name, repo in REPOS.items():
    dest=ROOT/'metadata'/name
    dest.mkdir(exist_ok=True)
    for label,args in [('commit',['rev-parse','HEAD']),('status',['status','--short']),('diff',['diff','--binary'])]:
        p=subprocess.run(['git','-C',str(repo),*args],capture_output=True,text=True)
        (dest/(label+'.txt')).write_text(p.stdout+p.stderr)
    # Track all engine and driver source bytes, including untracked local adaptations.
    paths=subprocess.check_output(['git','-C',str(repo),'ls-files','-z']).decode().split('\0')
    sources={p:file_hash(repo/p) for p in paths if p and (repo/p).is_file() and Path(p).suffix in ('.py','.cpp','.h','.cu','.cuh','.toml','.yaml')}
    write(dest/'source_hashes.json',sources)
for cmd,name in [(['nvidia-smi','-q'],'gpu.txt'),(['lscpu'],'cpu.txt'),(['nvidia-smi','topo','-m'],'topology.txt')]:
    (ROOT/'metadata'/name).write_text(subprocess.check_output(cmd,text=True))
files=list(MODEL.glob('*'))+[Path('/data1/models/Qwen3-30B-A3B-gguf.gguf'),Path('/data1/models/Qwen3-4B-Q8_0.gguf')]
write(ROOT/'metadata/model_inventory.json',[dict(path=str(p),size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns,
      sha256=file_hash(p) if p.stat().st_size<20*1024**2 else None) for p in files if p.is_file()])
write(ROOT/'metadata/prepared.json',dict(dataset_sha256=file_hash(DATA),seed=SEED,context=CONTEXT,
      gpu='GPU-8bc20170-8d8b-acf1-8538-5f5aad171841',cpu_affinity='32-63',threads=16,
      engine_source_changes=False,formal_requests=48,independent_pilot=False))
print('Prepared:', [(r['request_id'],len(r['prompt_token_ids'])) for r in requests])
