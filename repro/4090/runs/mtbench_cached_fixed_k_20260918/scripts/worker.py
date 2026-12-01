import argparse,dataclasses,ctypes,threading,time,subprocess,traceback,re
from common import *

class Monitor:
    class Info(ctypes.Structure):
        _fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
    def __init__(self,out):
        self.lib=ctypes.CDLL('libnvidia-ml.so.1');assert self.lib.nvmlInit_v2()==0
        self.h=ctypes.c_void_p();assert self.lib.nvmlDeviceGetHandleByIndex_v2(1,ctypes.byref(self.h))==0
        self.phase='load';self.peaks={};self.stop=threading.Event();self.out=out
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def used(self):
        x=self.Info();assert self.lib.nvmlDeviceGetMemoryInfo(self.h,ctypes.byref(x))==0
        return x.used
    def run(self):
        with (self.out/'gpu_memory.jsonl').open('w') as f:
            while not self.stop.is_set():
                phase=self.phase;used=self.used();self.peaks[phase]=max(used,self.peaks.get(phase,0))
                f.write(json.dumps(dict(timestamp=time.time(),phase=phase,used_bytes=used))+'\n');f.flush()
                self.stop.wait(.5)
    def finish(self):
        self.stop.set();self.thread.join();write(self.out/'gpu_memory_summary.json',dict(peaks=self.peaks,peak_bytes=max(self.peaks.values(),default=0),sample_interval_s=.5))

def memory(torch):
    free,total=torch.cuda.mem_get_info()
    return dict(free_bytes=free,total_bytes=total,allocated_bytes=torch.cuda.memory_allocated(),reserved_bytes=torch.cuda.memory_reserved(),
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())

def save(a,request,result,monitor):
    r=dict(system=a.system,request_id=request['request_id'],hbm_budget_gib=a.hbm,fixed_k=a.k,memory_policy="legacy_budget_scaled",max_new_tokens=512,seed=(SEED+request["source_index"] if a.system=="CACHED" else 8),temperature=.8,top_k=40,top_p=.95,ignore_eos=False,
           input_tokens=len(request['prompt_token_ids']),status='ok',**result)
    r.update(expert_cache_slots=a.slots*48 if a.system=='CACHED' else a.slots if a.system=='MoE-SpAc' else 0)
    r['expert_cache_ratio']=r['expert_cache_slots']/6144
    r['expert_cache_bytes']=r['expert_cache_slots']*9437184
    r['request_sampled_peak_bytes']=monitor.peaks.get(request['request_id'],monitor.used())
    write(a.out/request['request_id']/'result.json',r)
    print('REQUEST',request['request_id'],r['generated_tokens'],r['tpot_ms'],flush=True)

def cached(a,requests,m):
    import torch
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import warmup_llm,reset_runtime_seed
    v=json.loads((ROOT/'metadata/cached_auto_values.json').read_text())
    v.update(max_draft_tokens=a.k,draft_stop_policy='none',acceptance_predictor_enabled=False,
             draft_tpot_stop_rule='first_increase',draft_tpot_model_free_route_cost_mode='shadow',max_model_len=CONTEXT,max_num_batched_tokens=16384,max_num_seqs=1,dist_port=59630,
             heterogeneous_slots_per_layer=a.slots,cpu_expert_execution_enabled=True,gpu_memory_utilization=a.util)
    write(a.out/'requested_config.json',v);reset_runtime_seed(SEED)
    from nanovllm.engine import model_runner
    original_budget=model_runner._kv_cache_block_budget
    def capped_budget(*args,**kwargs):
        usable,raw,reserved=original_budget(*args,**kwargs)
        return min(usable,25),raw,reserved
    model_runner._kv_cache_block_budget=capped_budget
    llm=LLM(str(MODEL),config='generic',**v)
    cfg={f.name:getattr(llm.config,f.name) for f in dataclasses.fields(llm.config)}
    write(a.out/'resolved_config.json',cfg)
    alloc=json.loads((ROOT/'metadata/slot_candidates.json').read_text())[str(a.slots)]
    actual_slots=[llm.model_runner.layer_caches[i].num_slots for i in sorted(llm.model_runner.layer_caches)]
    assert actual_slots==alloc['slots'], 'Runtime cache capacities differ from calculated allocation'
    alloc['runtime_verified']=True
    write(a.out/'actual_cache_allocation.json',alloc)
    write(a.out/'capacity.json',dict(available_blocks=llm.config.num_kvcache_blocks,required_blocks=25,block_bytes=llm.config.kvcache_block_bytes,**memory(torch)))
    assert llm.config.num_kvcache_blocks==25,'Insufficient KV cache capacity'
    m.phase='warmup'
    warmup_llm(llm,temperature=.8,top_k=40,top_p=.95,prompt='Warmup request for verify layer profile.',warmup_verify_buckets=True)
    write(a.out/'warmup_memory.json',memory(torch))
    if a.startup_only:
        llm.exit();return
    for req in requests:
        out=a.out/req['request_id'];out.mkdir(exist_ok=True);m.phase=req['request_id']
        reset_runtime_seed(SEED+req["source_index"]);llm.get_profile(reset=True)
        write(out/'prompt_token_ids.json',req['prompt_token_ids'])
        r=run_prompt_generate(llm,req['prompt_token_ids'],temperature=.8,top_k=40,top_p=.95,max_tokens=512,ignore_eos=False,eos_token_id=llm.config.eos,max_model_len=CONTEXT)
        write(out/'native.json',r)
        profile=llm.get_profile(reset=False);write(out/'profile.json',profile)
        traces=profile['spec_step_traces'];assert traces
        drafts=[]
        for t in traces:
            assert t['draft_stop_policy']=='none' and len(t['sequences'])==1
            seq=t['sequences'][0];expected=min(a.k,max(0,seq['remaining_before']-1))
            assert t['draft_steps_actual']==t['draft_steps']==seq['drafted_tokens']==expected,(t,expected)
            drafts.append(dict(step=t['step_index'],remaining=seq['remaining_before'],drafted=t['draft_steps_actual'],expected=expected))
        write(out/'draft_lengths.json',drafts)
        ids=r['generated_token_ids'];(out/'output.txt').write_text(llm.tokenizer.decode(ids,skip_special_tokens=True))
        stop=next((i for i,t in enumerate(ids) if t==llm.config.eos),None);n=r['generated_output_tokens']
        save(a,req,dict(generated_tokens=n,tpot_ms=r['tpot_ms'] if n>1 else None,decode_time_ms=r['decode_sec']*1000,decode_token_count=n-1,
            metric_definition='native step wall decode / (N-1)',finish_reason=r['stopped_by'],post_eos_tokens=n-stop-1 if stop is not None else 0,
            actual_input_verified=True,config_sha256=digest(v),kv_blocks=llm.config.num_kvcache_blocks),m)
    write(a.out/'end_memory.json',memory(torch));m.phase='shutdown';llm.exit()

def main():
    p=argparse.ArgumentParser();p.add_argument('--system',default='CACHED',choices=['CACHED']);p.add_argument('--k',type=int,required=True,choices=[2,3,4,6,8]);p.add_argument('--startup-only',action='store_true');p.add_argument('--hbm',type=int,default=0)
    p.add_argument('--slots',type=int,default=0);p.add_argument('--util',type=float,default=.5);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--requests',default='all');p.add_argument('--gguf');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,set(range(32,64)));os.chdir(REPOS[a.system]);sys.path.insert(0,str(REPOS[a.system]))
    requests=json.loads((ROOT/'metadata'/('requests_cached.json' if a.system=='CACHED' else 'requests_spac.json')).read_text())
    if a.requests!='all':requests=[r for r in requests if r['request_id'] in a.requests.split(',')]
    assert requests
    write(a.out/'job.json',vars(a));write(a.out/'request_order.json',[r['request_id'] for r in requests]);write(a.out/'runtime_environment.json',dict(cpu_affinity=sorted(os.sched_getaffinity(0)),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),omp_num_threads=os.environ.get('OMP_NUM_THREADS')));m=Monitor(a.out)
    try:
        cached(a,requests,m)
        write(a.out/'complete.json',dict(ok=True,requests=0 if a.startup_only else len(requests),finished_at=time.time()))
    except Exception:
        error=traceback.format_exc();(a.out/'error.txt').write_text(error);print(error,flush=True)
        write(a.out/'complete.json',dict(ok=False,error=error));raise
    finally:m.finish()

if __name__=='__main__':main()
