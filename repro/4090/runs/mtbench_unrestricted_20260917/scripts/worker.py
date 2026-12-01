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
    r=dict(system=a.system,request_id=request['request_id'],hbm_budget_gib=None,memory_policy="physical_gpu_only",max_new_tokens=512,seed=SEED,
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
    v.update(max_model_len=CONTEXT,max_num_batched_tokens=16384,max_num_seqs=1,dist_port=59530,
             heterogeneous_slots_per_layer=a.slots,cpu_expert_execution_enabled=True,gpu_memory_utilization=a.util)
    write(a.out/'requested_config.json',v);reset_runtime_seed(SEED)
    llm=LLM(str(MODEL),config='generic',**v)
    cfg={f.name:getattr(llm.config,f.name) for f in dataclasses.fields(llm.config)}
    write(a.out/'resolved_config.json',cfg)
    alloc=json.loads((ROOT/'metadata/slot_candidates.json').read_text())[str(a.slots)]
    actual_slots=[llm.model_runner.layer_caches[i].num_slots for i in sorted(llm.model_runner.layer_caches)]
    assert actual_slots==alloc['slots'], 'Runtime cache capacities differ from calculated allocation'
    alloc['runtime_verified']=True
    write(a.out/'actual_cache_allocation.json',alloc)
    write(a.out/'capacity.json',dict(available_blocks=llm.config.num_kvcache_blocks,required_blocks=4,block_bytes=llm.config.kvcache_block_bytes,**memory(torch)))
    assert llm.config.num_kvcache_blocks>=4,'Insufficient KV cache capacity'
    m.phase='warmup'
    warmup_llm(llm,temperature=0,prompt='Warmup request for verify layer profile.',warmup_verify_buckets=True)
    write(a.out/'warmup_memory.json',memory(torch))
    for req in requests:
        out=a.out/req['request_id'];out.mkdir(exist_ok=True);m.phase=req['request_id']
        reset_runtime_seed(SEED);llm.get_profile(reset=True)
        write(out/'prompt_token_ids.json',req['prompt_token_ids'])
        r=run_prompt_generate(llm,req['prompt_token_ids'],temperature=0,top_k=0,top_p=1,max_tokens=512,ignore_eos=False,eos_token_id=llm.config.eos,max_model_len=CONTEXT)
        write(out/'native.json',r);write(out/'profile.json',llm.get_profile(reset=False))
        ids=r['generated_token_ids'];(out/'output.txt').write_text(llm.tokenizer.decode(ids,skip_special_tokens=True))
        stop=next((i for i,t in enumerate(ids) if t==llm.config.eos),None);n=r['generated_output_tokens']
        save(a,req,dict(generated_tokens=n,tpot_ms=r['tpot_ms'] if n>1 else None,decode_time_ms=r['decode_sec']*1000,decode_token_count=n-1,
            metric_definition='native step wall decode / (N-1)',finish_reason=r['stopped_by'],post_eos_tokens=n-stop-1 if stop is not None else 0,
            actual_input_verified=True,config_sha256=digest(v),kv_blocks=llm.config.num_kvcache_blocks),m)
    write(a.out/'end_memory.json',memory(torch));m.phase='shutdown';llm.exit()

def kt(a,requests,m):
    b=module('kt_bench',REPOS['KTransformers']/'sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_dataset_tpot.py')
    argv=sys.argv;sys.argv=['kt_bench'];args=b.parse_args();sys.argv=argv
    args.max_new_tokens=512;args.max_context_length=CONTEXT;args.sample=False;args.temperature=0;args.top_k=0;args.top_p=1
    args.prompt_format='raw';args.seed=SEED;args.cpu_affinity='32-63';args.threads_env=args.cpu_infer_threads=16
    b.apply_cpu_affinity(args.cpu_affinity);b.configure_thread_env(16)
    runner=b.Qwen3CpuExpertsRunner(args);runner.load();write(a.out/'resolved_config.json',vars(args))
    m.phase='warmup';args.max_new_tokens=4;runner.generate(json.loads((ROOT/'metadata/warmup.json').read_text())['rendered_prompt'],SEED);args.max_new_tokens=512
    for req in requests:
        m.phase=req['request_id'];out=a.out/req['request_id'];out.mkdir(exist_ok=True)
        ids,_=runner.build_input_ids(req['rendered_prompt']);assert ids.tolist()[0]==req['prompt_token_ids']
        write(out/'prompt_token_ids.json',ids.tolist()[0]);r=runner.generate(req['rendered_prompt'],SEED)
        write(out/'native.json',r);(out/'output.txt').write_text(r['output_text']);n=r['generated_tokens']
        save(a,req,dict(generated_tokens=n,tpot_ms=r['decode_tpot_including_capture_ms'],decode_time_ms=sum(r['decode_times_s'])*1000,
             decode_token_count=n-1,metric_definition='native including-capture step time / (N-1)',finish_reason='eos' if r['stopped_on_eos'] else 'length',
             actual_input_verified=True,config_sha256=digest(vars(args)),kv_policy='native prompt length + output budget + 8'),m)
    write(a.out/'end_memory.json',memory(runner.torch))

def spac(a,requests,m):
    b=module('spac_bench',HOME/'MoE-SpAc/scripts/bench_speculative_tpot.py')
    sys.path.insert(0,str(HOME/'MoE-SpAc/gguf-py'))
    from gguf import GGUFReader
    reader=GGUFReader(a.gguf)
    cache_tensors=[t for t in reader.tensors if 'prefetch' in t.name]
    assert len(cache_tensors)==3 and all(int(t.shape[2])==a.slots for t in cache_tensors)
    cache_bytes=sum(t.n_bytes for t in cache_tensors)
    assert cache_bytes==a.slots*9437184
    write(a.out/'actual_cache_allocation.json',dict(slots=a.slots,ratio=a.slots/6144,bytes=cache_bytes,
        tensors=[dict(name=t.name,shape=t.shape.tolist(),bytes=t.n_bytes) for t in cache_tensors],gguf_shape_verified=True))
    del cache_tensors,reader
    checks=json.loads((ROOT/'metadata/spac_tokenizer_verification.json').read_text())
    write(a.out/'resolved_config.json',dict(slots=a.slots,ratio=a.slots/6144,model=a.gguf,context=CONTEXT,
          binary=str(REPOS['MoE-SpAc']/'build/bin/llama-speculative'),binary_sha256=file_hash(REPOS['MoE-SpAc']/'build/bin/llama-speculative')))
    for req in requests:
        assert checks[req['request_id']]==req['prompt_token_ids']
        m.phase=req['request_id'];out=a.out/req['request_id'];out.mkdir(exist_ok=True)
        command=[str(REPOS['MoE-SpAc']/'build/bin/llama-speculative'),'-m',a.gguf,'-md','/data1/models/Qwen3-4B-Q8_0.gguf',
                 '-p',req['rendered_prompt'],'--no-escape','-ot',r'\.ffn_(up|down|gate)_exps=CPU','-n','512','-c',str(CONTEXT),'-cd',str(CONTEXT),
                 '-s',str(SEED),'--draft','8','--temp','0','--top-k','0','--top-p','1','-t','16','-tb','16','-td','16','-tbd','16','--log-colors','off']
        write(out/'command.json',command)
        with (out/'engine.log').open('w') as f:p=subprocess.run(command,cwd=REPOS['MoE-SpAc'],env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT)
        log=(out/'engine.log').read_text(errors='replace');r=b.parse_metrics(log);write(out/'native.json',r)
        if p.returncode or r.get('decoded_tokens') is None:raise RuntimeError(f'MoE-SpAc exit={p.returncode}: '+log[-6000:])
        match=re.search(r'encoded\s+(\d+)\s+tokens\s+in',log);assert match and int(match.group(1))==len(req['prompt_token_ids'])
        write(out/'prompt_token_ids.json',checks[req['request_id']]);start=log.find(req['rendered_prompt']);end=log.rfind('encoded ')
        if start>=0 and end>start:(out/'output.txt').write_text(log[start+len(req['rendered_prompt']):end].rstrip('\n'))
        n=r['decoded_tokens'];save(a,req,dict(generated_tokens=n,tpot_ms=r['decode_tpot_ms'],decode_time_ms=r['decode_seconds']*1000,
              decode_token_count=n,metric_definition='native decode interval / N',finish_reason='native_unspecified',actual_input_verified=True,
              config_sha256=digest(command)),m)

def main():
    p=argparse.ArgumentParser();p.add_argument('--system',required=True);p.add_argument('--hbm',type=int,default=0)
    p.add_argument('--slots',type=int,default=0);p.add_argument('--util',type=float,default=.5);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--requests',default='all');p.add_argument('--gguf');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,set(range(32,64)));os.chdir(REPOS[a.system]);sys.path.insert(0,str(REPOS[a.system]))
    requests=json.loads((ROOT/'metadata/requests.json').read_text())
    if a.requests!='all':requests=[r for r in requests if r['request_id'] in a.requests.split(',')]
    assert requests
    write(a.out/'job.json',vars(a));m=Monitor(a.out)
    try:
        {'CACHED':cached,'KTransformers':kt,'MoE-SpAc':spac}[a.system](a,requests,m)
        write(a.out/'complete.json',dict(ok=True,requests=len(requests),finished_at=time.time()))
    except Exception:
        error=traceback.format_exc();(a.out/'error.txt').write_text(error);print(error,flush=True)
        write(a.out/'complete.json',dict(ok=False,error=error));raise
    finally:m.finish()

if __name__=='__main__':main()
