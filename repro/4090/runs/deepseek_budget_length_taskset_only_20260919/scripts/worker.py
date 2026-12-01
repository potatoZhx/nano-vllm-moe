"""Experiment-local workers: do not change the frameworks' public APIs."""
import argparse,dataclasses,re,subprocess,time,traceback
from common import *
from monitor import Monitor

def verify_affinity(a,stage):
    rows=[]
    for path in Path('/proc/self/task').glob('*/status'):
        try:
            fields={k:v.strip() for k,v in (line.split(':',1) for line in path.read_text().splitlines() if ':' in line)}
            allowed=os.sched_getaffinity(int(path.parent.name))
            rows.append(dict(tid=path.parent.name,name=fields['Name'],cpus=sorted(allowed)))
        except ProcessLookupError:continue
    write(a.out/f'thread_affinity_{stage}.json',rows)
    assert all(set(x['cpus'])<=set(range(32,64)) for x in rows),'Native thread escaped CPU affinity 32-63'

def cached(a,requests,m):
    import torch
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import warmup_llm,reset_runtime_seed
    v=json.loads((ROOT/'metadata/cached_auto_values.json').read_text())
    v.update(max_model_len=a.context,max_num_batched_tokens=16384,max_num_seqs=1,dist_port=59731,
             heterogeneous_slots_per_layer=a.slots//26,cpu_expert_execution_enabled=True,gpu_memory_utilization=.99)
    assert a.slots%26==0 and 0<a.slots<=1092
    blocks=25 if a.experiment=='hbm' else 34
    original=model_runner._kv_cache_block_budget
    def cap(*args,**kw):
        usable,raw,reserved=original(*args,**kw);return min(usable,blocks),raw,reserved
    model_runner._kv_cache_block_budget=cap
    write(a.out/'requested_config.json',v);reset_runtime_seed(SEED)
    llm=LLM(str(MODEL),config='generic',**v)
    verify_affinity(a,'after_load')
    write(a.out/'resolved_config.json',{f.name:getattr(llm.config,f.name) for f in dataclasses.fields(llm.config)})
    slots=[c.num_slots for _,c in sorted(llm.model_runner.layer_caches.items())]
    write(a.out/'actual_cache_allocation.json',dict(slots=slots,total=sum(slots),ratio=sum(slots)/1664,kv_blocks=llm.config.num_kvcache_blocks))
    assert len(slots)==26 and slots==[a.slots//26]*26
    if llm.config.num_kvcache_blocks<blocks:raise RuntimeError(f'Insufficient KV cache capacity: {llm.config.num_kvcache_blocks} < {blocks}')
    assert llm.config.num_kvcache_blocks==blocks
    assert llm.config.kt_num_threads==16
    temp=.8 if a.experiment=='hbm' else 0
    topk=40 if temp else 0;topp=.95 if temp else 1
    m.phase='warmup';warmup_llm(llm,temperature=temp,top_k=topk,top_p=topp,prompt='Warmup request for verify layer profile.',warmup_verify_buckets=True)
    for req in requests:
        d=a.out/req['request_id'];d.mkdir(exist_ok=True);m.phase='inference:'+req['request_id']
        seed=SEED+req['source_index'] if a.experiment=='hbm' else SEED
        reset_runtime_seed(seed);llm.get_profile(reset=True)
        r=run_prompt_generate(llm,req['cached_ids'],temperature=temp,top_k=topk,top_p=topp,max_tokens=a.output,ignore_eos=False,eos_token_id=llm.config.eos,max_model_len=a.context)
        write(d/'native.json',r);write(d/'profile.json',llm.get_profile(reset=False))
        ids=r['generated_token_ids'];write(d/'output_token_ids.json',ids);(d/'output.txt').write_text(llm.tokenizer.decode(ids,skip_special_tokens=True))
        n=len(ids)
        save(a,req,m,dict(generated_tokens=n,tpot_ms=r['tpot_ms'] if n>1 else None,decode_time_ms=r['decode_sec']*1000,decode_token_count=n-1,metric_definition='decode/(N-1)',finish_reason=r['stopped_by'],output_token_ids_available=True,seed=seed,temperature=temp,top_k=topk,top_p=topp,input_tokens=len(req['cached_ids']),kv_blocks=blocks))
    llm.exit()

def kt(a,requests,m):
    b=module('deepseek_adapter',REPOS['KTransformers']/'sosp25-ae/ktransformers-utils/bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py')
    argv=sys.argv;sys.argv=['kt'];args=b.shared.parse_args();sys.argv=argv
    args.model_path=MODEL;args.rule_path=b.DEFAULT_RULE_PATH
    args.max_new_tokens=a.output;args.max_context_length=a.context
    args.sample=a.experiment=='hbm';args.temperature=.6 if args.sample else 0
    args.top_k=20 if args.sample else 0;args.top_p=.95 if args.sample else 1
    args.seed=123 if args.sample else SEED;args.prompt_format='raw';args.cpu_affinity='32-63'
    args.threads_env=args.cpu_infer_threads=16
    b.shared.configure_thread_env(16)
    # The native TP llamafile output buffer is fixed to group_max_len=1024.
    # Only the synthetic long-prefill validation exceeds that limit; formal
    # prompts stay on the unmodified adapter/operator path.
    if getattr(a,'probe',False):
        import torch
        from ktransformers.operators.experts import KExpertsCPU
        native_forward=KExpertsCPU.forward
        def bounded_probe_forward(self,x,ids,weights,bsz_tensor=None,cuda_graph_idx=0):
            if x.shape[0]<=1024:
                return native_forward(self,x,ids,weights,bsz_tensor,cuda_graph_idx)
            assert self.backend=='llamafile'
            outputs=[]
            for start in range(0,x.shape[0],1024):
                end=min(start+1024,x.shape[0])
                count=torch.tensor([end-start],dtype=torch.int32,device=x.device)
                outputs.append(native_forward(self,x[start:end],ids[start:end],weights[start:end],count,cuda_graph_idx))
            return torch.cat(outputs,dim=0)
        KExpertsCPU.forward=bounded_probe_forward
        write(a.out/'validation_compatibility.json',dict(scope='synthetic long-prefill validation only',max_expert_batch=1024,reason='native TP CPU output buffer has group_max_len=1024; tokenwise experts split to avoid overflow',formal_path_unchanged=True))
    else:
        assert max(len(r.get('kt_ids',[100000]+r['raw_ids'])) for r in requests)<=1024
    runner=b.DeepSeekV2LiteCpuExpertsRunner(args);runner.load();verify_affinity(a,'after_load')
    write(a.out/'resolved_config.json',vars(args))
    write(a.out/'actual_cache_allocation.json',dict(total=0,ratio=0,cpu_experts=True))
    m.phase='warmup';args.max_new_tokens=4;runner.generate('Explain how a database index works.',args.seed);args.max_new_tokens=a.output
    for req in requests:
        d=a.out/req['request_id'];d.mkdir(exist_ok=True);m.phase='inference:'+req['request_id']
        ids,info=runner.build_input_ids(req['raw_prompt']);assert ids.tolist()[0]==req.get('kt_ids',[100000]+req['raw_ids']) and not info['prompt_truncated']
        r=runner.generate(req['raw_prompt'],args.seed);write(d/'native.json',r);(d/'output.txt').write_text(r['output_text'])
        n=r['generated_tokens']
        primary=r['decode_tpot_ms'] if a.experiment=='hbm' else r['decode_tpot_including_capture_ms']
        primary_times=r['graph_replay_times_s'] if a.experiment=='hbm' and r['graph_replay_times_s'] else r['decode_times_s']
        save(a,req,m,dict(generated_tokens=n,tpot_ms=primary,decode_time_ms=sum(primary_times)*1000,decode_token_count=len(primary_times),including_capture_decode_time_ms=sum(r['decode_times_s'])*1000,including_capture_decode_token_count=len(r['decode_times_s']),graph_replay_decode_time_ms=sum(r['graph_replay_times_s'])*1000,graph_replay_decode_token_count=len(r['graph_replay_times_s']),metric_definition=r['decode_tpot_source'] if a.experiment=='hbm' else 'including_capture/(N-1)',including_capture_tpot_ms=r['decode_tpot_including_capture_ms'],graph_replay_only_tpot_ms=r['decode_tpot_graph_replay_only_ms'],finish_reason='eos' if r['stopped_on_eos'] else 'length',output_token_ids_available=False,seed=args.seed,temperature=args.temperature,top_k=args.top_k,top_p=args.top_p,input_tokens=len(ids.tolist()[0]),kv_policy='native prompt + output budget + 8'))

def spac(a,requests,m):
    b=module('spac_metrics',REPOS['MoE-SpAc']/'scripts/bench_speculative_tpot.py')
    sys.path.insert(0,str(REPOS['MoE-SpAc']/'gguf-py'))
    from gguf import GGUFReader
    reader=GGUFReader(a.gguf);cache=[t for t in reader.tensors if 'prefetch' in t.name]
    assert (len(cache)==3 and all(int(t.shape[2])==a.slots for t in cache)) if a.slots else not cache
    assert sum(t.n_bytes for t in cache)==a.slots*EXPERT_BYTES
    write(a.out/'actual_cache_allocation.json',dict(total=a.slots,ratio=a.slots/1664,bytes=sum(t.n_bytes for t in cache),tensors=[dict(name=t.name,shape=t.shape.tolist()) for t in cache]))
    del cache,reader
    temp=.8 if a.experiment=='hbm' else 0;seed=8 if a.experiment=='hbm' else SEED
    for req in requests:
        d=a.out/req['request_id'];d.mkdir(exist_ok=True);m.phase='load:'+req['request_id']
        env=os.environ.copy();env['CUDA_VISIBLE_DEVICES']=''
        check=subprocess.run([str(BINARY.parent/'llama-tokenize'),'-m',a.gguf,'--ids','--log-disable','-p',req['raw_prompt']],env=env,capture_output=True,text=True,check=True)
        spac_ids=json.loads(check.stdout)
        assert spac_ids==req.get('spac_ids',[100000]+req['raw_ids'])
        cmd=['taskset','-c','32-63',str(BINARY),'-m',a.gguf,'-md',str(DRAFTER),'-p',req['raw_prompt'],'--no-escape','-ot',r'\.ffn_(up|down|gate)_exps=CPU','-n',str(a.output),'-c',str(a.context),'-cd',str(a.context),'-s',str(seed),'--draft','8','--temp',str(temp),'--top-k',str(40 if temp else 0),'--top-p',str(.95 if temp else 1),'--min-p',str(.05 if temp else 0),'--log-colors','off']
        assert not any(k in cmd for k in ('-t','-tb','-td','-tbd'))
        write(d/'command.json',cmd)
        native_env=os.environ.copy()
        if a.slots==0:
            native_env['MOE_SPAC_ZERO_CACHE']='1'
            native_env['LD_LIBRARY_PATH']=str(ROOT/'zero-cache-lib')+':'+str(BINARY.parent)
            write(d/'zero_cache_runtime.json',dict(library=str(ROOT/'zero-cache-lib/libggml-cpu.so'),sha256=file_hash(ROOT/'zero-cache-lib/libggml-cpu.so'),linkage=subprocess.check_output(['ldd',str(BINARY)],env=native_env,text=True)))
        affinity_phases=set()
        with (d/'engine.log').open('w') as f:
            proc=subprocess.Popen(cmd,cwd=REPOS['MoE-SpAc'],env=native_env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            write(d/'native_initial_affinity.json',dict(pid=proc.pid,cpus=sorted(os.sched_getaffinity(proc.pid))))
            for line in proc.stdout:
                f.write(line);f.flush()
                if m.phase not in affinity_phases:
                    affinity_phases.add(m.phase)
                    threads=[]
                    for thread in Path(f'/proc/{proc.pid}/task').glob('*'):
                        try: threads.append(dict(tid=int(thread.name),cpus=sorted(os.sched_getaffinity(int(thread.name)))))
                        except ProcessLookupError: pass
                    if threads:
                        assert all(set(t['cpus'])<=set(range(32,64)) for t in threads)
                        write(d/('native_thread_affinity_'+m.phase.split(':')[0]+'.json'),dict(phase=m.phase,observed_thread_count=len(threads),threads=threads))
                if 'warmup' in line.lower():m.phase='warmup:'+req['request_id']
                if 'system_info:' in line or 'sampling:' in line or '<｜begin▁of▁sentence｜>' in line and not line.startswith(('llama_', 'print_info', 'common_')):m.phase='inference:'+req['request_id']
            rc=proc.wait()
        log=(d/'engine.log').read_text(errors='replace');r=b.parse_metrics(log);write(d/'native.json',r)
        if rc or r.get('decoded_tokens') is None:raise RuntimeError(f'MoE-SpAc exit={rc}: '+log[-10000:])
        write(d/'native_thread_configuration.json',dict(native_thread_flags_omitted=True,taskset_cpus='32-63',resolved_parser_defaults=json.loads((ROOT/'metadata/native_thread_defaults.json').read_text())['resolved'],configured_counts_source='native defaults; unavailable if native log has no n_threads field; observed process threads saved separately',native_log_lines=[line for line in log.splitlines() if 'n_threads' in line or 'system_info:' in line]))
        counts=re.findall(r'n_ctx\s+=\s+(\d+)',log)
        assert len(counts)>=2 and all(int(x)==a.context for x in counts),counts
        match=re.search(r'encoded\s+(\d+)\s+tokens\s+in',log);assert match and int(match.group(1))==len(spac_ids)
        n=r['decoded_tokens']
        save(a,req,m,dict(generated_tokens=n,tpot_ms=r['decode_tpot_ms'],decode_time_ms=r['decode_seconds']*1000,decode_token_count=n,metric_definition='native decode/N',finish_reason='native_unspecified',output_token_ids_available=False,seed=seed,temperature=temp,top_k=40 if temp else 0,top_p=.95 if temp else 1,min_p=.05 if temp else 0,input_tokens=len(spac_ids),actual_contexts=[int(x) for x in counts],config_sha256=digest(cmd)))

def save(a,req,m,r):
    row=dict(system=a.system,experiment=a.experiment,phase=a.phase,hbm_budget_gib=a.hbm,max_new_tokens=a.output,request_id=req['request_id'],status='ok',expert_cache_slots=a.slots,expert_cache_ratio=a.slots/1664,context=a.context,ignore_eos=False,actual_input_verified=True,**r)
    row.update(reached_cap=row['generated_tokens']>=a.output,exceeded_cap=row['generated_tokens']>a.output,request_sampled_peak_bytes=max((v for k,v in m.peaks.items() if k.endswith(':'+req['request_id'])),default=m.used()))
    write(a.out/req['request_id']/'prompt_token_ids.json',req['cached_ids'] if a.system=='CACHED' else req.get('spac_ids',req['raw_ids']) if a.system=='MoE-SpAc' else req.get('kt_ids',[100000]+req['raw_ids']))
    write(a.out/req['request_id']/'result.json',row)
    print('REQUEST',req['request_id'],row['generated_tokens'],row['tpot_ms'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);x=p.parse_args();a=argparse.Namespace(**json.loads(x.job.read_text()));a.out=Path(a.out);a.out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).read_text();snapshot=ROOT/'metadata/worker_versions'/(file_hash(__file__)+'.py');snapshot.parent.mkdir(exist_ok=True);snapshot.write_text(source)
    os.sched_setaffinity(0,set(range(32,64)));os.chdir(REPOS[a.system]);sys.path.insert(0,str(REPOS[a.system]))
    reqs=json.loads((ROOT/'metadata'/f'{a.experiment}_requests.json').read_text())
    if a.requests!='all':reqs=[r for r in reqs if r['request_id'] in a.requests]
    if getattr(a,'probe',False):
        # A completed 8192-token calibration already exercises positions near the
        # full window. Validate that measured evidence without inventing a second run.
        prior=ROOT/'calibration/length'/a.system/'B24'/f'slots_{a.slots}'
        evidence=[x for x in prior.glob('*/result.json') if json.loads(x.read_text()).get('generated_tokens',0)>=8192]
        if evidence:
            r=json.loads(evidence[0].read_text())
            assert r['context']==8704 and r['actual_input_verified'] and r['expert_cache_slots']==a.slots
            assert r['input_tokens']+r['generated_tokens']<=8704
            if a.system=='CACHED':
                assert r['kv_blocks']==34
                assert len(json.loads((evidence[0].parent/'output_token_ids.json').read_text()))==r['generated_tokens']
            if a.system=='MoE-SpAc':assert r['actual_contexts']==[8704,8704]
            write(a.out/'validation.json',dict(mode='audit of actual long-decode calibration; no new timing sample',source=str(evidence[0]),total_sequence_tokens=r['input_tokens']+r['generated_tokens'],configuration_verified=True))
            write(a.out/'gpu_memory_summary.json',dict(**json.loads((prior/'gpu_memory_summary.json').read_text()),source_reference=str(prior),reused_calibration_evidence=True))
            write(a.out/'complete.json',dict(ok=True,requests=0,validated_prior_requests=1,mode='reused long-decode evidence'))
            return
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(str(MODEL),trust_remote_code=True,local_files_only=True)
        # Native speculative executable submits the prompt in one batch (default 2048).
        # Its preceding 8192-token decode calibration verifies positions near 8704.
        prompt='A database stores records and supports queries. '*(180 if a.system=='MoE-SpAc' else 700)
        ids=tok.encode(prompt,add_special_tokens=False);assert (1000<len(ids)<2048) if a.system=='MoE-SpAc' else (5000<len(ids)<8000)
        reqs=[dict(request_id='long_context_probe',source_index=0,cached_prompt=prompt,raw_prompt=prompt,cached_ids=ids,raw_ids=ids)]
    assert reqs
    write(a.out/'environment.json',dict(python=sys.executable,cpu_affinity=sorted(os.sched_getaffinity(0)),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),thread_env={k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},worker_hash=file_hash(__file__),ld_preload=os.getenv('LD_PRELOAD'),affinity_guard_sha256=file_hash(ROOT/'affinity_guard.so')))
    m=Monitor(a.out)
    try:
        {'CACHED':cached,'KTransformers':kt,'MoE-SpAc':spac}[a.system](a,reqs,m)
        verify_affinity(a,'end')
        write(a.out/'complete.json',dict(ok=True,requests=len(reqs),finished_at=time.time()))
    except Exception:
        err=traceback.format_exc();(a.out/'error.txt').write_text(err)
        oom=any(x in err.lower() for x in ('out of memory','failed to allocate','insufficient kv','cuda_error_out_of_memory'))
        write(a.out/'complete.json',dict(ok=False,status='cuda_oom' if oom else 'error',error=err));print(err,flush=True)
    finally:m.finish()
if __name__=='__main__':main()
