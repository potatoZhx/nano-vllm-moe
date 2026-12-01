from __future__ import annotations
import argparse, dataclasses, math, re, subprocess, traceback
from collections import Counter
from common import *

legacy = module('original_worker', BASELINE/'scripts/worker.py')

def save(a, req, monitor, result):
    n, t = result['generated_tokens'], result['tpot_ms']
    if t is not None:
        assert math.isfinite(t) and t > 0 and result['decode_token_count'] > 0
    row = dict(model=a.model, system=a.system, variant=a.variant, threads=a.threads,
        phase=a.phase, request_id=req['request_id'], source_index=req['source_index'],
        max_new_tokens=a.output, status='ok' if t is not None else 'no_decode', batch_size=1,
        expert_cache_slots=SLOTS[a.system][a.model],
        expert_cache_ratio=SLOTS[a.system][a.model]/EXPERTS[a.model],
        ignore_eos=a.variant=='three_dataset', **result)
    row.update(reached_cap=n >= a.output, exceeded_cap=n > a.output,
        request_sampled_peak_bytes=max((v for k,v in monitor.peaks.items() if k.endswith(':'+req['request_id'])), default=monitor.used()))
    write(a.out/req['request_id']/'result.json', row)
    print('REQUEST', req['request_id'], 'tokens', n, 'tpot_ms', t, flush=True)

legacy.save = save

def historical_nano(a, requests, monitor):
    os.chdir(SOURCES/'nano'); sys.path.insert(0, str(SOURCES/'nano'))
    # The historical protocol binds memory on node 0 and uses one BLAS/OMP thread.
    lib = ctypes.CDLL('libnuma.so.1', use_errno=True)
    lib.set_mempolicy.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_ulong), ctypes.c_ulong]
    mask = ctypes.c_ulong(1)
    if lib.set_mempolicy(2, ctypes.byref(mask), 64):
        raise OSError(ctypes.get_errno(), 'NUMA0 memory policy failed')
    import torch
    assert torch.get_num_threads() == 1
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed, validate_kv_cache_capacity
    values = read(ROOT/'metadata/historical_requested_config.json')
    values.update(kt_num_threads=a.threads, dist_port=59843,
        heterogeneous_slot_profile_csv=str(ROOT/'metadata/slot_profile.csv'))
    expected = read(ROOT/'metadata/historical_slots.json')
    write(a.out/'requested_config.json', dict(config='generic', overrides=values))
    original_budget = model_runner._kv_cache_block_budget
    def budget(*args, **kwargs):
        usable, raw, reserved = original_budget(*args, **kwargs)
        assert usable >= 25, f'Historical protocol needs 25 KV blocks, got {usable}'
        return 25, raw, reserved
    model_runner._kv_cache_block_budget = budget
    reset_runtime_seed(42)
    llm = LLM(str(MODELS['deepseek']), config='generic', **values)
    try:
        runner = llm.model_runner
        config = {f.name:getattr(llm.config,f.name) for f in dataclasses.fields(llm.config)}
        write(a.out/'resolved_config.json', config)
        for k,v in values.items():
            if k not in {'cpu_expert_execution_enabled','warmup_model_tokens','draft_tpot_td_ms','draft_tpot_tv_ms'}:
                assert config[k] == v, (k,config[k],v)
        assert config['num_kvcache_blocks']==25 and config['kt_num_threads']==a.threads
        slots={str(i):c.num_slots for i,c in sorted(runner.layer_caches.items())}
        assert slots==expected and sum(slots.values())==1092
        write(a.out/'cache.json',dict(slots=slots,total=1092,kv_blocks=25))
        write(a.out/'cost_calibration.json',llm.cost_calibration)
        legacy.audit_threads(a,'after_load')
        write(a.out/'dependencies.json',dict(python=sys.version,torch=torch.__version__,cuda=torch.version.cuda,
            torch_num_threads=torch.get_num_threads(),torch_interop_threads=torch.get_num_interop_threads(),
            memory_policy='MPOL_BIND node0',native_extensions={p:sha(p) for p in sorted({
                line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                if line.split()[-1].startswith('/') and 'kt_kernel' in line.split()[-1]})}))
        monitor.phase='warmup'
        names=('_replay_standard_graph','_replay_draft_graph','_run_verify_with_kt_hybrid_graph','_run_verify_with_kt_hybrid_segment_graph')
        calls=Counter();originals={name:getattr(runner,name) for name in names}
        for name,fn in originals.items():
            def counted(*args,_name=name,_fn=fn,**kwargs):
                calls[_name]+=1
                return _fn(*args,**kwargs)
            setattr(runner,name,counted)
        try:
            ids=encode_prompt_for_model(llm.tokenizer,'Explain how a database index speeds up a query.',llm.config.hf_config)
            warm=run_prompt_generate(llm,ids,temperature=0,max_tokens=32,ignore_eos=True,
                eos_token_id=llm.config.eos,max_model_len=4096)
        finally:
            for name,fn in originals.items():setattr(runner,name,fn)
        assert warm['generated_output_tokens']==32 and not warm['output_validation_error']
        assert calls['_replay_draft_graph'] and calls['_run_verify_with_kt_hybrid_graph']+calls['_run_verify_with_kt_hybrid_segment_graph']
        write(a.out/'warmup.json',warm);write(a.out/'warmup_graph_evidence.json',dict(calls))
        legacy.audit_threads(a,'after_warmup')
        frozen={p['id']:p for p in read(ROOT/'metadata/historical_prompts.json')}
        write(a.out/'kv_validation.json',validate_kv_cache_capacity(llm,prompt_tokens=max(len(frozen[r['request_id']]['tokens']) for r in requests),max_tokens=512))
        for req in requests:
            prompt=frozen[req['request_id']];ids=prompt['tokens']
            assert ids[0]==100000 and ids[1]!=100000 and prompt['source_index']==req['source_index']
            d=a.out/req['request_id'];d.mkdir()
            (d/'prompt.txt').write_text(prompt['text']);write(d/'input_ids.json',ids)
            monitor.phase='inference:'+req['request_id']
            seed=42+req['source_index'];reset_runtime_seed(seed)
            start=len(llm.spec_engine._step_traces)
            result=run_prompt_generate(llm,ids,temperature=0,top_k=0,top_p=1,max_tokens=a.output,
                ignore_eos=True,eos_token_id=llm.config.eos,max_model_len=4096)
            traces=llm.spec_engine._step_traces[start:]
            assert result['generated_output_tokens']==a.output and not result['output_validation_error']
            write(d/'native.json',result);write(d/'trace.json',traces)
            output=result['generated_token_ids'];write(d/'output_ids.json',output)
            (d/'output.txt').write_text(llm.tokenizer.decode(output))
            counts=Counter()
            for trace in traces:
                for seq in trace['sequences']:
                    counts['drafted']+=seq['drafted_tokens'];counts['accepted']+=seq['accepted_draft_tokens']
                counts['rounds']+=1
            save(a,req,monitor,dict(generated_tokens=len(output),tpot_ms=result['tpot_ms'],
                decode_time_ms=result['decode_sec']*1000,decode_token_count=len(output)-1,
                metric_definition='native decode/(N-1)',input_tokens=len(ids),seed=seed,
                temperature=0,top_k=0,top_p=1,context=4096,finish_reason=result['stopped_by'],
                output_token_ids_available=True,output_sha256=sha(d/'output.txt'),**dict(counts)))
        legacy.audit_threads(a,'complete')
    finally:
        llm.exit()

def taskset_spac(a,requests,monitor):
    metrics=module('spac_metrics',SOURCES/'spac_metrics.py')
    sys.path.insert(0,str(SOURCES/'gguf-py'))
    from gguf import GGUFReader
    reader=GGUFReader(str(TARGETS[a.model]));cache=[t for t in reader.tensors if 'prefetch' in t.name]
    assert len(cache)==3 and all(int(t.shape[2])==SLOTS['spac'][a.model] for t in cache)
    write(a.out/'cache.json',dict(total=SLOTS['spac'][a.model],tensors=[dict(name=t.name,shape=t.shape.tolist(),bytes=t.n_bytes) for t in cache]))
    del cache,reader
    binary=SOURCES/f'spac_{a.model}'/'llama-speculative'
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(binary.parent);env.pop('LD_PRELOAD',None)
    assert not any(k.startswith(('OMP_','GOMP_','KMP_','MKL_','OPENBLAS_','NUMEXPR_','LLAMA_ARG_','GGML_')) for k in env)
    flags=['-m',str(TARGETS[a.model]),'-md',str(DRAFTERS[a.model]),'-e','-ot',r'\.ffn_(up|down|gate)_exps=CPU',
        '-n',str(a.output),'-c','4096','-s','8','--draft','8']
    assert not any(f in flags for f in ('-t','-tb','-td','-tbd','--threads','--threads-batch','--threads-draft','--threads-batch-draft'))
    probe=subprocess.run([str(binary.parent/'params_probe'),*flags],env=env,capture_output=True,text=True,check=True)
    parsed=json.loads(probe.stdout.strip().splitlines()[-1])
    write(a.out/'thread_probe.json',dict(parsed=parsed,stdout=probe.stdout,stderr=probe.stderr))
    allowed=set(expected_affinity(vars(a)));assert set(os.sched_getaffinity(0))==allowed
    write(a.out/'resolved_config.json',dict(command_flags=flags,binary=str(binary),native_threads=parsed,
        sampling=dict(temperature=.8,top_k=40,top_p=.95,min_p=.05),placement='external taskset only',
        allowed_cpus=sorted(allowed),native_thread_flags=False,thread_environment_limits=False,smoke_observer=a.phase=='smoke'))
    if a.phase=='smoke':env['LD_PRELOAD']=str(SOURCES/'omp_observer.so')
    for req in requests:
        d=a.out/req['request_id'];d.mkdir();(d/'prompt.txt').write_text(req['raw_prompt'])
        cmd=[str(binary),*flags,'-p',req['raw_prompt']];write(d/'command.json',cmd)
        monitor.phase='load:'+req['request_id'];snapshots={};started=time.time()
        with (d/'engine.log').open('w') as log:
            proc=subprocess.Popen(cmd,cwd=binary.parent,env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                while proc.poll() is None:
                    elapsed=time.time()-started
                    if elapsed>1800:raise TimeoutError(f'SpAc request {req["request_id"]} exceeded 1800s')
                    bucket=int(elapsed//5)
                    if bucket not in snapshots:
                        snapshots[bucket]=thread_snapshot(proc.pid)
                        write(d/'thread_snapshots.json',snapshots)
                        for row in snapshots[bucket]:
                            assert set(row['cpus'])<=allowed, f'Child escaped taskset: {row}'
                    monitor.phase='request:'+req['request_id'];time.sleep(.5)
            except BaseException:
                proc.terminate()
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:proc.kill();proc.wait()
                raise
        log=(d/'engine.log').read_text(errors='replace');r=metrics.parse_metrics(log);write(d/'native.json',r)
        assert proc.returncode==0 and r.get('decoded_tokens') is not None,f'SpAc exit {proc.returncode}: {d}'
        teams=[list(map(int,x)) for x in re.findall(r'OMP_AUDIT requested=(\d+) actual=(\d+)',log)]
        if a.phase=='smoke':assert teams, 'Missing OpenMP observation'
        assert any(snapshots.values()),'No process affinity evidence'
        write(d/'thread_audit.json',dict(ok=True,configured=parsed,allowed_cpus=sorted(allowed),
            observed_openmp_teams=teams,process_thread_count_max=max(map(len,snapshots.values())),
            evidence='taskset inherited by all sampled threads; no native count override',
            note='N counts distinct available physical cores, not created threads'))
        contexts=list(map(int,re.findall(r'n_ctx\s+=\s+(\d+)',log)))
        assert len(contexts)>=2 and all(n==4096 for n in contexts),contexts
        encoded=re.search(r'encoded\s+(\d+)\s+tokens\s+in',log);assert encoded
        start=log.find(req['raw_prompt']);end=log.rfind('encoded ')
        output=log[start+len(req['raw_prompt']):end].rstrip() if start>=0 and end>start else None
        if output is not None:(d/'output.txt').write_text(output)
        save(a,req,monitor,dict(generated_tokens=r['decoded_tokens'],tpot_ms=r['decode_tpot_ms'],
            decode_time_ms=r['decode_seconds']*1000,decode_token_count=r['decoded_tokens'],metric_definition='native decode/N',
            input_tokens=int(encoded.group(1)),seed=8,temperature=.8,top_k=40,top_p=.95,min_p=.05,context=4096,
            actual_contexts=contexts,finish_reason='native_unspecified',output_token_ids_available=False,
            output_text_extracted=output is not None,output_sha256=sha(d/'output.txt') if output is not None else None,
            acceptance_percent=r.get('accept_percent')))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    a=argparse.Namespace(**read(args.job));a.out=Path(a.out)
    assert not list(a.out.glob('*/result.json')),'No partial-cell resume'
    reqs=read(ROOT/'metadata/requests.json')
    if a.phase=='smoke':reqs=[reqs[0],reqs[52]]
    assert sorted(os.sched_getaffinity(0))==expected_affinity(vars(a))
    write(a.out/'environment.json',dict(python=sys.executable,affinity=sorted(os.sched_getaffinity(0)),
        env={k:v for k,v in os.environ.items() if k.startswith(('NANOVLLM_','OMP_','MKL_','OPENBLAS_','NUMEXPR_','GOMP_','KMP_','CUDA_VISIBLE_','LD_PRELOAD'))},
        worker_sha256=sha(__file__),legacy_worker_sha256=sha(BASELINE/'scripts/worker.py')))
    monitor=Monitor(a.out);ok=False
    try:
        if a.variant=='three_dataset':historical_nano(a,reqs,monitor)
        elif a.variant=='taskset':taskset_spac(a,reqs,monitor)
        else:{'nano':legacy.nano,'kt':legacy.kt,'spac':legacy.spac}[a.system](a,reqs,monitor)
        ok=True
    except BaseException:
        (a.out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        monitor.finish()
        write(a.out/'complete.json',dict(ok=ok,requests=len(list(a.out.glob('*/result.json'))),expected=len(reqs),finished_at=time.time()))

if __name__=='__main__':main()
