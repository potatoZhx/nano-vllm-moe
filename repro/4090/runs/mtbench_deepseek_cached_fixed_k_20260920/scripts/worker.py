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
    if a.system!='KTransformers' and getattr(a,'affinity','bound')=='bound':
        assert all(set(x['cpus'])<=set(range(32,64)) for x in rows),'Native thread escaped CPU affinity 32-63'
    if a.system=='CACHED':
        experts=[x for x in rows if x['name'].startswith('numa_')]
        assert len(experts)==16 and all(len(x['cpus'])==1 for x in experts),experts
        cores=[]
        for x in experts:
            base=Path('/sys/devices/system/cpu')/f"cpu{x['cpus'][0]}"/'topology'
            cores.append(((base/'physical_package_id').read_text().strip(),(base/'core_id').read_text().strip()))
        assert len(set(cores))==16,cores
        write(a.out/f'physical_cores_{stage}.json',cores)
    if a.system=='KTransformers':
        experts=[x for x in rows if x['name'].startswith('numa_')]
        assert len(experts)==16 and all(len(x['cpus'])==1 for x in experts)
        assert {x['cpus'][0] for x in experts}==set(range(8))|set(range(64,72)),'KT must use its native two-NUMA placement'
        assert not os.getenv('LD_PRELOAD'),'Native KT must not load an affinity interposer'

def cached(a,requests,m):
    import torch
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import warmup_llm,reset_runtime_seed
    v=json.loads((ROOT/'metadata/cached_auto_values.json').read_text())
    if a.k>0:
        v.update(max_draft_tokens=a.k,draft_stop_policy='none',acceptance_predictor_enabled=False,
                 draft_tpot_stop_rule='first_increase',draft_tpot_model_free_route_cost_mode='shadow')
    v.update(verify_cuda_graph_bucket_steps=list(range(2,11)),max_model_len=a.context,max_num_batched_tokens=16384,max_num_seqs=1,dist_port=59731,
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
    m.phase='warmup'
    llm.get_profile(reset=True)
    # The shared helper limits buckets to max_draft_tokens+1. Warm all 2..10
    # outside measurement, then restore the requested fixed K.
    llm.config.max_draft_tokens=9;llm.spec_engine.max_draft_tokens=9
    try:
        warmup_llm(llm,temperature=temp,top_k=topk,top_p=topp,prompt='Warmup request for verify layer profile.',warmup_verify_buckets=True)
    finally:
        llm.config.max_draft_tokens=v['max_draft_tokens'];llm.spec_engine.max_draft_tokens=v['max_draft_tokens']
    assert llm.config.verify_cuda_graph_bucket_steps==list(range(2,11))
    write(a.out/'warmup.json',dict(buckets=list(range(2,11)),repeats_per_bucket=3,restored_k=v['max_draft_tokens'],draft_stop_policy=v['draft_stop_policy']))
    write(a.out/'warmup_profile.json',llm.get_profile(reset=False))
    verify_affinity(a,'after_warmup')
    for req in requests:
        d=a.out/req['request_id'];d.mkdir(exist_ok=True);m.phase='inference:'+req['request_id']
        seed=SEED+req['source_index'] if a.experiment=='hbm' else SEED
        reset_runtime_seed(seed);llm.get_profile(reset=True)
        r=run_prompt_generate(llm,req['cached_ids'],temperature=temp,top_k=topk,top_p=topp,max_tokens=a.output,ignore_eos=False,eos_token_id=llm.config.eos,max_model_len=a.context)
        write(d/'native.json',r)
        profile=llm.get_profile(reset=False);write(d/'profile.json',profile)
        traces=profile['spec_step_traces'];assert traces or len(r['generated_token_ids'])<=1
        drafts=[]
        for t in traces:
            assert len(t['sequences'])==1
            if a.k>0:assert t['draft_stop_policy']=='none'
            seq=t['sequences'][0];expected=min(a.k,max(0,seq['remaining_before']-1))
            if a.k>0:assert t['draft_steps_actual']==t['draft_steps']==seq['drafted_tokens']==expected,(t,expected)
            else:expected=None
            drafts.append(dict(step=t['step_index'],remaining=seq['remaining_before'],drafted=t['draft_steps_actual'],expected=expected))
        write(d/'draft_lengths.json',drafts)
        ids=r['generated_token_ids'];write(d/'output_token_ids.json',ids);(d/'output.txt').write_text(llm.tokenizer.decode(ids,skip_special_tokens=True))
        n=len(ids)
        save(a,req,m,dict(generated_tokens=n,tpot_ms=r['tpot_ms'] if n>1 else None,decode_time_ms=r['decode_sec']*1000,decode_token_count=n-1,metric_definition='decode/(N-1)',finish_reason=r['stopped_by'],output_token_ids_available=True,seed=seed,temperature=temp,top_k=topk,top_p=topp,input_tokens=len(req['cached_ids']),kv_blocks=blocks))
    llm.exit()

def save(a,req,m,r):
    row=dict(affinity=getattr(a,'affinity','bound'),fixed_k=a.k if a.k>0 else None,k_policy='fixed' if a.k>0 else 'dynamic',system=a.system,experiment=a.experiment,phase=a.phase,hbm_budget_gib=a.hbm,max_new_tokens=a.output,request_id=req['request_id'],status='ok',expert_cache_slots=a.slots,expert_cache_ratio=a.slots/1664,context=a.context,ignore_eos=False,actual_input_verified=True,**r)
    row.update(reached_cap=row['generated_tokens']>=a.output,exceeded_cap=row['generated_tokens']>a.output,request_sampled_peak_bytes=max((v for k,v in m.peaks.items() if k.endswith(':'+req['request_id'])),default=m.used()))
    write(a.out/req['request_id']/'prompt_token_ids.json',req['cached_ids'] if a.system=='CACHED' else req.get('spac_ids',req['raw_ids']) if a.system=='MoE-SpAc' else req.get('kt_ids',[100000]+req['raw_ids']))
    write(a.out/req['request_id']/'result.json',row)
    print('REQUEST',req['request_id'],row['generated_tokens'],row['tpot_ms'],flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);x=p.parse_args();a=argparse.Namespace(**json.loads(x.job.read_text()));a.out=Path(a.out);a.out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).read_text();snapshot=ROOT/'metadata/worker_versions'/(file_hash(__file__)+'.py');snapshot.parent.mkdir(exist_ok=True);snapshot.write_text(source)
    if getattr(a,'affinity','bound')=='bound':os.sched_setaffinity(0,set(range(32,64)))
    os.chdir(REPOS[a.system]);sys.path.insert(0,str(REPOS[a.system]))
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
    write(a.out/'request_order.json',[r['request_id'] for r in reqs])
    write(a.out/'environment.json',dict(python=sys.executable,cpu_affinity=sorted(os.sched_getaffinity(0)),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),thread_env={k:os.getenv(k) for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS')},worker_hash=file_hash(__file__),ld_preload=os.getenv('LD_PRELOAD'),affinity_guard_sha256=file_hash(os.environ['LD_PRELOAD']) if os.getenv('LD_PRELOAD') else None,cpu_affinity_scope='launcher and inherited threads only; KT CPUInfer uses native binding' if a.system=='KTransformers' else ('all threads constrained to32-63' if getattr(a,'affinity','bound')=='bound' else 'unrestricted launcher; native CPUInfer placement')))
    m=Monitor(a.out)
    try:
        cached(a,reqs,m)
        verify_affinity(a,'end')
        write(a.out/'complete.json',dict(ok=True,requests=len(reqs),finished_at=time.time()))
    except Exception as exc:
        err=traceback.format_exc();(a.out/'error.txt').write_text(err)
        oom=('torch' in sys.modules and isinstance(exc,sys.modules['torch'].cuda.OutOfMemoryError)) or any(x in err.lower() for x in ('cuda out of memory','cuda_error_out_of_memory','cuda error: out of memory'))
        write(a.out/'complete.json',dict(ok=False,status='cuda_oom' if oom else 'error',error=err));print(err,flush=True)
    finally:m.finish()
if __name__=='__main__':main()
