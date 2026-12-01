import argparse
import dataclasses
import json
import os
import re
import shlex
import subprocess
import sys
import time
import traceback
from common import *

def memory(torch):
    free,total=torch.cuda.mem_get_info()
    return dict(free_bytes=free,total_bytes=total,allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved(),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())

def cached(a, request):
    import torch
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import warmup_llm, reset_runtime_seed
    values=json.loads((ROOT/'metadata/cached_auto_values.json').read_text())
    values.update(max_model_len=CONTEXT,max_num_batched_tokens=16384,max_num_seqs=1,
                  dist_port=59510,heterogeneous_slots_per_layer=a.slots,
                  cpu_expert_execution_enabled=True)
    write(a.out/'requested_config.json',dict(origin='frozen latest auto defaults',values=values))
    reset_runtime_seed(SEED)
    llm=LLM(str(MODEL),config='generic',**values)
    cfg={f.name:getattr(llm.config,f.name) for f in dataclasses.fields(llm.config)}
    write(a.out/'resolved_config.json',cfg)
    cap=dict(available_blocks=llm.config.num_kvcache_blocks,required_blocks=34,
             block_bytes=llm.config.kvcache_block_bytes,**memory(torch))
    write(a.out/'capacity.json',cap)
    if cap['available_blocks']<34:
        raise RuntimeError('Insufficient KV cache capacity: '+json.dumps(cap))
    warm=time.monotonic()
    warmup_llm(llm,temperature=0,prompt='Warmup request for verify layer profile.',warmup_verify_buckets=True)
    warm_s=time.monotonic()-warm
    reset_runtime_seed(SEED)
    llm.get_profile(reset=True)
    r=run_prompt_generate(llm,request['prompt_token_ids'],temperature=0,top_k=0,top_p=1,
                          max_tokens=a.budget,ignore_eos=False,eos_token_id=llm.config.eos,max_model_len=CONTEXT)
    write(a.out/'native.json',r)
    write(a.out/'output_token_ids.json',r['generated_token_ids'])
    (a.out/'output.txt').write_text(llm.tokenizer.decode(r['generated_token_ids'],skip_special_tokens=True))
    write(a.out/'memory.json',memory(torch))
    n=r['generated_output_tokens']
    stop_positions=[i for i,t in enumerate(r['generated_token_ids']) if t==llm.config.eos]
    first_stop=stop_positions[0] if stop_positions else None
    return dict(generated_tokens=n,decode_time_ms=r['decode_sec']*1000,decode_token_count=n-1,
                tpot_ms=r['tpot_ms'] if n>1 else None,metric_definition='native step wall decode / (N-1)',
                finish_reason='eos' if r['stopped_by']=='eos' else 'length' if r['stopped_by']=='max_output_tokens' else r['stopped_by'],
                native_stop_ids=[llm.config.eos],warmup_seconds=warm_s,config_sha256=digest(values),
                first_native_stop_position_1based=first_stop+1 if first_stop is not None else None,
                post_eos_committed_tokens=n-first_stop-1 if first_stop is not None else 0,
                actual_input_verified=True,output_token_ids_available=True)

def kt(a,request):
    bench=module('kt_bench',REPOS['KTransformers']/'sosp25-ae/ktransformers-utils/bench_qwen3_cpu_experts_dataset_tpot.py')
    argv=sys.argv
    sys.argv=['kt_bench']
    args=bench.parse_args()
    sys.argv=argv
    args.max_new_tokens=a.budget
    args.max_context_length=CONTEXT
    args.sample=False
    args.temperature=0
    args.top_k=0
    args.top_p=1
    args.prompt_format='raw'
    args.seed=SEED
    args.cpu_affinity='32-63'
    args.threads_env=args.cpu_infer_threads=16
    bench.apply_cpu_affinity(args.cpu_affinity)
    bench.configure_thread_env(16)
    runner=bench.Qwen3CpuExpertsRunner(args)
    runner.load()
    write(a.out/'resolved_config.json',vars(args))
    ids,info=runner.build_input_ids(request['rendered_prompt'])
    assert ids.tolist()[0]==request['prompt_token_ids'], 'KTransformers input token IDs differ'
    write(a.out/'actual_prompt_token_ids.json',ids.tolist()[0])
    old=args.max_new_tokens
    args.max_new_tokens=4
    warm_request=next(r for r in json.loads((ROOT/'metadata/requests.json').read_text()) if r['request_id']=='warmup')
    runner.generate(warm_request['rendered_prompt'],SEED)
    args.max_new_tokens=old
    r=runner.generate(request['rendered_prompt'],SEED)
    write(a.out/'native.json',r)
    (a.out/'output.txt').write_text(r['output_text'])
    write(a.out/'memory.json',memory(runner.torch))
    n=r['generated_tokens']
    return dict(generated_tokens=n,decode_time_ms=sum(r['decode_times_s'])*1000,decode_token_count=n-1,
                tpot_ms=r['decode_tpot_including_capture_ms'],metric_definition='native sum step times including graph capture / (N-1); excludes sampling and loop overhead',
                graph_replay_only_tpot_ms=r['decode_tpot_graph_replay_only_ms'],
                finish_reason='eos' if r['stopped_on_eos'] else 'length',native_stop_ids=sorted(runner.eos_ids()),
                config_sha256=digest(vars(args)),actual_input_verified=True,output_token_ids_available=False,
                kv_policy='native per-request prompt_tokens + max_new_tokens + 8')

def spac(a,request):
    repo=REPOS['MoE-SpAc']
    bench=module('spac_bench',repo/'scripts/bench_speculative_tpot.py')
    verification=json.loads((ROOT/'metadata/spac_tokenizer_verification.json').read_text())[a.request]
    assert verification['matches'] and verification['token_ids']==request['prompt_token_ids']
    write(a.out/'actual_prompt_token_ids.json',verification['token_ids'])
    command=[str(repo/'build/bin/llama-speculative'),'-m','/data1/models/Qwen3-30B-A3B-gguf.gguf',
             '-md','/data1/models/Qwen3-4B-Q8_0.gguf','-p',request['rendered_prompt'],'--no-escape',
             '-ot',r'\.ffn_(up|down|gate)_exps=CPU','-n',str(a.budget),'-c',str(CONTEXT),'-cd',str(CONTEXT),
             '-s',str(SEED),'--draft','8','--temp','0','--top-k','0','--top-p','1',
             '-t','16','-tb','16','-td','16','-tbd','16','--log-colors','off']
    write(a.out/'resolved_config.json',dict(command=command,cache_slots=1024,context=CONTEXT,
          source_unchanged=True,precision='target F16/F32 GGUF; drafter Q8_0',warmup='native common_init warmup'))
    (a.out/'engine_command.txt').write_text(shlex.join(command)+'\n')
    with (a.out/'engine.log').open('w') as f:
        p=subprocess.run(command,cwd=repo,env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT)
    log=(a.out/'engine.log').read_text(errors='replace')
    r=bench.parse_metrics(log)
    write(a.out/'native.json',r)
    if p.returncode or r.get('decoded_tokens') is None:
        raise RuntimeError(f'MoE-SpAc exit={p.returncode}: '+log[-6000:])
    encoded=re.search(r'encoded\s+(\d+)\s+tokens\s+in',log)
    actual_prompt_count=int(encoded.group(1)) if encoded else None
    assert actual_prompt_count==len(request['prompt_token_ids']), 'MoE-SpAc actual input count differs'
    # Exact prompt bytes delimit the native token stream when present. No retokenization.
    start=log.find(request['rendered_prompt'])
    end=log.rfind('encoded ')
    if start>=0 and end>start:
        (a.out/'output.txt').write_text(log[start+len(request['rendered_prompt']):end].rstrip('\n'))
    n=r['decoded_tokens']
    return dict(generated_tokens=n,decode_time_ms=r['decode_seconds']*1000,decode_token_count=n,
                tpot_ms=r['decode_tpot_ms'],metric_definition='native decode interval / N; includes initial sampling and native tail work',
                finish_reason='native_unspecified',native_stop_ids=[151643,151645,151662,151663,151664],
                config_sha256=digest(command),actual_input_verified=True,output_token_ids_available=False,
                actual_prompt_tokens=actual_prompt_count,input_verification_method='same-library tokenizer IDs plus native encoded count',
                kv_policy='native context reservation')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--system',required=True,choices=list(REPOS))
    parser.add_argument('--request',required=True)
    parser.add_argument('--budget',type=int,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--slots',type=int,default=42)
    parser.add_argument('--phase',default='main')
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    os.sched_setaffinity(0,set(range(32,64)))
    os.chdir(REPOS[a.system])
    sys.path.insert(0,str(REPOS[a.system]))
    request=next(r for r in json.loads((ROOT/'metadata/requests.json').read_text()) if r['request_id']==a.request)
    write(a.out/'prompt_token_ids.json',request['prompt_token_ids'])
    (a.out/'prompt.txt').write_text(request['rendered_prompt'])
    row=dict(system=a.system,request_id=a.request,max_new_tokens=a.budget,repeat=0,seed=SEED,phase=a.phase,
             input_tokens=len(request['prompt_token_ids']),dataset_sha256=file_hash(DATA),started_at=time.time(),
             slots_per_layer=a.slots if a.system=='CACHED' else None,raw_output_path=str(a.out))
    write(a.out/'environment.json',dict(python=sys.executable,version=sys.version,
          cpu_affinity=sorted(os.sched_getaffinity(0)),cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
          driver_sha256=file_hash(Path(__file__)),common_sha256=file_hash(ROOT/'scripts/common.py')))
    try:
        row.update({'CACHED':cached,'KTransformers':kt,'MoE-SpAc':spac}[a.system](a,request))
        row.update(status='ok',error=None,reached_cap=row['generated_tokens']>=a.budget,
                   exceeded_cap=row['generated_tokens']>a.budget)
    except Exception as exc:
        error=traceback.format_exc()
        (a.out/'error.txt').write_text(error)
        oom=any(s in error.lower() for s in ('out of memory','insufficient kv','failed to allocate','cuda_error_out_of_memory'))
        row.update(status='oom' if oom else 'error',error=str(exc))
        try:
            import torch
            if torch.cuda.is_initialized():
                write(a.out/'failure_memory.json',memory(torch))
        except Exception:
            pass
        traceback.print_exc()
    row['finished_at']=time.time()
    write(a.out/'result.json',row)
    print('RESULT',json.dumps(row,ensure_ascii=False),flush=True)
    return 0 if row['status']=='ok' else 1

if __name__=='__main__':
    sys.exit(main())
