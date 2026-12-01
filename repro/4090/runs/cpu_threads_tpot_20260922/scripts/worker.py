from __future__ import annotations
import argparse, dataclasses, math, re, subprocess, traceback
from common import *

def audit_threads(a, stage):
    rows = thread_snapshot(os.getpid())
    write(a.out/f'threads_{stage}.json', rows)
    result = validate_experts(rows, a.threads)
    write(a.out/f'thread_audit_{stage}.json', dict(ok=True, **result))
    assert not os.getenv('LD_PRELOAD'), 'Inference Python must use native affinity'

def save(a, req, m, result):
    n = result['generated_tokens']; t = result['tpot_ms']
    if t is not None:
        assert math.isfinite(t) and t > 0, f'Invalid TPOT {t}'
        assert result['decode_token_count'] > 0
    slots = SLOTS[a.system][a.model]
    row = dict(model=a.model, system=a.system, threads=a.threads, phase=a.phase,
        request_id=req['request_id'], source_index=req['source_index'], max_new_tokens=a.output,
        status='ok' if t is not None else 'no_decode', batch_size=1,
        expert_cache_slots=slots, expert_cache_ratio=slots/EXPERTS[a.model],
        ignore_eos=False, **result)
    row.update(reached_cap=n >= a.output, exceeded_cap=n > a.output,
               request_sampled_peak_bytes=max((v for k,v in m.peaks.items() if k.endswith(':'+req['request_id'])), default=m.used()))
    write(a.out/req['request_id']/'result.json', row)
    print('REQUEST', req['request_id'], 'tokens', n, 'tpot_ms', t, flush=True)

def runtime_dependencies(a):
    import torch, transformers
    mapped = set()
    for line in Path('/proc/self/maps').read_text().splitlines():
        fields = line.split()
        if fields and fields[-1].startswith('/') and any(x in fields[-1] for x in ('cpuinfer', 'kt_kernel')):
            mapped.add(fields[-1])
    write(a.out/'dependencies.json', dict(python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
        transformers=transformers.__version__, native_extensions={p:sha(p) for p in sorted(mapped)},
        torch_num_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads()))
    assert torch.get_num_threads() == a.threads

def nano(a, requests, m):
    os.chdir(SOURCES/'nano'); sys.path.insert(0, str(SOURCES/'nano'))
    import torch
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import warmup_llm, reset_runtime_seed, validate_kv_cache_capacity
    from benchmarks.eval_tpot.data import load_mt_bench, prepare_prompt_tokens
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(MODELS[a.model]), use_fast=True, local_files_only=True)
    samples = {str(x.sample_id):x for x in load_mt_bench(DATA)}
    inputs = []
    for req in requests:
        sample = samples[req['request_id']]
        assert sample.source_index == req['source_index']
        ids, info = prepare_prompt_tokens(tok, sample, max_input_tokens=8191, truncate_prompts=True)
        assert len(ids)+512 <= 8192
        inputs.append((req, ids, info, sample.text))
    overrides = dict(max_model_len=8192, max_num_batched_tokens=16384, max_num_seqs=1,
                     dist_port=59841, cpu_expert_execution_enabled=True, kt_num_threads=a.threads)
    write(a.out/'requested_config.json', dict(config='auto', overrides=overrides))
    reset_runtime_seed(SEED)
    llm = LLM(str(MODELS[a.model]), config='auto', **overrides)
    try:
        cfg = {f.name:getattr(llm.config, f.name) for f in dataclasses.fields(llm.config)}
        write(a.out/'resolved_config.json', cfg)
        slots = {str(i):c.num_slots for i,c in sorted(llm.model_runner.layer_caches.items())}
        assert sum(slots.values()) == SLOTS['nano'][a.model]
        assert llm.config.kt_num_threads == a.threads
        assert llm.config.max_draft_tokens == (9 if a.model == 'qwen' else 6)
        assert llm.config.draft_tpot_min_steps == (1 if a.model == 'qwen' else 3)
        write(a.out/'cache.json', dict(slots=slots, total=sum(slots.values()), kv_blocks=llm.config.num_kvcache_blocks))
        write(a.out/'kv_validation.json', validate_kv_cache_capacity(llm, prompt_tokens=max(len(i[1]) for i in inputs), max_tokens=512))
        audit_threads(a, 'after_load'); runtime_dependencies(a)
        m.phase = 'warmup'
        warmup_llm(llm, temperature=.8, top_k=40, top_p=.95,
                   prompt='Warmup request for verify layer profile.', warmup_verify_buckets=True)
        audit_threads(a, 'after_warmup')
        for req, ids, info, prompt in inputs:
            d = a.out/req['request_id']; d.mkdir()
            (d/'prompt.txt').write_text(prompt); write(d/'input_ids.json', ids); write(d/'input_info.json', info)
            m.phase = 'inference:'+req['request_id']
            seed = SEED+req['source_index']; reset_runtime_seed(seed); llm.get_profile(reset=True)
            r = run_prompt_generate(llm, ids, temperature=.8, top_k=40, top_p=.95, max_tokens=a.output,
                                    ignore_eos=False, eos_token_id=llm.config.eos, max_model_len=8192)
            write(d/'native.json', r); write(d/'profile.json', llm.get_profile(reset=False))
            assert not r.get('output_validation_error'), r.get('output_validation_error')
            output = r['generated_token_ids']; n = len(output)
            write(d/'output_ids.json', output); (d/'output.txt').write_text(llm.tokenizer.decode(output, skip_special_tokens=True))
            save(a, req, m, dict(generated_tokens=n, tpot_ms=r['tpot_ms'] if n>1 else None,
                 decode_time_ms=r['decode_sec']*1000, decode_token_count=max(n-1,0),
                 metric_definition='native decode/(N-1)', input_tokens=len(ids), seed=seed,
                 temperature=.8, top_k=40, top_p=.95, context=8192, finish_reason=r['stopped_by'],
                 output_token_ids_available=True, output_sha256=sha(d/'output.txt')))
        audit_threads(a, 'complete')
    finally: llm.exit()

def kt(a, requests, m):
    os.chdir(SOURCES/'kt'); sys.path.insert(0, str(SOURCES/'kt'))
    import torch
    torch.set_num_threads(a.threads); torch.set_num_interop_threads(1)
    # Must precede adapter/attention imports: the experts class creates CPUInfer at import time.
    from ktransformers.server.config.config import Config
    Config().cpu_infer = a.threads
    filename = 'bench_qwen3_cpu_experts_dataset_tpot.py' if a.model=='qwen' else 'bench_deepseek_v2_lite_cpu_experts_dataset_tpot.py'
    b = module('kt_adapter', SOURCES/'kt/sosp25-ae/ktransformers-utils'/filename)
    shared = b if a.model=='qwen' else b.shared
    argv = sys.argv; sys.argv = ['benchmark']; args = shared.parse_args(); sys.argv = argv
    args.model_path=MODELS[a.model]; args.rule_path=b.DEFAULT_RULE_PATH
    args.max_new_tokens=a.output; args.max_context_length=4096
    args.sample=True; args.temperature=.6; args.top_k=20; args.top_p=.95; args.seed=123
    args.prompt_format='chat' if a.model=='qwen' else 'raw'; args.cpu_affinity=''; args.enable_thinking=False
    args.cpu_infer_threads=args.threads_env=a.threads
    runner = (b.Qwen3CpuExpertsRunner if a.model=='qwen' else b.DeepSeekV2LiteCpuExpertsRunner)(args)
    runner.load(); audit_threads(a, 'after_load'); runtime_dependencies(a)
    write(a.out/'resolved_config.json', vars(args)); write(a.out/'cache.json', dict(total=0))
    m.phase='warmup'; args.max_new_tokens=4
    runner.generate('Explain how a database index works.',123); args.max_new_tokens=a.output
    audit_threads(a,'after_warmup')
    for req in requests:
        d=a.out/req['request_id']; d.mkdir(); (d/'prompt.txt').write_text(req['raw_prompt'])
        ids, info=runner.build_input_ids(req['raw_prompt']); assert not info['prompt_truncated']
        write(d/'input_ids.json',ids.tolist()[0]); write(d/'input_info.json',info)
        m.phase='inference:'+req['request_id']; r=runner.generate(req['raw_prompt'],123)
        write(d/'native.json',r); (d/'output.txt').write_text(r['output_text'])
        replay=r['graph_replay_times_s']; times=replay if replay else r['decode_times_s']
        save(a,req,m,dict(generated_tokens=r['generated_tokens'],tpot_ms=r['decode_tpot_ms'],
            decode_time_ms=sum(times)*1000,decode_token_count=len(times),metric_definition=r['decode_tpot_source'],
            including_capture_tpot_ms=r['decode_tpot_including_capture_ms'],
            including_capture_time_ms=sum(r['decode_times_s'])*1000,
            including_capture_count=len(r['decode_times_s']),graph_replay_count=len(replay),
            input_tokens=info['prompt_tokens'],seed=123,temperature=.6,top_k=20,top_p=.95,context=4096,
            finish_reason='eos' if r['stopped_on_eos'] else 'length',output_token_ids_available=False,
            output_sha256=sha(d/'output.txt')))
    audit_threads(a,'complete')

def spac(a, requests, m):
    b=module('spac_metrics',SOURCES/'spac_metrics.py')
    sys.path.insert(0,str(SOURCES/'gguf-py'))
    from gguf import GGUFReader
    reader=GGUFReader(str(TARGETS[a.model]))
    cache=[t for t in reader.tensors if 'prefetch' in t.name]
    assert len(cache)==3 and all(int(t.shape[2])==SLOTS['spac'][a.model] for t in cache)
    write(a.out/'cache.json',dict(total=SLOTS['spac'][a.model],tensors=[dict(name=t.name,shape=t.shape.tolist(),bytes=t.n_bytes) for t in cache]))
    del cache,reader
    binary=SOURCES/f'spac_{a.model}'/'llama-speculative'
    env=os.environ.copy();env['LD_LIBRARY_PATH']=str(binary.parent)
    env.pop('LD_PRELOAD',None)
    flags=['-m',str(TARGETS[a.model]),'-md',str(DRAFTERS[a.model]),'-e','-ot',r'\.ffn_(up|down|gate)_exps=CPU',
           '-n',str(a.output),'-c','4096','-s','8','--draft','8',
           '-t',str(a.threads),'-tb',str(a.threads),'-td',str(a.threads),'-tbd',str(a.threads)]
    probe=subprocess.run([str(binary.parent/'params_probe'),*flags],env=env,capture_output=True,text=True,check=True)
    parsed=json.loads(probe.stdout.strip().splitlines()[-1])
    write(a.out/'thread_probe.json',dict(parsed=parsed,stdout=probe.stdout,stderr=probe.stderr))
    assert set(parsed.values())=={a.threads},parsed
    write(a.out/'resolved_config.json',dict(command_flags=flags,binary=str(binary),native_threads=parsed,
        sampling=dict(temperature=.8,top_k=40,top_p=.95,min_p=.05),placement='native, no external affinity',
        smoke_observer=a.phase=='smoke'))
    if a.phase=='smoke':env['LD_PRELOAD']=str(SOURCES/'omp_observer.so')
    for req in requests:
        d=a.out/req['request_id'];d.mkdir();(d/'prompt.txt').write_text(req['raw_prompt'])
        cmd=[str(binary),*flags,'-p',req['raw_prompt']];write(d/'command.json',cmd)
        m.phase='load:'+req['request_id']; snapshots={}; started=time.time()
        with (d/'engine.log').open('w') as f:
            proc=subprocess.Popen(cmd,cwd=binary.parent,env=env,stdout=f,stderr=subprocess.STDOUT)
            while proc.poll() is None:
                elapsed=time.time()-started
                if elapsed>900:
                    proc.terminate()
                    try:proc.wait(timeout=10)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
                    raise TimeoutError(f'SpAc request {req["request_id"]} exceeded 900s')
                # Low-frequency samples retained separately from the measured native interval.
                bucket=int(elapsed//5)
                if bucket not in snapshots:
                    snapshots[bucket]=thread_snapshot(proc.pid)
                    write(d/'thread_snapshots.json',snapshots)
                m.phase='request:'+req['request_id']
                time.sleep(.5)
        log=(d/'engine.log').read_text(errors='replace');r=b.parse_metrics(log);write(d/'native.json',r)
        assert proc.returncode==0 and r.get('decoded_tokens') is not None, f'SpAc exit {proc.returncode}: {d}/engine.log'
        runtime_teams=[list(map(int,x)) for x in re.findall(r'OMP_AUDIT requested=(\d+) actual=(\d+)',log)]
        if a.phase=='smoke':
            assert [a.threads,a.threads] in runtime_teams,runtime_teams
            assert all(actual<=a.threads for requested,actual in runtime_teams),runtime_teams
        write(d/'thread_audit.json',dict(ok=True,configured=parsed,observed_openmp_teams=runtime_teams,
              evidence='actual inference GOMP observer' if a.phase=='smoke' else 'same frozen binary and env as smoke; parameter probe and process snapshots',
              process_thread_count_max=max(map(len,snapshots.values()),default=0)))
        contexts=list(map(int,re.findall(r'n_ctx\s+=\s+(\d+)',log)))
        assert len(contexts)>=2 and all(n==4096 for n in contexts),contexts
        encoded=re.search(r'encoded\s+(\d+)\s+tokens\s+in',log);assert encoded
        start=log.find(req['raw_prompt']);end=log.rfind('encoded ')
        output=log[start+len(req['raw_prompt']):end].rstrip() if start>=0 and end>start else None
        if output is not None:(d/'output.txt').write_text(output)
        n=r['decoded_tokens']
        save(a,req,m,dict(generated_tokens=n,tpot_ms=r['decode_tpot_ms'],decode_time_ms=r['decode_seconds']*1000,
            decode_token_count=n,metric_definition='native decode/N',input_tokens=int(encoded.group(1)),seed=8,
            temperature=.8,top_k=40,top_p=.95,min_p=.05,context=4096,actual_contexts=contexts,
            finish_reason='native_unspecified',output_token_ids_available=False,
            output_text_extracted=output is not None,output_sha256=sha(d/'output.txt') if output is not None else None,
            acceptance_percent=r.get('accept_percent')))

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--job',type=Path,required=True);args=parser.parse_args()
    a=argparse.Namespace(**read(args.job));a.out=Path(a.out);a.out.mkdir(parents=True,exist_ok=True)
    assert not list(a.out.glob('*/result.json')), 'Refuse partial-cell resume; runtime state would differ'
    reqs=read(ROOT/'metadata/requests.json')
    if a.phase=='smoke':reqs=[reqs[0],reqs[52]]
    assert len(os.sched_getaffinity(0))==os.cpu_count(), 'Launch with unrestricted native process affinity'
    write(a.out/'environment.json',dict(python=sys.executable,affinity=sorted(os.sched_getaffinity(0)),
        env={k:os.getenv(k) for k in (*ENV_THREADS,'OMP_DYNAMIC','LD_PRELOAD','CUDA_VISIBLE_DEVICES')},worker_sha256=sha(__file__)))
    monitor=Monitor(a.out);ok=False
    try:
        {'nano':nano,'kt':kt,'spac':spac}[a.system](a,reqs,monitor)
        ok=True
    except BaseException:
        (a.out/'error.txt').write_text(traceback.format_exc());raise
    finally:
        monitor.finish()
        write(a.out/'complete.json',dict(ok=ok,requests=len(list(a.out.glob('*/result.json'))),expected=len(reqs),finished_at=time.time()))

if __name__=='__main__':main()
