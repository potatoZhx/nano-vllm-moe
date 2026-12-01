import os,sys,json,time,subprocess,hashlib,statistics,csv,fcntl
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];REPO=Path('/home/linke/nano-vllm-moe-dynamic-k-adaptive');PY='/home/linke/miniconda3/envs/nano_moe/bin/python'
def write(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def hashes():
 return {str(p.relative_to(REPO)):hashlib.sha256(p.read_bytes()).hexdigest() for folder in ['nanovllm','configs','benchmarks/eval_tpot'] for p in (REPO/folder).rglob('*') if p.is_file() and p.suffix in ['.py','.toml']}
def report():
 rows=[];summ=[]
 for d,n in [('mmlu_pro',70),('mt_bench',80),('humaneval',164)]:
  group=[json.loads(p.read_text()) for p in (ROOT/d/'requests').glob('*/result.json')];rows+=group
  if group:
   v=[r['tpot_ms'] for r in group if r['tpot_ms'] is not None];a=json.loads((ROOT/d/'actual_cache.json').read_text());m=json.loads((ROOT/d/'memory_summary.json').read_text())
   summ.append(dict(dataset=d,count=len(group),expected=n,request_mean_tpot_ms=statistics.mean(v),median_tpot_ms=statistics.median(v),actual_cache_ratio=a['ratio'],expert_slots=a['slots'],peak_gib=m['peak_gib'],mean_output_tokens=statistics.mean(r['generated_tokens'] for r in group)))
 write(ROOT/'summary.json',summ);write(ROOT/'results.json',rows)
 for name,data in [('summary.csv',summ),('per_request.csv',rows)]:
  with (ROOT/name).open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
 lines=['# CACHED 最新默认配置：三数据集，无额外显存预算','',f'已完成 {len(rows)}/314；每个数据集一次正式运行。','',"使用 config=auto，模型Qwen3-30B-A3B。direct-active=all，staging=0，默认2016缓存槽位（32.8125%），最大K=9，CPU expert 16线程。保留默认gpu_memory_utilization=0.99及自动KV分配，没有分档HBM上限、缓存容量或KV容量覆盖。",'采样temperature=0.8、top-k=40、top-p=0.95；原生EOS停止，最多512 tokens。种子20260719+source_index；GPU1、CPU32–63。复用原benchmark数据加载/提示词和TPOT测量函数，MMLU-Pro validation 70、MT-Bench首轮80、HumanEval164。与20260914固定512、ignore_eos=true、top-k=0、top-p=1的旧三数据集结果口径不同。','TPOT为逐请求 decode_sec/(生成tokens−1) 的算术平均。每数据集一个独立引擎，warmup不计入正式统计。显存按NVML 0.5秒采样，含加载和warmup。','', '| 数据集 | 完成 | 平均TPOT ms/token | 中位TPOT | 实际缓存比例 | 峰值GiB | 平均输出tokens |','|---|---:|---:|---:|---:|---:|---:|']
 for s in summ:lines.append(f"| {s['dataset']} | {s['count']}/{s['expected']} | {s['request_mean_tpot_ms']:.3f} | {s['median_tpot_ms']:.3f} | {s['actual_cache_ratio']*100:.4f}% | {s['peak_gib']:.3f} | {s['mean_output_tokens']:.2f} |")
 (ROOT/'REPORT.md').write_text('\n'.join(lines)+'\n')
 return rows
lock=(ROOT/'runner.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env={k:v for k,v in os.environ.items() if not k.startswith('NANOVLLM_')};env.update(CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='16',MKL_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16',NUMEXPR_NUM_THREADS='16',PYTHONUNBUFFERED='1')
write(ROOT/'metadata/source_hashes.json',hashes());write(ROOT/'metadata/environment.json',{k:v for k,v in env.items() if k in ['CUDA_VISIBLE_DEVICES','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']})
try:
 for d in ['mmlu_pro','mt_bench','humaneval']:
  (ROOT/d).mkdir(exist_ok=True);command=[PY,str(ROOT/'scripts/worker.py'),d];write(ROOT/d/'command.json',command)
  with (ROOT/d/'engine.log').open('w') as f:
   p=subprocess.Popen(command,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT);write(ROOT/'status.json',dict(state='running',dataset=d,pid=p.pid,updated_at=time.time()));rc=p.wait()
  assert rc==0,f'{d} exited {rc}; inspect log and memory before changing capacity'
  assert json.loads((ROOT/d/'complete.json').read_text())['ok'];report()
 rows=report();assert len(rows)==314
 assert hashes()==json.loads((ROOT/'metadata/source_hashes.json').read_text()),'Source changed during run'
 for r in rows:
  if r['tpot_ms'] is not None:assert abs(r['tpot_ms']-r['decode_sec']*1000/(r['generated_tokens']-1))<1e-6
 write(ROOT/'audit.json',dict(expected=314,recorded=len(rows),issues=[],source_unchanged=True));write(ROOT/'status.json',dict(state='complete',finished_at=time.time()))
except Exception as e:write(ROOT/'status.json',dict(state='needs_inspection',error=str(e),updated_at=time.time()));raise
