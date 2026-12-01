import os,sys,json,time,dataclasses,hashlib,ctypes,threading
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
REPO=Path('/home/linke/nano-vllm-moe-dynamic-k-adaptive')
os.chdir(REPO);sys.path.insert(0,str(REPO));os.sched_setaffinity(0,set(range(32,64)))
def write(p,x):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(x,indent=2,default=str)+'\n')
class Monitor:
 class Info(ctypes.Structure):_fields_=[('total',ctypes.c_ulonglong),('free',ctypes.c_ulonglong),('used',ctypes.c_ulonglong)]
 def __init__(self,out):
  self.lib=ctypes.CDLL('libnvidia-ml.so.1');assert self.lib.nvmlInit_v2()==0;self.h=ctypes.c_void_p();assert self.lib.nvmlDeviceGetHandleByIndex_v2(1,ctypes.byref(self.h))==0
  self.phase='load';self.peak=0;self.stop=threading.Event();self.out=out;self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
 def run(self):
  with (self.out/'memory.jsonl').open('w') as f:
   while not self.stop.is_set():
    x=self.Info();assert self.lib.nvmlDeviceGetMemoryInfo(self.h,ctypes.byref(x))==0;self.peak=max(self.peak,x.used);f.write(json.dumps(dict(time=time.time(),phase=self.phase,used_bytes=x.used))+'\n');f.flush();self.stop.wait(.5)
 def finish(self):
  self.stop.set();self.thread.join();write(self.out/'memory_summary.json',dict(peak_bytes=self.peak,peak_gib=self.peak/2**30,sample_interval_s=.5))
def main():
 from argparse import Namespace
 from transformers import AutoTokenizer
 from benchmarks.eval_tpot.data import load_dataset_samples,prepare_prompt_tokens
 from benchmarks.eval_tpot.runtime import warmup_llm,reset_runtime_seed,validate_kv_cache_capacity
 from benchmarks.eval_tpot.metrics import run_prompt_generate
 from nanovllm import LLM
 d=sys.argv[1];expected={'mmlu_pro':70,'mt_bench':80,'humaneval':164}[d];out=ROOT/d;out.mkdir(exist_ok=True)
 assert not list((out/'requests').glob('*/result.json')),'Refuse to overwrite formal results'
 args=Namespace(sharegpt_path='',mt_bench_path='',humaneval_path='',mmlu_pro_path='/home/linke/nano-vllm-moe-unified/results/cached/e1_e5_smoke_20260831/inputs/mmlu_pro_validation.jsonl')
 samples=load_dataset_samples(d,args);assert len(samples)==expected
 oldroot=Path('/home/linke/benchmark_outputs/qwen_dynamic_k_cache_update_adaptive_budget_3datasets_20260914/qwen_dynamic_k_cache_update_adaptive_budget')
 old=json.loads(next((oldroot/d).glob('*_r0.json')).read_text())['rows']
 tok=AutoTokenizer.from_pretrained('/data1/models/Qwen3-30B-A3B',use_fast=True)
 requests=[]
 for sample,ref in zip(samples,old):
  ids,info=prepare_prompt_tokens(tok,sample,max_input_tokens=8191,truncate_prompts=True)
  assert str(sample.sample_id)==str(ref['sample_id']) and len(ids)==ref['prompt_tokens']
  assert len(ids)+512<=8192
  requests.append(dict(sample_id=sample.sample_id,source_index=sample.source_index,prompt=sample.text,prompt_token_ids=ids,**info))
 write(out/'requests.json',requests)
 mon=Monitor(out);llm=None
 try:
  reset_runtime_seed(20260719)
  overrides=dict(max_model_len=8192,max_num_batched_tokens=16384,max_num_seqs=1,dist_port=59810,cpu_expert_execution_enabled=True)
  write(out/'launch_config.json',dict(config='auto',overrides=overrides,hbm_budget_gib=None,sampling=dict(temperature=.8,top_k=40,top_p=.95,ignore_eos=False,max_tokens=512),seed='20260719 + source_index'))
  llm=LLM('/data1/models/Qwen3-30B-A3B',config='auto',**overrides)
  cfg={f.name:getattr(llm.config,f.name) for f in dataclasses.fields(llm.config)};write(out/'resolved_config.json',cfg)
  assert llm.config.prefetch_staging_slots_per_layer==0 and llm.config.predictive_segment_direct_active_mode=='all'
  assert llm.config.kt_num_threads==16
  slots=[llm.model_runner.layer_caches[i].num_slots for i in sorted(llm.model_runner.layer_caches)]
  write(out/'actual_cache.json',dict(per_layer=slots,slots=sum(slots),ratio=sum(slots)/6144,bytes=sum(slots)*9437184))
  assert sum(slots)==2016
  write(out/'kv_capacity.json',validate_kv_cache_capacity(llm,prompt_tokens=max(len(r['prompt_token_ids']) for r in requests),max_tokens=512))
  mon.phase='warmup';warmup_llm(llm,temperature=.8,top_k=40,top_p=.95,prompt='Warmup request for verify layer profile.',warmup_verify_buckets=True)
  for i,req in enumerate(requests):
   p=out/'requests'/str(i);p.mkdir(parents=True);mon.phase=str(i);reset_runtime_seed(20260719+req['source_index']);llm.get_profile(reset=True)
   r=run_prompt_generate(llm,req['prompt_token_ids'],temperature=.8,top_k=40,top_p=.95,max_tokens=512,ignore_eos=False,eos_token_id=llm.config.eos,max_model_len=8192)
   assert not r.get('output_validation_error'),r.get('output_validation_error')
   write(p/'native.json',r);write(p/'profile.json',llm.get_profile(reset=False));(p/'output.txt').write_text(llm.tokenizer.decode(r['generated_token_ids'],skip_special_tokens=True))
   n=r['generated_output_tokens'];write(p/'result.json',dict(dataset=d,sample_id=req['sample_id'],source_index=req['source_index'],seed=20260719+req['source_index'],prompt_tokens=len(req['prompt_token_ids']),generated_tokens=n,tpot_ms=r['tpot_ms'] if n>1 else None,decode_sec=r['decode_sec'],status='ok',stop=r['stopped_by']))
   write(out/'progress.json',dict(completed=i+1,total=expected,updated_at=time.time()));print(d,i+1,expected,r['tpot_ms'],flush=True)
  write(out/'complete.json',dict(ok=True,count=expected))
 finally:
  if llm is not None:llm.exit()
  mon.finish()
if __name__=='__main__':main()
