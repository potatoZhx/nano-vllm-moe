import json,pathlib,time,random,statistics
import torch
from nanovllm.engine.model_runner import ModelRunner
root=pathlib.Path('/home/linke/benchmark_outputs/shared_overlap_optimization_20260910')
old=ModelRunner.run_verify;calls=0;pair=None;records=[]
@torch.inference_mode()
def run(self,*args,**kwargs):
 global calls,pair
 calls+=1;result=old(self,*args,**kwargs)
 if calls not in [12,14,16]:return result
 torch.cuda.synchronize();saved_result=result.clone() if torch.is_tensor(result) else result
 self._flush_pending_prefetch_metadata(block=True)
 with self._prefetch_runtime_lock:
  torch.cuda.synchronize()
  oldvars=self.verify_graph_vars;olds=self.verify_kt_hybrid_segment_graphs;oldbounds=self.verify_kt_hybrid_segment_boundaries
  inputs={k:v.clone() for k,v in oldvars.items() if torch.is_tensor(v) and k!='hidden_states'}
  if pair is None:
   kv=self.kv_cache.cpu()
   for layer in self.model.model.layers:
    if hasattr(layer.mlp,'verify_overlap_shared_experts'):layer.mlp.verify_overlap_shared_experts=True
   with torch.device('cuda'):
    self._capture_verify_cudagraph_kt_hybrid_segments()
   pair=(self.verify_kt_hybrid_segment_graphs,self.verify_graph_vars)
   self.kv_cache.copy_(kv);del kv
   self.verify_kt_hybrid_segment_graphs=olds;self.verify_kt_hybrid_segment_boundaries=oldbounds;self.verify_graph_vars=oldvars
   for layer in self.model.model.layers:
    if hasattr(layer.mlp,'verify_overlap_shared_experts'):layer.mlp.verify_overlap_shared_experts=False
  newgraphs,newvars=pair
  for k,v in inputs.items():newvars[k].copy_(v);oldvars[k].copy_(v)
  torch.cuda.synchronize()
  cases={False:(olds[9],oldvars),True:(newgraphs[9],newvars)}
  def replay(flag):
   graphs,gv=cases[flag]
   for g in graphs:g.replay()
   torch.cuda.synchronize()
   return gv['hidden_states']
  reference=replay(False).clone();torch.cuda.synchronize();vals={False:[],True:[]};rng=random.Random(calls)
  for rep in range(35):
   order=[False,True];rng.shuffle(order)
   for flag in order:
    t=time.perf_counter();h=replay(flag);ms=(time.perf_counter()-t)*1000
    assert torch.equal(h,reference),(calls,rep,flag,float((h-reference).abs().max()))
    if rep>=5:vals[flag].append(ms)
  records.append({'call':calls,'bitwise_equal':True,'mean_ms':{str(k):statistics.mean(v) for k,v in vals.items()},'samples_ms':{str(k):v for k,v in vals.items()}})
  (root/'paired_graph_results.json').write_text(json.dumps(records,indent=2));print('PAIRED_GRAPH',records[-1]['mean_ms'],flush=True)
  replay(False)
 return saved_result
ModelRunner.run_verify=run
