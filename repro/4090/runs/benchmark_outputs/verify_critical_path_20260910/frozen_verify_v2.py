import ctypes,pathlib,json,time,statistics,random
import torch
from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend,KtDirectCPUBuffer
from nanovllm.engine.model_runner import ModelRunner
root=pathlib.Path('/home/linke/benchmark_outputs/verify_critical_path_20260910')
lib=ctypes.CDLL(str(root/'task_gate.so'));mode=ctypes.c_int(0);keep=[];backends={}
class Args(ctypes.Structure):_fields_=[('runtime',ctypes.c_void_p),('fn',ctypes.c_void_p),('original',ctypes.c_void_p),('mode',ctypes.POINTER(ctypes.c_int)),('layer',ctypes.c_int)]
oldtask=KtDirectCpuMoeBackend._make_forward_task
def task(self,**kw):
 backends[self.layer_idx]=self;fn,original=oldtask(self,**kw);arg=Args(None,fn,original,ctypes.pointer(mode),self.layer_idx);keep.append(arg);return(ctypes.cast(lib.dispatch,ctypes.c_void_p).value,ctypes.addressof(arg))
KtDirectCpuMoeBackend._make_forward_task=task
KtDirectCPUBuffer.buffer_depth=32
oldrun=ModelRunner.run_verify;calls=0;finished=False
def run(self,*a,**kw):
 global calls,finished
 calls+=1;result=oldrun(self,*a,**kw)
 if calls!=12 or finished:return result
 finished=True;torch.cuda.synchronize();self._flush_pending_prefetch_metadata(block=True)
 with self._prefetch_runtime_lock:
  torch.cuda.synchronize();graphs=self.verify_kt_hybrid_segment_graphs[9];gv=self.verify_graph_vars
  def replay():
   for g in graphs:g.replay()
   torch.cuda.synchronize()
  mode.value=0
  for _ in range(3):replay()
  reference=gv['hidden_states'].clone();torch.cuda.synchronize()
  values={k:[] for k in [0,1,2,3]};valid={k:True for k in values};rng=random.Random(0)
  for rep in range(15):
   order=list(values);rng.shuffle(order)
   for k in order:
    mode.value=k;t=time.perf_counter();replay();elapsed=(time.perf_counter()-t)*1000
    if rep>=3:values[k].append(elapsed)
    valid[k]=valid[k] and torch.equal(gv['hidden_states'],reference)
  mode.value=0;replay()
  layer_records=[]
  buffer=KtDirectCPUBuffer.get_buffer(torch.empty((9,2048),device='cuda',dtype=torch.bfloat16),6)
  for idx,backend in sorted(backends.items()):
   slot=idx%32;ids=buffer[1][slot];mask=backend.gpu_expert_mask_cpu;cpu_ids=ids[~mask[ids]]
   vals=[];expected=buffer[3][slot].clone()
   for rep in range(8):
    task=oldtask(backend,batch_size_ptr=buffer[4][slot].data_ptr(),top_k=6,expert_ids_ptr=ids.data_ptr(),routing_weights_ptr=buffer[2][slot].data_ptr(),input_ptr=buffer[0][slot].data_ptr(),output_ptr=buffer[3][slot].data_ptr())
    t=time.perf_counter();backend.runtime.cpu_infer.submit(task);backend.runtime.cpu_infer.sync();ms=(time.perf_counter()-t)*1000
    if rep>=2:vals.append(ms)
   assert torch.equal(buffer[3][slot],expected),idx
   layer_records.append({'layer':idx,'cpu_routes':cpu_ids.numel(),'cpu_experts':cpu_ids.unique().numel(),'native_ms':statistics.mean(vals)})
  layer_ablation=[]
  for idx in sorted(backends):
   mode.value=100+idx;vals=[]
   for rep in range(4):
    t=time.perf_counter();replay();ms=(time.perf_counter()-t)*1000
    if rep:vals.append(ms)
   layer_ablation.append({'layer':idx,'graph_ms':statistics.mean(vals),'hidden_equal':torch.equal(gv['hidden_states'],reference)})
  mode.value=0;replay()
  output={'scope':'Frozen full model segmented CUDA graph, actual model weights and inputs, no prefetch or metadata host processing during replay','buffer_depth':32,'layer_cpu':layer_records,'layer_ablation':layer_ablation,'timings_ms':values,'mean_ms':{k:statistics.mean(v) for k,v in values.items()},'hidden_states_bitwise_equal':valid,'modes':{0:'all CPU live',1:'all CPU frozen',2:'CPU layers 1..13 frozen',3:'CPU layers 14..26 frozen'}}
  (root/'frozen_verify_v2_results.json').write_text(json.dumps(output,indent=2));print('FROZEN_VERIFY',output['mean_ms'],valid,flush=True)
 return result
ModelRunner.run_verify=run
