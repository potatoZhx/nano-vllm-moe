import os,sys,json,pathlib,ctypes,collections,time
root=pathlib.Path(__file__).parent
sys.path[:0]=['/home/linke/baseline_docs','/home/linke/HybriMoE']
lib=ctypes.CDLL('libnuma.so.1',use_errno=True);lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong];mask=ctypes.c_ulong(1<<int(os.getenv('DIAG_NUMA_NODE','0')));assert lib.set_mempolicy(2,ctypes.byref(mask),64)==0
import torch
import bench_hybrimoe_tpot as bench
origbuild=bench.build_model
active=[]; records=[]
def span(label,fn):
 def wrapped(*a,**kw):
  if not torch.cuda.is_current_stream_capturing():return fn(*a,**kw)
  start=torch.cuda.Event(enable_timing=True,external=True);end=torch.cuda.Event(enable_timing=True,external=True);start.record();result=fn(*a,**kw);end.record();active.append((label,start,end));return result
 return wrapped
def build(args):
 b=origbuild(args)
 from ktransformers.operators.experts import KExpertsCPU
 for meth in ['submit_for_one_decode','sync_for_one_decode']:
  setattr(KExpertsCPU,meth,span('cpu.'+meth,getattr(KExpertsCPU,meth)))
 for idx,layer in enumerate(b['model'].model.layers):
  layer.forward=span('layer.total',layer.forward)
  layer.self_attn.forward=span('attention',layer.self_attn.forward)
  layer.mlp.forward=span('moe' if idx else 'dense_mlp',layer.mlp.forward)
  if idx and hasattr(layer.mlp,'shared_experts'):layer.mlp.shared_experts.forward=span('shared',layer.mlp.shared_experts.forward)
 from ktransformers.util.cuda_graph_runner import CUDAGraphRunner
 cap=CUDAGraphRunner.capture;fwd=CUDAGraphRunner.forward
 def capture(self,*a,**kw):
  active.clear();result=cap(self,*a,**kw);self.diag_events=list(active);return result
 def forward(self,*a,**kw):
  t=time.perf_counter();result=fwd(self,*a,**kw);wall=(time.perf_counter()-t)*1000;s=collections.defaultdict(float)
  for label,start,end in self.diag_events:s[label]+=start.elapsed_time(end)
  records.append({'wall_ms':wall,'events_ms':dict(s)})
  (root/os.getenv('DIAG_EVENTS_FILE','hyb_events.json')).write_text(json.dumps(records,indent=2));return result
 CUDAGraphRunner.capture=capture;CUDAGraphRunner.forward=forward
 return b
bench.build_model=build
raise SystemExit(bench.main())
