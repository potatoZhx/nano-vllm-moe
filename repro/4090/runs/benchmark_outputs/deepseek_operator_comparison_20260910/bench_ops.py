import os,sys,time,json,statistics,argparse
import torch
p=argparse.ArgumentParser();p.add_argument('--mode',choices=['unified','hybrimoe','gpu'],required=True);p.add_argument('--out',required=True);a=p.parse_args()
import ctypes
lib=ctypes.CDLL('libnuma.so.1',use_errno=True);lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong];mask=ctypes.c_ulong(1)
assert lib.set_mempolicy(2,ctypes.byref(mask),64)==0
if a.mode=='hybrimoe':os.sched_setaffinity(0,set(range(32)))
torch.set_num_threads(1);torch.manual_seed(20260910);torch.set_grad_enabled(False)
E,H,I,K=64,2048,1408,6
results=[]
def summarize(v):return {'mean_ms':statistics.mean(v),'median_ms':statistics.median(v),'p95_ms':sorted(v)[int(len(v)*.95)]}
if a.mode!='gpu':
 gate=torch.randn(E,I,H,dtype=torch.bfloat16)*.01; up=torch.randn_like(gate)*.01;down=torch.randn(E,H,I,dtype=torch.bfloat16)*.01
 if a.mode=='unified':
  sys.path.insert(0,'/home/linke/nano-vllm-moe-unified')
  from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend
  pool={e:{'gate_up':torch.cat([gate[e],up[e]],0).contiguous(),'down':down[e].contiguous()} for e in range(E)}
  b=KtDirectCpuMoeBackend(layer_idx=0,cpu_expert_pool=pool,max_routes=54,moe_intermediate_size=I,hidden_size=H,num_experts=E,num_experts_per_tok=K,gpu_expert_mask=torch.zeros(E,dtype=torch.bool),kt_num_threads=16,kt_threadpool_count=1,kt_direct_backend='avx2_bf16',kt_numa_nodes=[0],kt_capture_bs=[1,9])
  runtime=b.runtime.cpu_infer
 else:
  import cpuinfer_ext as ext
  gate=gate.to(torch.float16);up=up.to(torch.float16);down=down.to(torch.float16)
  c=ext.moe.MOEConfig(E,K,H,I,64,10,1024,gate.data_ptr(),up.data_ptr(),down.data_ptr(),1,1,1,30)
  moe=ext.moe.MOE(c);runtime=ext.CPUInfer(16)
 for q in [1,9]:
  x=torch.randn(q,H,dtype=torch.bfloat16)*.1;y=torch.empty_like(x);rw=torch.full((q,K),1/K,dtype=torch.float32);ql=torch.tensor([q],dtype=torch.int32);sz=torch.full((q,),K,dtype=torch.int64)
  ids=torch.stack([torch.randperm(E)[:K] for _ in range(160*q)]).reshape(160,q,K).contiguous()
  values=[]
  for n in range(160):
   t=time.perf_counter()
   if a.mode=='unified':task=b._make_forward_task(batch_size_ptr=ql.data_ptr(),top_k=K,expert_ids_ptr=ids[n].data_ptr(),routing_weights_ptr=rw.data_ptr(),input_ptr=x.data_ptr(),output_ptr=y.data_ptr())
   else:task=moe.forward(q,K,sz.data_ptr(),ids[n].data_ptr(),rw.data_ptr(),x.data_ptr(),y.data_ptr())
   runtime.submit(task);runtime.sync()
   if n>=40:values.append((time.perf_counter()-t)*1000)
  assert torch.isfinite(y).all()
  row={'mode':a.mode,'q':q,'routes':q*K,'threads':16,**summarize(values)};results.append(row);print(row,flush=True)
else:
 sys.path.insert(0,'/home/linke/nano-vllm-moe-unified')
 from nanovllm.layers.fuse_moe.functional import fused_moe_linear
 from nanovllm.layers.activation import SiluAndMul
 act=SiluAndMul();wg=torch.randn(42,2*I,H,device='cuda',dtype=torch.bfloat16)*.01;wd=torch.randn(42,H,I,device='cuda',dtype=torch.bfloat16)*.01
 for q in [1,9]:
  routes=q*K;x=torch.randn(routes,H,device='cuda',dtype=torch.bfloat16)*.1
  counts=torch.bincount(torch.arange(routes)%42,minlength=42).to(device='cuda',dtype=torch.int32)
  def fn():return fused_moe_linear(act(fused_moe_linear(x,wg,counts)),wd,counts)
  for _ in range(10):fn()
  torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):y=fn()
  vals=[]
  for _ in range(120):
   start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();g.replay();end.record();end.synchronize();vals.append(start.elapsed_time(end))
  row={'mode':a.mode,'q':q,'routes':routes,'scope':'gate_up+silu+down, grouped routes, graph replay CUDA events, excludes gather/scatter/router',**summarize(vals)};results.append(row);print(row,flush=True)
json.dump({'mode':a.mode,'shape':{'experts':E,'hidden':H,'intermediate':I,'topk':K},'affinity':sorted(os.sched_getaffinity(0)),'results':results},open(a.out,'w'),indent=2)
# Native runtimes own background threads; bypass interpreter teardown after files are closed.
sys.stdout.flush();os._exit(0)
