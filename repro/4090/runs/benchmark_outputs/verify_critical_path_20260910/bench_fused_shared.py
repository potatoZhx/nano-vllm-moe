import os,sys,time,json,pathlib,statistics,ctypes,argparse,types,random
p=argparse.ArgumentParser();p.add_argument('--tag',required=True);p.add_argument('--traces',type=int,default=26);a=p.parse_args()
root=pathlib.Path(__file__).parent;src=root.parent/'verify_vs_hybrimoe_20260910'
lib=ctypes.CDLL('libnuma.so.1',use_errno=True);lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong];mask=ctypes.c_ulong(1);assert lib.set_mempolicy(2,ctypes.byref(mask),64)==0
os.sched_setaffinity(0,set(range(32)))
sys.path.insert(0,'/home/linke/nano-vllm-moe-unified')
import torch
from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend,KtDirectCPUBuffer
from nanovllm.expert.placement import build_verify_graph_safe_plan_gpu
from nanovllm.layers.fuse_moe.functional import fused_moe_linear
from nanovllm.layers.activation import SiluAndMul
torch.set_num_threads(1);torch.manual_seed(20260910);torch.set_grad_enabled(False)
E,H,I,S,K=64,2048,1408,42,6
wgcpu=torch.randn(E,I*2,H,dtype=torch.bfloat16)*.01;wdcpu=torch.randn(E,H,I,dtype=torch.bfloat16)*.01
pool={i:{'gate_up':wgcpu[i],'down':wdcpu[i]} for i in range(E)}
gpu_mask=torch.zeros(E,device='cuda',dtype=torch.bool)
b=KtDirectCpuMoeBackend(layer_idx=0,cpu_expert_pool=pool,max_routes=54,moe_intermediate_size=I,hidden_size=H,num_experts=E,num_experts_per_tok=K,gpu_expert_mask=gpu_mask,kt_num_threads=16,kt_threadpool_count=1,kt_direct_backend='avx2_bf16',kt_numa_nodes=[0],kt_capture_bs=[9])
wg=torch.randn(S,I*2,H,device='cuda',dtype=torch.bfloat16)*.01;wd=torch.randn(S,H,I,device='cuda',dtype=torch.bfloat16)*.01
sg=torch.randn(I*4,H,device='cuda',dtype=torch.bfloat16)*.01;sd=torch.randn(H,I*2,device='cuda',dtype=torch.bfloat16)*.01;act=SiluAndMul()
traces=json.loads((src/'routes.json').read_text());indices=json.loads((src/'actual_trace_indices.json').read_text())[:a.traces]
rows=[]; numeric=[]
fg=torch.cat([wg,torch.stack([torch.cat([sg[:I],sg[2*I:3*I]]),torch.cat([sg[I:2*I],sg[3*I:]])])]);fd=torch.cat([wd,torch.stack([sd[:,:I].contiguous(),sd[:,I:].contiguous()])])
variants=['cpu_graph','gpu_graph','routed_serial','routed_overlap','shared_after','shared_overlap','compact_shared_overlap','fused_shared_overlap','fused_gpu_only']
for ti in indices:
 t=traces[ti];ids=torch.tensor(t['ids'],device='cuda',dtype=torch.int64);status=torch.tensor(t['status'],device='cuda');miss=set(ids[status==2].tolist());cached=set(ids[status==1].tolist());cached=sorted(cached|set([e for e in range(E) if e not in miss and e not in cached][:S-len(cached)]))
 slots=torch.tensor(cached,device='cuda');lut=torch.full((E,),-1,device='cuda',dtype=torch.int64);lut[slots]=torch.arange(S,device='cuda');gpu_mask.copy_(lut>=0)
 cache=types.SimpleNamespace(get_cached_expert_mask=lambda:gpu_mask,get_slot_to_expert_lut=lambda:slots,expert_to_slot_lut=lut,num_slots=S)
 x=torch.randn(9,H,device='cuda',dtype=torch.bfloat16)*.1;rw=torch.full((9,K),1/K,device='cuda',dtype=torch.float32)
 plans={c:build_verify_graph_safe_plan_gpu(1,ids,rw,cache,E,c) for c in [False,True]};gxs={c:x[plans[c].gpu_route_indices//6] for c in plans}
 def gpu(c=False):return fused_moe_linear(act(fused_moe_linear(gxs[c],wg,plans[c].gpu_m_sizes)),wd,plans[c].gpu_m_sizes)
 fm=torch.cat([plans[False].gpu_m_sizes,torch.tensor([9,9],device='cuda',dtype=torch.int32)]);fx=torch.cat([gxs[False],x,x])
 def fused():return fused_moe_linear(act(fused_moe_linear(fx,fg,fm)),fd,fm)
 def shared():return torch.nn.functional.linear(act(torch.nn.functional.linear(x,sg)),sd)
 def run(v):
  if v=='gpu_graph':gpu();return shared()
  if v=='fused_gpu_only':return fused()
  b.begin_forward_graph_verify(x,ids,rw)
  if v=='routed_serial':
   out=b.finish_forward_graph_verify(x);gpu();return out
  if v=='fused_shared_overlap':fused()
  elif v!='cpu_graph':gpu(v=='compact_shared_overlap')
  if v in ['shared_overlap','compact_shared_overlap','fused_shared_overlap','fused_gpu_only']:shared()
  out=b.finish_forward_graph_verify(x)
  if v=='shared_after':shared()
  return out
 # Native reference on exactly the same inputs, ids, weights and mask.
 b._refresh_gpu_expert_mask(non_blocking=False);buf=KtDirectCPUBuffer.get_buffer(x,K)
 buf[0][0].copy_(x);buf[1][0].copy_(ids);buf[2][0].copy_(rw);torch.cuda.synchronize()
 def task():return b._make_forward_task(batch_size_ptr=buf[4][0].data_ptr(),top_k=K,expert_ids_ptr=buf[1][0].data_ptr(),routing_weights_ptr=buf[2][0].data_ptr(),input_ptr=buf[0][0].data_ptr(),output_ptr=buf[3][0].data_ptr())
 vals=[]
 for rep in range(25):
  q=task();start=time.perf_counter();b.runtime.cpu_infer.submit(q);b.runtime.cpu_infer.sync();elapsed=(time.perf_counter()-start)*1000
  if rep>=5:vals.append(elapsed)
 reference=buf[3][0].clone();rows.append({'trace':ti,'variant':'cpu_native','ms':statistics.mean(vals),'samples':vals})
 fy=fused();sref=shared();ss=fy[-18:-9]+fy[-9:];err=(ss.float()-sref.float());numeric.append({'trace':ti,'shared_relative_l2':float(err.norm()/sref.float().norm()),'shared_max_abs':float(err.abs().max()),'bitwise_equal':torch.equal(ss,sref)})
 graphs={};outs={}
 for v in variants:
  for _ in range(2):run(v)
  torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):outs[v]=run(v)
  graphs[v]=g
 values={v:[] for v in variants};rng=random.Random(ti)
 for rep in range(25):
  order=list(variants);rng.shuffle(order)
  for v in order:
   start=time.perf_counter();graphs[v].replay();torch.cuda.synchronize();elapsed=(time.perf_counter()-start)*1000
   if rep>=5:values[v].append(elapsed)
   if rep==24 and v not in ['gpu_graph','fused_gpu_only']:assert torch.equal(outs[v].cpu(),reference),(ti,v)
 for v in variants:rows.append({'trace':ti,'variant':v,'ms':statistics.mean(values[v]),'samples':values[v]})
 print(ti,{v:round(statistics.mean(values[v]),4) for v in variants},flush=True)
 summary={v:statistics.mean(r['ms'] for r in rows if r['variant']==v) for v in ['cpu_native']+variants}
 (root/(a.tag+'.json')).write_text(json.dumps({'gpu':os.getenv('CUDA_VISIBLE_DEVICES'),'numa':0,'affinity':sorted(os.sched_getaffinity(0)),'rows':rows,'summary':summary,'numerics':numeric},indent=2))
print(summary,flush=True);os._exit(0)
