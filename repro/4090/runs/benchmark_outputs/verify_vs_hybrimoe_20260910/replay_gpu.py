import os,sys,json,pathlib,types,statistics,argparse
p=argparse.ArgumentParser();p.add_argument('--ncu',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).parent
sys.path.insert(0,'/home/linke/nano-vllm-moe-unified')
import torch
from nanovllm.expert.placement import build_verify_graph_safe_plan_gpu
from nanovllm.layers.fuse_moe.functional import fused_moe_linear
from nanovllm.layers.activation import SiluAndMul
torch.manual_seed(20260910);torch.set_grad_enabled(False);torch.set_num_threads(1)
E,H,I,S=64,2048,1408,42
wg=torch.randn(S,I*2,H,device='cuda',dtype=torch.bfloat16)*.01;wd=torch.randn(S,H,I,device='cuda',dtype=torch.bfloat16)*.01;act=SiluAndMul()
rs=json.load(open(root/'routes.json'));indices=json.load(open(root/'actual_trace_indices.json'));indices=indices[:26]
out=[]
for ti in indices[:1] if a.ncu else indices:
 t=rs[ti];ids=torch.tensor(t['ids'],device='cuda',dtype=torch.int64);status=torch.tensor(t['status'],device='cuda');cpu=set(ids[status==2].tolist());cached=set(ids[status==1].tolist());cached=sorted(cached|set([e for e in range(E) if e not in cpu and e not in cached][:S-len(cached)]));assert len(cached)==S
 slots=torch.tensor(cached,device='cuda');lut=torch.full((E,),-1,device='cuda',dtype=torch.int64);lut[slots]=torch.arange(S,device='cuda');mask=lut>=0
 cache=types.SimpleNamespace(get_cached_expert_mask=lambda:mask,get_slot_to_expert_lut=lambda:slots,expert_to_slot_lut=lut,num_slots=S)
 rw=torch.full(ids.shape,1/6,device='cuda',dtype=torch.float32);x=torch.randn(9,H,device='cuda',dtype=torch.bfloat16)
 for compact in [False,True]:
  plan=build_verify_graph_safe_plan_gpu(1,ids,rw,cache,E,compact);ix=plan.gpu_route_indices//6;gx=x[ix];ms=plan.gpu_m_sizes
  def fn():return fused_moe_linear(act(fused_moe_linear(gx,wg,ms)),wd,ms)
  if a.ncu:
   y=fn();torch.cuda.synchronize();break
  for _ in range(4):fn()
  torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
  with torch.cuda.graph(g):y=fn()
  vals=[]
  for _ in range(20):
   start=torch.cuda.Event(enable_timing=True);end=torch.cuda.Event(enable_timing=True);start.record();g.replay();end.record();end.synchronize();vals.append(start.elapsed_time(end))
  counts=ms.tolist();out.append({'trace':ti,'compact':compact,'mean_ms':statistics.mean(vals),'active_experts':sum(v>0 for v in counts),'routes_computed':sum(counts),'m_sizes':counts})
 if a.ncu:break
(root/('gpu_ncu_shapes.json' if a.ncu else 'gpu_replay.json')).write_text(json.dumps(out,indent=2))
if out:print({str(c):statistics.mean(r['mean_ms'] for r in out if r['compact']==c) for c in [False,True]})
