import os,sys,json,pathlib,argparse,time,statistics,ctypes
p=argparse.ArgumentParser();p.add_argument('--backend',choices=['unified','hyb'],required=True);a=p.parse_args();root=pathlib.Path(__file__).parent
lib=ctypes.CDLL('libnuma.so.1',use_errno=True);lib.set_mempolicy.argtypes=[ctypes.c_int,ctypes.POINTER(ctypes.c_ulong),ctypes.c_ulong];mask=ctypes.c_ulong(1);assert lib.set_mempolicy(2,ctypes.byref(mask),64)==0
os.sched_setaffinity(0,set(range(32)))
import torch
torch.set_num_threads(1);torch.manual_seed(20260910);torch.set_grad_enabled(False)
E,H,I,K=64,2048,1408,6
gate=torch.randn(E,I,H,dtype=torch.bfloat16)*.01;up=torch.randn_like(gate)*.01;down=torch.randn(E,H,I,dtype=torch.bfloat16)*.01
if a.backend=='unified':
 sys.path.insert(0,'/home/linke/nano-vllm-moe-unified')
 from nanovllm.layers.fuse_moe.kt_direct_backend import KtDirectCpuMoeBackend
 pool={e:{'gate_up':torch.cat([gate[e],up[e]],0).contiguous(),'down':down[e].contiguous()} for e in range(E)}
 b=KtDirectCpuMoeBackend(layer_idx=0,cpu_expert_pool=pool,max_routes=54,moe_intermediate_size=I,hidden_size=H,num_experts=E,num_experts_per_tok=K,gpu_expert_mask=torch.zeros(E,dtype=torch.bool),kt_num_threads=16,kt_threadpool_count=1,kt_direct_backend='avx2_bf16',kt_numa_nodes=[0],kt_capture_bs=[1,9])
 runtime=b.runtime.cpu_infer
else:
 sys.path.insert(0,'/home/linke/HybriMoE/ktransformers/ktransformers_ext/build')
 import cpuinfer_ext as ext
 gate=gate.to(torch.float16);up=up.to(torch.float16);down=down.to(torch.float16)
 c=ext.moe.MOEConfig(E,K,H,I,64,10,1024,gate.data_ptr(),up.data_ptr(),down.data_ptr(),1,1,1,30);moe=ext.moe.MOE(c);runtime=ext.CPUInfer(16)
traces=json.loads((root/'routes.json').read_text()); results=[]
for workload in ['decode_q1_all_cpu','verify_q9_sparse_cpu']:
 prepared=[]
 for t in traces:
  ids=torch.tensor(t['ids'],dtype=torch.int64);status=torch.tensor(t['status']);q=ids.shape[0]
  if workload.startswith('decode'):ids=ids[:1].contiguous();status=torch.full_like(ids,2);q=1
  cpu=(status==2); gpu_mask=torch.ones(E,dtype=torch.bool);gpu_mask[ids[cpu]]=False
  sizes=cpu.sum(1).to(torch.int64);packed=torch.zeros_like(ids)
  for row in range(q):packed[row,:sizes[row]]=ids[row,cpu[row]]
  x=torch.randn(q,H,dtype=torch.bfloat16)*.1;y=torch.empty_like(x);rw=torch.full((q,K),1/K,dtype=torch.float32);ql=torch.tensor([q],dtype=torch.int32)
  if a.backend=='hyb':
   keep=sizes>0;packed=packed[keep].contiguous();sizes=sizes[keep].contiguous();x=x[keep].contiguous();y=y[keep].contiguous();rw=rw[keep].contiguous()
  prepared.append((ids,packed,sizes,gpu_mask,x,y,rw,ql))
 vals=[]
 for rep in range(5):
  for ti,(ids,packed,sizes,gpu_mask,x,y,rw,ql) in enumerate(prepared):
   if a.backend=='unified':
    b.gpu_expert_mask_cpu.copy_(gpu_mask);task=b._make_forward_task(batch_size_ptr=ql.data_ptr(),top_k=K,expert_ids_ptr=ids.data_ptr(),routing_weights_ptr=rw.data_ptr(),input_ptr=x.data_ptr(),output_ptr=y.data_ptr())
   elif x.shape[0]:task=moe.forward(x.shape[0],K,sizes.data_ptr(),packed.data_ptr(),rw.data_ptr(),x.data_ptr(),y.data_ptr())
   start=time.perf_counter()
   if x.shape[0]:runtime.submit(task);runtime.sync()
   ms=(time.perf_counter()-start)*1000
   if rep:vals.append({'trace':ti,'rep':rep,'ms':ms,'cpu_routes':int(sizes.sum()),'experts':int((~gpu_mask).sum())})
   assert torch.isfinite(y).all()
  print(workload,rep,flush=True)
 results.append({'workload':workload,'mean_ms':statistics.mean(v['ms'] for v in vals),'median_ms':statistics.median(v['ms'] for v in vals),'rows':vals})
(root/f'cpu_replay_{a.backend}.json').write_text(json.dumps(results,indent=2));print([(r['workload'],r['mean_ms']) for r in results],flush=True)
os._exit(0)
