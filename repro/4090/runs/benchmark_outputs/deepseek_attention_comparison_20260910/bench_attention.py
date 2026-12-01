import os,sys,json,math,time,pathlib,statistics,argparse
import torch
import torch.nn.functional as F
from safetensors import safe_open
sys.path.insert(0,'/home/linke/HybriMoE')
sys.path.insert(0,'/home/linke/nano-vllm-moe-unified')
from ktransformers.operators.triton_attention import decode_attention_fwd_grouped
from nanovllm.layers.attention import Attention
from nanovllm.utils.context import set_context
from flash_attn import flash_attn_func,flash_attn_with_kvcache,flash_attn_varlen_func
p=argparse.ArgumentParser();p.add_argument('--lengths',default='73,128,512,1024,4096,8192');p.add_argument('--memory-only',action='store_true');p.add_argument('--cold-l2',action='store_true');p.add_argument('--splits',type=int,default=4);p.add_argument('--out',required=True);a=p.parse_args()
root=pathlib.Path(a.out);root.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(1);torch.set_grad_enabled(False);torch.manual_seed(20260910)
# Compare the implementation-specific attention subgraph. Inputs begin after
# common Q/KV-A projection, KV RMSNorm and RoPE. Use real layer-1 KV-B/O weights.
model=pathlib.Path('/data1/models/DeepSeek-V2-Lite');idx=json.load((model/'model.safetensors.index.json').open())['weight_map']
def weight(name):
 key='model.layers.1.self_attn.'+name+'.weight'
 with safe_open(str(model/idx[key]),framework='pt',device='cpu') as f:return f.get_tensor(key).to('cuda')
w=weight('kv_b_proj');wo=weight('o_proj');wk=w.view(16,256,512)[:,:128,:];wv=w.view(16,256,512)[:,128:,:]
scale=192**-.5*(1+.1*.707*math.log(40))**2
rows=[]
evict=torch.empty(256*1024*1024,device='cuda',dtype=torch.uint8) if a.cold_l2 else None
def graph(fn):
 for _ in range(8):fn()
 torch.cuda.synchronize();g=torch.cuda.CUDAGraph()
 with torch.cuda.graph(g):out=fn()
 return g,out

def timings(fns):
 gs={k:graph(f) for k,f in fns.items()};values={k:[] for k in gs}
 # Interleave execution order across five repeats; 20 samples x 5 graph replays.
 for rep in range(5):
  keys=list(gs) if rep%2==0 else list(reversed(gs))
  for name in keys:
   g,_=gs[name]
   for _ in range(20):
    st=torch.cuda.Event(enable_timing=True);en=torch.cuda.Event(enable_timing=True)
    if evict is not None:evict.zero_()
    replay_count=1 if a.cold_l2 else 5
    st.record()
    for _ in range(replay_count):g.replay()
    en.record();en.synchronize();values[name].append(st.elapsed_time(en)/replay_count)
 return {k:{'mean_ms':statistics.mean(v),'median_ms':statistics.median(v),'p95_ms':sorted(v)[95]} for k,v in values.items()}

for L in map(int,a.lengths.split(',')):
 for q in [1,9]:
  pages=math.ceil(L/256);capacity=pages*256
  c=torch.randn(L,512,device='cuda',dtype=torch.bfloat16)
  pe=torch.randn(L,64,device='cuda',dtype=torch.bfloat16)*.2
  qn=torch.randn(q,16,128,device='cuda',dtype=torch.bfloat16)*.2
  qp=torch.randn(q,16,64,device='cuda',dtype=torch.bfloat16)*.2
  query=torch.cat([qn,qp],-1)
  expanded=F.linear(c,w).view(L,16,256)
  keys=torch.cat([expanded[:,:,:128],pe[:,None,:].expand(-1,16,-1)],-1)
  vals=F.pad(expanded[:,:,128:],(0,64))
  kc=torch.zeros(pages,256,16,192,device='cuda',dtype=torch.bfloat16);vc=torch.zeros_like(kc)
  kc.view(-1,16,192)[:L].copy_(keys);vc.view(-1,16,192)[:L].copy_(vals)
  latent=torch.zeros(pages,256,1,576,device='cuda',dtype=torch.bfloat16)
  latent.view(-1,576)[:L].copy_(torch.cat([c,pe],-1))
  table=torch.arange(pages,device='cuda',dtype=torch.int32).view(1,-1)
  seq=torch.tensor([L],device='cuda',dtype=torch.int32)
  slot=torch.arange(L-q,L,device='cuda',dtype=torch.int32)
  cuq=torch.tensor([0,q],device='cuda',dtype=torch.int32);cuk=torch.tensor([0,L],device='cuda',dtype=torch.int32)
  if q==1:set_context(False,slot_mapping=slot,context_lens=seq,block_tables=table)
  else:set_context(True,cu_seqlens_q=cuq,cu_seqlens_k=cuk,max_seqlen_q=q,max_seqlen_k=L,slot_mapping=slot,block_tables=table)
  att=Attention(16,192,scale,16);att.k_cache=kc;att.v_cache=vc
  def nano():
   kv=F.linear(c[-q:],w).view(q,16,256)
   kn=torch.cat([kv[:,:,:128],pe[-q:,None,:].expand(-1,16,-1)],-1)
   vn=F.pad(kv[:,:,128:],(0,64))
   qq=torch.cat([qn,qp],-1)
   o=att(qq,kn,vn)[...,:128].flatten(1,-1)
   return F.linear(o,wo)
  def flash_core():
   if q==1:return flash_attn_with_kvcache(query.unsqueeze(0),kc,vc,cache_seqlens=seq,block_table=table,softmax_scale=scale,causal=True)
   return flash_attn_varlen_func(query,kc,vc,cu_seqlens_q=cuq,cu_seqlens_k=cuk,max_seqlen_q=q,max_seqlen_k=L,block_table=table,softmax_scale=scale,causal=True)
  if q==1:
   logits=torch.empty(1,16,a.splits,513,device='cuda',dtype=torch.float32)
   qa=torch.matmul(qn.unsqueeze(0).transpose(1,2),wk).transpose(1,2)
   mla_query=torch.cat([qa,qp.unsqueeze(0)],-1).squeeze(1)
   mla_out=torch.zeros_like(qa)
   assert mla_out.stride(1)==512,mla_out.stride()
   def mla_core():
    decode_attention_fwd_grouped(mla_query,latent,latent[...,:512],mla_out,table,seq,logits,a.splits,scale,256)
    return mla_out
   def hyb():
    latent.view(-1,576)[L-1:L].copy_(torch.cat([c[-1:],pe[-1:]],-1))
    qa=torch.matmul(qn.unsqueeze(0).transpose(1,2),wk).transpose(1,2)
    qq=torch.cat([qa,qp.unsqueeze(0)],-1).squeeze(1)
    out=torch.zeros_like(qa)
    decode_attention_fwd_grouped(qq,latent,latent[...,:512],out,table,seq,logits,a.splits,scale,256)
    out=torch.matmul(out.transpose(1,2),wv.mT).transpose(1,2).reshape(q,2048)
    return F.linear(out,wo)
   funcs={'unified_path':nano,'hybrimoe_mla_path':hyb,'unified_attention_core':flash_core,'hybrimoe_mla_core':mla_core}
  else:
   def hyb():
    latent.view(-1,576)[L-q:L].copy_(torch.cat([c[-q:],pe[-q:]],-1))
    cc=latent.view(-1,576)[:L,:512];pp=latent.view(-1,576)[:L,512:]
    kv=F.linear(cc,w).view(L,16,256)
    qq=torch.empty(1,q,16,192,device='cuda',dtype=torch.bfloat16);qq[0,:,:,:128]=qn;qq[0,:,:,128:]=qp
    kk=torch.empty(1,L,16,192,device='cuda',dtype=torch.bfloat16);kk[0,:,:,:128]=kv[:,:,:128];kk[0,:,:,128:]=pp[:,None,:]
    vv=F.pad(kv[:,:,128:].view(1,L,16,128),(0,64))
    out=flash_attn_func(qq,kk,vv,softmax_scale=scale,causal=True)[...,:128].reshape(q,2048).contiguous()
    return F.linear(out,wo)
   funcs={'unified_path':nano,'hybrimoe_expand_history_path':hyb,'unified_attention_core':flash_core}
  yn=nano().clone();yh=hyb().clone();torch.cuda.synchronize()
  # FP32 mathematical reference, with causal alignment to the last q rows.
  cf=c.float();wf=w.float();ex=F.linear(cf,wf).view(L,16,256)
  kf=torch.cat([ex[:,:,:128],pe.float()[:,None,:].expand(-1,16,-1)],-1)
  scores=torch.einsum('qhd,lhd->hql',query.float(),kf)*scale
  mask=torch.arange(L,device='cuda')[None,:]>torch.arange(L-q,L,device='cuda')[:,None]
  scores.masked_fill_(mask.unsqueeze(0),-float('inf'))
  refatt=torch.einsum('hql,lhd->qhd',scores.softmax(-1),ex[:,:,128:])
  ref=F.linear(refatt.reshape(q,2048),wo.float())
  def err(y):
   delta=y.float()-ref
   return {'relative_l2':(delta.norm()/ref.norm()).item(),'max_abs':delta.abs().max().item(),'cosine':F.cosine_similarity(y.float().flatten(),ref.flatten(),dim=0).item()}
  errors={'unified':err(yn),'hybrimoe':err(yh),'pair_relative_l2':((yn.float()-yh.float()).norm()/yn.float().norm()).item()}
  assert torch.isfinite(yn).all() and torch.isfinite(yh).all()
  if max(errors['unified']['relative_l2'],errors['hybrimoe']['relative_l2'])>.05:raise RuntimeError(str(errors))
  peak={}
  for name,fn in funcs.items():
   if not name.endswith('path'):continue
   torch.cuda.synchronize();baseline=torch.cuda.memory_allocated();torch.cuda.reset_peak_memory_stats()
   yy=fn();torch.cuda.synchronize();peak[name]=torch.cuda.max_memory_allocated()-baseline
   del yy
  times={} if a.memory_only else timings(funcs)
  row={'context_tokens_including_queries':L,'query_tokens':q,'timings':times,'incremental_peak_allocated_bytes':peak,'errors':errors,'kv_cache_bytes_per_layer':{'unified':kc.numel()*2+vc.numel()*2,'hybrimoe':latent.numel()*2},'allocated_capacity_tokens':capacity}
  rows.append(row);json.dump(rows,open(root/'results.json','w'),indent=2);print(json.dumps(row),flush=True)
  del kc,vc,latent,att,funcs
  torch.cuda.empty_cache()
json.dump({'gpu':torch.cuda.get_device_name(),'torch':torch.__version__,'scale':scale,'weights':'real DeepSeek-V2-Lite layer 1 KV-B/O BF16','input':'synthetic shared post-Q/KV-A/RMSNorm/RoPE tensors; no common projection/normalization/RoPE cost','timing':'CUDA graph, five alternating-order repeats; 100 samples; 1 replay with cache thrash or 5 warm replays per sample; thrash excluded from timing','page_size':256,'mla_splits':a.splits,'cold_l2':a.cold_l2,'cache_thrash_bytes':256*1024*1024 if a.cold_l2 else 0,'cpu_affinity':sorted(os.sched_getaffinity(0))},open(root/'environment.json','w'),indent=2)
