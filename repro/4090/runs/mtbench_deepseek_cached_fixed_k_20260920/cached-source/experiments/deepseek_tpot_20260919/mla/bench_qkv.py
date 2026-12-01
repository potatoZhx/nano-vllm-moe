import json
from types import SimpleNamespace
from pathlib import Path
import torch
import torch.nn.functional as F
from nanovllm.layers.deepseek_mla import prepare_deepseek_qkv
from nanovllm.models.deepseek_v2 import DeepseekV2YarnRotaryEmbedding

torch.set_num_threads(1)
results=[]
for tokens in [1, 7, 128, 2048]:
    dtype=torch.bfloat16
    heads,nope,rope,value=16,128,64,128
    config=SimpleNamespace(qk_rope_head_dim=rope,rope_scaling={'type':'yarn','factor':40,'mscale':0.707,'mscale_all_dim':0.707},rope_theta=10000,max_position_embeddings=4096)
    rotary=DeepseekV2YarnRotaryEmbedding(config).cuda().to(dtype)
    q=torch.randn(tokens,heads,nope+rope,device='cuda',dtype=dtype)
    kv=torch.randn(tokens,heads,nope+value,device='cuda',dtype=dtype)
    latent=torch.randn(tokens,512+rope,device='cuda',dtype=dtype)
    k_pe=latent[:,512:]
    positions=torch.randint(0,4096,(tokens,),device='cuda')
    def reference():
        q_nope,q_rope=q.split([nope,rope],-1)
        k_nope,v=kv.split([nope,value],-1)
        qr,kr=rotary(positions,q_rope,k_pe.view(-1,1,rope))
        return torch.cat((q_nope,qr),-1),torch.cat((k_nope,kr.expand(-1,heads,-1)),-1),F.pad(v,(0,nope+rope-value))
    def fused():
        return prepare_deepseek_qkv(positions,q,kv,k_pe,rotary.cos_sin_cache,nope,rope,value)
    def measure(fn):
        for _ in range(10): fn()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for _ in range(100): result=fn()
        for _ in range(3): graph.replay()
        pairs=[]
        for _ in range(10):
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record(); graph.replay(); end.record()
            pairs.append((start,end))
        torch.cuda.synchronize()
        return sum(start.elapsed_time(end) for start,end in pairs)/len(pairs)/100*1000
    a,b=measure(reference),measure(fused)
    row={'tokens':tokens,'reference_us':a,'fused_us':b,'speedup':a/b,'saved_27_layers_ms':(a-b)*27/1000}
    results.append(row)
    print(json.dumps(row),flush=True)
Path(__file__).with_suffix('.json').write_text(json.dumps(results,indent=2)+'\n')
