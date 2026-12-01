"""Compare CPU expert compute with the same compute behind CUDA host callbacks."""
import sys, time, statistics
sys.path.insert(0, '/home/linke/HybriMoE')
import torch
from transformers import AutoConfig
from ktransformers.server.config.config import Config
import ktransformers.operators.experts as ex
from ktransformers.util.custom_gguf import GGUFLoader
Config().cpu_infer = 10
torch.set_num_threads(1)
torch.set_default_dtype(torch.bfloat16)
torch.set_grad_enabled(False)
config = AutoConfig.from_pretrained('/data1/models/Qwen3-30B-A3B')
loader = GGUFLoader('/data1/models/Qwen3-30B-A3B-gguf/')
expert = ex.KExpertsCPU('blk.1', loader, config, config.num_experts)
expert.load()
x = torch.randn(1, config.hidden_size)
ids = torch.arange(config.num_experts_per_tok).reshape(1,-1)
w = torch.ones(1,config.num_experts_per_tok,dtype=torch.float32)/config.num_experts_per_tok
xg, ig, wg = x.cuda(), ids.cuda(), w.cuda()
def direct():
    return expert.forward(x,ids,w)
def callback():
    expert.submit_for_one_decode(xg[0],ig[0],wg[0])
    return expert.sync_for_one_decode()
for fn in [direct,callback]:
    times=[]
    for i in range(30):
        torch.cuda.synchronize();t=time.perf_counter();fn();torch.cuda.synchronize();times.append(1000*(time.perf_counter()-t))
    print(fn.__name__,statistics.mean(times[5:]),'ms',flush=True)
graph=torch.cuda.CUDAGraph()
with torch.cuda.graph(graph):
    callback()
times=[]
for i in range(30):
    torch.cuda.synchronize();t=time.perf_counter();graph.replay();torch.cuda.synchronize();times.append(1000*(time.perf_counter()-t))
print('graph',statistics.mean(times[5:]),'ms',flush=True)
