"""Paired DeepSeek draft projection microbenchmark; CUDA_VISIBLE_DEVICES selects GPU."""
import json
import random
import torch
import triton
from nanovllm.layers.fuse_moe.grouped_gemm import grouped_gemm_forward, route_gemm_forward


def graph_of(fn):
    for _ in range(3):
        out = fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn()
    graph.replay()
    torch.cuda.synchronize()
    return graph, out


def time_graph(graph, repeats=200):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


torch.manual_seed(123)
torch.cuda.set_device(0)
results = []
for counts_list in ([0, 1, 4, 11, 25, 41], [0, 0, 11, 11, 25, 25], [41] * 6):
    counts = torch.bincount(torch.tensor(counts_list, device="cuda"), minlength=42).int()
    for N, K in ((2816, 2048), (2048, 1408)):
        x = torch.randn(6, K, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(42, N, K, device="cuda", dtype=torch.bfloat16) * 0.02
        base, reference = graph_of(lambda: grouped_gemm_forward(x, w, counts))
        cand, candidate = graph_of(lambda: route_gemm_forward(x, w, counts))
        dif = (reference.float() - candidate.float()).abs()
        case = dict(slots=counts_list, N=N, K=K, equal=torch.equal(reference, candidate),
                    max_abs=dif.max().item(), rel_l2=((reference-candidate).float().norm()/reference.float().norm()).item())
        samples = {"base": [], "route": []}
        for _ in range(5):
            order = [("base", base), ("route", cand)]
            random.shuffle(order)
            for name, graph in order:
                samples[name].append(time_graph(graph))
        case.update({name+"_ms":sum(times)/len(times) for name,times in samples.items()})
        results.append(case)
        print(json.dumps(case), flush=True)
print(json.dumps(results, indent=2), flush=True)
