"""Use four independent expert banks to avoid warm single-projection L2 bias."""
import json
import random
import torch
from nanovllm.layers.activation import SiluAndMul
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


def time_graph(graph, repeats=100):
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats / 4


torch.manual_seed(123)
random.seed(123)
torch.cuda.set_device(0)
act = SiluAndMul()
banks = [(torch.randn(6, 2048, device="cuda", dtype=torch.bfloat16),
          torch.randn(42, 2816, 2048, device="cuda", dtype=torch.bfloat16) * 0.02,
          torch.randn(42, 2048, 1408, device="cuda", dtype=torch.bfloat16) * 0.02)
         for _ in range(4)]
for slots in ([0, 1, 4, 11, 25, 41], [0, 0, 11, 11, 25, 25], [41] * 6):
    counts = torch.bincount(torch.tensor(slots, device="cuda"), minlength=42).int()
    def run(kernel):
        return tuple(kernel(act(kernel(x, gu, counts)), down, counts) for x, gu, down in banks)
    base, reference = graph_of(lambda: run(grouped_gemm_forward))
    cand, candidate = graph_of(lambda: run(route_gemm_forward))
    assert all(torch.equal(a, b) for a, b in zip(reference, candidate))
    samples = {"base": [], "route": []}
    for _ in range(7):
        order = [("base", base), ("route", cand)]
        random.shuffle(order)
        for name, graph in order:
            samples[name].append(time_graph(graph))
    print(json.dumps(dict(slots=slots, equal=True,
                          **{name+"_ms": sum(times)/len(times) for name,times in samples.items()})), flush=True)
