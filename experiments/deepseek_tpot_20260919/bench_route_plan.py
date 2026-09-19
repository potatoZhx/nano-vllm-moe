import json
import os
import random
import torch
from nanovllm.expert.placement import _build_grouped_layout_for_contiguous_routes

slots = torch.tensor([41, 0, 11, 0, 4, 11], device="cuda", dtype=torch.int64)
graphs = {}
for enabled in ("0", "1"):
    os.environ["NANOVLLM_DEEPSEEK_ROUTE_PLAN"] = enabled
    for _ in range(3):
        outputs = _build_grouped_layout_for_contiguous_routes(slots, 42)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(100):
            outputs = _build_grouped_layout_for_contiguous_routes(slots, 42)
    graphs[enabled] = graph

samples = {"0": [], "1": []}
for _ in range(10):
    keys = ["0", "1"]
    random.shuffle(keys)
    for key in keys:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(20):
            graphs[key].replay()
        end.record()
        end.synchronize()
        samples[key].append(start.elapsed_time(end) / 2000)
print(json.dumps({key:sum(times)/len(times) for key,times in samples.items()}, indent=2))
