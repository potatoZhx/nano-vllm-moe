"""Check native adapter against original expert outputs, eager and CUDA graph."""
import json
from pathlib import Path
import torch
from kt_kernel import kt_kernel_ext as k
from instrument import NativeTrace

torch.manual_seed(42)
trace = NativeTrace()
p = k.WorkerPoolConfig()
p.subpool_count = 1
p.subpool_numa_map = [0]
p.subpool_thread_count = [2]
r = k.CPUInfer(p)
mask = torch.zeros(2, dtype=torch.bool, pin_memory=True)
c = k.moe.MOEConfig(2, 1, 64, 64, mask.data_ptr())
c.pool = r.backend_
c.max_len = 5
c.load = False
c.save = False
weights = [torch.randn(2, 64, 64, dtype=torch.bfloat16) * .02 for _ in range(3)]
for name, w in zip(('gate_projs', 'up_projs', 'down_projs'), weights):
    setattr(c, name, [[w[i].data_ptr() for i in range(2)]])
for name in ('gate_scales', 'up_scales', 'down_scales'):
    setattr(c, name, [[0, 0]])
m = k.moe.AVX2BF16_MOE(c)
r.submit(m.load_weights_task(0))
r.sync()
x = torch.randn(5, 64, dtype=torch.bfloat16, pin_memory=True)
ids = torch.tensor([[0], [1], [0], [1], [0]], dtype=torch.int64, pin_memory=True)
rw = torch.ones(5, 1, dtype=torch.float32, pin_memory=True)
y = torch.empty_like(x, pin_memory=True)
n = torch.tensor([5], dtype=torch.int32, pin_memory=True)
task = m.forward_task(n.data_ptr(), 1, ids.data_ptr(), rw.data_ptr(), x.data_ptr(), y.data_ptr(), False)
wrapped = trace.wrap(task, mask.data_ptr(), 0)
trace.install_sync()
device_output = torch.empty_like(y, device='cuda')
torch.cuda.cudart().cudaProfilerStart()
checks = []
for cached in (False, True):
    mask[0] = cached
    r.submit(task); r.sync(); expected = y.clone()
    trace.enable(True)
    r.submit(wrapped); r.sync()
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        stream = torch.cuda.current_stream().cuda_stream
        r.submit_with_cuda_stream(stream, wrapped)
        r.sync_with_cuda_stream(stream, 0)
        device_output.copy_(y, non_blocking=True)
    for _ in range(3):
        y.zero_(); g.replay(); torch.cuda.synchronize()
        torch.testing.assert_close(y, expected, rtol=0, atol=0)
    checks.append(dict(cached_expert_zero=cached, bitwise_identical=True, graph_replays=3))
trace.enable(False)
torch.cuda.cudart().cudaProfilerStop()
result = dict(abi=trace.abi, checks=checks)
(Path(__file__).parent / 'smoke_native.json').write_text(json.dumps(result, indent=2)+'\n')
print(json.dumps(result, indent=2))
