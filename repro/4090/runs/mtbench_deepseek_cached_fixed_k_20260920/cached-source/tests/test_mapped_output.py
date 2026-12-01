"""Mapped output correctness: raw BF16 bits, changing host data and graph reuse."""
import ctypes
import gc
from unittest.mock import patch
import weakref

import pytest
import torch

from nanovllm.layers.fuse_moe.mapped_output import make_mapped_output_copy


def test_cpu_destination_uses_fallback():
    source = torch.arange(16, dtype=torch.float32)
    target = torch.empty_like(source)
    assert make_mapped_output_copy(source, target) is None


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@cuda
@pytest.mark.parametrize('batch', [1, 2, 3, 5, 7, 9, 10, 16])
def test_graph_replays_copy_updated_bf16_bits(batch):
    source = torch.empty((batch,2048), dtype=torch.bfloat16, pin_memory=True)
    target = torch.empty_like(source, device='cuda')
    plan = make_mapped_output_copy(source, target)
    assert plan is not None
    plan.copy()  # Compile outside capture.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        plan.copy()
    for seed in range(20):
        generator = torch.Generator().manual_seed(seed)
        # Include all bit patterns: NaNs, infinities, signed zero, subnormals.
        bits = torch.randint(-32768,32768,source.shape,dtype=torch.int16,generator=generator)
        source.view(torch.int16).copy_(bits)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(target.cpu().view(torch.int16), bits)


@cuda
def test_kernel_follows_host_callback_and_buffer_reuse():
    from nanovllm.layers.fuse_moe.cuda_host_callback import register_host_callback, launch_host_callback
    sources = [torch.zeros(2048, dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
    targets = [torch.empty_like(x, device='cuda') for x in sources]
    plans = [make_mapped_output_copy(s,t) for s,t in zip(sources,targets)]
    assert all(plan is not None for plan in plans)
    snapshots = [torch.empty_like(targets[0]) for _ in range(12)]
    # Plain CPU byte copies inside callbacks: no CUDA API is invoked there.
    patterns = [torch.full((2048,), i, dtype=torch.bfloat16) for i in range(12)]
    ids = []
    for i in range(12):
        def publish(i=i):
            ctypes.memmove(sources[i%2].data_ptr(),patterns[i].data_ptr(),sources[i%2].nbytes)
        ids.append(register_host_callback(publish))
    for plan in plans:plan.copy()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        stream = torch.cuda.current_stream().cuda_stream
        for i in range(12):
            launch_host_callback(stream,ids[i])
            plans[i%2].copy()
            snapshots[i].copy_(targets[i%2])
    for replay in range(30):
        for i,p in enumerate(patterns):p.fill_(replay*12+i)
        graph.replay()
        torch.cuda.synchronize()
        for actual,expected in zip(snapshots,patterns):
            assert torch.equal(actual.cpu(),expected)


@cuda
def test_plan_keeps_host_allocation_alive():
    source = torch.ones(2048, dtype=torch.bfloat16, pin_memory=True)
    target = torch.empty_like(source, device='cuda')
    reference = weakref.ref(source)
    plan = make_mapped_output_copy(source,target)
    assert plan is not None
    del source
    gc.collect()
    assert reference() is not None
    plan.copy()
    torch.cuda.synchronize()
    assert torch.equal(target.cpu(),torch.ones_like(target,device='cpu'))


@cuda
def test_unsupported_layout_size_dtype_and_mapping_fall_back():
    cpu = torch.empty(2048,dtype=torch.bfloat16,pin_memory=True)
    gpu = torch.empty_like(cpu,device='cuda')
    assert make_mapped_output_copy(torch.empty_like(cpu,pin_memory=False),gpu) is None
    assert make_mapped_output_copy(cpu,gpu.to(torch.float16)) is None
    assert make_mapped_output_copy(cpu[::2],gpu[::2]) is None
    assert make_mapped_output_copy(cpu[1:],gpu[1:]) is None
    assert make_mapped_output_copy(torch.empty(65538,dtype=torch.uint8,pin_memory=True),
                                   torch.empty(65538,dtype=torch.uint8,device='cuda')) is None
    with patch('nanovllm.layers.fuse_moe.mapped_output._device_pointer', return_value=None):
        assert make_mapped_output_copy(cpu,gpu) is None
