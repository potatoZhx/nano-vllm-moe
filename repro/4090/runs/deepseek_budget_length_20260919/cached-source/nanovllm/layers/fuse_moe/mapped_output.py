"""Small pinned CPU results copied by SMs, without using the H2D copy engine.

The caller must order this kernel after CPU result completion on the compute
stream and keep the source immutable until that stream passes the kernel.
KtDirect's result-sync host node and two-slot buffer reuse provide that order.
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass

import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=["host_address"])
def _copy_mapped_output_kernel(host_address, output, WORDS: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    source = host_address.to(tl.uint64).to(tl.pointer_type(tl.uint32))
    target = output.to(tl.pointer_type(tl.uint32))
    # System-memory values change on every CPU forward. .cv discards cached
    # system-memory lines instead of reusing data from an earlier graph replay.
    values = tl.load(source + offsets, offsets < WORDS, other=0, cache_modifier=".cv")
    tl.store(target + offsets, values, offsets < WORDS)


_driver = None


def _device_pointer(host_address: int) -> int | None:
    global _driver
    if _driver is None:
        try:
            driver = ctypes.CDLL("libcuda.so.1")
        except OSError:
            return None
        driver.cuPointerGetAttribute.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_uint64]
        driver.cuPointerGetAttribute.restype = ctypes.c_int
        _driver = driver
    pointer = ctypes.c_uint64()
    # CU_POINTER_ATTRIBUTE_DEVICE_POINTER. Query the actual mapped alias rather
    # than assuming the CPU and GPU virtual addresses happen to be identical.
    error = _driver.cuPointerGetAttribute(ctypes.byref(pointer), 3, host_address)
    return int(pointer.value) if error == 0 and pointer.value else None


@dataclass
class MappedOutputCopy:
    # Strong references are required: captured graphs retain only raw pointers.
    source: torch.Tensor
    target: torch.Tensor
    device_pointer: int

    def copy(self) -> None:
        words = self.source.numel() * self.source.element_size() // 4
        _copy_mapped_output_kernel[(triton.cdiv(words, 256),)](
            self.device_pointer, self.target, words, 256, num_warps=4,
        )


def make_mapped_output_copy(source: torch.Tensor, target: torch.Tensor) -> MappedOutputCopy | None:
    """Create a reusable graph-safe copy, or select the existing DMA fallback.

    This path is intentionally limited to at most 64 KiB. Large copies benefit
    from DMA throughput; conversions and noncontiguous tensors use torch.copy_.
    """
    if source.device.type != "cpu" or target.device.type != "cuda":
        return None
    size = source.numel() * source.element_size()
    if not (0 < size <= 65536) or size % 4:
        return None
    if source.shape != target.shape or source.dtype != target.dtype:
        return None
    if not source.is_contiguous() or not target.is_contiguous() or not source.is_pinned():
        return None
    if source.data_ptr() % 4 or target.data_ptr() % 4:
        return None
    with torch.cuda.device(target.device):
        pointer = _device_pointer(source.data_ptr())
    if pointer is None:
        return None
    return MappedOutputCopy(source, target, pointer)


def warmup_mapped_output_copies(
    buckets: list[int], hidden_size: int, dtype: torch.dtype, device: torch.device,
) -> None:
    """Load copy kernels before KV sizing accounts for CUDA module memory."""
    # CPUInfer produces BF16. Other destination dtypes require the DMA path's
    # conversion and will never launch this kernel.
    if dtype != torch.bfloat16:
        return
    for bucket in sorted(set(buckets)):
        if not (0 < bucket * hidden_size * 2 <= 65536):
            continue
        source = torch.zeros((bucket, hidden_size), dtype=dtype, device="cpu", pin_memory=True)
        target = torch.empty_like(source, device=device)
        plan = make_mapped_output_copy(source, target)
        if plan is not None:
            plan.copy()
            # Host storage must remain alive until this asynchronous read ends.
            torch.cuda.current_stream(device).synchronize()
