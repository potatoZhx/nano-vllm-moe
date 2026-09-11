"""Small, synchronous Python results using an asynchronous pinned D2H copy.

Waiting on an event preserves the producer dependency without making a
pageable D2H call on the legacy default stream. That call can hold up weight
H2D submission on another host thread while CPU expert callbacks run.
"""
from collections import OrderedDict
import threading

import torch


_LOCAL = threading.local()
_MAX_ENTRIES = 16
_MAX_BYTES = 64 * 1024


def _to_host(tensor: torch.Tensor, pinned: bool) -> torch.Tensor:
    if (not pinned or tensor.device.type != "cuda"
            or tensor.numel() * tensor.element_size() > _MAX_BYTES
            or tensor.layout != torch.strided):
        return tensor
    # The pool never escapes as a tensor: the caller converts to an owned
    # Python value before another read can reuse the buffer. Threads and CUDA
    # devices have separate entries; every reuse follows event completion.
    with torch.cuda.device(tensor.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Python CUDA readback is not allowed during graph capture")
        pool = getattr(_LOCAL, "pool", None)
        if pool is None:
            pool = _LOCAL.pool = OrderedDict()
        key = (tensor.device.index, tuple(tensor.shape), tensor.dtype)
        entry = pool.pop(key, None)
        if entry is None:
            entry = (torch.empty(tensor.shape, dtype=tensor.dtype,
                                 device="cpu", pin_memory=True), torch.cuda.Event())
        pool[key] = entry
        if len(pool) > _MAX_ENTRIES:
            pool.popitem(last=False)
        host, ready = entry
        host.copy_(tensor.detach(), non_blocking=True)
        ready.record(torch.cuda.current_stream(tensor.device))
        ready.synchronize()
        return host


def readback_list(tensor: torch.Tensor, *, pinned: bool = False):
    """Return an owned Python list (or scalar for a zero-dimensional tensor)."""
    return _to_host(tensor, pinned).tolist()


def readback_item(tensor: torch.Tensor, *, pinned: bool = False):
    """Return a Python scalar, preserving Tensor.item's shape validation."""
    if tensor.numel() != 1:
        return tensor.item()
    return _to_host(tensor, pinned).item()
