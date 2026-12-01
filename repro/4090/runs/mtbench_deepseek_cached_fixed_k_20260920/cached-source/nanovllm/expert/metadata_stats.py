"""Equivalent integer histogram statistics for CPU-owned routing metadata."""
import numpy as np
import torch


def histogram_statistics_numpy(meta):
    """Return logical totals and execution arrays, or None for the Torch path.

    Only complete CPU integer histograms use this path. Raw routing, diagnostic
    overrides and other representations keep the reference implementation.
    Returned arrays are consumed before the caller releases the metadata lease.
    """
    ids = getattr(meta, "aggregated_expert_ids", None)
    counts = getattr(meta, "aggregated_activation_count", None)
    status = getattr(meta, "expert_status", None)
    execution = getattr(meta, "execution_activation_count", None)
    tensors = [ids, counts, status] + ([] if execution is None else [execution])
    if any(t is None or t.device.type != "cpu" or t.ndim != 1 for t in tensors):
        return None
    integer_types = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)
    if any(t.dtype not in integer_types for t in tensors):
        return None
    ids_np, counts_np, status_np = ids.numpy(), counts.numpy(), status.numpy()
    if ids_np.size != counts_np.size or (ids_np.size and
            (ids_np.min() < 0 or ids_np.max() >= status_np.size)):
        return None
    if execution is not None and execution.numel() != status.numel():
        return None
    miss = status_np[ids_np] == 2
    logical = (float(counts_np.sum(dtype=np.int64)), float(np.count_nonzero(counts_np > 0)),
               float(counts_np[miss].sum(dtype=np.int64)), float(np.count_nonzero(miss)))
    execution_np = None if execution is None else execution.numpy().astype(np.int64, copy=False)
    cpu_np = None if execution_np is None else np.where(status_np == 2, execution_np, 0)
    return logical, execution_np, cpu_np
