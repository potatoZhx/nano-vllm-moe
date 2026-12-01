"""Registry of ``NANOVLLM_*`` environment variables.

Single source of truth for every environment knob the engine reads. Grades
follow ``docs/config_inventory_and_deprecation.md``:

* ``kept``     — mainline functionality or diagnostics
* ``absorb``   — kept, but slated to become a Config field / constant
* ``P1``/``P2``— only reachable from deprecated code paths

Call sites should migrate to :func:`env_get` / :func:`env_flag` as files are
touched; the raw ``os.getenv`` reads still behave identically because the
defaults registered here mirror them exactly.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class EnvVar:
    name: str
    default: str
    consumer: str
    purpose: str
    grade: str  # kept | absorb | P1 | P2


ENV_VARS: tuple[EnvVar, ...] = (
    # -- mainline functional (§4.1) ------------------------------------------------
    EnvVar("NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER", "1",
           "expert/prefetcher.py:1685", "verify segment candidate scan cap = budget x multiplier", "absorb"),
    EnvVar("NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA", "1",
           "engine/model_runner.py:5707", "defer verify segment metadata offload to end of round", "absorb"),
    EnvVar("NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC", "0",
           "engine/model_runner.py:560", "async worker for verify boundary prefetch", "absorb"),
    # -- profile / debug (§4.2) ----------------------------------------------------
    EnvVar("NANOVLLM_DRAFT_DEFER_SEGMENT_METADATA", "0",
           "engine/model_runner.py:2442", "defer draft segment metadata submission", "kept"),
    EnvVar("NANOVLLM_PREFETCH_SKIP_OBSERVE", "0",
           "engine/model_runner.py:151", "skip prefetch metadata observation", "kept"),
    EnvVar("NANOVLLM_DEBUG_PREFETCH_SUBMIT", "0",
           "engine/model_runner.py:5261; expert/prefetcher.py:1949", "prefetch submit debug logging", "kept"),
    EnvVar("NANOVLLM_VERIFY_DISABLE_RUNTIME_METADATA", "0",
           "engine/model_runner.py:581", "disable verify runtime metadata (alias 1/2)", "kept"),
    EnvVar("NANOVLLM_VERIFY_SKIP_METADATA_OFFLOAD", "0",
           "engine/model_runner.py:584", "disable verify metadata offload (alias 2/2)", "kept"),
    EnvVar("NANOVLLM_VERIFY_SKIP_SYNC_METADATA_READBACK", "0",
           "engine/model_runner.py:5536", "skip synchronous metadata profile readback", "kept"),
    EnvVar("NANOVLLM_VERIFY_SYNC_METADATA_PROFILE_READBACK", "0",
           "engine/model_runner.py:5712", "force synchronous metadata profile readback", "kept"),
    EnvVar("NANOVLLM_VERIFY_METADATA_LIGHTWEIGHT", "0",
           "expert/runtime_meta.py:113", "lightweight verify metadata mode", "kept"),
    EnvVar("NANOVLLM_VERIFY_METADATA_OMIT_SCORE_SUM", "0",
           "expert/runtime_meta.py:116", "omit score_sum from verify metadata", "kept"),
    EnvVar("NANOVLLM_VERIFY_METADATA_OMIT_STATUS", "0",
           "expert/runtime_meta.py:118", "omit status from verify metadata", "kept"),
    EnvVar("NANOVLLM_VERIFY_COST_MODEL_PROFILE", "0",
           "engine/model_runner.py:3867; expert/runtime_meta.py:126", "verify cost model profiling", "kept"),
    EnvVar("NANOVLLM_TRANSFER_AWARE_PROFILE", "0",
           "expert/runtime_meta.py:129", "v3 ground-truth profile (OR-ed with Config field)", "kept"),
    EnvVar("NANOVLLM_LATENCY_BREAKDOWN", "0",
           "utils/verify_op_events.py:32", "low-disturbance TPOT latency breakdown", "kept"),
    EnvVar("NANOVLLM_VERIFY_OP_EVENT_TIMING", "0",
           "utils/verify_op_events.py:47", "per-op CUDA events on verify path (syncs)", "kept"),
    EnvVar("NANOVLLM_DRAFT_OP_EVENT_TIMING", "0",
           "utils/verify_op_events.py:57", "per-op CUDA events on draft path (syncs)", "kept"),
    EnvVar("NANOVLLM_VERIFY_STREAM_EVENT_TIMING", "0",
           "engine/model_runner.py:3869", "verify stream-level CUDA events", "kept"),
    EnvVar("NANOVLLM_VERIFY_BREAKDOWN_SYNC", "0",
           "engine/model_runner.py:4288", "synchronous verify breakdown collection", "kept"),
    EnvVar("NANOVLLM_VERIFY_DEEP_PROFILE", "0",
           "engine/model_runner.py:5663", "deep verify profiling", "kept"),
    EnvVar("NANOVLLM_VERIFY_DEEP_PROFILE_SYNC", "0",
           "engine/model_runner.py:5701", "synchronous deep verify profiling", "kept"),
    EnvVar("NANOVLLM_SEGMENT_CUDA_EVENT_TIMING", "0",
           "engine/model_runner.py:3724", "segment-level CUDA events (both phases)", "kept"),
    EnvVar("NANOVLLM_VERIFY_SEGMENT_CUDA_EVENT_TIMING", "0",
           "engine/model_runner.py:3725", "segment-level CUDA events (verify)", "kept"),
    EnvVar("NANOVLLM_DRAFT_SEGMENT_CUDA_EVENT_TIMING", "0",
           "engine/model_runner.py:3726", "segment-level CUDA events (draft)", "kept"),
    EnvVar("NANOVLLM_DRAFT_TORCH_PROFILE_DIR", "",
           "engine/model_runner.py:3498", "torch profiler output dir (draft)", "kept"),
    EnvVar("NANOVLLM_VERIFY_TORCH_PROFILE_DIR", "",
           "engine/model_runner.py:4338", "torch profiler output dir (verify)", "kept"),
    EnvVar("NANOVLLM_NVTX_RANGES", "0",
           "engine/profiling.py", "NVTX ranges for nsys timelines", "kept"),
    EnvVar("NANOVLLM_PREFETCH_FINE_PROFILE", "0",
           "expert/prefetcher", "fine publish/submit/segment counters", "kept"),
    EnvVar("NANOVLLM_DRAFT_PERFECT_MATCH_TRACE", "0",
           "engine/model_runner.py:196", "draft perfect-match tracing", "kept"),
    EnvVar("NANOVLLM_DRAFT_PERFECT_MATCH_TRACE_REFILL_REJECTED", "0",
           "engine/model_runner.py:198", "also trace rejected refill events", "kept"),
    EnvVar("NANOVLLM_DRAFT_PERFECT_MATCH_TRACE_DETAIL_LIMIT", "8",
           "engine/model_runner.py:200", "trace detail row limit", "kept"),
    EnvVar("NANOVLLM_DRAFT_PERFECT_MATCH_TRACE_MAX_CHECK_TOKENS", "0",
           "engine/model_runner.py:202", "max tokens to check in trace", "kept"),
    EnvVar("NANOVLLM_ACCEPTANCE_TRACE_PROBS", "0",
           "engine/speculative/acceptance.py:147", "acceptance probability ground truth (diagnostic only)", "kept"),
    EnvVar("NANOVLLM_DRAFT_GRAPH_FUSED_ASYNC_SIDE_COMPUTE", "0",
           "models/qwen3_moe.py:585; layers/fuse_moe/heterogeneous.py:193", "async CPU sidecar inside draft graph", "P2"),
    EnvVar("NANOVLLM_VG_DEBUG", "0",
           "engine/model_runner.py:5337; layers/fuse_moe/heterogeneous.py:82", "fused MoE debug", "kept"),
    EnvVar("NANOVLLM_GROUPED_GEMM_FIXED_QWEN3", "",
           "layers/fuse_moe/grouped_gemm.py:161", "force fixed RTX-3080 grouped-GEMM tiling", "kept"),
)

_BY_NAME: dict[str, EnvVar] = {v.name: v for v in ENV_VARS}


def env_var(name: str) -> Optional[EnvVar]:
    return _BY_NAME.get(name)


def env_get(name: str, default: Optional[str] = None) -> str:
    """Read a registered NANOVLLM_* variable (registry default when omitted)."""
    entry = _BY_NAME.get(name)
    fallback = entry.default if entry is not None and default is None else (default if default is not None else "")
    return os.getenv(name, fallback)


def env_flag(name: str, default: Optional[str] = None) -> bool:
    """Read a registered boolean-style variable ("1"/"0" or any truthy string)."""
    value = env_get(name, default)
    if value.lower() in {"1", "true", "yes", "on"}:
        return True
    if value.lower() in {"0", "false", "no", "off", ""}:
        return False
    return bool(value)
