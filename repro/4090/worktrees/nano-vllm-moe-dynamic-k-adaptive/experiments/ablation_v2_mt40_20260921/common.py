"""Frozen, cumulative v2 definitions. Old experiment artifacts are read-only."""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
MODELS = {"qwen": Path("/data1/models/Qwen3-30B-A3B"),
          "deepseek": Path("/data1/models/DeepSeek-V2-Lite")}
DATA = Path("/data1/datasets/mt_bench/question.jsonl")
SHAREGPT = Path("/data1/datasets/sharegpt/ShareGPT_V3_unfiltered_cleaned_split.json")
QWEN_PROFILE = ROOT / "artifacts/slot_profiles/unique_count_plot_summary_n1024.csv"
LEGACY = ROOT / "experiments/ablation_deepseek_mt40_20260920/run.py"
HELPER = ROOT / "experiments/prefetch_pipeline/deepseek_dynamic_k_adaptive_budget_20260914/run.py"
PLOT_PYTHON = "/home/linke/miniconda3/envs/ktransformers/bin/python"
RUNGS = ("A0_offload_eager", "A1_cuda_graph", "A2_cache_only_draft",
         "A3_rerouting", "A4_updater", "A5_dynamic_k")
LABELS = ("Offload eager (zero cache)", "+ CUDA Graph", "+ Uniform cache + draft",
          "+ Rerouting", "+ Updater + profiled slots", "+ Dynamic K")
KERNEL_ENV = {"NANOVLLM_DEEPSEEK_FUSED_QKV": "1", "NANOVLLM_DEEPSEEK_ROUTE_PLAN": "1",
              "NANOVLLM_DEEPSEEK_ROUTE_GEMM": "1"}


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


legacy = load_module("v2_legacy_metrics", LEGACY)
save, read, stamp = legacy.save, legacy.read, legacy.stamp


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    paths = [*ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("configs/**/*.toml"),
             *ROOT.glob("benchmarks/eval_tpot/*.py"), *HERE.glob("*.py"), LEGACY, HELPER, DATA, QWEN_PROFILE]
    for model in MODELS.values():
        paths.extend(model / name for name in ("config.json", "tokenizer_config.json", "tokenizer.json"))
    return {str(p): sha(p) for p in sorted(paths)}


def profile_path(model, output):
    return QWEN_PROFILE if model == "qwen" else output / "calibration/slot_profile.csv"


def overrides(model, rung, output):
    i = RUNGS.index(rung)
    values = legacy.overrides(rung, type("Args", (), {"fixed_k": 4})())
    values.update(heterogeneous_gpu_cache_enabled=i >= 2, heterogeneous_slots_per_layer=42,
                  heterogeneous_slots_per_layer_list=[], heterogeneous_slot_buckets=4,
                  heterogeneous_slot_max_bucket_ratio=2.0,
                  heterogeneous_slot_allocation="profile_weighted" if i >= 4 else "uniform",
                  heterogeneous_slot_profile_csv=str(profile_path(model, output)) if i >= 4 else "",
                  dist_port=39720 + i + (10 if model == "deepseek" else 0))
    if i < 2:
        values.update(draft_reroute_policy="round_robin", draft_reroute_artifact="")
    return values


def resolve(model, rung, output):
    from nanovllm.config import Config
    from nanovllm.config.file_config import HardwareInfo, resolve_config
    changes = overrides(model, rung, output)
    cpu_enabled = changes.pop("cpu_expert_execution_enabled")
    values, _, hf = resolve_config(str(MODELS[model]), "auto", changes,
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
    return Config(model=str(MODELS[model]), hf_config=hf,
                  cpu_expert_execution_enabled=cpu_enabled, **values)


def allocation(model, path):
    """Validate the input strictly; the production allocator's fallback is forbidden here."""
    import math
    from nanovllm.expert.slot_allocation import allocate_slots_per_layer, compute_layer_demand_from_csv
    n, experts, offset = (48, 128, 0) if model == "qwen" else (26, 64, 1)
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    assert {int(r["layer_idx"]) for r in rows} == set(range(n)), "profile logical layer mapping mismatch"
    assert all(math.isfinite(float(r["unique_expert_count_mean"])) and
               0 < float(r["unique_expert_count_mean"]) <= experts for r in rows), "invalid profile demand"
    demand = compute_layer_demand_from_csv(str(path))
    slots = allocate_slots_per_layer(demand, n * 42, experts, 4, 2.0)
    assert sum(slots) == n * 42 and len(set(slots)) > 1, "profile allocation must be nonuniform with exact budget"
    return {str(i + offset): s for i, s in enumerate(slots)}


def expected_slots(model, rung, output):
    i = RUNGS.index(rung)
    layers = range(48) if model == "qwen" else range(1, 27)
    return allocation(model, profile_path(model, output)) if i >= 4 else {
        str(layer): 0 if i < 2 else 42 for layer in layers}


def progress(folder, state, **details):
    import os
    save(folder / "status.json", dict(state=state, updated_at=stamp(), timestamp=time.time(),
                                    pid=os.getpid(), **details))


def install_kv_budget(blocks):
    from nanovllm.engine import model_runner
    original = model_runner._kv_cache_block_budget
    def budget(*a, **kw):
        usable, raw, reserved = original(*a, **kw)
        if usable < blocks:
            raise RuntimeError(f"only {usable} KV blocks available; need {blocks}")
        return blocks, raw, reserved
    model_runner._kv_cache_block_budget = budget


def memory_and_slots(runner, expected):
    import torch
    actual = {str(layer): cache.num_slots for layer, cache in runner.layer_caches.items()}
    assert actual == expected, (actual, expected)
    routed = staging = 0
    for cache in runner.layer_caches.values():
        routed += sum(t.untyped_storage().nbytes() for t in (cache.gate_up_buffer, cache.down_buffer))
        staging += sum(t.untyped_storage().nbytes() for t in
                       (cache.staging_gate_up_buffer, cache.staging_down_buffer) if t is not None)
        if cache.num_slots == 0:
            assert cache.slot_to_expert == [] and cache.expert_to_slot == {}
            assert not cache.cached_expert_mask.any().item() and not cache.cached_expert_mask_host.any()
    nonrouted = list(runner.model.named_parameters())
    assert all(p.device.type == "cuda" for _, p in nonrouted)
    assert not any("mlp.experts" in name for name, _ in nonrouted)
    if sum(actual.values()) == 0:
        assert routed == staging == runner.gpu_fallback_staging_bytes == runner.gpu_fallback_runtime_reserve_bytes == 0
        assert runner.prefetch_runtime is None
    return dict(slots=actual, active_expert_slots=sum(actual.values()), routed_gpu_weight_bytes=routed,
                updater_staging_weight_bytes=staging, fallback_staging_bytes=runner.gpu_fallback_staging_bytes,
                fallback_runtime_reserve_bytes=runner.gpu_fallback_runtime_reserve_bytes,
                nonrouted_parameter_bytes=sum(p.numel()*p.element_size() for _, p in nonrouted),
                shared_expert_parameter_bytes=sum(p.numel()*p.element_size() for n, p in nonrouted if "shared_experts" in n),
                cuda_allocated=torch.cuda.memory_allocated(), cuda_reserved=torch.cuda.memory_reserved(),
                cuda_max_allocated=torch.cuda.max_memory_allocated())


def weight_check(runner):
    if all(c.num_slots == 0 for c in runner.layer_caches.values()):
        assert runner.prefetch_runtime is None
        assert all(c.gate_up_buffer.numel() == c.down_buffer.numel() == 0 for c in runner.layer_caches.values())
        return dict(checked_weight_values=0, no_routed_gpu_weights=True, pending_transfers=0,
                    note="No resident routed weights to sample; fixed-input KT equivalence is checked in smoke.")
    return legacy.helper().check_weights(runner)
