"""Eight-rung, single-figure DeepSeek smoke protocol. Historical runs are read-only."""
from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import json
from pathlib import Path
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODEL = Path("/data1/models/DeepSeek-V2-Lite")
DATA = Path("/data1/datasets/mt_bench/question.jsonl")
PROFILE = ROOT / "results/ablation_v2_mt40_20260921/calibration/slot_profile.csv"
PYTHON = "/home/linke/miniconda3/envs/nano_moe_refactor/bin/python"
PLOT_PYTHON = "/home/linke/miniconda3/envs/ktransformers/bin/python"
INDICES = tuple(range(0, 40, 4))
RUNGS = ("A0_offload_eager", "A1_static_cache", "A2_draft_eager", "A3_cuda_graph",
         "A4_rerouting", "A5_updater", "A6_profiled_slots", "A7_dynamic_k")
LABELS = ("Offload\neager", "+ Static\ncache", "+ Draft\neager", "+ CUDA\nGraph",
          "+ Rerouting", "+ Updater", "+ Profiled\nslots", "+ Dynamic K")
DISABLE_UPDATER = (
    "spec_enable_prefetch", "cost_auto_calibrate", "predictive_next_segment",
    "predictive_reroute_confidence", "predictive_candidate_streaming", "predictive_rank_cache_lazy",
    "predictive_metadata_early_publish", "predictive_candidate_snapshots",
    "predictive_snapshot_reuse_unchanged", "predictive_snapshot_incremental_order",
    "predictive_segment_fence", "predictive_dynamic_budget", "predictive_adaptive_verify_budget",
    "predictive_verify_submit_after_replay",
)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


v2 = load_module("deepseek_mt10_v2_helpers", ROOT / "experiments/ablation_v2_mt40_20260921/common.py")
save, read, stamp = v2.save, v2.read, v2.stamp


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_hashes():
    sources = {*ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("configs/**/*.toml"),
               *ROOT.glob("benchmarks/eval_tpot/*.py"), *HERE.glob("*.py"),
               ROOT / "experiments/ablation_v2_mt40_20260921/common.py",
               ROOT / "experiments/ablation_deepseek_mt40_20260920/run.py",
               ROOT / "experiments/prefetch_pipeline/deepseek_dynamic_k_adaptive_budget_20260914/run.py",
               ROOT / "scripts/exp_resource_guard.py", DATA, PROFILE, PROFILE.with_name("manifest.json"),
               ROOT / "tests/test_ablation_deepseek_mt10.py",
               ROOT / "experiments/ablation_qwen_mt10_20260924/run.py",
               ROOT / "experiments/ablation_qwen_mt10_20260924/common.py",
               ROOT / "experiments/ablation_qwen_mt10_20260924/runtime.py",
               *ROOT.glob("tests/test_eager_*.py"),
               ROOT / "tests/test_small_route_layout.py",
               MODEL / "config.json", MODEL / "tokenizer_config.json", MODEL / "tokenizer.json"}
    return {str(p): sha(p) for p in sorted(sources)}


def overrides(rung):
    i = RUNGS.index(rung)
    values = dict(max_num_seqs=1, max_model_len=4096, max_num_batched_tokens=16384,
        cpu_expert_execution_enabled=True, kt_num_threads=16, kt_numa_nodes=[0],
        engine_profile=False, engine_profile_cuda_sync=False, spec_profile=False,
        dist_port=39840+i, enforce_eager=i < 3,
        inference_mode="heter" if i < 2 else "spec",
        draft_cuda_graph_enabled=i >= 3, verify_cuda_graph=i >= 3,
        prefetch_verify_layer_enabled=False,
        heterogeneous_gpu_cache_enabled=i >= 1, heterogeneous_slots_per_layer=42,
        heterogeneous_slots_per_layer_list=[], heterogeneous_slot_buckets=4,
        heterogeneous_slot_max_bucket_ratio=2.0,
        heterogeneous_slot_allocation="profile_weighted" if i >= 6 else "uniform",
        heterogeneous_slot_profile_csv=str(PROFILE) if i >= 6 else "",
        draft_reroute_artifact="",
        draft_reroute_policy="round_robin" if i >= 4 else "drop_miss" if i >= 1 else "round_robin",
        draft_top_c=0, prefetch_staging_slots_per_layer=0,
        verify_cuda_graph_bucket_steps=list(range(2, 8)),
        kt_capture_bs=[1, 2, 3, 4, 5, 6, 7, 16, 32])
    if i < 7:
        values.update(max_draft_tokens=4, draft_stop_policy="none", draft_tpot_stop_rule="first_increase",
            acceptance_predictor_enabled=False, draft_tpot_model_free_route_cost_mode="shadow")
    if i < 5:
        values.update({k: False for k in DISABLE_UPDATER})
        values["predictive_segment_direct_active_mode"] = "off"
    return values


def resolve(rung):
    from nanovllm.config import Config
    from nanovllm.config.file_config import HardwareInfo, resolve_config
    changes = overrides(rung)
    cpu = changes.pop("cpu_expert_execution_enabled")
    values, _, hf = resolve_config(str(MODEL), "auto", changes,
        hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
    return Config(model=str(MODEL), hf_config=hf, cpu_expert_execution_enabled=cpu, **values)


def expected_slots(rung):
    i = RUNGS.index(rung)
    return v2.allocation("deepseek", PROFILE) if i >= 6 else {str(n): 42 if i else 0 for n in range(1, 27)}


def progress(folder, state, **details):
    import os
    save(folder / "status.json", dict(state=state, updated_at=stamp(), timestamp=time.time(),
                                    pid=os.getpid(), **details))


def verify_frozen(plan):
    assert source_hashes() == plan["source_hashes"], "Frozen source/config/input changed"
    for path, stat in plan["model_files"].items():
        info = Path(path).stat()
        assert [info.st_size, info.st_mtime_ns] == stat, f"Checkpoint changed: {path}"


def trace_counts(traces, rung, output_tokens=512):
    from collections import Counter
    i = RUNGS.index(rung)
    hist, drafted, accepted = Counter(), 0, 0
    for trace in traces:
        assert len(trace["sequences"]) == 1
        seq = trace["sequences"][0]
        k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
        assert 0 <= a <= k <= (6 if i == 7 else 4)
        if i < 7:
            assert k == min(4, max(0, int(seq["remaining_before"])-1))
        if i == 7:
            assert k >= min(3, max(0, int(seq["remaining_before"])-1))
        hist[str(k)] += 1
        drafted += k
        accepted += a
    assert (bool(traces) and accepted + len(traces) + 1 == output_tokens) if i >= 2 else not traces
    return dict(chosen_k=dict(hist), drafted=drafted, accepted=accepted, rounds=len(traces))


def summarize(rows):
    return v2.legacy.summarize_rows(rows)


def assert_paths(evidence, rung):
    i = RUNGS.index(rung)
    graphs = sum(evidence.get(k, 0) for k in
                 ("_replay_standard_graph", "_replay_draft_graph", "_run_verify_with_kt_hybrid_graph",
                  "_run_verify_with_kt_hybrid_segment_graph"))
    if i < 3:
        assert graphs == 0, evidence
        key = "matched_verify_eager" if i == 2 else "matched_decode_eager"
        assert evidence.get(key, 0) > 0, evidence
    else:
        assert evidence.get("_replay_draft_graph", 0) > 0, evidence
        assert evidence.get("_run_verify_with_kt_hybrid_graph", 0) + evidence.get("_run_verify_with_kt_hybrid_segment_graph", 0) > 0, evidence


_base_memory_and_slots = v2.memory_and_slots


def deepseek_memory_and_slots(runner, expected):
    memory = _base_memory_and_slots(runner, expected)
    assert set(memory["slots"]) == {str(i) for i in range(1, 27)}
    assert memory["shared_expert_parameter_bytes"] > 0, "Shared experts must remain on GPU"
    dense = runner.model.model.layers[0].mlp
    assert not hasattr(dense, "cpu_backend"), "Layer 0 must remain dense"
    assert all(p.device.type == "cuda" for p in dense.parameters())
    return memory


v2.memory_and_slots = deepseek_memory_and_slots
