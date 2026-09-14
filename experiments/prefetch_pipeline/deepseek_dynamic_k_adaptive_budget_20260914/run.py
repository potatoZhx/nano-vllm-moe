#!/usr/bin/env python3
"""Run one isolated DeepSeek MMLU-Pro Dynamic-K tuning process."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODEL = "/data1/models/DeepSeek-V2-Lite"
MMLU_PRO = Path(
    "/home/linke/benchmark_outputs/deepseek_full_parallel_20260909T105959Z/"
    "mmlu_pro_validation.jsonl"
)
WARMUP_PROMPT = "Warmup request for verify layer profile."


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def bind_resources(restrict_cpu: bool) -> None:
    """Keep memory on NUMA 0; optionally reproduce the old outer affinity."""
    if restrict_cpu:
        os.sched_setaffinity(0, set(range(64)))
    libnuma = ctypes.CDLL("libnuma.so.1", use_errno=True)
    libnuma.set_mempolicy.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_ulong),
        ctypes.c_ulong,
    ]
    mask = ctypes.c_ulong(1)
    result = libnuma.set_mempolicy(2, ctypes.byref(mask), 64)
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(error, "libnuma set_mempolicy failed")


def check_weights(runner: object) -> dict[str, object]:
    """Check fixed positions in every resident expert after pending work drains."""
    import torch
    from nanovllm.expert.cpu_weights import NumaShardedExpertTensor

    def sample_source(source: object, indices: torch.Tensor) -> torch.Tensor:
        if isinstance(source, torch.Tensor):
            return source.reshape(-1)[indices]
        if not isinstance(source, NumaShardedExpertTensor):
            raise TypeError(type(source))
        values = []
        if source.kind == "gate_up":
            hidden = int(source.shape[1])
            intermediate = int(source.shape[0]) // 2
            shard_rows = [int(shard.shape[0]) for shard in source.gate_shards]
            for flat_index in indices.tolist():
                row, column = divmod(int(flat_index), hidden)
                family = source.gate_shards if row < intermediate else source.up_shards
                local_row = row if row < intermediate else row - intermediate
                for shard, width in zip(family, shard_rows, strict=True):
                    if local_row < width:
                        values.append(shard[local_row, column])
                        break
                    local_row -= width
        else:
            width = int(source.shape[1])
            shard_widths = [int(shard.shape[1]) for shard in source.down_shards]
            for flat_index in indices.tolist():
                row, column = divmod(int(flat_index), width)
                for shard, shard_width in zip(
                    source.down_shards, shard_widths, strict=True
                ):
                    if column < shard_width:
                        values.append(shard[row, column])
                        break
                    column -= shard_width
        if len(values) != len(indices):
            raise AssertionError("failed to sample every NUMA-sharded weight")
        return torch.stack(values)

    runner._flush_pending_prefetch_metadata(block=True)
    runtime = runner.prefetch_runtime
    if runtime is not None:
        with runner._prefetch_runtime_lock:
            runtime.drain_direct_active_ready(step_id=runner._prefetch_step_id)
            runtime.poll_adaptive_verify_feedback(block=True)
    torch.cuda.synchronize()
    checked = 0
    for layer, cache in runner.layer_caches.items():
        for name, buffer in (
            ("gate_up", cache.gate_up_buffer),
            ("down", cache.down_buffer),
        ):
            flat = buffer.reshape(buffer.shape[0], -1)
            indices = torch.linspace(0, flat.shape[1] - 1, 17).long()
            actual = flat[:, indices.to(flat.device)].cpu()
            for slot, expert in enumerate(cache.slot_to_expert):
                if expert >= 0:
                    expected = sample_source(
                        runner.cpu_expert_pool[layer][expert][name], indices
                    )
                    if not torch.equal(actual[slot], expected):
                        raise AssertionError((layer, slot, expert, name))
                    checked += len(indices)
    inflight = 0 if runtime is None else len(runtime.inflight)
    pending_feedback = len(getattr(runtime, "_adaptive_verify_pending", ()))
    if inflight or pending_feedback:
        raise AssertionError(
            f"undrained runtime: inflight={inflight}, feedback={pending_feedback}"
        )
    return {
        "layers": len(runner.layer_caches),
        "checked_weight_values": checked,
        "all_samples_equal": True,
        "pending_transfers": 0,
        "pending_feedback": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--config",
        default="deepseek_dynamic_k_cache_update_adaptive_budget",
    )
    parser.add_argument("--overrides-json", default="{}")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--sample-offset", type=int, default=0)
    parser.add_argument("--weight-check", action="store_true")
    parser.add_argument(
        "--cpu-affinity",
        choices=("unrestricted", "historical-0-63"),
        default="unrestricted",
    )
    args = parser.parse_args()

    bind_resources(args.cpu_affinity == "historical-0-63")
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    environment_defaults = {
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "NANOVLLM_VERIFY_PREFETCH_RANK_MULTIPLIER": "1",
        "NANOVLLM_VERIFY_DEFER_SEGMENT_METADATA": "1",
        "NANOVLLM_VERIFY_BOUNDARY_PREFETCH_ASYNC": "0",
        "NANOVLLM_GROUPED_GEMM_FIXED_QWEN3": "1",
    }
    for name, value in environment_defaults.items():
        os.environ.setdefault(name, value)

    import torch
    import nanovllm
    from nanovllm import LLM
    from benchmarks.eval_tpot.data import load_mmlu_pro, prepare_prompt_tokens
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed, warmup_llm

    if not Path(nanovllm.__file__).resolve().is_relative_to(ROOT):
        raise AssertionError(f"wrong nanovllm source: {nanovllm.__file__}")
    if not MMLU_PRO.is_file():
        raise FileNotFoundError(MMLU_PRO)
    overrides = json.loads(args.overrides_json)
    if not isinstance(overrides, dict):
        raise TypeError("--overrides-json must contain an object")
    runtime_overrides = {
        "max_num_seqs": 1,
        "max_num_batched_tokens": 512,
        "max_model_len": 512,
        "warmup_model_tokens": 128,
        "gpu_memory_utilization": 0.99,
        "heterogeneous_slots_per_layer": 42,
        "heterogeneous_slot_allocation": "uniform",
        "kt_num_threads": 16,
        "kt_numa_nodes": [0],
        "kt_direct_backend": "avx2_bf16",
        "engine_profile": True,
        **overrides,
    }

    args.output.mkdir(parents=True, exist_ok=False)
    random.seed(0)
    torch.manual_seed(0)
    started = time.perf_counter()
    llm = LLM(MODEL, config=args.config, **runtime_overrides)
    initialization_seconds = time.perf_counter() - started
    try:
        config = llm.config
        if config.kt_num_threads != 16:
            raise AssertionError(f"thread count changed: {config.kt_num_threads}")
        expected_max_draft_tokens = int(
            runtime_overrides.get("max_draft_tokens", config.max_draft_tokens)
        )
        expected_verify_buckets = list(
            runtime_overrides.get(
                "verify_cuda_graph_bucket_steps",
                config.verify_cuda_graph_bucket_steps,
            )
        )
        if config.max_draft_tokens != expected_max_draft_tokens:
            raise AssertionError(f"unexpected max draft K: {config.max_draft_tokens}")
        if list(config.verify_cuda_graph_bucket_steps) != expected_verify_buckets:
            raise AssertionError(config.verify_cuda_graph_bucket_steps)

        warmup_llm(
            llm,
            temperature=0.0,
            prompt=WARMUP_PROMPT,
            warmup_verify_buckets=True,
        )
        llm.get_profile(reset=True)

        samples = load_mmlu_pro(MMLU_PRO)[
            args.sample_offset : args.sample_offset + args.samples
        ]
        result: dict[str, object] = {
            "protocol": {
                "model": MODEL,
                "dataset": str(MMLU_PRO),
                "dataset_sha256": hashlib.sha256(MMLU_PRO.read_bytes()).hexdigest(),
                "sample_offset": args.sample_offset,
                "samples": args.samples,
                "max_input_tokens": 447,
                "max_model_len": 512,
                "output_tokens": 64,
                "temperature": 0.0,
                "ignore_eos": True,
                "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "cpu_affinity": sorted(os.sched_getaffinity(0)),
                "kt_num_threads": config.kt_num_threads,
                "kt_numa_nodes": list(config.kt_numa_nodes),
            },
            "config_profile": args.config,
            "overrides": runtime_overrides,
            "effective_config": dataclasses.asdict(config),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "source_hashes": {
                str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in (
                    ROOT / "nanovllm/engine/model_runner.py",
                    ROOT / "nanovllm/models/qwen3_moe.py",
                    ROOT / "nanovllm/scheduling/draft_reroute.py",
                    ROOT
                    / "configs/experiments/deepseek_dynamic_k_cache_update_adaptive_budget.toml",
                    Path(__file__).resolve(),
                )
            },
            "working_tree_diff_sha256": hashlib.sha256(
                subprocess.check_output(["git", "diff"], cwd=ROOT)
            ).hexdigest(),
            "initialization_seconds": initialization_seconds,
            "cost_calibration": llm.cost_calibration,
            "requests": [],
        }
        save(args.output / "result.json", result)

        for request_index, sample in enumerate(samples):
            prompt_tokens, prompt_info = prepare_prompt_tokens(
                llm.tokenizer,
                sample,
                max_input_tokens=447,
                truncate_prompts=True,
            )
            if prompt_tokens is None:
                raise AssertionError(prompt_info)
            reset_runtime_seed(0)
            llm.get_profile(reset=True)
            before = len(llm.spec_engine._step_traces)
            row = run_prompt_generate(
                llm,
                prompt_tokens,
                temperature=0.0,
                max_tokens=64,
                ignore_eos=True,
                eos_token_id=config.eos,
                max_model_len=512,
            )
            steps = llm.spec_engine._step_traces[before:]
            profile = llm.get_profile(reset=True)
            if row["generated_output_tokens"] != 64 or row["output_validation_error"]:
                raise AssertionError(row)
            chosen_k = Counter(int(step["draft_steps_actual"]) for step in steps)
            drafted_tokens = sum(
                int(sequence["drafted_tokens"])
                for step in steps
                for sequence in step["sequences"]
            )
            prefetch_runtime = llm.model_runner.prefetch_runtime
            row.update(
                request_index=request_index,
                sample_id=sample.sample_id,
                source_index=sample.source_index,
                metadata=sample.metadata,
                **prompt_info,
                chosen_k=dict(sorted(chosen_k.items())),
                verify_rounds=len(steps),
                drafted_tokens=drafted_tokens,
                accepted_draft_tokens=sum(
                    int(step["sequences"][0]["accepted_draft_tokens"])
                    for step in steps
                ),
                profile=profile,
                adaptive_state=(
                    prefetch_runtime.adaptive_verify_snapshot()
                    if prefetch_runtime is not None
                    else {}
                ),
                online_costs=(
                    prefetch_runtime.calibrated_cost_snapshot()
                    if prefetch_runtime is not None
                    else {}
                ),
            )
            result["requests"].append(row)
            save(args.output / "result.json", result)
            print(
                f"request {request_index}: TPOT={row['tpot_ms']:.3f} ms; "
                f"K={dict(chosen_k)}",
                flush=True,
            )

        if args.weight_check:
            result["weight_check"] = check_weights(llm.model_runner)
        result["final_profile"] = llm.get_profile()
        result["completed"] = True
        save(args.output / "result.json", result)
    finally:
        llm.exit()


if __name__ == "__main__":
    main()
