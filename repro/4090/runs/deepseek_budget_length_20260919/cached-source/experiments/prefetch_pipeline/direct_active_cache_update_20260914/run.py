"""Quick single-process screen for cache-update transfer destinations."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
MODEL = "/data1/models/Qwen3-30B-A3B"
PROMPT = (
    "Explain how a database index speeds up queries. Compare a full table scan "
    "with a B-tree lookup, and give a concrete example of each. Then discuss "
    "when an index might not help.\n"
)
PROFILES = {
    "staging": "qwen_dynamic_k_cache_update_adaptive_budget",
    "empty": "qwen_dynamic_k_cache_update_direct_empty",
    "all": "qwen_dynamic_k_cache_update_direct_all",
}


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n")


def check_weights(runner) -> dict[str, object]:
    import torch

    runner._flush_pending_prefetch_metadata(block=True)
    runtime = runner.prefetch_runtime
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
            indices = torch.linspace(0, flat.shape[1] - 1, 33).long()
            actual = flat[:, indices.to(flat.device)].cpu()
            for slot, expert in enumerate(cache.slot_to_expert):
                if expert < 0:
                    continue
                expected = runner.cpu_expert_pool[layer][expert][name].reshape(-1)[indices]
                assert torch.equal(actual[slot], expected), (layer, slot, expert, name)
                checked += len(indices)
    assert not runtime.inflight and not runtime._adaptive_verify_pending
    return {
        "checked_weight_values": checked,
        "all_samples_equal": True,
        "pending_transfers": 0,
        "pending_feedback": 0,
    }


def main(case: str, output: Path, requests: int) -> None:
    os.chdir(ROOT)
    import torch
    import nanovllm
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from nanovllm import LLM
    from nanovllm.engine import model_runner

    assert Path(nanovllm.__file__).resolve().is_relative_to(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    original = model_runner._kv_cache_block_budget

    def capped(*args, **kwargs):
        usable, raw, reserved = original(*args, **kwargs)
        assert usable >= 25, f"Available KV {usable} below common cap 25"
        return 25, raw, reserved

    model_runner._kv_cache_block_budget = capped
    profile = PROFILES[case]
    sources = sorted(
        [*ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("configs/**/*.toml"), Path(__file__)]
    )
    source_hashes = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sources
    }
    random.seed(42)
    torch.manual_seed(42)
    llm = LLM(
        MODEL,
        config=profile,
        max_num_seqs=1,
        cpu_expert_execution_enabled=True,
        kt_num_threads=16,
    )
    try:
        tokens = llm.tokenizer.encode(PROMPT)
        assert len(tokens) == 38
        result = {
            "case": case,
            "profile": profile,
            "config": dataclasses.asdict(llm.config),
            "git_commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            "source_hashes": source_hashes,
            "source_root": str(ROOT),
            "physical_gpu": os.getenv("CUDA_VISIBLE_DEVICES"),
            "cpu_affinity": sorted(os.sched_getaffinity(0)),
            "prompt_tokens": len(tokens),
            "output_tokens": 64,
            "requests": [],
        }
        for request_index in range(requests):
            random.seed(42)
            torch.manual_seed(42)
            row = run_prompt_generate(
                llm,
                tokens,
                temperature=0,
                max_tokens=64,
                ignore_eos=True,
                eos_token_id=llm.config.eos,
                max_model_len=llm.config.max_model_len,
            )
            assert row["generated_output_tokens"] == 64
            assert not row["output_validation_error"]
            row["request_index"] = request_index
            row["prefetch_counters"] = llm.model_runner.prefetch_runtime.get_profile()
            result["requests"].append(row)
            save(output / "result.json", result)
            print(
                f"{case} request {request_index}: TPOT={row['tpot_ms']:.3f} ms",
                flush=True,
            )
        result["weight_check"] = check_weights(llm.model_runner)
        result["prefetch_counters"] = llm.model_runner.prefetch_runtime.get_profile()
        result["online_costs"] = (
            llm.model_runner.prefetch_runtime.calibrated_cost_snapshot()
        )
        tpots = [float(row["tpot_ms"]) for row in result["requests"]]
        result["summary"] = {
            "request_count": len(tpots),
            "mean_tpot_ms": statistics.mean(tpots),
            "first_tpot_ms": tpots[0],
            "repeated_mean_tpot_ms": statistics.mean(tpots[1:]) if len(tpots) > 1 else tpots[0],
            "min_tpot_ms": min(tpots),
            "max_tpot_ms": max(tpots),
        }
        save(output / "result.json", result)
    finally:
        llm.exit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", required=True, choices=tuple(PROFILES))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--requests", type=int, default=3)
    args = parser.parse_args()
    main(args.case, args.output.resolve(), args.requests)
