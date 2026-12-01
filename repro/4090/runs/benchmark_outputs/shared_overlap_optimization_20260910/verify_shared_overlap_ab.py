#!/usr/bin/env python3
"""Compare DeepSeek verify graphs on identical inputs and frozen cache state.

Accepts the regular scripts/bench_eval_workload_tpot.py arguments, plus
--ab-output and optional --ab-call-indices (default 12,14,16). Use a single
verify bucket and --verify-overlap-shared-experts false. Leave GPU memory
headroom for a second capture. Request TPOT includes this diagnostic and
must not be treated as an end-to-end performance result.
"""
from __future__ import annotations

import argparse
import json
import random
import runpy
import statistics
import sys
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))


def install_comparison(output: Path, call_indices: set[int]) -> None:
    import torch
    from nanovllm.engine.model_runner import ModelRunner

    original = ModelRunner.run_verify
    calls = 0
    pair = None
    records = []

    @torch.inference_mode()
    def run(self, *args, **kwargs):
        nonlocal calls, pair
        calls += 1
        result = original(self, *args, **kwargs)
        if calls not in call_indices:
            return result
        torch.cuda.synchronize()
        saved_result = result.clone() if torch.is_tensor(result) else result
        self._flush_pending_prefetch_metadata(block=True)
        with self._prefetch_runtime_lock:
            torch.cuda.synchronize()
            if self.config.hf_config.model_type != "deepseek_v2":
                raise ValueError("This diagnostic requires a DeepSeek-V2 model")
            old_vars = self.verify_graph_vars
            old_graphs = self.verify_kt_hybrid_segment_graphs
            old_boundaries = self.verify_kt_hybrid_segment_boundaries
            if len(old_graphs) != 1:
                raise ValueError("A/B diagnostic requires exactly one verify bucket")
            bucket = next(iter(old_graphs))
            blocks = [
                layer.mlp for layer in self.model.model.layers
                if hasattr(layer.mlp, "verify_overlap_shared_experts")
            ]
            if not blocks or any(block.verify_overlap_shared_experts for block in blocks):
                raise ValueError("Start with DeepSeek shared overlap disabled")
            inputs = {
                key: value.clone() for key, value in old_vars.items()
                if torch.is_tensor(value) and key != "hidden_states"
            }
            if pair is None:
                # Capture warmup can overwrite KV entries. Preserve the live
                # request and restore its cache before comparing either graph.
                kv = self.kv_cache.cpu()
                try:
                    for block in blocks:
                        block.verify_overlap_shared_experts = True
                    with torch.device("cuda"):
                        self._capture_verify_cudagraph_kt_hybrid_segments()
                    pair = (self.verify_kt_hybrid_segment_graphs, self.verify_graph_vars)
                finally:
                    self.kv_cache.copy_(kv)
                    self.verify_kt_hybrid_segment_graphs = old_graphs
                    self.verify_kt_hybrid_segment_boundaries = old_boundaries
                    self.verify_graph_vars = old_vars
                    for block in blocks:
                        block.verify_overlap_shared_experts = False
                del kv
            new_graphs, new_vars = pair
            for key, value in inputs.items():
                new_vars[key].copy_(value)
                old_vars[key].copy_(value)
            torch.cuda.synchronize()
            cases = {
                False: (old_graphs[bucket], old_vars),
                True: (new_graphs[bucket], new_vars),
            }

            def replay(enabled):
                graphs, variables = cases[enabled]
                for graph in graphs:
                    graph.replay()
                torch.cuda.synchronize()
                return variables["hidden_states"]

            reference = replay(False).clone()
            torch.cuda.synchronize()
            samples = {False: [], True: []}
            rng = random.Random(calls)
            for repeat in range(35):
                order = [False, True]
                rng.shuffle(order)
                for enabled in order:
                    started = perf_counter()
                    hidden = replay(enabled)
                    elapsed = (perf_counter() - started) * 1000
                    if not torch.equal(hidden, reference):
                        raise AssertionError(
                            f"Verify output differs: call={calls}, overlap={enabled}"
                        )
                    if repeat >= 5:
                        samples[enabled].append(elapsed)
            records.append({
                "call": calls,
                "bucket": bucket,
                "bitwise_equal": True,
                "mean_ms": {str(k): statistics.mean(v) for k, v in samples.items()},
                "samples_ms": {str(k): v for k, v in samples.items()},
            })
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(records, indent=2) + "\n")
            print("PAIRED_GRAPH", records[-1]["mean_ms"], flush=True)
            replay(False)
        return saved_result

    ModelRunner.run_verify = run


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--ab-output", type=Path, required=True)
    parser.add_argument("--ab-call-indices", default="12,14,16")
    args, remaining = parser.parse_known_args()
    if args.ab_output.exists():
        raise FileExistsError(args.ab_output)
    install_comparison(args.ab_output, {int(v) for v in args.ab_call_indices.split(",")})
    entrypoint = REPO_ROOT / "scripts" / "bench_eval_workload_tpot.py"
    sys.argv = [str(entrypoint), *remaining]
    runpy.run_path(str(entrypoint), run_name="__main__")
    if not args.ab_output.exists():
        raise RuntimeError("No requested verify call was reached; A/B was not measured")


if __name__ == "__main__":
    main()
