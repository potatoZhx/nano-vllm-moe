#!/usr/bin/env python3
"""Compare DeepSeek/Qwen using the current Qwen MT-Bench 40 protocol."""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
DATA = Path("/data1/datasets/mt_bench/question.jsonl")
MODELS = {"deepseek": "/data1/models/DeepSeek-V2-Lite",
          "qwen": "/data1/models/Qwen3-30B-A3B"}
WARMUP_PROMPT = "Explain how a database index speeds up a query."


def save(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def source_hashes():
    paths = [*ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("configs/**/*.toml"),
             *ROOT.glob("benchmarks/eval_tpot/*.py"), Path(__file__).resolve()]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths)}


def helper_module():
    path = ROOT / "experiments/prefetch_pipeline/deepseek_dynamic_k_adaptive_budget_20260914/run.py"
    spec = importlib.util.spec_from_file_location("aligned_weight_check", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_cpus(value):
    cpus = set()
    for field in value.split(","):
        ends = [int(x) for x in field.split("-")]
        if len(ends) == 1:
            cpus.add(ends[0])
        elif len(ends) == 2 and ends[0] <= ends[1]:
            cpus.update(range(ends[0], ends[1] + 1))
        else:
            raise ValueError(f"invalid CPU range: {field}")
    if len(cpus) < 16:
        raise ValueError("the aligned protocol requires at least 16 available CPUs")
    return cpus


def summarize(rows):
    from benchmarks.eval_tpot.metrics import percentile
    intervals = sum(row["decode_token_intervals"] for row in rows)
    seconds = sum(row["decode_sec"] for row in rows)
    drafted = sum(row["drafted"] for row in rows)
    accepted = sum(row["accepted"] for row in rows)
    rounds = sum(row["rounds"] for row in rows)
    hist = Counter()
    for row in rows:
        hist.update(row["chosen_k"])
    return dict(samples=len(rows), tpot_ms=1000 * seconds / intervals,
                p50_ms=percentile([r["tpot_ms"] for r in rows], 50),
                p90_ms=percentile([r["tpot_ms"] for r in rows], 90),
                decode_seconds=seconds, decode_token_intervals=intervals,
                output_tokens=sum(r["generated_output_tokens"] for r in rows),
                drafted=drafted, accepted=accepted, rounds=rounds,
                chosen_k=dict(sorted(hist.items())),
                acceptance_rate=accepted / drafted if drafted else None,
                mean_k=drafted / rounds if rounds else None,
                mal=accepted / rounds if rounds else None)


def run(args):
    destination = Path(__file__).resolve().parent / args.tag
    destination.mkdir(parents=True, exist_ok=False)

    def progress(state, **details):
        save(destination / "status.json", dict(state=state, pid=os.getpid(),
             updated_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **details))

    llm = None
    original_budget = None
    progress("preparing")
    try:
        overrides = json.loads(args.overrides_json)
        if not isinstance(overrides, dict):
            raise ValueError("--overrides-json must be an object")
        fixed = dict(max_num_seqs=1, max_model_len=4096,
                     cpu_expert_execution_enabled=True,
                     kt_num_threads=16, kt_numa_nodes=[0],
                     engine_profile=False, engine_profile_cuda_sync=False,
                     spec_profile=False)
        for key, value in fixed.items():
            if key in overrides and overrides[key] != value:
                raise ValueError(f"aligned protocol fixes {key}={value!r}")
        changes = {**fixed, "dist_port": args.port, **overrides}
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[name] = "1"
        os.sched_setaffinity(0, parse_cpus(args.cpus))
        helpers = helper_module()
        helpers.bind_resources(False)
        os.chdir(ROOT)
        sys.path.insert(0, str(ROOT))
        from nanovllm import LLM
        from nanovllm.engine import model_runner
        from benchmarks.eval_tpot.data import load_mt_bench
        from benchmarks.eval_tpot.metrics import run_prompt_generate
        from benchmarks.eval_tpot.runtime import reset_runtime_seed
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODELS[args.model], use_fast=True)
        samples = load_mt_bench(DATA)[:args.samples]
        if len(samples) != args.samples:
            raise ValueError("not enough MT-Bench records")
        prompts = [dict(id=s.sample_id, source_index=s.source_index,
                        category=s.metadata.get("category"), text=s.text,
                        tokens=tokenizer.encode(s.text)) for s in samples]
        if max(len(p["tokens"]) for p in prompts) + args.output_tokens + 10 > 4096:
            raise ValueError("prompt plus output and speculative suffix exceeds context")
        hashes = source_hashes()
        save(destination / "invocation.json", dict(
            argv=sys.argv, model=MODELS[args.model], config="auto", overrides=changes,
            source_sha256=hashes, data_path=str(DATA),
            data_sha256=hashlib.sha256(DATA.read_bytes()).hexdigest(),
            git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            environment={k: v for k, v in os.environ.items()
                         if k.startswith(("NANOVLLM_", "CUDA_", "OMP_", "MKL_", "OPENBLAS_", "KT_"))},
            cpu_affinity=sorted(os.sched_getaffinity(0)),
            protocol=dict(dataset="mt_bench", samples=args.samples, temperature=0,
                          seed=42, output_tokens=args.output_tokens, ignore_eos=True,
                          max_model_len=4096, kv_blocks=25, block_size=256,
                          warmup_prompt=WARMUP_PROMPT, warmup_tokens=32,
                          tpot_definition="1000 * sum(decode_sec) / sum(output_tokens - 1)")))
        save(destination / "prompts.json", prompts)
        (destination / "source.patch").write_text(subprocess.check_output(
            ["git", "diff", "--", "nanovllm", "configs", "benchmarks/eval_tpot"], cwd=ROOT, text=True))
        original_budget = model_runner._kv_cache_block_budget

        def fixed_budget(*a, **kw):
            usable, raw, reserved = original_budget(*a, **kw)
            if usable < 25:
                raise RuntimeError(f"only {usable} KV blocks available, aligned protocol requires 25")
            return 25, raw, reserved

        model_runner._kv_cache_block_budget = fixed_budget
        reset_runtime_seed(42)
        progress("loading")
        llm = LLM(MODELS[args.model], config="auto", **changes)
        if llm.config.num_kvcache_blocks != 25:
            raise AssertionError("KV cap did not apply")
        if llm.config.inference_mode != "spec":
            raise ValueError("aligned runner requires the speculative auto configuration")
        runner = llm.model_runner
        save(destination / "resolved_config.json", dataclasses.asdict(llm.config))
        save(destination / "calibration.json", llm.cost_calibration)
        save(destination / "slot_layout.json", {
            layer: dict(slots=cache.num_slots, experts=cache.slot_to_expert)
            for layer, cache in runner.layer_caches.items()})
        progress("warmup")
        warmup = run_prompt_generate(llm, tokenizer.encode(WARMUP_PROMPT),
            temperature=0, max_tokens=32, ignore_eos=True,
            eos_token_id=llm.config.eos, max_model_len=4096)
        if warmup["output_validation_error"] or warmup["generated_output_tokens"] != 32:
            raise RuntimeError(f"warmup failed: {warmup['output_validation_error']}")
        save(destination / "warmup.json", warmup)
        rows = []
        for i, prompt in enumerate(prompts):
            progress("running", completed=i, total=args.samples, sample_id=prompt["id"])
            reset_runtime_seed(42 + i)
            trace_start = len(llm.spec_engine._step_traces)
            runtime = runner.prefetch_runtime
            prefetch_before = runtime.get_profile() if runtime is not None else None
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0,
                max_tokens=args.output_tokens, ignore_eos=True,
                eos_token_id=llm.config.eos, max_model_len=4096)
            if row["output_validation_error"] or row["generated_output_tokens"] != args.output_tokens:
                raise RuntimeError(f"request {i}: {row['output_validation_error']}")
            traces = llm.spec_engine._step_traces[trace_start:]
            ks, drafted, accepted = Counter(), 0, 0
            for step in traces:
                if len(step["sequences"]) != 1:
                    raise AssertionError("unexpected sequence count")
                seq = step["sequences"][0]
                k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
                if not 0 <= a <= k <= llm.config.max_draft_tokens:
                    raise AssertionError((k, a))
                ks[k] += 1
                drafted += k
                accepted += a
            if not traces or accepted + len(traces) + 1 != args.output_tokens:
                raise AssertionError("speculative token accounting mismatch")
            row.update(sample_index=i, sample_id=prompt["id"],
                       source_index=prompt["source_index"], category=prompt["category"],
                       prompt_tokens=len(prompt["tokens"]), drafted=drafted,
                       accepted=accepted, rounds=len(traces), chosen_k=dict(ks),
                       generated_text=tokenizer.decode(row["generated_token_ids"]),
                       prefetch_before=prefetch_before,
                       prefetch_cumulative=runtime.get_profile() if runtime is not None else None)
            save(destination / f"request_{i:03d}.json", row)
            save(destination / f"trace_{i:03d}.json", traces)
            rows.append(row)
            summary = summarize(rows)
            save(destination / "summary.json", {**summary, "complete": False})
            progress("running", completed=i + 1, total=args.samples,
                     latest_tpot_ms=row["tpot_ms"], mean_tpot_ms=summary["tpot_ms"])
            print(f"{args.tag} {i + 1}/{args.samples}: {row['tpot_ms']:.3f} ms/token; "
                  f"mean {summary['tpot_ms']:.3f}; K {dict(ks)}", flush=True)
        progress("checking_weights", completed=args.samples, total=args.samples)
        weight_check = helpers.check_weights(runner)
        save(destination / "weight_check.json", weight_check)
        final_hashes = source_hashes()
        summary.update(complete=True, weight_check=weight_check,
                       source_hashes_match_at_end=hashes == final_hashes,
                       changed_source_paths=sorted(k for k in hashes.keys() | final_hashes.keys()
                                                   if hashes.get(k) != final_hashes.get(k)),
                       prefetch=runtime.get_profile() if runtime is not None else None)
        save(destination / "summary.json", summary)
        progress("complete", completed=args.samples, total=args.samples,
                 tpot_ms=summary["tpot_ms"])
        print(json.dumps(summary, default=str), flush=True)
    except BaseException:
        progress("failed", error=traceback.format_exc())
        raise
    finally:
        if original_budget is not None:
            model_runner._kv_cache_block_budget = original_budget
        if llm is not None:
            llm.exit()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=tuple(MODELS), default="deepseek")
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--cpus", default="0-63")
    parser.add_argument("--port", type=int, default=39431)
    parser.add_argument("--overrides-json", default="{}")
    args = parser.parse_args()
    if not 0 < args.samples <= 80:
        parser.error("--samples must be between 1 and 80")
    if not 2 <= args.output_tokens <= 4096:
        parser.error("--output-tokens must be between 2 and 4096")
    if "," in args.gpu:
        parser.error("the aligned protocol requires one GPU")
    run(args)


if __name__ == "__main__":
    main()
