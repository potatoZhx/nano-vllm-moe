"""Small ABBA measurement of Qwen direct-active Dynamic-K host overhead."""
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
sys.path.insert(0, str(ROOT))
from instrument import Recorder, instrument_method, timer_floor, wrap_callable


def load_ablation():
    spec = importlib.util.spec_from_file_location("overhead_ablation_helpers", ROOT / "experiments/ablation_qwen_mt40_20260918/run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


def worker(args):
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from nanovllm.engine.speculative.spec_engine import SpeculativeEngine
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed

    helpers = load_ablation()
    plan = json.loads((args.output / "plan.json").read_text())
    assert helpers.source_hashes() == plan["source_hashes"]
    folder = args.output / args.worker
    folder.mkdir(exist_ok=False)
    save(folder / "status.json", dict(state="loading", pid=os.getpid()))
    original_budget = model_runner._kv_cache_block_budget

    def fixed_budget(*a, **kw):
        usable, raw, reserved = original_budget(*a, **kw)
        if usable < args.kv_blocks:
            raise RuntimeError(f"KV blocks available {usable} < {args.kv_blocks}")
        return args.kv_blocks, raw, reserved

    model_runner._kv_cache_block_budget = fixed_budget
    reset_runtime_seed(args.seed)
    llm = None
    try:
        changes = helpers.overrides("A5_dynamic_k", args)
        changes["dist_port"] = 38940
        llm = LLM(helpers.MODEL, config="auto", **changes)
        save(folder / "resolved_config.json", dataclasses.asdict(llm.config))
        save(folder / "calibration.json", llm.cost_calibration)
        assert llm.config.acceptance_model_free_source == "svip_entropy"
        assert llm.config.draft_tpot_stop_rule == "model_free_boundary"
        assert llm.config.predictive_segment_direct_active_mode == "all"
        assert not llm.config.engine_profile_cuda_sync and not llm.config.engine_profile
        save(folder / "warmup_graph_evidence.json", helpers.warmup_and_check(llm, "A5_dynamic_k"))
        recorder = Recorder()
        timed = "timed" in args.worker
        original = SpeculativeEngine.speculative_step
        patched, manifest, source = instrument_method(original, recorder)
        save(folder / "instrumentation.json", manifest)
        (folder / "instrumented_method.py").write_text(source)
        save(folder / "timer_floor.json", timer_floor())
        if timed:
            SpeculativeEngine.speculative_step = patched
            engine = llm.spec_engine
            engine._prepare_model_free_request = wrap_callable(engine._prepare_model_free_request, "request_state", recorder)
            extractor = llm.model_runner._acceptance_extractor
            extractor.read_outputs = wrap_callable(extractor.read_outputs, "acceptance_readback", recorder)
        rows = []
        for i, prompt in enumerate(plan["prompts"]):
            reset_runtime_seed(args.seed + i)
            recorder.reset()
            before = llm.model_runner.prefetch_runtime.get_profile()
            trace_start = len(llm.spec_engine._step_traces)
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0,
                max_tokens=args.output_tokens, ignore_eos=True,
                eos_token_id=llm.config.eos, max_model_len=4096)
            timers = recorder.export()
            after = llm.model_runner.prefetch_runtime.get_profile()
            traces = llm.spec_engine._step_traces[trace_start:]
            assert not row["output_validation_error"] and row["generated_output_tokens"] == args.output_tokens
            ks = Counter(int(t["sequences"][0]["drafted_tokens"]) for t in traces)
            drafted = sum(k * v for k, v in ks.items())
            accepted = sum(int(t["sequences"][0]["accepted_draft_tokens"]) for t in traces)
            assert accepted + len(traces) + 1 == args.output_tokens
            if timed:
                for name in ["decision", "signal_processing", "step_prepare", "acceptance_readback"]:
                    assert len(timers[name]) == drafted, (name, len(timers.get(name, [])), drafted)
                for name in ["round_setup", "cost_feedback", "request_state"]:
                    assert len(timers[name]) == len(traces), name
                assert all(v >= 0 for values in timers.values() for v in values)
            row.update(sample_index=i, sample_id=prompt["id"], rounds=len(traces),
                       drafted=drafted, accepted=accepted, chosen_k=dict(ks),
                       prefetch_before=before, prefetch_after=after, timer_samples_ns=timers)
            save(folder / f"request_{i:03d}.json", row)
            save(folder / f"trace_{i:03d}.json", traces)
            rows.append(row)
            save(folder / "status.json", dict(state="running", completed=i + 1, samples=args.samples, pid=os.getpid()))
            print(f"{args.worker} {i+1}/{args.samples}: TPOT {row['tpot_ms']:.3f} ms, rounds {len(traces)}, decisions {len(timers.get('decision', []))}", flush=True)
        save(folder / "summary.json", dict(timed=timed, samples=len(rows),
             decode_seconds=sum(r["decode_sec"] for r in rows),
             decode_token_intervals=sum(r["decode_token_intervals"] for r in rows),
             rounds=sum(r["rounds"] for r in rows), drafted=sum(r["drafted"] for r in rows),
             source_hashes_match_at_end=helpers.source_hashes() == plan["source_hashes"]))
        save(folder / "status.json", dict(state="complete", completed=len(rows), pid=os.getpid()))
    except BaseException:
        save(folder / "status.json", dict(state="failed", error=traceback.format_exc()))
        raise
    finally:
        if llm is not None:
            llm.exit()


def suite(args):
    helpers = load_ablation()
    # Reuse the previously frozen prompts, preserving the main experiment's
    # formatting, sample order and tokenization without regenerating inputs.
    prior = json.loads((ROOT / "results/qwen_ablation_mt40_20260918/plan.json").read_text())
    sequence = ["0_control", "1_timed", "2_timed", "3_control"]
    args.output.mkdir(parents=True, exist_ok=True)
    plan = dict(created_at=helpers.stamp(), sequence=sequence, samples=args.samples,
        output_tokens=args.output_tokens, gpu=args.gpu, cpus=args.cpus, seed=args.seed,
        prompts=prior["prompts"][:args.samples], source_hashes=helpers.source_hashes(),
        protocol="Independent-process ABBA; control uninstrumented, timed in-memory host timers; no new CUDA synchronization",
        script_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in Path(__file__).parent.glob("*.py")},
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    assert len(plan["prompts"]) == args.samples
    assert max(len(p["tokens"]) for p in plan["prompts"]) + args.output_tokens + 10 < args.kv_blocks * 256
    if (args.output / "plan.json").exists():
        raise RuntimeError("use a fresh output directory")
    save(args.output / "plan.json", plan)
    (args.output / "source_diff.patch").write_text(subprocess.check_output(["git", "diff", "--", "nanovllm", "configs", "benchmarks/eval_tpot"], cwd=ROOT, text=True))
    for case in sequence:
        guard = subprocess.run([sys.executable, str(ROOT / "scripts/exp_resource_guard.py"),
            "--gpu", str(args.gpu), "--cpus", args.cpus, "--min-cpu-count", "16"], capture_output=True, text=True)
        save(args.output / f"{case}.resource_guard.json", dict(returncode=guard.returncode, stdout=guard.stdout, stderr=guard.stderr))
        if guard.returncode:
            raise RuntimeError(f"resource guard: {guard.stdout}")
        command = ["taskset", "--cpu-list", args.cpus, sys.executable, str(Path(__file__).resolve()),
            "--worker", case, "--output", str(args.output), "--samples", str(args.samples),
            "--output-tokens", str(args.output_tokens), "--gpu", str(args.gpu), "--cpus", args.cpus,
            "--kv-blocks", str(args.kv_blocks), "--seed", str(args.seed)]
        env = {k: v for k, v in os.environ.items() if not k.startswith("NANOVLLM_")}
        env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
        save(args.output / f"{case}.command.json", dict(argv=command, cuda_visible_devices=str(args.gpu)))
        print(f"Starting {case}", flush=True)
        with (args.output / f"{case}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(args.output / "status.json", dict(state="running", case=case, pid=process.pid))
            code = process.wait()
        if code:
            raise RuntimeError(f"{case} exited {code}; inspect its log")
        print(f"Completed {case}", flush=True)
    save(args.output / "status.json", dict(state="complete", cases=len(sequence)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--cpus", default="64-96")
    parser.add_argument("--kv-blocks", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--worker", choices=["0_control", "1_timed", "2_timed", "3_control"])
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.chdir(ROOT)
    if args.worker:
        worker(args)
    else:
        try:
            suite(args)
        except BaseException:
            save(args.output / "status.json", dict(state="failed", error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
