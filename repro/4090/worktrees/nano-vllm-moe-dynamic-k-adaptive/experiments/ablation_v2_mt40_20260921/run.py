"""Two-model v2: held-out calibration, 12 smokes, 12 serial MT40 measurements."""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

from common import *


def prepare(output):
    from benchmarks.eval_tpot.data import load_mt_bench
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from transformers import AutoTokenizer
    calibration = read(output / "calibration/manifest.json")
    assert read(output / "calibration/status.json")["state"] == "complete"
    assert calibration["source_hashes"] == source_hashes(), "calibration code/data provenance changed"
    assert calibration["dataset_sha256"] == sha(SHAREGPT)
    assert calibration["prompts_sha256"] == sha(output / "calibration/prompts.json")
    calibrated = read(output / "calibration/allocation.json")
    assert calibrated["profile_sha256"] == sha(profile_path("deepseek", output))
    configs, prompts, slots, artifacts = {}, {}, {}, {}
    for model in MODELS:
        configs[model], slots[model] = {}, {}
        for rung in RUNGS:
            cfg = resolve(model, rung, output)
            configs[model][rung] = {k: v for k, v in dataclasses.asdict(cfg).items() if k != "hf_config"}
            slots[model][rung] = expected_slots(model, rung, output)
            if cfg.draft_reroute_artifact:
                artifact = Path(cfg.draft_reroute_artifact)
                artifacts.update({str(p): sha(p) for p in ([artifact] if artifact.is_file() else sorted(artifact.rglob("*"))) if p.is_file()})
        assert configs[model][RUNGS[2]]["draft_reroute_artifact"] == configs[model][RUNGS[5]]["draft_reroute_artifact"]
        assert configs[model][RUNGS[3]]["draft_reroute_policy"] == ("entropy_cache_bias" if model == "qwen" else "round_robin")
        tokenizer = AutoTokenizer.from_pretrained(str(MODELS[model]), use_fast=True)
        samples = load_mt_bench(DATA)[:40]
        assert len(samples) == 40
        prompts[model] = [dict(id=s.sample_id, source_index=s.source_index, category=s.metadata.get("category"),
            text=s.text, tokens=encode_prompt_for_model(tokenizer, s.text, cfg.hf_config)) for s in samples]
        assert max(len(p["tokens"]) for p in prompts[model]) + 512 + 10 <= 4096
        if model == "deepseek":
            assert all(p["tokens"][0] == tokenizer.bos_token_id for p in prompts[model])
    plan = dict(created_at=stamp(), configs=configs, prompts=prompts, slots=slots, artifacts=artifacts,
        source_hashes=source_hashes(), profiles={m: dict(path=str(profile_path(m, output)),
        sha256=sha(profile_path(m, output))) for m in MODELS}, samples=40, output_tokens=512,
        fixed_k=4, kv_blocks=25, gpu=1, cpus="0-63", numa=0, kt_threads=16, seed=42, repeats=1,
        labels=LABELS, rungs=RUNGS, models={m: str(p) for m, p in MODELS.items()},
        tpot_definition="1000 * sum(decode_sec) / sum(output_tokens - 1)",
        token_identity_required=False, monitor_seconds=1800, calibration="ShareGPT, 64x128, decode only",
        attribution={"A1_to_A2": "uniform GPU cache + cache-only speculative draft (joint)",
                     "A3_to_A4": "updater + profiled per-layer capacities (joint)"},
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip())
    if (output / "plan.json").exists():
        previous = read(output / "plan.json")
        for key in ("configs", "prompts", "slots", "artifacts", "source_hashes", "profiles"):
            assert previous[key] == plan[key], f"frozen plan differs: {key}"
        return previous
    save(output / "plan.json", plan)
    (output / "source_diff.patch").write_text(subprocess.check_output(["git", "diff", "--", "nanovllm", "configs"], cwd=ROOT, text=True))
    with tarfile.open(output / "measured_source.tar.gz", "w:gz") as archive:
        for path in plan["source_hashes"]:
            p = Path(path)
            archive.add(p, arcname=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else "external/" + p.parent.name + "/" + p.name)
    return plan


def verify_frozen(plan):
    assert source_hashes() == plan["source_hashes"], "source/config/data changed during suite"
    assert all(sha(p) == h for p, h in plan["artifacts"].items()), "reroute artifact changed"
    assert all(sha(p["path"]) == p["sha256"] for p in plan["profiles"].values()), "slot profile changed"


def worker(args):
    from nanovllm import LLM
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    from checks import offload_reference
    plan = read(args.output / "plan.json")
    verify_frozen(plan)
    assert all(os.environ.get(k) == v for k, v in KERNEL_ENV.items())
    legacy.helper().bind_resources(False)
    assert sorted(os.sched_getaffinity(0)) == list(range(64))
    install_kv_budget(25)
    rung, model = args.worker, args.model
    folder = args.output / ("smoke" if args.smoke else "formal") / model / rung
    folder.mkdir(parents=True, exist_ok=False)
    progress(folder, "loading")
    save(folder / "environment.json", dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
        variables={k: v for k, v in os.environ.items() if k.startswith(("NANOVLLM_", "CUDA_", "OMP_", "MKL_", "OPENBLAS_"))}))
    reset_runtime_seed(42)
    llm = None
    try:
        # Capture placement before startup calibration can legitimately update
        # the cache. Do not mistake post-calibration residents for initialization.
        from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader
        original_placement = HeterogeneousModelLoader._load_initial_placement
        def record_initial(loader, caches, pool):
            original_placement(loader, caches, pool)
            save(folder / "initial_slots.json", {str(layer): dict(count=c.num_slots, experts=list(c.slot_to_expert))
                                                for layer, c in caches.items()})
        HeterogeneousModelLoader._load_initial_placement = record_initial
        try:
            llm = LLM(str(MODELS[model]), config="auto", **overrides(model, rung, args.output))
        finally:
            HeterogeneousModelLoader._load_initial_placement = original_placement
        assert llm.config.num_kvcache_blocks == 25
        runner = llm.model_runner
        save(folder / "resolved_config.json", dataclasses.asdict(llm.config))
        save(folder / "cost_calibration.json", llm.cost_calibration)
        initial = {str(layer): dict(count=c.num_slots, experts=list(c.slot_to_expert)) for layer, c in runner.layer_caches.items()}
        save(folder / "post_calibration_slots.json", initial)
        expected = plan["slots"][model][rung]
        save(folder / "memory_initial.json", memory_and_slots(runner, expected))
        if args.smoke and RUNGS.index(rung) < 2:
            save(folder / "offload_reference.json", offload_reference(runner))
        progress(folder, "warmup")
        evidence, warm = legacy.warmup(llm, rung)
        save(folder / "warmup_graph_evidence.json", evidence)
        save(folder / "warmup.json", warm)
        rows = []
        prompts = plan["prompts"][model][:1] if args.smoke else plan["prompts"][model]
        output_tokens = 32 if args.smoke else 512
        for i, prompt in enumerate(prompts):
            progress(folder, "running", completed=i, total=len(prompts), sample_id=prompt["id"])
            reset_runtime_seed(42 + i)
            start = len(llm.spec_engine._step_traces)
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0, max_tokens=output_tokens,
                ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
            assert not row["output_validation_error"] and row["generated_output_tokens"] == output_tokens
            traces = llm.spec_engine._step_traces[start:]
            ks, accepted, drafted = Counter(), 0, 0
            for step in traces:
                assert len(step["sequences"]) == 1
                seq = step["sequences"][0]
                k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
                assert 0 <= a <= k <= llm.config.max_draft_tokens
                if RUNGS.index(rung) < 5:
                    assert k == min(4, max(0, int(seq["remaining_before"])-1))
                ks[k] += 1
                accepted += a
                drafted += k
            if RUNGS.index(rung) >= 2:
                assert traces and accepted + len(traces) + 1 == output_tokens
            else:
                assert not traces
            row.update(sample_index=i, sample_id=prompt["id"], category=prompt["category"],
                prompt_tokens=len(prompt["tokens"]), drafted=drafted, accepted=accepted,
                rounds=len(traces), chosen_k=dict(ks), generated_text=llm.tokenizer.decode(row["generated_token_ids"]))
            if runner.prefetch_runtime is not None:
                row["prefetch_cumulative"] = runner.prefetch_runtime.get_profile()
            save(folder / f"request_{i:03d}.json", row)
            save(folder / f"trace_{i:03d}.json", traces)
            rows.append(row)
            summary = legacy.summarize_rows(rows)
            save(folder / "summary.json", dict(**summary, model=model, rung=rung, complete=False))
            progress(folder, "running", completed=i+1, total=len(prompts), tpot_ms=summary["tpot_ms"])
            print(f"{model}/{rung} {i+1}/{len(prompts)}: {row['tpot_ms']:.3f} ms/token", flush=True)
        progress(folder, "checking_weights")
        weights = weight_check(runner)
        memory = memory_and_slots(runner, expected)
        save(folder / "weight_check.json", weights)
        save(folder / "memory_final.json", memory)
        verify_frozen(plan)
        save(folder / "summary.json", dict(**summary, model=model, rung=rung, complete=True,
            graph_evidence=evidence, weight_check=weights, memory=memory,
            prefetch=runner.prefetch_runtime.get_profile() if runner.prefetch_runtime is not None else None))
        progress(folder, "complete", completed=len(prompts), total=len(prompts), tpot_ms=summary["tpot_ms"])
    except BaseException:
        progress(folder, "failed", error=traceback.format_exc())
        raise
    finally:
        if llm is not None:
            llm.exit()


def run_child(args, folder, arguments):
    if folder.exists():
        if (folder / "status.json").exists() and read(folder / "status.json")["state"] == "complete":
            return
        raise RuntimeError(f"incomplete attempt {folder}; preserve before retry, no silent fallback")
    while True:
        guard = subprocess.run([sys.executable, str(ROOT / "scripts/exp_resource_guard.py"),
            "--gpu", "1", "--cpus", "0-63", "--min-cpu-count", "16"], capture_output=True, text=True)
        if guard.returncode == 0:
            break
        progress(args.output, "waiting_resources", next=str(folder), reason=guard.stdout + guard.stderr)
        time.sleep(60)
    command = ["taskset", "--cpu-list", "0-63", sys.executable, "-u", str(HERE / "run.py"),
               "--output", str(args.output), *arguments]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANOVLLM_")}
    env.update(KERNEL_ENV, CUDA_VISIBLE_DEVICES="1", PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    folder.parent.mkdir(parents=True, exist_ok=True)
    save(folder.with_suffix(".command.json"), dict(argv=command, env=KERNEL_ENV, gpu=1, cpus="0-63", numa=0))
    with folder.with_suffix(".log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        progress(args.output, "running", worker=str(folder), worker_pid=process.pid)
        next_monitor = time.monotonic() + 1800
        while True:
            # Short waits keep supervision interruptible; active status is sampled only every 30 min.
            try:
                code = process.wait(timeout=60)
                break
            except subprocess.TimeoutExpired:
                if time.monotonic() < next_monitor:
                    continue
                next_monitor += 1800
                current = read(folder / "status.json") if (folder / "status.json").exists() else {}
                save(args.output / "monitor.json", dict(checked_at=stamp(), worker=str(folder), status=current))
                print(f"{stamp()} monitor: {folder}: {current}", flush=True)
                if current and time.time() - current["timestamp"] > 1800:
                    process.terminate()
                    try:
                        process.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    raise RuntimeError(f"No progress for 30 minutes: {folder}")
    if code or not (folder / "status.json").exists() or read(folder / "status.json")["state"] != "complete":
        raise RuntimeError(f"worker failed ({code}): {folder}; inspect its log")


def suite(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepare_only:
        if not (args.output / "calibration/status.json").exists():
            # Read-only preflight validates all configuration definitions, without making a profile.
            for model in MODELS:
                for rung in RUNGS:
                    resolve(model, rung, args.output)
            print("12 configurations valid. DeepSeek profile still requires --calibrate / full suite.")
            return
        prepare(args.output)
        return
    subprocess.run([PLOT_PYTHON, "-c", "import matplotlib"], check=True)
    run_child(args, args.output / "calibration", ["--calibrate"])
    prepare(args.output)
    for smoke in (True, False):
        for model in MODELS:
            for rung in RUNGS:
                folder = args.output / ("smoke" if smoke else "formal") / model / rung
                run_child(args, folder, ["--worker", rung, "--model", model] + (["--smoke"] if smoke else []))
        if smoke:
            # Equal active-weight budgets, same initial selection rule, real nonuniform A4/A5.
            for model in MODELS:
                memories = [read(args.output / "smoke" / model / r / "memory_initial.json") for r in RUNGS]
                assert memories[0]["routed_gpu_weight_bytes"] == memories[1]["routed_gpu_weight_bytes"] == 0
                assert len({m["routed_gpu_weight_bytes"] for m in memories[2:]}) == 1
                placements = [read(args.output / "smoke" / model / r / "initial_slots.json") for r in RUNGS]
                assert placements[2] == placements[3] and placements[4] == placements[5]
                for layer in placements[2]:
                    a, b = placements[2][layer]["experts"], placements[4][layer]["experts"]
                    assert a[:min(len(a), len(b))] == b[:min(len(a), len(b))]
            save(args.output / "smoke_checks.json", dict(complete=True, configs=12, equal_cache_weight_budgets=True,
                 initial_selection_rule_unchanged=True, zero_cache_baselines=True, checked_at=stamp()))
    progress(args.output, "postprocessing", measurements="complete")
    subprocess.run([PLOT_PYTHON, str(HERE / "report.py"), "--output", str(args.output)], check=True)
    progress(args.output, "complete", cases=12, requests=480, report="report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--worker", choices=RUNGS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.chdir(ROOT)
    if args.detach:
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "launch.json").exists():
            raise RuntimeError("launch.json exists; inspect prior process before relaunch")
        command = [sys.executable, "-u", str(HERE / "run.py"), *[a for a in sys.argv[1:] if a != "--detach"]]
        with (args.output / "runner.log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(args.output / "launch.json", dict(pid=process.pid, started_at=stamp(), argv=command))
        print(f"Supervisor PID {process.pid}; output {args.output}")
        return
    try:
        if args.calibrate:
            import calibrate
            calibrate.worker(args.output)
        elif args.worker:
            assert args.model, "--worker requires --model"
            worker(args)
        else:
            suite(args)
    except BaseException:
        folder = args.output / "calibration" if args.calibrate else args.output
        if not args.worker:
            progress(folder, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
