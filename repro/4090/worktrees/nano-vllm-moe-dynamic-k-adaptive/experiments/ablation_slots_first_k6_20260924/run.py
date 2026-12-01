"""Slots-first K6 serial worker, parameterized MT10 / EOS-aware MT80."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import dataclasses
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_slots_first_k6_20260924 import protocol as p

c = runtime = None


def prepare(output):
    from benchmarks.eval_tpot.data import load_mt_bench
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from transformers import AutoTokenizer
    if (output / "plan.json").exists():
        plan = c.read(output / "plan.json")
        c.verify_frozen(plan)
        return plan
    cfgs = {r: c.resolve(r) for r in c.RUNGS}
    configs = {r: {k: v for k, v in dataclasses.asdict(cfg).items() if k != "hf_config"}
               for r, cfg in cfgs.items()}
    tokenizer = AutoTokenizer.from_pretrained(str(c.MODEL), use_fast=True)
    samples = load_mt_bench(c.DATA)
    prompts = [dict(id=samples[j].sample_id, source_index=samples[j].source_index,
                    category=samples[j].metadata["category"], text=samples[j].text,
                    tokens=encode_prompt_for_model(tokenizer, samples[j].text, cfgs[c.RUNGS[0]].hf_config))
               for j in c.INDICES]
    assert len(prompts) == c.SAMPLES and max(len(p["tokens"]) for p in prompts) + 522 <= 4096
    assert len(samples) == 80 and len({s.sample_id for s in samples}) == 80
    deltas = {r: {k: dict(before=configs[c.RUNGS[i-1]][k], after=v)
                  for k, v in configs[r].items() if configs[c.RUNGS[i-1]][k] != v}
              for i, r in enumerate(c.RUNGS) if i}
    model_files = {str(p): [p.stat().st_size, p.stat().st_mtime_ns]
                   for p in sorted(c.MODEL.glob("*.safetensors"))}
    assert model_files
    plan = dict(created_at=c.stamp(), model=str(c.MODEL), model_key=c.MODEL_KEY, phase=c.PHASE,
        ignore_eos=c.IGNORE_EOS, eos_token_id=tokenizer.eos_token_id,
        features=c.FEATURES, dynamic_k_range=[c.DYNAMIC_MIN, c.DYNAMIC_MAX],
        rungs=c.RUNGS, labels=c.LABELS,
        configs=configs, adjacent_config_deltas=deltas, prompts=prompts,
        slots={r: c.expected_slots(r) for r in c.RUNGS}, source_hashes=c.source_hashes(),
        model_files=model_files, source_indices=c.INDICES, samples=c.SAMPLES, output_tokens=512,
        warmup_tokens=32, repeats=1, fixed_k=6, temperature=0, seed="42+source_index",
        gpu=1, cpus="0-63", numa=0, kt_threads=16, context=4096, kv_blocks=25,
        monitor_seconds=1800, token_identity_required=False, quality_judged=False,
        tpot_definition="1000 * sum(decode_sec) / sum(output_tokens-1)",
        purpose="MT10 fixed-length smoke then first-turn MT80 honoring EOS; one run, no quality claim",
        prompt_mode="all MT-Bench first-turn prompts in source order; no second turn",
        warmup_ignore_eos=True, zero_decode_tpot="null; excluded from request quantiles",
        eager_adapter="A0/A1 decode and A2 verify reuse graph-compatible KT hybrid operators without capture/replay",
        common_diagnostic_override="disable unconditional unique(expert_ids) profile on all rungs",
        git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=c.ROOT, text=True).strip())
    c.save(output / "plan.json", plan)
    (output / "source_diff.patch").write_text(subprocess.check_output(
        ["git", "diff", "--", "nanovllm", "configs"], cwd=c.ROOT, text=True))
    with tarfile.open(output / "measured_source.tar.gz", "w:gz") as archive:
        for filename in plan["source_hashes"]:
            p = Path(filename)
            name = str(p.relative_to(c.ROOT)) if p.is_relative_to(c.ROOT) else "external/"+p.parent.name+"/"+p.name
            archive.add(p, arcname=name)
    return plan


def assert_effective_config(saved, frozen):
    # These fields are set after initialization or calibrated from actual execution.
    runtime_fields = {"hf_config", "eos", "num_kvcache_blocks", "draft_tpot_td_ms", "draft_tpot_tv_ms"}
    actual = {k: v for k, v in saved.items() if k not in runtime_fields}
    expected = {k: v for k, v in frozen.items() if k not in runtime_fields}
    assert actual == expected, {k: (expected.get(k), actual.get(k))
                               for k in expected.keys() | actual.keys() if expected.get(k) != actual.get(k)}
    assert saved["num_kvcache_blocks"] == 25


def worker(output, rung):
    import torch
    from nanovllm import LLM
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    plan = c.read(output / "plan.json")
    c.verify_frozen(plan)
    i = c.RUNGS.index(rung)
    folder = output / "runs" / rung
    folder.mkdir(parents=True, exist_ok=False)
    c.progress(folder, "loading", completed=0, total=c.SAMPLES)
    c.v2.legacy.helper().bind_resources(False)
    assert sorted(os.sched_getaffinity(0)) == list(range(64))
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1"
    assert not any(k.startswith("NANOVLLM_") for k in os.environ), "unfrozen runtime override"
    c.save(folder / "environment.json", dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
        variables={k: v for k, v in os.environ.items() if k.startswith(("CUDA_", "OMP_", "MKL_", "OPENBLAS_", "NANOVLLM_"))},
        torch_version=torch.__version__, gpu_name=torch.cuda.get_device_name(0)))
    c.v2.install_kv_budget(25)
    reset_runtime_seed(42)
    llm = None
    counts = Counter()
    try:
        with ExitStack() as stack:
            stack.enter_context(runtime.matched_static_eager(i < 3, counts))
            stack.enter_context(runtime.suppress_inactive_route_diagnostic())
            original = HeterogeneousModelLoader._load_initial_placement
            def record_initial(loader, caches, pool):
                original(loader, caches, pool)
                c.save(folder / "initial_slots.json", {str(layer): dict(count=cache.num_slots, experts=list(cache.slot_to_expert))
                                                       for layer, cache in caches.items()})
            HeterogeneousModelLoader._load_initial_placement = record_initial
            try:
                llm = LLM(str(c.MODEL), config="auto", **c.overrides(rung))
            finally:
                HeterogeneousModelLoader._load_initial_placement = original
            runner = llm.model_runner
            cfg = dataclasses.asdict(llm.config)
            assert_effective_config(cfg, plan["configs"][rung])
            c.save(folder / "resolved_config.json", cfg)
            c.save(folder / "cost_calibration.json", llm.cost_calibration)
            c.save(folder / "post_calibration_slots.json", runtime.placements(runner))
            c.save(folder / "memory_initial.json", c.v2.memory_and_slots(runner, plan["slots"][rung]))
            assert (runner.prefetch_runtime is not None) == c.FEATURES[rung]["updater"]
            # This fixed-input comparison is a correctness check within the same
            # process, not another timing configuration or an extra MT request.
            if i < 3:
                c.progress(folder, "operator_check", completed=0, total=c.SAMPLES)
                c.save(folder / "operator_check.json", runtime.control_check(runner))
            stack.enter_context(runtime.dispatch_counters(runner, counts))
            c.progress(folder, "warmup", completed=0, total=c.SAMPLES)
            counts.clear()
            reset_runtime_seed(42)
            warm_tokens = encode_prompt_for_model(llm.tokenizer,
                "Explain how a database index speeds up a query.", llm.config.hf_config)
            warm = run_prompt_generate(llm, warm_tokens, temperature=0, max_tokens=32,
                                       ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
            assert warm["generated_output_tokens"] == 32 and not warm["output_validation_error"]
            c.assert_paths(counts, rung)
            c.save(folder / "warmup.json", warm)
            c.save(folder / "warmup_paths.json", dict(counts))
            start_placement = runtime.placements(runner)
            c.save(folder / "measured_start_slots.json", start_placement)
            if not c.FEATURES[rung]["updater"]:
                assert start_placement == c.read(folder / "initial_slots.json"), "static cache changed during warmup"
            counts.clear()
            rows = []
            for n, prompt in enumerate(plan["prompts"]):
                c.progress(folder, "running", completed=n, total=c.SAMPLES, sample_id=prompt["id"])
                reset_runtime_seed(42+prompt["source_index"])
                start = len(llm.spec_engine._step_traces)
                row = run_prompt_generate(llm, prompt["tokens"], temperature=0, max_tokens=512,
                                          ignore_eos=c.IGNORE_EOS, eos_token_id=llm.config.eos, max_model_len=4096)
                p.validate_result(row, ignore_eos=c.IGNORE_EOS, eos=llm.config.eos, normalize=True)
                traces = llm.spec_engine._step_traces[start:]
                row.update(p.trace_counts(traces, rung, row, c))
                row.update(sample_index=n, source_index=prompt["source_index"], sample_id=prompt["id"],
                           category=prompt["category"], prompt_tokens=len(prompt["tokens"]),
                           generated_text=llm.tokenizer.decode(row["generated_token_ids"]))
                if runner.prefetch_runtime is not None:
                    row["prefetch_cumulative"] = runner.prefetch_runtime.get_profile()
                else:
                    assert runtime.placements(runner) == start_placement, "static cache changed"
                c.save(folder / f"request_{n:03d}.json", row)
                c.save(folder / f"trace_{n:03d}.json", traces)
                rows.append(row)
                summary = c.summarize(rows)
                c.save(folder / "summary.json", dict(**summary, rung=rung, complete=False))
                c.progress(folder, "running", completed=n+1, total=c.SAMPLES, tpot_ms=summary["tpot_ms"])
                shown = "N/A" if row["tpot_ms"] is None else f"{row['tpot_ms']:.3f}"
                print(f"{rung} {n+1}/{c.SAMPLES}: {shown} ms/token, {row['generated_output_tokens']} tokens, {row['stopped_by']}", flush=True)
            c.assert_paths(counts, rung, decode_intervals=summary["decode_token_intervals"])
            if i == 2:
                assert counts["matched_verify_eager"] == counts["run_verify"], counts
            if i < 2:
                assert counts["matched_decode_eager"] == summary["decode_token_intervals"], counts
                assert not counts["run_draft"] and not counts["run_verify"], counts
            c.progress(folder, "checking_weights", completed=c.SAMPLES, total=c.SAMPLES)
            weight = c.v2.weight_check(runner)
            memory = c.v2.memory_and_slots(runner, plan["slots"][rung])
            prefetch = runner.prefetch_runtime.get_profile() if runner.prefetch_runtime is not None else {}
            if c.FEATURES[rung]["updater"]:
                assert prefetch.get("prefetch_submit_count", 0) > 0, "updater did not submit"
            c.save(folder / "weight_check.json", weight)
            c.save(folder / "memory_final.json", memory)
            c.save(folder / "measured_paths.json", dict(counts))
            c.save(folder / "summary.json", dict(**summary, rung=rung, complete=True,
                paths=dict(counts), memory=memory, weight_check=weight, prefetch=prefetch,
                raw_request_hashes={f.name: c.sha(f) for pattern in ("request_*.json", "trace_*.json") for f in folder.glob(pattern)}))
            c.verify_frozen(plan)
            c.progress(folder, "complete", completed=c.SAMPLES, total=c.SAMPLES, tpot_ms=summary["tpot_ms"])
    except BaseException:
        c.progress(folder, "failed", error=traceback.format_exc())
        raise
    finally:
        if llm is not None:
            llm.exit()


def run_child(output, rung):
    folder = output / "runs" / rung
    if folder.exists():
        if (folder / "status.json").exists() and c.read(folder / "status.json")["state"] == "complete":
            saved = c.read(folder / "summary.json")
            assert saved["complete"] and saved["samples"] == c.SAMPLES
            assert saved["raw_request_hashes"] == {f.name: c.sha(f) for pattern in ("request_*.json", "trace_*.json") for f in folder.glob(pattern)}
            return
        raise RuntimeError(f"Incomplete attempt {folder}; preserve and inspect before retry")
    while True:
        guard = subprocess.run([c.PYTHON, str(c.ROOT / "scripts/exp_resource_guard.py"),
            "--gpu", "1", "--cpus", "0-63", "--min-cpu-count", "16"], capture_output=True, text=True)
        if guard.returncode == 0:
            break
        c.progress(output, "waiting_resources", next=rung, reason=guard.stdout+guard.stderr)
        time.sleep(60)
    argv = ["taskset", "--cpu-list", "0-63", c.PYTHON, "-u", str(c.HERE / "run.py"),
            "--output", str(output), "--worker", rung]
    env = {k: v for k, v in os.environ.items() if not k.startswith("NANOVLLM_")}
    env.update(CUDA_VISIBLE_DEVICES="1", PYTHONPATH=str(c.ROOT), PYTHONUNBUFFERED="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    folder.parent.mkdir(parents=True, exist_ok=True)
    c.save(folder.with_suffix(".command.json"), dict(argv=argv, gpu=1, cpus="0-63", numa=0))
    with folder.with_suffix(".log").open("w") as log:
        child = subprocess.Popen(argv, cwd=c.ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        c.progress(output, "running", worker=rung, worker_pid=child.pid)
        next_monitor = time.monotonic()+1800
        try:
            while child.poll() is None:
                try:
                    child.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= next_monitor:
                        state = c.read(folder / "status.json") if (folder / "status.json").exists() else {}
                        record = dict(checked_at=c.stamp(), worker=rung, status=state)
                        with (output / "monitor.jsonl").open("a") as stream:
                            import json
                            stream.write(json.dumps(record)+"\n")
                        print(record, flush=True)
                        next_monitor += 1800
                        if state and time.time()-state["timestamp"] > 1800:
                            raise RuntimeError(f"No worker progress for 30 minutes: {rung}")
        except BaseException:
            child.terminate()
            try:
                child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            raise
    if child.returncode != 0 or not (folder / "status.json").exists() or c.read(folder / "status.json")["state"] != "complete":
        raise RuntimeError(f"Worker failed ({child.returncode}): {folder}; inspect log")


def suite(output, prepare_only=False):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        plan = prepare(output)
        if prepare_only:
            print(f"Frozen {len(c.RUNGS)} configurations, {c.SAMPLES} requests each: {output}")
            return
        subprocess.run([c.PLOT_PYTHON, "-c", "import matplotlib"], check=True)
        for rung in c.RUNGS:
            c.verify_frozen(plan)
            run_child(output, rung)
        c.progress(output, "reporting", completed=8, total=8)
        subprocess.run([c.PLOT_PYTHON, str(c.HERE / "report.py"), "--output", str(output)], check=True)
        c.verify_frozen(plan)
        c.progress(output, "complete", configurations=8, requests=8*c.SAMPLES)


def main():
    global c, runtime
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--detach", action="store_true")
    parser.add_argument("--worker", choices=p.RUNGS)
    parser.add_argument("--model", choices=p.MODELS)
    parser.add_argument("--phase", choices=p.PHASES)
    args = parser.parse_args()
    args.output = args.output.resolve()
    if (args.output / "plan.json").exists():
        import json
        plan = json.loads((args.output / "plan.json").read_text())
        assert args.model in (None, plan["model_key"]) and args.phase in (None, plan["phase"])
        args.model, args.phase = plan["model_key"], plan["phase"]
    if args.model is None or args.phase is None:
        parser.error("a new suite requires --model and --phase")
    c, runtime = p.build(args.model, args.phase)
    if args.detach:
        assert not args.worker and not args.prepare_only
        suite(args.output, prepare_only=True)
        args.output.mkdir(parents=True, exist_ok=True)
        command = [c.PYTHON, "-u", str(c.HERE / "run.py"), "--output", str(args.output)]
        with (args.output / "supervisor.log").open("a") as log:
            child = subprocess.Popen(command, cwd=c.ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        c.save(args.output / "launch.json", dict(pid=child.pid, argv=command, started_at=c.stamp()))
        print(f"Supervisor {child.pid}; {args.output}")
        return
    try:
        if args.worker:
            worker(args.output, args.worker)
        else:
            suite(args.output, args.prepare_only)
    except BaseException:
        if not args.worker:
            c.progress(args.output, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
