"""Run six cumulative DeepSeek ablations, serially, with 30-minute monitoring."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import dataclasses
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import time
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
MODEL = Path("/data1/models/DeepSeek-V2-Lite")
DATA = Path("/data1/datasets/mt_bench/question.jsonl")
HELPER = ROOT / "experiments/prefetch_pipeline/deepseek_dynamic_k_adaptive_budget_20260914/run.py"
PLOT_PYTHON = "/home/linke/miniconda3/envs/ktransformers/bin/python"
RUNGS = ("A0_offload_eager", "A1_cuda_graph", "A2_cache_only_draft",
         "A3_rerouting", "A4_updater", "A5_dynamic_k")
LABELS = ("Offload (eager)", "+ CUDA Graph", "+ Cache-only draft",
          "+ Rerouting", "+ Updater", "+ Dynamic K")
KERNEL_ENV = {"NANOVLLM_DEEPSEEK_FUSED_QKV": "1", "NANOVLLM_DEEPSEEK_ROUTE_PLAN": "1",
              "NANOVLLM_DEEPSEEK_ROUTE_GEMM": "1"}


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def read(path):
    return json.loads(path.read_text())


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str, ensure_ascii=False) + "\n")
    temporary.replace(path)


def hashes():
    sources = [*ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("configs/**/*.toml"),
               *ROOT.glob("benchmarks/eval_tpot/*.py"), HERE / "run.py", HELPER, DATA,
               MODEL / "config.json", MODEL / "tokenizer_config.json", MODEL / "tokenizer.json"]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(sources)}


def helper():
    spec = importlib.util.spec_from_file_location("deepseek_ablation_weight_check", HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def overrides(rung, args):
    i = RUNGS.index(rung)
    values = dict(max_num_seqs=1, max_model_len=4096, cpu_expert_execution_enabled=True,
                  kt_num_threads=16, kt_numa_nodes=[0], engine_profile=False,
                  engine_profile_cuda_sync=False, spec_profile=False, dist_port=39620+i)
    if i < 5:
        values.update(max_draft_tokens=args.fixed_k, draft_stop_policy="none",
                      draft_tpot_stop_rule="first_increase", acceptance_predictor_enabled=False,
                      draft_tpot_model_free_route_cost_mode="shadow")
    if i < 4:
        values.update({name: False for name in (
            "spec_enable_prefetch", "cost_auto_calibrate", "predictive_next_segment",
            "predictive_reroute_confidence", "predictive_candidate_streaming", "predictive_rank_cache_lazy",
            "predictive_metadata_early_publish", "predictive_candidate_snapshots",
            "predictive_snapshot_reuse_unchanged", "predictive_snapshot_incremental_order",
            "predictive_segment_fence", "predictive_dynamic_budget",
            "predictive_adaptive_verify_budget", "predictive_verify_submit_after_replay")})
        values["predictive_segment_direct_active_mode"] = "off"
    if i < 2:
        values.update(inference_mode="heter", draft_cuda_graph_enabled=False, verify_cuda_graph=False)
    if i == 0:
        values["enforce_eager"] = True
    if i == 2:
        values["draft_reroute_policy"] = "drop_miss"
    return values


def prepare(args):
    from nanovllm.config import Config
    from nanovllm.config.file_config import HardwareInfo, resolve_config
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from benchmarks.eval_tpot.data import load_mt_bench
    from transformers import AutoTokenizer
    configs = {}
    for rung in RUNGS:
        changes = overrides(rung, args)
        cpu_enabled = changes.pop("cpu_expert_execution_enabled")
        values, _, hf = resolve_config(str(MODEL), "auto", changes,
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
        cfg = Config(model=str(MODEL), hf_config=hf, cpu_expert_execution_enabled=cpu_enabled, **values)
        assert cfg.heterogeneous_slots_per_layer == 42 and cfg.kt_num_threads == 16
        assert cfg.cpu_expert_execution_enabled and cfg.spec_verify_miss_policy == "cpu"
        configs[rung] = {k: v for k, v in dataclasses.asdict(cfg).items() if k != "hf_config"}
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), use_fast=True)
    samples = load_mt_bench(DATA)[:args.samples]
    assert len(samples) == args.samples
    prompts = [dict(id=s.sample_id, source_index=s.source_index, category=s.metadata.get("category"),
                    text=s.text, tokens=encode_prompt_for_model(tokenizer, s.text, hf)) for s in samples]
    assert all(p["tokens"][0] == tokenizer.bos_token_id for p in prompts)
    assert max(len(p["tokens"]) for p in prompts) + args.output_tokens + 10 <= 4096
    assert args.kv_blocks * 256 >= max(len(p["tokens"]) for p in prompts) + args.output_tokens + 10
    plan = dict(created_at=stamp(), model=str(MODEL), model_name="DeepSeek-V2-Lite",
        rungs=list(RUNGS), labels=list(LABELS), configs=configs, prompts=prompts,
        samples=args.samples, output_tokens=args.output_tokens, fixed_k=args.fixed_k, repeats=1,
        gpu=args.gpu, cpus=args.cpus, numa=0, cpu_threads=16, kv_blocks=args.kv_blocks, seed=args.seed,
        active_expert_slots=1092, kernel_environment=KERNEL_ENV,
        tokenizer_policy="Existing first-turn text formatter + encode_prompt_for_model (explicit DeepSeek BOS)",
        source_hashes=hashes(), git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
        tpot_definition="1000 * sum(decode_sec) / sum(generated_output_tokens - 1)",
        token_identity_required=False, monitor_seconds=1800)
    if (args.output / "plan.json").exists():
        previous = read(args.output / "plan.json")
        for key in ("source_hashes", "configs", "prompts", "output_tokens", "seed", "kv_blocks", "gpu", "cpus"):
            if previous[key] != plan[key]:
                raise RuntimeError(f"frozen plan differs in {key}; do not mix runs")
        return previous
    save(args.output / "plan.json", plan)
    (args.output / "source_diff.patch").write_text(subprocess.check_output(
        ["git", "diff", "--", "nanovllm", "configs", "benchmarks/eval_tpot"], cwd=ROOT, text=True))
    with tarfile.open(args.output / "measured_source.tar.gz", "w:gz") as archive:
        for path in plan["source_hashes"]:
            p = Path(path)
            archive.add(p, arcname=str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else "external/" + p.name)
    return plan


def warmup(llm, rung):
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    runner, calls = llm.model_runner, Counter()
    names = ("_replay_standard_graph", "_replay_draft_graph", "_run_verify_with_kt_hybrid_graph",
             "_run_verify_with_kt_hybrid_segment_graph")
    originals = {name: getattr(runner, name) for name in names}
    for name, original in originals.items():
        def counted(*a, _name=name, _original=original, **kw):
            calls[_name] += 1
            return _original(*a, **kw)
        setattr(runner, name, counted)
    try:
        tokens = encode_prompt_for_model(llm.tokenizer, "Explain how a database index speeds up a query.", llm.config.hf_config)
        row = run_prompt_generate(llm, tokens, temperature=0, max_tokens=32, ignore_eos=True,
                                 eos_token_id=llm.config.eos, max_model_len=4096)
        assert not row["output_validation_error"] and row["generated_output_tokens"] == 32
    finally:
        for name, original in originals.items():
            setattr(runner, name, original)
    i = RUNGS.index(rung)
    if i == 0:
        assert not sum(calls.values()), calls
    elif i == 1:
        assert calls["_replay_standard_graph"] > 0 and not calls["_replay_draft_graph"], calls
    else:
        assert calls["_replay_draft_graph"] > 0, calls
        assert calls["_run_verify_with_kt_hybrid_graph"] + calls["_run_verify_with_kt_hybrid_segment_graph"] > 0, calls
    assert (runner.prefetch_runtime is not None) == (i >= 4)
    return dict(calls), row


def summarize_rows(rows):
    from benchmarks.eval_tpot.metrics import percentile
    hist = Counter()
    for row in rows:
        hist.update(row["chosen_k"])
    counts = {key: sum(r[key] for r in rows) for key in ("drafted", "accepted", "rounds")}
    seconds, intervals = sum(r["decode_sec"] for r in rows), sum(r["decode_token_intervals"] for r in rows)
    return dict(samples=len(rows), tpot_ms=1000*seconds/intervals, decode_seconds=seconds,
        decode_token_intervals=intervals, output_tokens=sum(r["generated_output_tokens"] for r in rows),
        p50_ms=percentile([r["tpot_ms"] for r in rows], 50), p90_ms=percentile([r["tpot_ms"] for r in rows], 90),
        **counts, chosen_k=dict(hist), mean_k=counts["drafted"]/counts["rounds"] if counts["rounds"] else None,
        mal=counts["accepted"]/counts["rounds"] if counts["rounds"] else None,
        acceptance_rate=counts["accepted"]/counts["drafted"] if counts["drafted"] else None)


def worker(args):
    helper().bind_resources(False)
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    plan = read(args.output / "plan.json")
    if hashes() != plan["source_hashes"]:
        raise RuntimeError("source/config/tokenizer/data changed since preparation")
    assert all(os.environ.get(k) == v for k, v in KERNEL_ENV.items())
    folder = args.output / args.worker
    folder.mkdir(exist_ok=False)
    def progress(state, **details):
        save(folder / "status.json", dict(state=state, updated_at=stamp(), timestamp=time.time(), pid=os.getpid(), **details))
    progress("loading")
    save(folder / "environment.json", dict(cpu_affinity=sorted(os.sched_getaffinity(0)),
        variables={k: v for k, v in os.environ.items() if k.startswith(("NANOVLLM_", "CUDA_", "OMP_", "MKL_", "OPENBLAS_"))}))
    original_budget = model_runner._kv_cache_block_budget
    def common_kv(*a, **kw):
        usable, raw, reserved = original_budget(*a, **kw)
        if usable < args.kv_blocks:
            raise RuntimeError(f"only {usable} KV blocks available; need {args.kv_blocks}")
        return args.kv_blocks, raw, reserved
    model_runner._kv_cache_block_budget = common_kv
    reset_runtime_seed(args.seed)
    llm = None
    try:
        llm = LLM(str(MODEL), config="auto", **overrides(args.worker, args))
        assert llm.config.num_kvcache_blocks == args.kv_blocks
        save(folder / "resolved_config.json", dataclasses.asdict(llm.config))
        save(folder / "calibration.json", llm.cost_calibration)
        progress("warmup")
        evidence, warmup_row = warmup(llm, args.worker)
        save(folder / "warmup_graph_evidence.json", evidence)
        save(folder / "warmup.json", warmup_row)
        runner = llm.model_runner
        save(folder / "resident_slots.json", {str(layer): dict(count=c.num_slots, experts=list(c.slot_to_expert))
                                              for layer, c in runner.layer_caches.items()})
        assert sum(c.num_slots for c in runner.layer_caches.values()) == plan["active_expert_slots"]
        rows = []
        for i, prompt in enumerate(plan["prompts"]):
            progress("running", completed=i, total=args.samples, sample_id=prompt["id"])
            reset_runtime_seed(args.seed+i)
            start = len(llm.spec_engine._step_traces)
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0, max_tokens=args.output_tokens,
                ignore_eos=True, eos_token_id=llm.config.eos, max_model_len=4096)
            assert not row["output_validation_error"] and row["generated_output_tokens"] == args.output_tokens, row
            traces = llm.spec_engine._step_traces[start:]
            ks, accepted, drafted = Counter(), 0, 0
            for step in traces:
                assert len(step["sequences"]) == 1
                seq = step["sequences"][0]
                k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
                assert 0 <= a <= k <= llm.config.max_draft_tokens
                if RUNGS.index(args.worker) < 5:
                    assert k == min(args.fixed_k, max(0, int(seq["remaining_before"])-1))
                ks[k] += 1
                accepted += a
                drafted += k
            if RUNGS.index(args.worker) >= 2:
                assert traces and accepted + len(traces) + 1 == args.output_tokens
            row.update(sample_index=i, sample_id=prompt["id"], category=prompt["category"],
                prompt_tokens=len(prompt["tokens"]), drafted=drafted, accepted=accepted,
                rounds=len(traces), chosen_k=dict(ks), generated_text=llm.tokenizer.decode(row["generated_token_ids"]))
            if runner.prefetch_runtime is not None:
                row["prefetch_cumulative"] = runner.prefetch_runtime.get_profile()
            save(folder / f"request_{i:03d}.json", row)
            save(folder / f"trace_{i:03d}.json", traces)
            rows.append(row)
            summary = summarize_rows(rows)
            save(folder / "summary.json", dict(**summary, rung=args.worker, complete=False, graph_evidence=evidence))
            progress("running", completed=i+1, total=args.samples, latest_tpot_ms=row["tpot_ms"], mean_tpot_ms=summary["tpot_ms"])
            print(f"{args.worker} {i+1}/{args.samples}: {row['tpot_ms']:.3f} ms/token; mean {summary['tpot_ms']:.3f}", flush=True)
        progress("checking_weights", completed=args.samples, total=args.samples)
        weights = helper().check_weights(runner)
        save(folder / "weight_check.json", weights)
        if hashes() != plan["source_hashes"]:
            raise RuntimeError("source/config/data changed during the measurement")
        save(folder / "summary.json", dict(**summary, rung=args.worker, complete=True, graph_evidence=evidence,
             weight_check=weights, source_hashes_match=True,
             prefetch=runner.prefetch_runtime.get_profile() if runner.prefetch_runtime is not None else None))
        progress("complete", completed=args.samples, total=args.samples, tpot_ms=summary["tpot_ms"])
    except BaseException:
        progress("failed", error=traceback.format_exc())
        raise
    finally:
        model_runner._kv_cache_block_budget = original_budget
        if llm is not None:
            llm.exit()


def summarize(output):
    summaries = []
    for rung, label in zip(RUNGS, LABELS):
        path = output / rung / "status.json"
        if not path.exists() or read(path)["state"] != "complete":
            continue
        s = read(output / rung / "summary.json")
        s.update(label=label, previous_speedup=summaries[-1]["tpot_ms"]/s["tpot_ms"] if summaries else None)
        summaries.append(s)
    for s in summaries:
        s["speedup_vs_A0"] = summaries[0]["tpot_ms"] / s["tpot_ms"]
        s["speedup_vs_A1"] = summaries[1]["tpot_ms"] / s["tpot_ms"] if len(summaries) > 1 else None
    save(output / "summary.json", summaries)
    fields = ["rung", "label", "samples", "tpot_ms", "p50_ms", "p90_ms", "previous_speedup",
              "speedup_vs_A0", "speedup_vs_A1", "mean_k", "mal", "acceptance_rate"]
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)


def suite(args):
    prepare(args)
    if args.prepare_only:
        print("Validated all six DeepSeek configurations and froze the plan.", flush=True)
        return
    subprocess.run([PLOT_PYTHON, "-c", "import matplotlib"], check=True)
    for rung in RUNGS:
        folder = args.output / rung
        if folder.exists():
            if (folder / "status.json").exists() and read(folder / "status.json")["state"] == "complete":
                continue
            raise RuntimeError(f"incomplete attempt {folder}; preserve before retrying")
        while True:
            guard = subprocess.run([sys.executable, str(ROOT / "scripts/exp_resource_guard.py"),
                "--gpu", str(args.gpu), "--cpus", args.cpus, "--min-cpu-count", "16"], capture_output=True, text=True)
            print(guard.stdout, end="", flush=True)
            if guard.returncode == 0:
                break
            save(args.output / "status.json", dict(state="waiting_resources", rung=rung, updated_at=stamp(), reason=guard.stdout))
            time.sleep(60)
        command = ["taskset", "--cpu-list", args.cpus, sys.executable, "-u", str(HERE / "run.py"),
            "--worker", rung, "--output", str(args.output), "--samples", str(args.samples),
            "--output-tokens", str(args.output_tokens), "--fixed-k", str(args.fixed_k),
            "--kv-blocks", str(args.kv_blocks), "--seed", str(args.seed), "--gpu", str(args.gpu), "--cpus", args.cpus]
        env = {k: v for k, v in os.environ.items() if not k.startswith("NANOVLLM_")}
        env.update(KERNEL_ENV, CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1",
                   OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        save(args.output / f"{rung}.command.json", dict(argv=command, kernel_env=KERNEL_ENV, gpu=args.gpu, cpus=args.cpus))
        with (args.output / f"{rung}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(args.output / "status.json", dict(state="running", rung=rung, pid=process.pid, updated_at=stamp()))
            while True:
                try:
                    code = process.wait(timeout=1800)
                    break
                except subprocess.TimeoutExpired:
                    current = read(folder / "status.json") if (folder / "status.json").exists() else {}
                    save(args.output / "monitor.json", dict(checked_at=stamp(), rung=rung, worker=current))
                    print(f"{stamp()} monitor {rung}: {current}", flush=True)
                    if current and time.time() - current["timestamp"] > 1800:
                        process.terminate()
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise RuntimeError(f"{rung}: no request progress for 30 minutes")
        if code:
            raise RuntimeError(f"{rung} exited {code}; inspect its log")
        summarize(args.output)
    summarize(args.output)
    save(args.output / "status.json", dict(state="postprocessing", measurements="complete", updated_at=stamp()))
    subprocess.run([PLOT_PYTHON, str(HERE / "report.py"), "--output", str(args.output)], check=True)
    save(args.output / "status.json", dict(state="complete", cases=6, requests=6*args.samples,
         updated_at=stamp(), token_identity_required=False, report="report.md"))
    print(f"All six DeepSeek cases and report completed: {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--fixed-k", type=int, default=4)
    parser.add_argument("--kv-blocks", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=1)
    parser.add_argument("--cpus", default="0-63")
    parser.add_argument("--worker", choices=RUNGS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.chdir(ROOT)
    if args.detach:
        args.output.mkdir(parents=True, exist_ok=True)
        if (args.output / "launch.json").exists():
            raise RuntimeError("launch.json exists; inspect the previous process before relaunch")
        command = [sys.executable, "-u", str(HERE / "run.py"), *[a for a in sys.argv[1:] if a != "--detach"]]
        with (args.output / "runner.log").open("a") as log:
            process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        save(args.output / "launch.json", dict(pid=process.pid, started_at=stamp(), argv=command))
        print(json.dumps(dict(pid=process.pid, output=str(args.output))))
        return
    try:
        worker(args) if args.worker else suite(args)
    except BaseException:
        if not args.worker:
            save(args.output / "suite_error.json", dict(at=stamp(), error=traceback.format_exc()))
            save(args.output / "status.json", dict(state="failed", updated_at=stamp(), error=traceback.format_exc()))
        raise


if __name__ == "__main__":
    main()
