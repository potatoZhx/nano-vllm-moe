"""Six cumulative Qwen ablations, one independent MT-Bench run per rung."""
from __future__ import annotations

import argparse
from collections import Counter
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
MODEL = "/data1/models/Qwen3-30B-A3B"
DATA = Path("/data1/datasets/mt_bench/question.jsonl")
RUNGS = (
    "A0_offload_eager", "A1_cuda_graph", "A2_cache_only_draft",
    "A3_rerouting", "A4_updater", "A5_dynamic_k",
)
LABELS = ("Offload (eager)", "+ CUDA Graph", "+ Cache-only draft",
          "+ Rerouting", "+ Updater", "+ Dynamic K")


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def source_hashes():
    sources = sorted([*ROOT.glob("nanovllm/**/*.py"), *ROOT.glob("configs/**/*.toml"),
                      ROOT / "benchmarks/eval_tpot/data.py",
                      ROOT / "benchmarks/eval_tpot/metrics.py",
                      ROOT / "benchmarks/eval_tpot/runtime.py", DATA])
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}


def overrides(rung, args):
    index = RUNGS.index(rung)
    values = dict(max_num_seqs=1, max_model_len=4096,
                  cpu_expert_execution_enabled=True, kt_num_threads=16,
                  engine_profile=False, engine_profile_cuda_sync=False,
                  spec_profile=False, dist_port=38920 + index)
    if index < 5:
        values.update(max_draft_tokens=args.fixed_k, draft_stop_policy="none",
                      draft_tpot_stop_rule="first_increase",
                      draft_tpot_model_free_route_cost_mode="shadow",
                      acceptance_predictor_enabled=False)
    if index < 4:
        # Disable the complete updater, including cyclic-only validation
        # dependencies. Keep the segment partition and CPU-miss backend.
        values.update({name: False for name in (
            "spec_enable_prefetch", "cost_auto_calibrate",
            "predictive_next_segment", "predictive_reroute_confidence",
            "predictive_candidate_streaming", "predictive_rank_cache_lazy",
            "predictive_metadata_early_publish", "predictive_candidate_snapshots",
            "predictive_snapshot_reuse_unchanged", "predictive_snapshot_incremental_order",
            "predictive_segment_fence", "predictive_dynamic_budget",
            "predictive_adaptive_verify_budget", "predictive_verify_submit_after_replay",
        )})
        values["predictive_segment_direct_active_mode"] = "off"
    if index < 2:
        values.update(inference_mode="heter", draft_cuda_graph_enabled=False,
                      verify_cuda_graph=False)
    if index == 0:
        values["enforce_eager"] = True
    if index == 2:
        values["draft_reroute_policy"] = "drop_miss"
    return values


def prepare(args):
    from nanovllm.config import Config
    from nanovllm.config.file_config import HardwareInfo, resolve_config
    from benchmarks.eval_tpot.data import load_mt_bench
    from transformers import AutoTokenizer
    samples = load_mt_bench(DATA)[:args.samples]
    if len(samples) != args.samples:
        raise ValueError("not enough MT-Bench requests")
    tokenizer = AutoTokenizer.from_pretrained(MODEL, use_fast=True)
    prompts = [dict(id=s.sample_id, source_index=s.source_index,
                    category=s.metadata.get("category"), text=s.text,
                    tokens=tokenizer.encode(s.text)) for s in samples]
    assert max(len(p["tokens"]) for p in prompts) + args.output_tokens <= 4096
    assert args.kv_blocks * 256 >= max(len(p["tokens"]) for p in prompts) + args.output_tokens + 10
    configs = {}
    for rung in RUNGS:
        changes = overrides(rung, args)
        cpu_enabled = changes.pop("cpu_expert_execution_enabled")
        values, _, hf = resolve_config(MODEL, "auto", changes,
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
        cfg = Config(model=MODEL, hf_config=hf,
                     cpu_expert_execution_enabled=cpu_enabled, **values)
        configs[rung] = {k: v for k, v in dataclasses.asdict(cfg).items() if k != "hf_config"}
        assert cfg.heterogeneous_slots_per_layer == 42
        assert cfg.cpu_expert_execution_enabled and cfg.spec_verify_miss_policy == "cpu"
    plan = dict(created_at=stamp(), rungs=list(RUNGS), prompts=prompts,
                samples=args.samples, output_tokens=args.output_tokens, repeats=1,
                fixed_k=args.fixed_k, seed=args.seed, gpu=args.gpu, cpus=args.cpus,
                kv_blocks=args.kv_blocks, configs=configs,
                source_hashes=source_hashes(),
                runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                git_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                git_status=subprocess.check_output(["git", "status", "--short"], cwd=ROOT, text=True),
                tpot_definition="1000 * sum(decode_sec) / sum(generated_output_tokens - 1)")
    if (args.output / "plan.json").exists():
        previous = json.loads((args.output / "plan.json").read_text())
        for key in ("source_hashes", "configs", "prompts", "output_tokens", "seed", "kv_blocks", "gpu", "cpus"):
            if previous[key] != plan[key]:
                raise RuntimeError(f"existing experiment differs in {key}; use a new output directory")
        return previous
    save(args.output / "plan.json", plan)
    diff = subprocess.check_output(["git", "diff", "--", "nanovllm", "configs", "benchmarks/eval_tpot"], cwd=ROOT, text=True)
    (args.output / "source_diff.patch").write_text(diff)
    return plan


def warmup_and_check(llm, rung):
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    runner = llm.model_runner
    names = ("_replay_standard_graph", "_replay_draft_graph",
             "_run_verify_with_kt_hybrid_graph", "_run_verify_with_kt_hybrid_segment_graph")
    originals = {name: getattr(runner, name) for name in names}
    calls = Counter()
    for name, original in originals.items():
        def counted(*a, _name=name, _original=original, **kw):
            calls[_name] += 1
            return _original(*a, **kw)
        setattr(runner, name, counted)
    try:
        row = run_prompt_generate(llm, llm.tokenizer.encode("Explain how a database index speeds up a query."),
            temperature=0, max_tokens=32, ignore_eos=True,
            eos_token_id=llm.config.eos, max_model_len=4096)
        assert not row["output_validation_error"]
    finally:
        for name, original in originals.items():
            setattr(runner, name, original)
    index = RUNGS.index(rung)
    if index == 0:
        assert not sum(calls.values()), calls
    elif index == 1:
        assert calls["_replay_standard_graph"] > 0, calls
        assert not calls["_replay_draft_graph"], calls
    else:
        assert calls["_replay_draft_graph"] > 0, calls
        assert calls["_run_verify_with_kt_hybrid_graph"] + calls["_run_verify_with_kt_hybrid_segment_graph"] > 0, calls
    assert (runner.prefetch_runtime is not None) == (index >= 4)
    return dict(calls)


def worker(args):
    from nanovllm import LLM
    from nanovllm.engine import model_runner
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed
    plan = json.loads((args.output / "plan.json").read_text())
    if source_hashes() != plan["source_hashes"]:
        raise RuntimeError("production code/config/data changed after preparation")
    folder = args.output / args.worker
    folder.mkdir(exist_ok=False)
    def progress(state, **details):
        save(folder / "status.json", dict(state=state, updated_at=stamp(),
             timestamp=time.time(), pid=os.getpid(), **details))
    progress("loading")
    original_budget = model_runner._kv_cache_block_budget
    def common_kv(*a, **kw):
        usable, raw, reserved = original_budget(*a, **kw)
        if usable < args.kv_blocks:
            raise RuntimeError(f"only {usable} KV blocks available, need {args.kv_blocks}")
        return args.kv_blocks, raw, reserved
    model_runner._kv_cache_block_budget = common_kv
    reset_runtime_seed(args.seed)
    llm = None
    try:
        llm = LLM(MODEL, config="auto", **overrides(args.worker, args))
        assert llm.config.num_kvcache_blocks == args.kv_blocks
        save(folder / "resolved_config.json", dataclasses.asdict(llm.config))
        save(folder / "calibration.json", llm.cost_calibration)
        progress("warmup")
        evidence = warmup_and_check(llm, args.worker)
        save(folder / "warmup_graph_evidence.json", evidence)
        runner = llm.model_runner
        save(folder / "resident_slots.json", {
            str(layer): dict(count=cache.num_slots, initial_experts=list(cache.slot_to_expert))
            for layer, cache in runner.layer_caches.items()})
        assert sum(c.num_slots for c in runner.layer_caches.values()) == 2016
        rows = []
        is_spec = llm.config.inference_mode == "spec"
        for i, prompt in enumerate(plan["prompts"]):
            progress("running", completed=i, total=args.samples, sample_id=prompt["id"])
            reset_runtime_seed(args.seed + i)
            before = len(llm.spec_engine._step_traces)
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0,
                max_tokens=args.output_tokens, ignore_eos=True,
                eos_token_id=llm.config.eos, max_model_len=4096)
            if row["output_validation_error"] or row["generated_output_tokens"] != args.output_tokens:
                raise RuntimeError(f"request {i}: {row['output_validation_error']}")
            traces = llm.spec_engine._step_traces[before:]
            ks, accepted, drafted = Counter(), 0, 0
            for step in traces:
                assert len(step["sequences"]) == 1
                seq = step["sequences"][0]
                k, a = int(seq["drafted_tokens"]), int(seq["accepted_draft_tokens"])
                assert 0 <= a <= k <= llm.config.max_draft_tokens
                if RUNGS.index(args.worker) < 5:
                    assert k == min(args.fixed_k, max(0, int(seq["remaining_before"]) - 1))
                ks[k] += 1
                drafted += k
                accepted += a
            if is_spec:
                assert traces and accepted + len(traces) + 1 == args.output_tokens
            row.update(sample_index=i, sample_id=prompt["id"], category=prompt["category"],
                       prompt_tokens=len(prompt["tokens"]), drafted=drafted, accepted=accepted,
                       rounds=len(traces), chosen_k=dict(ks))
            if runner.prefetch_runtime is not None:
                row["prefetch_cumulative"] = runner.prefetch_runtime.get_profile()
            save(folder / f"request_{i:03d}.json", row)
            save(folder / f"trace_{i:03d}.json", traces)
            rows.append(row)
            progress("running", completed=i + 1, total=args.samples,
                     latest_tpot_ms=row["tpot_ms"])
            print(f"{args.worker} {i+1}/{args.samples}: {row['tpot_ms']:.3f} ms/token", flush=True)
        summary = dict(rung=args.worker, samples=len(rows),
            tpot_ms=1000 * sum(r["decode_sec"] for r in rows) / sum(r["decode_token_intervals"] for r in rows),
            decode_seconds=sum(r["decode_sec"] for r in rows),
            output_tokens=sum(r["generated_output_tokens"] for r in rows),
            drafted=sum(r["drafted"] for r in rows), accepted=sum(r["accepted"] for r in rows),
            rounds=sum(r["rounds"] for r in rows), graph_evidence=evidence)
        hist = Counter()
        for row in rows:
            hist.update(row["chosen_k"])
        summary["chosen_k"] = dict(hist)
        summary["mal"] = summary["accepted"] / summary["rounds"] if summary["rounds"] else None
        summary["acceptance_rate"] = summary["accepted"] / summary["drafted"] if summary["drafted"] else None
        summary["mean_k"] = summary["drafted"] / summary["rounds"] if summary["rounds"] else None
        summary["prefetch"] = runner.prefetch_runtime.get_profile() if runner.prefetch_runtime is not None else None
        save(folder / "summary.json", summary)
        progress("complete", completed=args.samples, total=args.samples, tpot_ms=summary["tpot_ms"])
    except BaseException:
        progress("failed", error=traceback.format_exc())
        raise
    finally:
        if llm is not None:
            llm.exit()


def summarize(output):
    import csv
    from benchmarks.eval_tpot.metrics import percentile
    summaries = []
    previous = None
    reference = None
    for rung, label in zip(RUNGS, LABELS):
        folder = output / rung
        if not (folder / "summary.json").exists():
            continue
        summary = json.loads((folder / "summary.json").read_text())
        rows = [json.loads(p.read_text()) for p in sorted(folder.glob("request_*.json"))]
        outputs = {r["sample_id"]: r["generated_token_ids"] for r in rows}
        if reference is None:
            reference = outputs
        summary["label"] = label
        summary["p50_ms"] = percentile([r["tpot_ms"] for r in rows], 50)
        summary["p90_ms"] = percentile([r["tpot_ms"] for r in rows], 90)
        summary["exact_output_match_vs_A0"] = sum(reference[k] == v for k, v in outputs.items())
        summary["previous_speedup"] = previous / summary["tpot_ms"] if previous else None
        previous = summary["tpot_ms"]
        summaries.append(summary)
    for row in summaries:
        row["speedup_vs_A0"] = summaries[0]["tpot_ms"] / row["tpot_ms"]
        row["speedup_vs_A1"] = summaries[1]["tpot_ms"] / row["tpot_ms"] if len(summaries) > 1 else None
    save(output / "summary.json", summaries)
    fields = ["rung", "label", "samples", "tpot_ms", "p50_ms", "p90_ms", "previous_speedup",
              "speedup_vs_A0", "speedup_vs_A1", "mean_k", "mal", "acceptance_rate", "exact_output_match_vs_A0"]
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    if len(summaries) != len(RUNGS):
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(10, 4.5), layout="constrained")
    xs = list(range(len(summaries)))
    bars = ax.bar(xs, [s["tpot_ms"] for s in summaries], color=["#87929f", "#547da6", "#6ba5b0", "#72b19a", "#73a661", "#29794a"])
    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(xs, [s["label"].replace("+ ", "+\n") for s in summaries])
    ax.set_ylabel("Decode TPOT (ms/token; lower is better)")
    ax.set_ylim(0, max(s["tpot_ms"] for s in summaries) * 1.18)
    ax.set_title("Qwen3-30B-A3B · MT-Bench first 40 prompts · one run")
    ax.spines[["top", "right"]].set_visible(False)
    for suffix in ("png", "pdf", "svg"):
        fig.savefig(output / f"ablation.{suffix}", dpi=180)
    plt.close(fig)


def suite(args):
    prepare(args)
    if args.prepare_only:
        print(f"Validated all six configurations: {args.output / 'plan.json'}")
        return
    for rung in RUNGS:
        folder = args.output / rung
        if (folder / "status.json").exists():
            status = json.loads((folder / "status.json").read_text())
            if status["state"] == "complete" and (folder / "summary.json").exists():
                continue
            raise RuntimeError(f"incomplete existing case {folder}; preserve it before retrying")
        guard = [sys.executable, str(ROOT / "scripts/exp_resource_guard.py"),
                 "--gpu", str(args.gpu), "--cpus", args.cpus, "--min-cpu-count", "16"]
        while True:
            result = subprocess.run(guard, capture_output=True, text=True)
            if result.returncode == 0:
                print(result.stdout, end="", flush=True)
                break
            save(args.output / "status.json", dict(state="waiting_resources", rung=rung, updated_at=stamp(), reason=result.stdout))
            print(f"{stamp()} waiting for GPU {args.gpu} and CPUs {args.cpus}", flush=True)
            time.sleep(60)
        command = ["taskset", "--cpu-list", args.cpus, sys.executable, str(Path(__file__).resolve()),
            "--worker", rung, "--output", str(args.output), "--samples", str(args.samples),
            "--output-tokens", str(args.output_tokens), "--fixed-k", str(args.fixed_k),
            "--kv-blocks", str(args.kv_blocks), "--seed", str(args.seed),
            "--gpu", str(args.gpu), "--cpus", args.cpus]
        env = {k: v for k, v in os.environ.items() if not k.startswith("NANOVLLM_")}
        env.update(CUDA_VISIBLE_DEVICES=str(args.gpu), PYTHONPATH=str(ROOT), PYTHONUNBUFFERED="1")
        save(args.output / f"{rung}.command.json", dict(argv=command, gpu=args.gpu, cpus=args.cpus))
        with (args.output / f"{rung}.log").open("w") as log:
            process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
            save(args.output / "status.json", dict(state="running", rung=rung, pid=process.pid, updated_at=stamp()))
            while True:
                try:
                    code = process.wait(timeout=1800)
                    break
                except subprocess.TimeoutExpired:
                    current = json.loads((folder / "status.json").read_text()) if (folder / "status.json").exists() else {}
                    print(f"{stamp()} monitor {rung}: {current}", flush=True)
                    save(args.output / "monitor.json", dict(checked_at=stamp(), rung=rung, worker=current))
                    if current and time.time() - current["timestamp"] > 1800:
                        process.terminate()
                        try:
                            process.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            process.kill()
                            process.wait()
                        raise RuntimeError(f"{rung}: no request progress for 30 minutes")
        if code:
            save(args.output / "status.json", dict(state="failed", rung=rung, exit_code=code, updated_at=stamp()))
            raise RuntimeError(f"{rung} failed; inspect {args.output / (rung + '.log')}")
        summarize(args.output)
    save(args.output / "status.json", dict(state="complete", updated_at=stamp(), cases=len(RUNGS)))
    print(f"All six cases completed: {args.output / 'summary.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=40)
    parser.add_argument("--output-tokens", type=int, default=512)
    parser.add_argument("--fixed-k", type=int, default=4)
    parser.add_argument("--kv-blocks", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--cpus", default="64-96")
    parser.add_argument("--worker", choices=RUNGS)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    os.chdir(ROOT)
    if args.summarize:
        summarize(args.output)
    elif args.worker:
        worker(args)
    else:
        try:
            suite(args)
        except BaseException:
            save(args.output / "suite_error.json", dict(at=stamp(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
