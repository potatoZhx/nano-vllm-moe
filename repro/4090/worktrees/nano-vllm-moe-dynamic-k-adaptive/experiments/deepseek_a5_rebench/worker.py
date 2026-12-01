"""One isolated engine, A5 warmup, ordered requests, and untimed audits."""
from __future__ import annotations

import argparse
from collections import Counter
import ctypes
import dataclasses
import os
from pathlib import Path
import threading
import time
import traceback

from common import *


class MemoryMonitor:
    class Info(ctypes.Structure):
        _fields_ = [(key, ctypes.c_ulonglong) for key in ("total", "free", "used")]

    def __init__(self, folder):
        self.folder, self.phase = folder, "loading"
        self.peaks, self.error = {}, None
        self.lib = ctypes.CDLL("libnvidia-ml.so.1")
        assert self.lib.nvmlInit_v2() == 0
        self.handle = ctypes.c_void_p()
        assert self.lib.nvmlDeviceGetHandleByIndex_v2(1, ctypes.byref(self.handle)) == 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def sample(self):
        info = self.Info()
        assert self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(info)) == 0
        self.peaks[self.phase] = max(self.peaks.get(self.phase, 0), info.used)
        return dict(timestamp=time.time(), phase=self.phase, used_bytes=info.used, total_bytes=info.total)

    def run(self):
        try:
            with (self.folder / "gpu_memory.jsonl").open("w") as stream:
                while not self.stop.is_set():
                    stream.write(json.dumps(self.sample()) + "\n")
                    stream.flush()
                    self.stop.wait(0.5)
        except Exception:
            self.error = traceback.format_exc()

    def finish(self):
        self.stop.set()
        self.thread.join()
        return dict(peak_bytes=max(self.peaks.values(), default=0), phases=self.peaks,
                    interval_seconds=0.5, sampling_error=self.error,
                    limitation="NVML sampling can miss transients shorter than 0.5 s; allocator peaks also recorded.")


def affinity_audit(folder, stage):
    rows, cores = [], []
    for path in Path("/proc/self/task").glob("*/status"):
        try:
            fields = dict(line.split(":", 1) for line in path.read_text().splitlines() if ":" in line)
            cpus = sorted(os.sched_getaffinity(int(path.parent.name)))
        except (ProcessLookupError, FileNotFoundError):
            continue
        name = fields["Name"].strip()
        assert set(cpus) <= set(range(64)), (name, cpus)
        rows.append(dict(tid=path.parent.name, name=name, cpus=cpus))
        if name.startswith("numa_"):
            assert len(cpus) == 1
            root = Path(f"/sys/devices/system/cpu/cpu{cpus[0]}/topology")
            cores.append(((root / "physical_package_id").read_text().strip(), (root / "core_id").read_text().strip()))
    assert len(cores) == len(set(cores)) == 16, cores
    save(folder / f"affinity_{stage}.json", dict(threads=rows, expert_cores=cores))


def drop_miss_audit(runner):
    import torch
    checks = []
    for block in runner.model.modules():
        cache = getattr(block, "expert_cache", None)
        if cache is None:
            continue
        policy = block.draft_reroute_policy
        assert policy is not None and policy.policy == "drop_miss"
        hits = cache.cached_expert_mask.nonzero().flatten()
        misses = (~cache.cached_expert_mask).nonzero().flatten()
        assert hits.numel() and misses.numel()
        k = block.num_selected
        ids = torch.stack((hits[torch.arange(k, device=hits.device) % hits.numel()],
                           misses[torch.arange(k, device=misses.device) % misses.numel()]))
        ids = torch.cat((ids, ids[1:2].clone()), dim=0)
        ids[2, 0] = hits[0]
        weights = torch.full((3, k), 0.5 / k, device=ids.device, dtype=torch.float32)
        logits = torch.zeros((3, cache.num_experts), device=ids.device, dtype=torch.float32)
        out_ids, out_weights = policy.forward.__wrapped__(policy, logits, logits.softmax(-1), ids, weights, torch.float32)
        assert torch.isfinite(out_weights).all().item()
        assert not out_weights[1].any().item(), "all-miss draft injected an expert"
        for row in range(3):
            allowed = set(ids[row][cache.cached_expert_mask[ids[row]]].tolist())
            actual = set(out_ids[row][out_weights[row] > 0].tolist())
            assert actual <= allowed, (actual, allowed)
        assert block.shared_experts is not None
        assert all(p.is_cuda for p in block.shared_experts.parameters())
        checks.append(dict(layer=block.layer_idx, strict_drop_miss=True, shared_experts_gpu=True))
    assert len(checks) == 26
    return dict(layers=checks, all_miss_nonzero_fallback=False,
                note="Untimed synthetic policy checks; warmup separately proves real draft/verify graph replay.")


def main(output, job_path):
    import torch
    from nanovllm import LLM
    from nanovllm.utils.heterogeneous_loader import HeterogeneousModelLoader
    from benchmarks.eval_tpot.metrics import run_prompt_generate
    from benchmarks.eval_tpot.runtime import reset_runtime_seed

    plan, job = load_plan(output), read(job_path)
    folder = job_path.parent
    verify_frozen(plan)
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "1" and not os.environ.get("LD_PRELOAD")
    assert all(os.environ.get(k) == v for k, v in KERNEL_ENV.items())
    os.sched_setaffinity(0, set(range(64)))
    helpers = reference_helpers()
    helpers.legacy.helper().bind_resources(False)
    helpers.install_kv_budget(job["kv_blocks"])
    values = requested_config(plan, job)
    expected = expected_slots(plan["profile_path"], job["slots"])
    save(folder / "requested_config.json", values)
    save(folder / "config_diff_from_a5.json", {k: dict(old=plan["base_config"].get(k), new=v)
        for k, v in values.items() if plan["base_config"].get(k) != v})
    save(folder / "environment.json", dict(python=sys.executable, cpu_affinity=sorted(os.sched_getaffinity(0)),
        variables={k: v for k, v in os.environ.items() if k.startswith(("NANOVLLM_", "CUDA_", "OMP_", "MKL_", "OPENBLAS_"))}, ld_preload=None))
    monitor = MemoryMonitor(folder)
    llm, result = None, dict(ok=False, status="error", job=job)
    def progress(state, **kwargs):
        save(folder / "status.json", dict(state=state, updated_at=stamp(), pid=os.getpid(), **kwargs))
    try:
        progress("loading")
        reset_runtime_seed(42)
        original = HeterogeneousModelLoader._load_initial_placement
        def record_initial(loader, caches, pool):
            original(loader, caches, pool)
            save(folder / "initial_slots.json", {str(layer): dict(count=c.num_slots, experts=list(c.slot_to_expert)) for layer, c in caches.items()})
        HeterogeneousModelLoader._load_initial_placement = record_initial
        try:
            llm = LLM(str(MODEL), config="generic", **values)
        finally:
            HeterogeneousModelLoader._load_initial_placement = original
        runner = llm.model_runner
        assert llm.config.num_kvcache_blocks == job["kv_blocks"]
        assert runner.prefetch_runtime is not None
        resolved = dataclasses.asdict(llm.config)
        save(folder / "resolved_config.json", resolved)
        runtime_exceptions = {"cpu_expert_execution_enabled", "draft_tpot_td_ms", "draft_tpot_tv_ms"}
        for key, value in values.items():
            if key not in runtime_exceptions:
                assert resolved[key] == value, (key, resolved[key], value)
        save(folder / "cost_calibration.json", llm.cost_calibration)
        save(folder / "memory_initial.json", helpers.memory_and_slots(runner, expected))
        save(folder / "post_calibration_slots.json", {str(i): dict(count=c.num_slots, experts=list(c.slot_to_expert)) for i, c in runner.layer_caches.items()})
        affinity_audit(folder, "after_load")
        if job["phase"] == "smoke":
            save(folder / "drop_miss_audit.json", drop_miss_audit(runner))
        progress("warmup")
        monitor.phase = "warmup"
        evidence, warm = helpers.legacy.warmup(llm, "A5_dynamic_k")
        save(folder / "warmup.json", warm)
        save(folder / "warmup_graph_evidence.json", evidence)
        rows = []
        prompts = selected_prompts(plan, job)
        for i, prompt in enumerate(prompts):
            assert len(prompt["tokens"]) + job["output_tokens"] + 9 <= llm.config.max_model_len
            assert len(prompt["tokens"]) + job["output_tokens"] + 9 <= job["kv_blocks"] * 256
            assert prompt["tokens"][0] == 100000 and prompt["tokens"][1] != 100000
            monitor.phase = "inference:" + prompt["id"]
            progress("running", completed=i, total=len(prompts), sample_id=prompt["id"])
            reset_runtime_seed(42 + prompt["source_index"])
            start = len(llm.spec_engine._step_traces)
            row = run_prompt_generate(llm, prompt["tokens"], temperature=0, top_k=0, top_p=1,
                max_tokens=job["output_tokens"], ignore_eos=True, eos_token_id=llm.config.eos,
                max_model_len=llm.config.max_model_len)
            assert not row["output_validation_error"] and row["generated_output_tokens"] == job["output_tokens"]
            trace = llm.spec_engine._step_traces[start:]
            row.update(trace_counts(trace, job["k"], job["output_tokens"]))
            row.update(sample_index=i, sample_id=prompt["id"], source_index=prompt["source_index"],
                       prompt_tokens=len(prompt["tokens"]), seed=42 + prompt["source_index"],
                       temperature=0, top_k=0, top_p=1, prompt_truncated=False,
                       generated_text=llm.tokenizer.decode(row["generated_token_ids"]))
            row["quality"] = quality_flags(row["generated_token_ids"], row["generated_text"], llm.config.eos)
            save(folder / f"request_{i:03d}.json", row)
            save(folder / f"trace_{i:03d}.json", trace)
            rows.append(row)
            save(folder / "summary.json", dict(**summarize(rows), complete=False, job=job))
            progress("running", completed=i + 1, total=len(prompts), last_tpot_ms=row["tpot_ms"])
            print(f"{job['label']} {i+1}/{len(prompts)} {row['tpot_ms']:.3f} ms/token", flush=True)
        monitor.phase = "audit"
        weights = helpers.weight_check(runner)
        save(folder / "weight_check.json", weights)
        save(folder / "memory_final.json", helpers.memory_and_slots(runner, expected))
        affinity_audit(folder, "end")
        verify_frozen(plan)
        result.update(ok=True, status="complete", summary=summarize(rows))
        save(folder / "summary.json", dict(**result["summary"], complete=True, job=job))
    except BaseException:
        error = traceback.format_exc()
        result.update(error=error, status="oom" if any(x in error.lower() for x in
            ("out of memory", "insufficient kv", "kv blocks available", "cuda_error_out_of_memory")) else "error")
        print(error, flush=True)
    finally:
        if torch.cuda.is_initialized():
            result["torch_peaks"] = dict(allocated=torch.cuda.max_memory_allocated(), reserved=torch.cuda.max_memory_reserved())
        memory = monitor.finish()
        save(folder / "gpu_memory_summary.json", memory)
        result["peak_bytes"] = memory["peak_bytes"]
        if memory["sampling_error"]:
            result.update(ok=False, status="error", error=memory["sampling_error"])
        if result["ok"] and result["peak_bytes"] > job["limit_bytes"]:
            result.update(ok=False, status="over_budget")
        try:
            if llm is not None:
                llm.exit()
        except BaseException:
            result.update(ok=False, status="error", error=traceback.format_exc())
        result.update(finished_at=stamp())
        save(folder / "complete.json", result)
        progress(result["status"], completed=len(locals().get("rows", [])))
    return 0 if result["ok"] else 2


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--job", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(main(args.output, args.job))
