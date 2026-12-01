"""Prepare, validate, run, resume and monitor the complete serial rebenchmark."""
from __future__ import annotations

import argparse
import dataclasses
import difflib
import fcntl
import re
import shutil
import subprocess
import tarfile
import traceback

from common import *


def gpu_info():
    line = subprocess.check_output(["nvidia-smi", "-i", "1", "--query-gpu=memory.total,memory.used,utilization.gpu", "--format=csv,noheader,nounits"], text=True)
    total, used, utilization = [int(x.strip()) for x in line.strip().split(",")]
    return dict(total_bytes=total * 2**20, used_bytes=used * 2**20, utilization=utilization)


def prepare(output):
    from benchmarks.eval_tpot.data import load_mmlu_pro, load_mt_bench, load_humaneval
    from nanovllm.engine.llm_engine import encode_prompt_for_model
    from nanovllm.config import Config
    from nanovllm.config.file_config import resolve_config, HardwareInfo
    from transformers import AutoConfig, AutoTokenizer
    if (output / "plan.json").exists():
        plan = load_plan(output)
        verify_frozen(plan)
        return plan
    output.mkdir(parents=True, exist_ok=True)
    reference = read(REFERENCE / "plan.json")
    profile = output / "inputs/slot_profile.csv"
    profile.parent.mkdir(exist_ok=True)
    shutil.copy2(REFERENCE / "calibration/slot_profile.csv", profile)
    tokenizer = AutoTokenizer.from_pretrained(str(MODEL), local_files_only=True)
    hf = AutoConfig.from_pretrained(str(MODEL), trust_remote_code=True, local_files_only=True)
    prompts = {}
    for dataset, samples in (("mmlu_pro", load_mmlu_pro(MMLU)), ("mt_bench", load_mt_bench(MT)), ("humaneval", load_humaneval(HE))):
        prompts[dataset] = [dict(id=s.sample_id, source_index=s.source_index, text=s.text,
            tokens=encode_prompt_for_model(tokenizer, s.text, hf), category=s.metadata.get("category")) for s in samples]
    prompts["longbench_write"] = [dict(id=r["request_id"], source_index=i, text=r["cached_prompt"],
        tokens=encode_prompt_for_model(tokenizer, r["cached_prompt"], hf)) for i, r in enumerate(read(LONG))]
    assert [len(prompts[d]) for d in ("mmlu_pro", "mt_bench", "humaneval", "longbench_write")] == [70, 80, 164, 4]
    assert all(a["tokens"] == b["tokens"] for a, b in zip(prompts["mt_bench"][:40], reference["prompts"]["deepseek"]))
    for dataset, rows in prompts.items():
        for row in rows:
            assert row["tokens"][0] == 100000 and row["tokens"][1] != 100000
            assert len(row["tokens"]) + (8192 if dataset == "longbench_write" else 512) + 9 <= (8704 if dataset == "longbench_write" else 4096)
    plan = dict(created_at=stamp(), name="DeepSeek A5-no-reroute", base_config=reference["configs"]["deepseek"]["A5_dynamic_k"],
                profile_path=str(profile), prompts=prompts, gpu=1, cpus=list(range(64)), numa=0,
                kt_threads=16, seed=42, temperature=0, top_k=0, top_p=1, ignore_eos=True,
                monitor_seconds=1800, repeats=1, budgets=list(BUDGETS), ks=list(KS), lengths=list(LENGTHS),
                formal_groups=42, formal_requests=1930, model=str(MODEL), kernel_flags=KERNEL_ENV,
                no_reroute_semantics="Strict drop_miss, including zero routed contribution on all-miss rows; other policies unchanged",
                reference_plan_sha256=sha(REFERENCE / "plan.json"),
                tpot_definition="1000 * sum(decode_sec) / sum(generated_output_tokens - 1)",
                quality_judged=False, safety_margin_bytes=GUARD)
    assert expected_slots(profile, 1092) == reference["slots"]["deepseek"]["A5_dynamic_k"]
    configs = []
    for job in formal_matrix():
        values = requested_config(plan, job)
        derived_cpu = values.pop("cpu_expert_execution_enabled")
        values, _, model_hf = resolve_config(str(MODEL), "generic", values, hf_config=hf,
            hardware=HardwareInfo(("NVIDIA GeForce RTX 4090",), (24.0,)))
        config = Config(model=str(MODEL), hf_config=model_hf, cpu_expert_execution_enabled=derived_cpu, **values)
        assert config.draft_reroute_policy == "drop_miss" and config.spec_enable_prefetch
        configs.append(dict(job=job, config={k:v for k,v in dataclasses.asdict(config).items() if k != "hf_config"}))
    save(output / "validated_matrix.json", configs)
    model_files = sorted([*MODEL.glob("*.safetensors"), *MODEL.glob("*.json")])
    plan["model_stats"] = {str(p): [p.stat().st_size, p.stat().st_mtime_ns] for p in model_files}
    model_hashes = {}
    for p in model_files:
        print(f"Hashing model file {p.name}", flush=True)
        model_hashes[str(p)] = sha(p)
    save(output / "model_sha256.json", model_hashes)
    files = [*REPO.glob("nanovllm/**/*.py"), *REPO.glob("configs/**/*.toml"), *REPO.glob("benchmarks/eval_tpot/*.py"),
             *HERE.glob("*.py"), *REPO.glob("experiments/ablation_v2_mt40_20260921/*.py"),
             REPO / "experiments/ablation_deepseek_mt40_20260920/run.py",
             REPO / "experiments/prefetch_pipeline/deepseek_dynamic_k_adaptive_budget_20260914/run.py",
             MMLU, MT, HE, LONG, profile, output / "model_sha256.json", output / "validated_matrix.json"]
    plan["source_hashes"] = {str(p): sha(p) for p in sorted(set(files))}
    original_changes = {p: dict(reference=h, current=sha(p)) for p, h in reference["source_hashes"].items()
                        if Path(p).exists() and str(p).startswith(str(REPO / "nanovllm")) and sha(p) != h}
    assert set(original_changes) <= {str(REPO / "nanovllm/scheduling/draft_reroute.py")}, original_changes
    save(output / "changes_from_ablation.json", original_changes)
    with tarfile.open(output / "source_snapshot.tar.gz", "w:gz") as archive:
        for p in files:
            if p.is_relative_to(REPO) and not p.is_relative_to(output):
                archive.add(p, arcname=str(p.relative_to(REPO)))
    (output / "source_diff.patch").write_text(subprocess.check_output(["git", "diff", "--", "nanovllm", "configs", "tests/test_draft_reroute.py"], cwd=REPO, text=True))
    save(output / "plan.json", plan)
    save(output / "status.json", dict(state="prepared", updated_at=stamp(), groups=42, requests=1930))
    return plan


def prepare_resume(output):
    """Record the reviewed orchestration fix without rewriting the original plan."""
    if (output / "plan.resume.json").exists():
        plan = load_plan(output)
        verify_frozen(plan)
        return plan
    original = read(output / "plan.json")
    allowed = {str(HERE / name) for name in RESUME_SOURCE_NAMES}
    changes = {name: dict(before=digest, after=sha(name))
               for name, digest in original["source_hashes"].items() if sha(name) != digest}
    assert changes and set(changes) <= allowed, changes
    resumed = dict(original, source_hashes=dict(original["source_hashes"]))
    for name, change in changes.items():
        resumed["source_hashes"][name] = change["after"]
    verify_frozen(resumed)
    recovery = output / "recovery/capacity_filter_v1"
    recovery.mkdir(parents=True, exist_ok=False)
    # Keep both source versions and the precise diff, not just replacement hashes.
    patches = []
    with tarfile.open(output / "source_snapshot.tar.gz", "r:gz") as archive:
        for name, change in sorted(changes.items()):
            relative = str(Path(name).relative_to(REPO))
            before = archive.extractfile(relative).read()
            assert hashlib.sha256(before).hexdigest() == change["before"], relative
            patches.extend(difflib.unified_diff(before.decode().splitlines(keepends=True),
                Path(name).read_text().splitlines(keepends=True),
                fromfile="original/" + relative, tofile="resumed/" + relative))
    patch = recovery / "orchestration.patch"
    patch.write_text("".join(patches))
    snapshot = recovery / "source_snapshot.tar.gz"
    with tarfile.open(snapshot, "w:gz") as archive:
        for name in sorted(changes):
            archive.add(name, arcname=str(Path(name).relative_to(REPO)))
    accepted = read(output / "accepted.json") if (output / "accepted.json").exists() else {}
    preserved = []
    for directory in ("formal", "calibration", "capacities", "smoke"):
        preserved.extend(p for p in (output / directory).rglob("*") if p.is_file())
    checkpoint = recovery / "checkpoint.json"
    save(checkpoint, dict(created_at=stamp(), prior_status=read(output / "status.json"),
        accepted=accepted, preserved_files={str(p): sha(p) for p in sorted(preserved)},
        accepted_groups=len(accepted), requests=sum(r["summary"]["samples"] for r in accepted.values())))
    for name in ("status.json", "REPORT.md", "audit.json", "accepted.json"):
        if (output / name).exists():
            shutil.copy2(output / name, recovery / name)
    artifacts = [output / "source_snapshot.tar.gz", snapshot, patch, checkpoint]
    resumed["resume_provenance"] = dict(created_at=stamp(), scope="orchestration_only",
        revision="capacity_filter_v1", original_plan_sha256=sha(output / "plan.json"),
        reason="Exclude observation lists from capacity configuration discovery; preserve all inference settings and completed groups",
        changed_sources=changes, checkpoint_path=str(checkpoint),
        artifact_hashes={str(p): sha(p) for p in artifacts})
    save(output / "plan.resume.json", resumed)
    plan = load_plan(output)
    verify_frozen(plan)
    print(f"Resume freeze recorded: {len(changes)} orchestration files; "
          f"{len(accepted)} accepted groups preserved", flush=True)
    return plan


def capacity_records(directory):
    """Observation lists are evidence, never capacity configuration records."""
    records = []
    for path in sorted(Path(directory).glob("B*_r*.json")):
        if not re.fullmatch(r"B[0-9]+_r[0-9]+\.json", path.name):
            continue
        record = read(path)
        assert isinstance(record, dict) and record.get("status") == "ok", f"Invalid capacity record: {path}"
        overhead = record.get("overhead_bytes")
        assert isinstance(overhead, (int, float)) and math.isfinite(overhead) and overhead >= 0, path
        records.append(record)
    return records


class Suite:
    def __init__(self, output):
        self.output, self.plan = output, load_plan(output)
        verify_frozen(self.plan)
        self.total_bytes = gpu_info()["total_bytes"]
        self.accepted_path = output / "accepted.json"
        self.accepted = read(self.accepted_path) if self.accepted_path.exists() else {}
        self.last_monitor = 0

    def status(self, **kwargs):
        save(self.output / "status.json", dict(updated_at=stamp(), pid=os.getpid(), accepted_groups=len(self.accepted), **kwargs))

    def monitor(self, folder, process):
        now = time.time()
        if now - self.last_monitor < self.plan["monitor_seconds"]:
            return
        record = dict(timestamp=stamp(), worker_pid=process.pid, job_folder=str(folder), gpu=gpu_info(),
                      worker_status=read(folder / "status.json") if (folder / "status.json").exists() else None)
        with (self.output / "monitor.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        self.last_monitor = now
        print("MONITOR", json.dumps(record), flush=True)

    def run_job(self, job, destination):
        verify_frozen(self.plan)
        job = dict(job, limit_bytes=min(job["budget"] * GIB, self.total_bytes) - GUARD)
        folder = self.output / destination
        complete = folder / "complete.json"
        if complete.exists():
            assert read(folder / "job.json") == job
            result = read(complete)
            if result["ok"]:
                return dict(result, folder=str(folder))
            if result["status"] in ("oom", "over_budget"):
                return dict(result, folder=str(folder))
        if folder.exists():
            folder.rename(folder.with_name(folder.name + ".interrupted-" + str(time.time_ns())))
        folder.mkdir(parents=True)
        save(folder / "job.json", job)
        while gpu_info()["used_bytes"] > 128 * 2**20:
            self.status(state="waiting_for_gpu", destination=str(folder))
            time.sleep(30)
        command = ["taskset", "--cpu-list", "0-63", PYTHON, str(HERE / "worker.py"),
                   "--output", str(self.output), "--job", str(folder / "job.json")]
        save(folder / "command.json", command)
        with (folder / "worker.log").open("w") as log:
            process = subprocess.Popen(command, cwd=REPO, env=environment(), stdout=log, stderr=subprocess.STDOUT)
            self.status(state=job["phase"], job=job, worker_pid=process.pid, folder=str(folder))
            while process.poll() is None:
                self.monitor(folder, process)
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    pass
        if not complete.exists():
            raise RuntimeError(f"Worker exit {process.returncode} without completion: {folder}")
        result = read(complete)
        if process.returncode != 0 and result["ok"]:
            raise RuntimeError(f"Worker claimed success but exit={process.returncode}: {folder}")
        if not result["ok"] and result["status"] not in ("oom", "over_budget"):
            raise RuntimeError(f"Worker failed: {folder}\n{result.get('error')}")
        return dict(result, folder=str(folder))

    def accept(self, job, result):
        assert result["ok"]
        self.accepted[job["label"]] = result
        save(self.accepted_path, self.accepted)

    def report(self, final=False):
        command = [PLOT_PYTHON, str(HERE / "report.py"), "--output", str(self.output)]
        if final:
            command.append("--final")
        subprocess.run(command, check=True, env=environment(), cwd=REPO)

    def smoke(self):
        for k, n in ((0, 32), (1, 7), (2, 7), (8, 7), (8, 19)):
            job = job_definition(f"smoke/K{k}_N{n}", "mt_bench", 1, n, k=k, phase="smoke")
            result = self.run_job(job, job["label"])
            if not result["ok"]:
                raise RuntimeError(f"Smoke failed without changing full-budget A5: {result['folder']}")
        save(self.output / "smoke_passed.json", dict(passed=True, updated_at=stamp()))

    def calibrate(self, budget, maximum=1092, revision=0, long=False):
        label = "long" if long else f"B{budget}"
        path = self.output / f"capacities/{label}_r{revision}.json"
        if path.exists():
            return read(path)
        limit = min(budget * GIB, self.total_bytes) - GUARD
        overhead = 0
        existing = capacity_records(self.output / "capacities") if not long else []
        if existing:
            overhead = max(record["overhead_bytes"] for record in existing)
        guess = min(maximum, 26 * max(1, math.floor((limit - overhead) / (26 * EXPERT_BYTES))))
        longest = max(range(80), key=lambda i: len(self.plan["prompts"]["mt_bench"][i]["tokens"]))
        policies = [0] if long else [8, 0, 1, 2, 3, 4, 6]
        evidence, visited = [], set()
        while guess >= 26:
            assert guess not in visited, (guess, visited)
            visited.add(guess)
            batch = []
            for k in policies:
                job = job_definition(f"calibration/{label}/r{revision}/S{guess}/K{k}",
                    "longbench_write" if long else "mt_bench", 1 if long else 2,
                    8192 if long else 512, guess, k, budget, "calibration", [2] if long else [0, longest])
                result = self.run_job(job, job["label"])
                batch.append(result)
                overhead = max(overhead, result["peak_bytes"] - guess * EXPERT_BYTES)
                if not result["ok"]:
                    break
            evidence.extend(batch)
            save(path.with_suffix(".observations.json"), evidence)
            safe = len(batch) == len(policies) and all(r["ok"] for r in batch)
            if not safe:
                maximum = min(maximum, guess - 26)
            candidate = min(maximum, 26 * math.floor((limit - overhead) / (26 * EXPERT_BYTES)))
            if safe and candidate <= guess:
                allocation = expected_slots(self.plan["profile_path"], guess)
                config = dict(status="ok", slots=guess, allocation=allocation, limit_bytes=limit,
                    overhead_bytes=overhead, evidence=[r["folder"] for r in batch], revision=revision,
                    selection="Largest admissible 26-slot increment under the measured conservative noncache envelope; no TPOT selection")
                save(path, config)
                return config
            guess = candidate
        raise RuntimeError(f"No admissible positive-cache capacity for {label}; inspect calibration evidence")

    def formal(self, job, revision=0):
        previous = self.accepted.get(job["label"])
        if previous and previous["job"]["slots"] == job["slots"]:
            return previous
        result = self.run_job(job, f"formal/{job['label']}/r{revision}_S{job['slots']}")
        if result["ok"]:
            self.accept(job, result)
        return result

    def invalidate(self, labels, reason):
        removed = {key: self.accepted.pop(key) for key in labels if key in self.accepted}
        save(self.output / f"rejected/{time.time_ns()}.json", dict(reason=reason, previous_accepted=removed))
        save(self.accepted_path, self.accepted)

    def execute(self):
        self.smoke()
        for job in formal_matrix()[:3]:
            result = self.formal(job)
            if not result["ok"]:
                raise RuntimeError(f"Immutable 1092-slot three-dataset baseline failed: {result['folder']}")
            self.report()
        capacities = {}
        # Establish the largest-budget overhead first, then reuse only the
        # conservative memory estimate (never timings) for lower budgets.
        for budget in reversed(BUDGETS):
            capacities[budget] = self.calibrate(budget)
        save(self.output / "active_capacities.json", {str(b): c for b,c in capacities.items()})
        for budget in BUDGETS:
            capacity = capacities[budget]
            while True:
                job = job_definition(f"hbm/B{budget}", "mt_bench", 80, slots=capacity["slots"], budget=budget)
                if self.formal(job, capacity["revision"])["ok"]:
                    break
                self.invalidate([job["label"]], "dynamic formal budget failure")
                capacity = self.calibrate(budget, capacity["slots"] - 26, capacity["revision"] + 1)
            capacities[budget] = capacity
            self.report()
        long_capacity = self.calibrate(24, long=True)
        while True:
            success = True
            for n in LENGTHS:
                job = job_definition(f"length/L{n}", "longbench_write", 4, n, long_capacity["slots"])
                if not self.formal(job, long_capacity["revision"])["ok"]:
                    success = False
                    break
            if success:
                break
            self.invalidate([f"length/L{n}" for n in LENGTHS], "common long-output capacity reduced")
            long_capacity = self.calibrate(24, long_capacity["slots"] - 26, long_capacity["revision"] + 1, long=True)
        self.report()
        for budget in BUDGETS:
            capacity = capacities[budget]
            while True:
                success = True
                for k in KS:
                    job = job_definition(f"fixed/B{budget}/K{k}", "mt_bench", 40, slots=capacity["slots"], k=k, budget=budget)
                    if not self.formal(job, capacity["revision"])["ok"]:
                        success = False
                        break
                    self.report()
                if success:
                    break
                self.invalidate([f"hbm/B{budget}"] + [f"fixed/B{budget}/K{k}" for k in KS], "shared capacity reduced; redo dynamic and every K")
                capacity = self.calibrate(budget, capacity["slots"] - 26, capacity["revision"] + 1)
                dynamic = job_definition(f"hbm/B{budget}", "mt_bench", 80, slots=capacity["slots"], budget=budget)
                while not self.formal(dynamic, capacity["revision"])["ok"]:
                    capacity = self.calibrate(budget, capacity["slots"] - 26, capacity["revision"] + 1)
                    dynamic["slots"] = capacity["slots"]
            capacities[budget] = capacity
        save(self.output / "active_capacities.json", {str(b): c for b,c in capacities.items()})
        save(self.output / "long_capacity.json", long_capacity)
        verify_frozen(self.plan)
        for name, expected in read(self.output / "model_sha256.json").items():
            assert sha(name) == expected, f"Model checksum changed: {name}"
        preserved = {}
        if "resume_provenance" in self.plan:
            checkpoint = read(self.plan["resume_provenance"]["checkpoint_path"])
            for name, expected in checkpoint["preserved_files"].items():
                assert sha(name) == expected, f"Pre-resume result changed: {name}"
            preserved = dict(resume_revision=self.plan["resume_provenance"]["revision"],
                resume_plan_sha256=sha(self.output / "plan.resume.json"),
                preserved_files=len(checkpoint["preserved_files"]),
                preserved_formal_requests=checkpoint["requests"])
        save(self.output / "end_hash_audit.json", dict(passed=True, timestamp=stamp(), **preserved))
        self.report(final=True)
        self.status(state="complete", groups=42, requests=1930)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--phase", choices=("prepare", "prepare-resume", "smoke", "run"), default="run")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / "runner.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.phase == "prepare":
                prepare(output)
                return
            if args.phase == "prepare-resume":
                prepare_resume(output)
                return
            suite = Suite(output)
            suite.smoke() if args.phase == "smoke" else suite.execute()
        except BaseException:
            save(output / "status.json", dict(state="needs_inspection", updated_at=stamp(), pid=os.getpid(), error=traceback.format_exc()))
            raise


if __name__ == "__main__":
    main()
