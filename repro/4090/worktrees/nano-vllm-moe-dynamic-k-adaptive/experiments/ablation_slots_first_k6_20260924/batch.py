"""Two model smokes must pass before either EOS-aware MT80 suite can start."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from experiments.ablation_slots_first_k6_20260924 import protocol as p
from experiments.ablation_slots_first_k6_20260924 import report


def jobs():
    return [dict(name=f"{phase}/{model}", model=model, phase=phase)
            for phase in p.PHASES for model in p.MODELS]


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    hashes, plans = {}, {}
    for job in jobs():
        runner = p.legacy.load_module("slots_first_prepare", p.HERE / "run.py")
        runner.c, runner.runtime = p.build(job["model"], job["phase"])
        folder = output / job["name"]
        runner.suite(folder, prepare_only=True)
        hashes[job["name"]] = runner.c.sha(folder / "plan.json")
        plans[job["name"]] = runner.c.read(folder / "plan.json")
    for model in p.MODELS:
        smoke, full = plans[f"smoke/{model}"], plans[f"mt80/{model}"]
        assert smoke["configs"] == full["configs"] and smoke["source_hashes"] == full["source_hashes"]
        assert smoke["model_files"] == full["model_files"]
        assert smoke["prompts"] == [full["prompts"][i] for i in smoke["source_indices"]]
        assert smoke["ignore_eos"] is True and full["ignore_eos"] is False
    c = runner.c
    path = output / "batch_plan.json"
    if path.exists():
        plan = c.read(path)
        assert plan["jobs"] == jobs() and plan["suite_plan_hashes"] == hashes
    else:
        c.save(path, dict(created_at=c.stamp(), jobs=jobs(), suite_plan_hashes=hashes,
                         suites=4, configurations=32, requests=1440, monitor_seconds=1800,
                         gate="both model smokes audited before either MT80; quality warnings non-blocking",
                         smoke_requests=160, formal_requests=1280,
                         execution="serial GPU1 / CPU0-63 / NUMA0 / KT16"))
    return c


def smoke_gate(output):
    checked, warnings = {}, {}
    for model in p.MODELS:
        folder = output / "smoke" / model
        c, _, rows, _, _, _ = report.verified_suite(folder)
        checked[model] = c.sha(folder / "audit.json")
        warnings[model] = {row["rung"]: row["warning_requests"] for row in rows}
    # Generated once when both independent smoke suites have passed; repeated
    # calls still recheck the raw data and frozen sources before allowing MT80.
    path = output / "smoke_gate.json"
    if path.exists():
        assert c.read(path)["smoke_audit_hashes"] == checked
    else:
        subprocess.run([c.PLOT_PYTHON, str(p.HERE / "report.py"),
                        "--output", str(output), "--phase", "smoke"], check=True)
        c.save(path, dict(passed=True, checked_at=c.stamp(), smoke_audit_hashes=checked,
                         quality_warnings=warnings, quality_warnings_blocking=False,
                         formal_ignore_eos=False))
    return checked


def suite(output, prepare_only=False):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c = prepare(output)
        if prepare_only:
            return
        next_monitor = time.monotonic()+1800
        for index, job in enumerate(jobs()):
            if job["phase"] == "mt80":
                smoke_gate(output)
            folder = output / job["name"]
            argv = [c.PYTHON, "-u", str(p.HERE / "run.py"), "--output", str(folder)]
            with (folder / "supervisor.log").open("a") as log:
                child = subprocess.Popen(argv, cwd=p.ROOT, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                c.progress(output, "running", active_suite=job["name"], suite_pid=child.pid,
                           completed_suites=index, total_suites=4)
                try:
                    while child.poll() is None:
                        try:
                            child.wait(timeout=30)
                        except subprocess.TimeoutExpired:
                            if time.monotonic() >= next_monitor:
                                state = c.read(folder / "status.json") if (folder / "status.json").exists() else {}
                                worker = state.get("worker")
                                worker_status = folder / "runs" / str(worker) / "status.json"
                                record = dict(checked_at=c.stamp(), suite=job["name"], status=state,
                                    worker_status=c.read(worker_status) if worker_status.exists() else {})
                                with (output / "monitor.jsonl").open("a") as stream:
                                    stream.write(json.dumps(record)+"\n")
                                print(json.dumps(record), flush=True)
                                next_monitor = time.monotonic()+1800
                except BaseException:
                    # This process group was created above and contains only this suite's workers.
                    os.killpg(child.pid, signal.SIGTERM)
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        os.killpg(child.pid, signal.SIGKILL)
                        child.wait()
                    raise
            assert child.returncode == 0, f"Failed suite: {job['name']}; inspect {folder}/supervisor.log"
            assert c.read(folder / "status.json")["state"] == "complete"
            c.progress(output, "between_suites", completed_suites=index+1, total_suites=4)
        c.progress(output, "reporting", completed_suites=4, total_suites=4)
        subprocess.run([c.PLOT_PYTHON, str(p.HERE / "report.py"), "--output", str(output), "--batch"], check=True)
        c.progress(output, "complete", suites=4, configurations=32, requests=1440,
                   smoke_requests=160, formal_requests=1280)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.detach:
        suite(output, prepare_only=True)
        c, _ = p.build("deepseek", "smoke")
        argv = [c.PYTHON, "-u", str(p.HERE / "batch.py"), "--output", str(output)]
        with (output / "supervisor.log").open("a") as log:
            child = subprocess.Popen(argv, cwd=p.ROOT, stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        c.save(output / "launch.json", dict(pid=child.pid, argv=argv, started_at=c.stamp()))
        print(f"Four-suite supervisor {child.pid}; {output}")
        return
    try:
        suite(output, args.prepare_only)
    except BaseException:
        c, _ = p.build("deepseek", "smoke")
        c.progress(output, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
