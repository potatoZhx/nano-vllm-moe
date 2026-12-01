"""Serial four-suite queue on GPU1, with 30-minute monitoring and final audit."""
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
from experiments.ablation_k56_mt10_20260924 import protocol as p
from experiments.ablation_k56_mt10_20260924.run import make_runner


def jobs():
    return [dict(name=f"{model}_k{k}", model=model, fixed_k=k)
            for model in p.MODELS for k in p.FIXED_KS]


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for job in jobs():
        runner = make_runner(job["model"], job["fixed_k"])
        folder = output / job["name"]
        runner.suite(folder, prepare_only=True)
        hashes[job["name"]] = runner.c.sha(folder / "plan.json")
    c = runner.c
    path = output / "batch_plan.json"
    if path.exists():
        plan = c.read(path)
        assert plan["jobs"] == jobs() and plan["suite_plan_hashes"] == hashes
    else:
        c.save(path, dict(created_at=c.stamp(), jobs=jobs(), suite_plan_hashes=hashes,
                         suites=4, configurations=32, requests=320, monitor_seconds=1800,
                         execution="serial GPU1 / CPU0-63 / NUMA0 / KT16"))
    return c


def suite(output, prepare_only=False):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        c = prepare(output)
        if prepare_only:
            return
        next_monitor = time.monotonic()+1800
        for index, job in enumerate(jobs()):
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
                                worker_status = folder / "smoke" / str(worker) / "status.json"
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
        c.progress(output, "complete", suites=4, configurations=32, requests=320)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--detach", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.detach:
        suite(output, prepare_only=True)
        c, _ = p.build("deepseek", 5)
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
        c, _ = p.build("deepseek", 5)
        c.progress(output, "failed", error=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
