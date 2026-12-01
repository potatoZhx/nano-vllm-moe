#!/usr/bin/env python3
"""Resource idle guard for CACHED evaluation experiments.

Fails (exit 1) when the target GPU hosts foreign compute processes or the
pinned CPU list carries load above a threshold. Run before every experiment:

    python scripts/exp_resource_guard.py --gpu 2 --cpus 64-96

Checks:
  1. GPU: no compute process other than (optionally) our own PID is attached
     to the device, memory.used < --gpu-mem-limit-mb, utilization < --gpu-util-limit.
  2. CPU: per-core utilization over the pinned list, sampled over --sample-sec,
     must stay under --cpu-busy-limit percent on average.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time


def parse_cpu_list(spec: str) -> list[int]:
    cpus: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cpus.extend(range(int(lo), int(hi) + 1))
        else:
            cpus.append(int(part))
    return cpus


def query_csv(query: str) -> list[list[str]]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [line.split(",") for line in out.stdout.strip().splitlines() if line.strip()]


def check_gpu(device: int, mem_limit_mb: int, util_limit: int, own_pid: int) -> bool:
    rows = query_csv("index,pci.bus_id,memory.used,utilization.gpu")
    target = None
    for row in rows:
        if int(row[0].strip()) == device:
            target = row
            break
    if target is None:
        print(f"[guard] FAIL: nvidia-smi has no index {device}")
        return False
    bus_id = target[1].strip()
    mem_used = float(target[2].strip())
    util = float(target[3].strip())
    print(
        f"[guard] GPU {device} ({bus_id}): memory {mem_used:.0f} MiB, "
        f"util {util:.0f}%"
    )
    if mem_used >= mem_limit_mb:
        print(f"[guard] FAIL: GPU {device} memory {mem_used:.0f} MiB >= {mem_limit_mb} MiB")
        return False
    if util >= util_limit:
        print(f"[guard] FAIL: GPU {device} utilization {util:.0f}% >= {util_limit}%")
        return False

    apps = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,gpu_bus_id,used_memory",
            "--format=csv,noheader,nounits",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    for line in apps.stdout.strip().splitlines():
        if not line.strip():
            continue
        pid_str, app_bus, _ = [x.strip() for x in line.split(",", 2)]
        if app_bus == bus_id:
            pid = int(pid_str)
            if pid == own_pid:
                continue
            print(
                f"[guard] FAIL: foreign compute process pid {pid} on GPU {device} ({bus_id})"
            )
            return False
    return True


def read_proc_stat(cpus: list[int]) -> dict[int, tuple[float, float]]:
    want = {f"cpu{c}" for c in cpus}
    snap: dict[int, tuple[float, float]] = {}
    with open("/proc/stat") as fh:
        for line in fh:
            if not line.startswith("cpu"):
                continue
            name = line.split(None, 1)[0]
            if name not in want:
                continue
            fields = [float(x) for x in line.split()[1:]]
            idle = fields[3] + fields[4]  # idle + iowait
            total = sum(fields[:8])
            snap[int(name[3:])] = (idle, total)
    return snap


def check_cpu(cpus: list[int], sample_sec: float, busy_limit: float) -> bool:
    first = read_proc_stat(cpus)
    time.sleep(sample_sec)
    second = read_proc_stat(cpus)
    busy_values: list[float] = []
    for cpu in cpus:
        if cpu not in first or cpu not in second:
            print(f"[guard] FAIL: cannot read /proc/stat for cpu{cpu}")
            return False
        d_idle = second[cpu][0] - first[cpu][0]
        d_total = second[cpu][1] - first[cpu][1]
        busy = 0.0 if d_total <= 0 else max(0.0, 100.0 * (1.0 - d_idle / d_total))
        busy_values.append(busy)
    avg = sum(busy_values) / len(busy_values)
    hottest = max(range(len(cpus)), key=lambda i: busy_values[i])
    print(
        f"[guard] CPU {cpus[0]}-{cpus[-1]}: avg busy {avg:.1f}% over {sample_sec:.0f}s, "
        f"hottest cpu{cpus[hottest]} at {busy_values[hottest]:.1f}%"
    )
    if avg >= busy_limit:
        print(f"[guard] FAIL: average busy {avg:.1f}% >= {busy_limit}% on pinned CPUs")
        return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=str, default="auto",
                        help="GPU index to check, or 'auto' to pick the first "
                             "idle GPU (prints SELECTED_GPU=<n>)")
    parser.add_argument("--cpus", type=str, default="64-96")
    parser.add_argument("--gpu-mem-limit-mb", type=int, default=1000)
    parser.add_argument("--gpu-util-limit", type=int, default=5)
    parser.add_argument("--cpu-busy-limit", type=float, default=10.0)
    parser.add_argument("--sample-sec", type=float, default=2.0)
    args = parser.parse_args()

    cpus = parse_cpu_list(args.cpus)
    if str(args.gpu).lower() == "auto":
        rows = query_csv("index,pci.bus_id,memory.used,utilization.gpu")
        apps = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,gpu_bus_id,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=True,
        ).stdout
        busy_buses = {
            line.split(",")[1].strip()
            for line in apps.strip().splitlines() if line.strip()
        }
        selected = None
        for row in rows:
            idx, bus, mem, util = (x.strip() for x in row)
            if bus in busy_buses:
                continue
            if float(mem) >= args.gpu_mem_limit_mb or float(util) >= args.gpu_util_limit:
                continue
            selected = int(idx)
            print(f"[guard] auto-selected GPU {selected} ({bus}): "
                  f"memory {mem} MiB, util {util}%")
            break
        if selected is None:
            print("[guard] FAIL: no idle GPU found")
            return 1
        ok = check_cpu(cpus, args.sample_sec, args.cpu_busy_limit)
        if ok:
            print(f"[guard] SELECTED_GPU={selected}")
            print("[guard] OK: selected GPU and pinned CPUs are idle")
        return 0 if ok else 1

    ok = check_gpu(int(args.gpu), args.gpu_mem_limit, args.gpu_util_limit, -1)
    ok = check_cpu(cpus, args.sample_sec, args.cpu_busy_limit) and ok
    if ok:
        print("[guard] OK: target GPU and pinned CPUs are idle")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
