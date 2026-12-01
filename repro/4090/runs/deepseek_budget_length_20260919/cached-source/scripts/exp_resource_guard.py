#!/usr/bin/env python3
"""Require a clean single GPU and an adequately idle, isolated CPU set.

The guard is intentionally reusable by parallel CACHED invocations: each
runner supplies its own CPU affinity and either a physical GPU index or
``auto``. A successful auto selection is printed as ``SELECTED_GPU=<index>``.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Callable


@dataclass(frozen=True)
class GpuState:
    index: int
    bus_id: str
    memory_used_mb: float
    utilization: float


def parse_cpu_list(spec: str, *, cpu_count: int | None = None) -> list[int]:
    limit = int(cpu_count if cpu_count is not None else (os.cpu_count() or 0))
    values: list[int] = []
    for raw_part in str(spec).split(","):
        part = raw_part.strip()
        if not part:
            continue
        if "-" in part:
            lo_raw, hi_raw = part.split("-", 1)
            lo, hi = int(lo_raw), int(hi_raw)
            if hi < lo:
                raise ValueError(f"descending CPU range is invalid: {part}")
            values.extend(range(lo, hi + 1))
        else:
            values.append(int(part))
    if not values:
        raise ValueError("CPU list must not be empty")
    if len(values) != len(set(values)):
        raise ValueError("CPU list must not contain duplicates")
    invalid = [cpu for cpu in values if cpu < 0 or cpu >= limit]
    if invalid:
        raise ValueError(
            f"CPU ids outside the available 0-{max(0, limit - 1)} range: {invalid}"
        )
    return values


def _run_text(command: list[str]) -> str:
    return subprocess.run(
        command,
        check=True,
        capture_output=True,
        text=True,
    ).stdout


def query_gpu_states(run_text: Callable[[list[str]], str] = _run_text) -> list[GpuState]:
    output = run_text(
        [
            "nvidia-smi",
            "--query-gpu=index,pci.bus_id,memory.used,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
    )
    states: list[GpuState] = []
    for line in output.splitlines():
        if not line.strip():
            continue
        index, bus_id, memory, utilization = [
            value.strip() for value in line.split(",", 3)
        ]
        states.append(
            GpuState(
                index=int(index),
                bus_id=bus_id,
                memory_used_mb=float(memory),
                utilization=float(utilization),
            )
        )
    return states


def query_busy_gpu_buses(run_text: Callable[[list[str]], str] = _run_text) -> set[str]:
    output = run_text(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_bus_id,pid,used_memory",
            "--format=csv,noheader,nounits",
        ]
    )
    return {
        line.split(",", 1)[0].strip()
        for line in output.splitlines()
        if line.strip()
    }


def gpu_idle(
    state: GpuState,
    *,
    busy_buses: set[str],
    memory_limit_mb: int,
    utilization_limit: int,
) -> tuple[bool, str]:
    if state.bus_id in busy_buses:
        return False, "compute process attached"
    if state.memory_used_mb >= float(memory_limit_mb):
        return False, f"memory {state.memory_used_mb:.0f} MiB >= {memory_limit_mb} MiB"
    if state.utilization >= float(utilization_limit):
        return False, f"utilization {state.utilization:.0f}% >= {utilization_limit}%"
    return True, "idle"


def read_proc_stat(cpus: list[int]) -> dict[int, tuple[float, float]]:
    wanted = {f"cpu{cpu}" for cpu in cpus}
    snapshot: dict[int, tuple[float, float]] = {}
    with open("/proc/stat", encoding="utf-8") as stream:
        for line in stream:
            name = line.split(None, 1)[0]
            if name not in wanted:
                continue
            fields = [float(value) for value in line.split()[1:]]
            idle = fields[3] + fields[4]
            snapshot[int(name[3:])] = (idle, sum(fields[:8]))
    return snapshot


def cpu_busy_percentages(
    cpus: list[int],
    *,
    sample_sec: float,
    reader: Callable[[list[int]], dict[int, tuple[float, float]]] = read_proc_stat,
) -> dict[int, float]:
    first = reader(cpus)
    if sample_sec > 0.0:
        time.sleep(sample_sec)
    second = reader(cpus)
    busy: dict[int, float] = {}
    for cpu in cpus:
        if cpu not in first or cpu not in second:
            raise RuntimeError(f"cannot read /proc/stat for cpu{cpu}")
        delta_idle = second[cpu][0] - first[cpu][0]
        delta_total = second[cpu][1] - first[cpu][1]
        busy[cpu] = (
            0.0
            if delta_total <= 0.0
            else max(0.0, 100.0 * (1.0 - delta_idle / delta_total))
        )
    return busy


def choose_gpu(
    requested: str,
    *,
    states: list[GpuState],
    busy_buses: set[str],
    memory_limit_mb: int,
    utilization_limit: int,
) -> tuple[GpuState | None, list[str]]:
    candidates = states
    if requested.lower() != "auto":
        candidates = [state for state in states if state.index == int(requested)]
        if not candidates:
            return None, [f"nvidia-smi has no GPU index {requested}"]
    reasons: list[str] = []
    for state in candidates:
        idle, reason = gpu_idle(
            state,
            busy_buses=busy_buses,
            memory_limit_mb=memory_limit_mb,
            utilization_limit=utilization_limit,
        )
        if idle:
            return state, reasons
        reasons.append(f"GPU {state.index}: {reason}")
    return None, reasons


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="auto", help="Physical GPU index or auto")
    parser.add_argument("--cpus", default="64-96")
    parser.add_argument("--min-cpu-count", type=int, default=1)
    parser.add_argument("--gpu-mem-limit-mb", type=int, default=1000)
    parser.add_argument("--gpu-util-limit", type=int, default=5)
    parser.add_argument("--cpu-busy-limit", type=float, default=10.0)
    parser.add_argument("--cpu-core-busy-limit", type=float, default=50.0)
    parser.add_argument("--sample-sec", type=float, default=2.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        cpus = parse_cpu_list(args.cpus)
        if len(cpus) < int(args.min_cpu_count):
            raise ValueError(
                f"CPU list has {len(cpus)} cores; at least {args.min_cpu_count} required"
            )
        states = query_gpu_states()
        busy_buses = query_busy_gpu_buses()
        selected, reasons = choose_gpu(
            str(args.gpu),
            states=states,
            busy_buses=busy_buses,
            memory_limit_mb=int(args.gpu_mem_limit_mb),
            utilization_limit=int(args.gpu_util_limit),
        )
        if selected is None:
            for reason in reasons:
                print(f"[guard] {reason}")
            print("[guard] FAIL: no requested clean GPU is available")
            return 1
        busy = cpu_busy_percentages(cpus, sample_sec=float(args.sample_sec))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        print(f"[guard] FAIL: {error}")
        return 1

    average = sum(busy.values()) / len(busy)
    hottest_cpu = max(busy, key=busy.get)
    hottest = busy[hottest_cpu]
    print(
        f"[guard] GPU {selected.index} ({selected.bus_id}): "
        f"memory {selected.memory_used_mb:.0f} MiB, "
        f"util {selected.utilization:.0f}%"
    )
    print(
        f"[guard] CPUs {args.cpus}: count {len(cpus)}, avg busy {average:.1f}%, "
        f"hottest cpu{hottest_cpu} {hottest:.1f}%"
    )
    if average >= float(args.cpu_busy_limit):
        print(
            f"[guard] FAIL: average CPU busy {average:.1f}% >= "
            f"{args.cpu_busy_limit}%"
        )
        return 1
    if hottest >= float(args.cpu_core_busy_limit):
        print(
            f"[guard] FAIL: hottest CPU busy {hottest:.1f}% >= "
            f"{args.cpu_core_busy_limit}%"
        )
        return 1
    print(f"[guard] SELECTED_GPU={selected.index}")
    print("[guard] OK: one clean GPU and the requested CPU set are isolated")
    return 0


if __name__ == "__main__":
    sys.exit(main())
