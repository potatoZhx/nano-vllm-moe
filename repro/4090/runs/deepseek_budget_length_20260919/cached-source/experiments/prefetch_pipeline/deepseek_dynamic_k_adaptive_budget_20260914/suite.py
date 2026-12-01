#!/usr/bin/env python3
"""Run and summarize an isolated auto/adaptive ABBA on GPU 0."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

from controlled_study import summarize_result


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = "/home/linke/miniconda3/envs/nano_moe_refactor/bin/python"
PROFILE = "deepseek_dynamic_k_cache_update_adaptive_budget"
ORDER = (("auto", "auto"), ("adaptive", PROFILE), ("adaptive", PROFILE), ("auto", "auto"))


def save(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, default=str) + "\n", encoding="utf-8")


def gpu_state() -> dict[str, int]:
    raw = subprocess.check_output(
        [
            "nvidia-smi",
            "--id=0",
            "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    memory, utilization, temperature = (int(value.strip()) for value in raw.split(","))
    return {"memory_mib": memory, "utilization_percent": utilization, "temperature_c": temperature}


def summarize(output: Path) -> dict[str, object]:
    groups: dict[str, list[dict[str, object]]] = {"auto": [], "adaptive": []}
    for child in sorted(output.glob("[0-9]_*")):
        result_path = child / "result.json"
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text())
        groups[child.name.split("_", 1)[1]].append(result)

    summary: dict[str, object] = {"groups": {}}
    for name, runs in groups.items():
        rows = [row for run in runs for row in run["requests"]]
        values = [float(row["tpot_ms"]) for row in rows]
        run_metrics = [summarize_result(run) for run in runs]
        accepted = sum(int(run["accepted_draft_tokens"]) for run in run_metrics)
        drafted = sum(int(run["drafted_tokens"]) for run in run_metrics)
        verify_misses = sum(float(run["verify_cache_misses"]) for run in run_metrics)
        verify_active = sum(float(run["verify_active_routes"]) for run in run_metrics)
        k_counts: Counter[int] = Counter()
        for run in run_metrics:
            k_counts.update(
                {int(k): int(count) for k, count in run["chosen_k_counts"].items()}
            )
        process_means = [
            statistics.mean(float(row["tpot_ms"]) for row in run["requests"])
            for run in runs
        ]
        summary["groups"][name] = {
            "processes": len(runs),
            "requests": len(rows),
            "mean_tpot_ms": statistics.mean(values),
            "median_tpot_ms": statistics.median(values),
            "min_tpot_ms": min(values),
            "max_tpot_ms": max(values),
            "process_means_ms": process_means,
            "request_tpot_ms": values,
            "accepted_draft_tokens": accepted,
            "drafted_tokens": drafted,
            "acceptance_rate": accepted / drafted,
            "chosen_k_counts": dict(sorted(k_counts.items())),
            "mean_chosen_k": (
                sum(k * count for k, count in k_counts.items())
                / sum(k_counts.values())
            ),
            "verify_cache_hit_rate": 1.0 - verify_misses / verify_active,
            "prefetch_submitted_experts": sum(
                float(run["prefetch_submitted_experts"]) for run in run_metrics
            ),
            "prefetch_submitted_gib": sum(
                float(run["prefetch_submitted_gib"]) for run in run_metrics
            ),
            "prefetch_completed_gib": sum(
                float(run["prefetch_completed_gib"]) for run in run_metrics
            ),
            "prefetch_late_gib": sum(
                float(run["prefetch_late_gib"]) for run in run_metrics
            ),
            "prefetch_visible_overhead_ms": sum(
                float(run["prefetch_visible_overhead_ms"]) for run in run_metrics
            ),
            "prefetch_sync_wait_ms": sum(
                float(run["prefetch_sync_wait_ms"]) for run in run_metrics
            ),
            "all_completed": all(bool(run.get("completed")) for run in runs),
            "all_weight_checks_passed": all(
                bool(run.get("weight_check", {}).get("all_samples_equal"))
                for run in runs
            ),
        }
    auto = summary["groups"]["auto"]
    adaptive = summary["groups"]["adaptive"]
    summary["comparison"] = {
        "target_ms": 21.0,
        "historical_16_thread_mean_ms": 21.897195260010896,
        "adaptive_below_21ms": adaptive["mean_tpot_ms"] < 21.0,
        "adaptive_below_historical": (
            adaptive["mean_tpot_ms"] < 21.897195260010896
        ),
        "adaptive_below_current_auto": adaptive["mean_tpot_ms"] < auto["mean_tpot_ms"],
        "reduction_vs_historical_percent": (
            1.0 - adaptive["mean_tpot_ms"] / 21.897195260010896
        )
        * 100.0,
        "reduction_vs_current_auto_percent": (
            1.0 - adaptive["mean_tpot_ms"] / auto["mean_tpot_ms"]
        )
        * 100.0,
        "scope": (
            "DeepSeek-V2-Lite BF16; MMLU-Pro validation offset 0; 8 prompts x 64 "
            "output tokens per process; batch 1; temperature 0; ignore EOS; KV slots "
            "42/64; KT 16; GPU 0; CPU affinity 0-63; ABBA independent processes."
        ),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.summarize_only:
        save(output / "summary.json", summarize(output))
        return

    output.mkdir(parents=True, exist_ok=False)
    tracked_sources = sorted(
        [
            *ROOT.glob("nanovllm/**/*.py"),
            *ROOT.glob("configs/**/*.toml"),
            Path(__file__),
            HERE / "run.py",
        ]
    )
    save(
        output / "source_hashes.json",
        {
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in tracked_sources
        },
    )
    (output / "working_tree.patch").write_text(
        subprocess.check_output(["git", "diff"], cwd=ROOT, text=True),
        encoding="utf-8",
    )
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "0"
    records: list[dict[str, object]] = []
    for index, (name, config) in enumerate(ORDER):
        before = gpu_state()
        if before["memory_mib"] >= 100 or before["utilization_percent"] != 0:
            raise RuntimeError(f"GPU 0 is occupied before case {index}: {before}")
        child = output / f"{index}_{name}"
        command = [
            PYTHON,
            str(HERE / "run.py"),
            "--config",
            config,
            "--samples",
            "8",
            "--cpu-affinity",
            "historical-0-63",
            "--weight-check",
            "--output",
            str(child),
        ]
        record: dict[str, object] = {
            "index": index,
            "case": name,
            "config": config,
            "command": command,
            "gpu_before": before,
            "started_unix": time.time(),
        }
        records.append(record)
        save(output / "commands.json", records)
        with (output / f"{index}_{name}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                env=environment,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            while process.poll() is None:
                time.sleep(10)
        record["returncode"] = process.returncode
        record["wall_seconds"] = time.time() - float(record["started_unix"])
        record["gpu_after"] = gpu_state()
        save(output / "commands.json", records)
        if process.returncode:
            raise SystemExit(f"case {index} failed; see {output / f'{index}_{name}.log'}")
        result = json.loads((child / "result.json").read_text())
        mean_ms = statistics.mean(float(row["tpot_ms"]) for row in result["requests"])
        print(f"{index} {name}: {mean_ms:.3f} ms", flush=True)
    save(output / "summary.json", summarize(output))
    print(json.dumps(summarize(output)["comparison"], indent=2), flush=True)


if __name__ == "__main__":
    main()
