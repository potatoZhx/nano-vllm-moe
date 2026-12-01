#!/usr/bin/env python3
"""Run controlled DeepSeek reroute, Dynamic-K, and cache-update comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import time


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = "/home/linke/miniconda3/envs/nano_moe_refactor/bin/python"
PROFILE = "deepseek_dynamic_k_cache_update_adaptive_budget"
EXPERT_BYTES = 17_301_504

STATIC_CACHE = {
    # Preserve the same segmented CUDA-graph execution and memory reserve while
    # preventing every cache update submission.
    "draft_prefetch_max_per_boundary": 0,
    "verify_prefetch_max_per_boundary": 0,
    "prefetch_step_budget": 0,
}
FIXED_K4 = {
    "draft_stop_policy": "none",
    "max_draft_tokens": 4,
    "verify_cuda_graph_bucket_steps": [5],
    "acceptance_predictor_enabled": False,
    "draft_tpot_model_free_route_cost_mode": "shadow",
    "draft_tpot_stop_rule": "first_increase",
}
ENTROPY = {
    "draft_reroute_policy": "entropy_cache_bias",
    "draft_reroute_gamma0": 4.0,
    "draft_reroute_miss_gate": 0.25,
    "draft_reroute_protect_top1": False,
}
ROUND_ROBIN = {"draft_reroute_policy": "round_robin"}
BYTE_SCALED_UPDATE = {
    "draft_prefetch_max_per_boundary": 2,
    "verify_prefetch_max_per_boundary": 17,
    "prefetch_max_inflight": 26,
    "prefetch_step_budget": 17,
}
LEAN_UPDATE = {
    "draft_prefetch_max_per_boundary": 1,
    "verify_prefetch_max_per_boundary": 8,
    "prefetch_max_inflight": 12,
    "prefetch_step_budget": 8,
}


def merged(*parts: dict[str, object]) -> dict[str, object]:
    result: dict[str, object] = {}
    for part in parts:
        result.update(part)
    return result


CASES: tuple[tuple[str, dict[str, object]], ...] = (
    ("fixed_k4_round_static", merged(STATIC_CACHE, FIXED_K4, ROUND_ROBIN)),
    ("fixed_k4_entropy_static", merged(STATIC_CACHE, FIXED_K4, ENTROPY)),
    ("dynamic_entropy_static", merged(STATIC_CACHE, ENTROPY)),
    ("fixed_k4_round_update", merged(FIXED_K4, ROUND_ROBIN)),
    ("fixed_k4_entropy_update", merged(FIXED_K4, ENTROPY)),
    ("dynamic_entropy_update_base", merged(ENTROPY)),
    ("dynamic_min2_entropy_update", merged(ENTROPY, {"draft_tpot_min_steps": 2})),
    (
        "dynamic_min2_entropy_update_byte_scaled",
        merged(ENTROPY, {"draft_tpot_min_steps": 2}, BYTE_SCALED_UPDATE),
    ),
    (
        "dynamic_min2_entropy_update_lean",
        merged(ENTROPY, {"draft_tpot_min_steps": 2}, LEAN_UPDATE),
    ),
    ("dynamic_round_update_base", merged(ROUND_ROBIN)),
    (
        "dynamic_min2_round_update",
        merged(ROUND_ROBIN, {"draft_tpot_min_steps": 2}),
    ),
    (
        "dynamic_min3_round_update",
        merged(ROUND_ROBIN, {"draft_tpot_min_steps": 3}),
    ),
    (
        "dynamic_min4_round_update",
        merged(ROUND_ROBIN, {"draft_tpot_min_steps": 4}),
    ),
    (
        "dynamic_min4_round_update_byte_scaled",
        merged(ROUND_ROBIN, {"draft_tpot_min_steps": 4}, BYTE_SCALED_UPDATE),
    ),
    (
        "fixed_k4_round_update_byte_scaled",
        merged(FIXED_K4, ROUND_ROBIN, BYTE_SCALED_UPDATE),
    ),
    (
        "dynamic_k3_5_round_update",
        merged(
            ROUND_ROBIN,
            {
                "draft_tpot_min_steps": 3,
                "max_draft_tokens": 5,
                "verify_cuda_graph_bucket_steps": [4, 5, 6],
            },
        ),
    ),
    (
        "dynamic_k3_6_round_update",
        merged(
            ROUND_ROBIN,
            {
                "draft_tpot_min_steps": 3,
                "max_draft_tokens": 6,
                "verify_cuda_graph_bucket_steps": [4, 5, 6, 7],
            },
        ),
    ),
    (
        "dynamic_k3_7_round_update",
        merged(
            ROUND_ROBIN,
            {
                "draft_tpot_min_steps": 3,
                "max_draft_tokens": 7,
                "verify_cuda_graph_bucket_steps": [4, 5, 6, 7, 8],
            },
        ),
    ),
    ("fixed_k4_round_update_repeat", merged(FIXED_K4, ROUND_ROBIN)),
)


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
    return {
        "memory_mib": memory,
        "utilization_percent": utilization,
        "temperature_c": temperature,
    }


def metric(row: dict[str, object], key: str) -> float:
    value = row.get("profile", {}).get(key, 0.0)
    return float(value) if isinstance(value, (int, float)) else 0.0


def summarize_result(result: dict[str, object]) -> dict[str, object]:
    rows = result["requests"]
    tpot = [float(row["tpot_ms"]) for row in rows]
    accepted = sum(int(row["accepted_draft_tokens"]) for row in rows)
    drafted = sum(
        int(
            row.get(
                "drafted_tokens",
                sum(int(k) * int(count) for k, count in row["chosen_k"].items()),
            )
        )
        for row in rows
    )
    k_counts: Counter[int] = Counter()
    for row in rows:
        k_counts.update({int(k): int(count) for k, count in row["chosen_k"].items()})
    verify_misses = sum(metric(row, "model_verify_pre_transfer_cache_miss_sum") for row in rows)
    verify_active = sum(metric(row, "model_verify_pre_transfer_active_count_sum") for row in rows)
    submitted_bytes = sum(metric(row, "model_prefetch_submitted_bytes") for row in rows)
    completed_bytes = sum(metric(row, "model_prefetch_completed_bytes") for row in rows)
    late_bytes = sum(metric(row, "model_prefetch_late_bytes") for row in rows)
    submitted = sum(metric(row, "model_prefetch_submit_count") for row in rows)
    visible_overhead = sum(
        metric(row, "model_draft_segment_indexed_prefetch_visible_overhead_ms")
        + metric(row, "model_verify_segment_indexed_prefetch_visible_overhead_ms")
        for row in rows
    )
    return {
        "requests": len(rows),
        "mean_tpot_ms": statistics.mean(tpot),
        "median_tpot_ms": statistics.median(tpot),
        "min_tpot_ms": min(tpot),
        "max_tpot_ms": max(tpot),
        "request_tpot_ms": tpot,
        "accepted_draft_tokens": accepted,
        "drafted_tokens": drafted,
        "acceptance_rate": accepted / drafted,
        "chosen_k_counts": dict(sorted(k_counts.items())),
        "mean_chosen_k": sum(k * count for k, count in k_counts.items()) / sum(k_counts.values()),
        "verify_cache_hit_rate": (
            1.0 - verify_misses / verify_active if verify_active else None
        ),
        "verify_cache_misses": verify_misses,
        "verify_active_routes": verify_active,
        "prefetch_submitted_experts": submitted,
        "prefetch_submitted_gib": submitted_bytes / 2**30,
        "prefetch_completed_gib": completed_bytes / 2**30,
        "prefetch_late_gib": late_bytes / 2**30,
        "prefetch_submitted_experts_from_bytes": submitted_bytes / EXPERT_BYTES,
        "prefetch_visible_overhead_ms": visible_overhead,
        "prefetch_sync_wait_ms": sum(metric(row, "model_prefetch_wait_ms") for row in rows),
        "all_weight_checks_passed": bool(
            result.get("weight_check", {}).get("all_samples_equal")
        ),
        "completed": bool(result.get("completed")),
    }


def summarize(output: Path) -> dict[str, object]:
    cases: dict[str, object] = {}
    for index, (name, overrides) in enumerate(CASES):
        result_path = output / f"{index}_{name}" / "result.json"
        if not result_path.is_file():
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        cases[name] = {"overrides": overrides, **summarize_result(result)}
    return {
        "scope": (
            "DeepSeek-V2-Lite BF16; MMLU-Pro validation offset 0; 8 prompts x 64 "
            "output tokens; batch 1; temperature 0; ignore EOS; 42/64 cache slots; "
            "KT 16; GPU 0; CPU affinity 0-63; independent processes."
        ),
        "expert_bytes": EXPERT_BYTES,
        "qwen_expert_bytes": 9_437_184,
        "deepseek_to_qwen_expert_byte_ratio": EXPERT_BYTES / 9_437_184,
        "cases": cases,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--summarize-only", action="store_true")
    parser.add_argument("--start-index", type=int, default=0)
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
    for index, (name, overrides) in enumerate(CASES):
        if index < args.start_index:
            continue
        before = gpu_state()
        if before["memory_mib"] >= 100 or before["utilization_percent"] != 0:
            raise RuntimeError(f"GPU 0 is occupied before case {index}: {before}")
        child = output / f"{index}_{name}"
        command = [
            PYTHON,
            str(HERE / "run.py"),
            "--config",
            PROFILE,
            "--overrides-json",
            json.dumps(overrides, separators=(",", ":")),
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
            "overrides": overrides,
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
        case_summary = summarize_result(json.loads((child / "result.json").read_text()))
        print(
            f"{index} {name}: TPOT={case_summary['mean_tpot_ms']:.3f} ms; "
            f"accept={case_summary['acceptance_rate']:.4f}; "
            f"hit={case_summary['verify_cache_hit_rate']:.4f}",
            flush=True,
        )
    save(output / "summary.json", summarize(output))


if __name__ == "__main__":
    main()
