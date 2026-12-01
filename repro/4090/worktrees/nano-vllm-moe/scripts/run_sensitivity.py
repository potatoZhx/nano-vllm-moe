#!/usr/bin/env python3
"""E6: sensitivity sweeps for the CACHED paper (experiment_design_v2.md §3-E6).

Two axes, MMLU-Pro (70 samples, 512-token outputs, seed 20260719), one run
per point:

  cache axis: cache_ratio in {0.1875, 0.25, 0.375, 0.4375} on the official
              k12_transfer_step preset (explicit --cache-ratios overrides the
              preset's 0.3125). 0.125 and 0.3125 already exist from earlier
              runs and are reused, not re-run.
  k axis:     fixed draft length K in {2,4,6,8,10,12}. Fixed-K points cannot
              reuse the k12_transfer_step preset (its transfer_aware_step rule
              is validated only with K=12), so they hand-assemble the same
              runtime flags with --draft-stop-policy none. The dynamic point
              reuses the E5 A5 rung / mechanism run (same config, same seed).

Each point runs the resource guard first and waits until GPU 2 and CPUs
64-96 are idle.

Usage:
  python scripts/run_sensitivity.py --axis cache
  python scripts/run_sensitivity.py --axis k
  python scripts/run_sensitivity.py --axis k --values 2,4 --smoke
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PYTHON = "/home/linke/miniconda3/envs/nano_moe/bin/python"
BENCH = REPO / "scripts" / "bench_eval_workload_tpot.py"
GUARD = REPO / "scripts" / "exp_resource_guard.py"
MMLU_INPUT = (
    REPO / "results" / "k6_vpb4_eval_workloads_seed20260719_20260720"
    / "inputs" / "mmlu_pro_validation.jsonl"
)
SLOT_PROFILE_CSV = "pre_exps/exp_and_figs/unique/unique_count_plot_summary_n1024.csv"
V3_ARTIFACT = "results/transfer_v3_artifact_20260719/verify_cost_v3.json"

COMMON = [
    "--model-path", "/data1/models/Qwen3-30B-A3B",
    "--dataset", "mmlu_pro",
    "--request-mode", "dataset",
    "--segment-sizes", "12",
    "--slot-buckets", "4",
    "--slot-max-bucket-ratio", "2.0",
    "--slot-profile-csv", SLOT_PROFILE_CSV,
    "--kt-num-threads", "16",
    "--kt-direct-backend", "avx2_bf16",
    "--verify-cuda-graph-bucket-steps", "5,7,8,9,10,11,12,13",
    "--verify-prefetch-rank-multiplier", "1",
    "--decode-driver", "generate",
    "--reuse-engine-across-draft-lengths", "true",
    "--collect-profile", "true",
    "--engine-profile", "false",
    "--engine-profile-cuda-sync", "false",
    "--verify-cost-model-profile", "false",
    "--transfer-aware-profile", "false",
    "--save-profile-json", "true",
    "--save-token-ids", "true",
    "--save-text", "true",
    "--reset-seed-after-warmup", "true",
    "--reset-profile-before-request", "true",
    "--skip-existing", "false",
    "--fail-fast", "true",
    "--fail-on-output-validation-error", "true",
    "--repeats", "1",
    "--repeat-index-offset", "0",
    "--seed", "20260719",
    "--allocation-modes", "profile_weighted",
    "--spec-enable-prefetch", "true",
    "--prefetch-runtime-kind", "predictive",
    "--verify-prefetch-max-per-boundary", "4",
]

# Fixed-K points: identical runtime to the full system except the stop rule
# is replaced by "draft exactly K tokens".
FIXED_K_FLAGS = [
    "--optimized-config", "none",
    "--inference-mode", "spec",
    "--draft-reroute-policy", "entropy_cache_bias",
    "--draft-stop-policy", "none",
    "--acceptance-predictor-enabled", "true",
]


def pick_idle_gpu(cpus: str, max_wait_min: float) -> int:
    """Wait until some GPU and the pinned CPUs are idle; return the GPU index."""
    deadline = time.monotonic() + max_wait_min * 60.0
    attempt = 0
    while True:
        attempt += 1
        proc = subprocess.run(
            [sys.executable, str(GUARD), "--gpu", "auto", "--cpus", cpus],
            capture_output=True, text=True,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if line.startswith("[guard] SELECTED_GPU="):
                    return int(line.split("=", 1)[1])
        if time.monotonic() > deadline:
            raise SystemExit(f"resource guard still failing after {max_wait_min} min")
        if attempt == 1:
            print("[sens] resources busy; waiting for an idle GPU and CPUs...")
        time.sleep(60)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", choices=["cache", "k"], required=True)
    parser.add_argument("--values", type=str, default="",
                        help="comma-separated overrides (default: full sweep)")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--cpus", type=str, default="64-96")
    parser.add_argument("--wait-max-min", type=float, default=240.0)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--dataset", type=str, default="mmlu_pro",
                        choices=["mmlu_pro", "mt_bench", "humaneval"])
    parser.add_argument("--num-samples", type=int, default=0,
                        help="cap dataset size (0 = all)")
    parser.add_argument("--run-tag", type=str, default="",
                        help="optional suffix for results dir, e.g. mtbench_n16")
    parser.add_argument("--with-dynamic", action="store_true",
                        help="after fixed-K sweep, run A5 dynamic-K reference")
    args = parser.parse_args()

    tag_suffix = f"_{args.run_tag}" if args.run_tag else ""
    smoke_suffix = "_smoke" if args.smoke else ""

    if args.axis == "cache":
        values = args.values.split(",") if args.values else ["0.125", "0.1875", "0.25", "0.3125", "0.375", "0.4375"]
        root = REPO / "results" / f"sensitivity_cache{tag_suffix}{smoke_suffix}"
    else:
        values = args.values.split(",") if args.values else ["2", "4", "6", "8", "10", "12"]
        root = REPO / "results" / f"sensitivity_k{tag_suffix}{smoke_suffix}"

    import os

    if not args.dry_run:
        gpu = pick_idle_gpu(args.cpus, args.wait_max_min)
        print(f"[sens] using GPU {gpu} for the whole sweep")

    port = 38310
    failures = []
    dataset_args = ["--dataset", args.dataset]
    if args.dataset == "mmlu_pro":
        dataset_args.extend(["--mmlu-pro-path", str(MMLU_INPUT)])
    num_samples = "2" if args.smoke else str(args.num_samples)
    output_len = "64" if args.smoke else "512"

    def common_base() -> list[str]:
        out: list[str] = []
        it = iter(COMMON)
        for x in it:
            if x == "--dataset":
                next(it, None)
                continue
            out.append(x)
        return out

    def run_point(tag: str, extra: list[str], out_dir: Path) -> int:
        nonlocal port
        cmd = [
            PYTHON, str(BENCH),
            *common_base(),
            *dataset_args,
            *extra,
            "--num-samples", num_samples,
            "--output-lens", output_len,
            "--output-dir", str(out_dir),
            "--dist-port-base", str(port),
        ]
        print(f"\n[sens] === {tag} ===")
        print(f"[sens] output: {out_dir}")
        print("[sens] cmd:", " ".join(cmd))
        if args.dry_run:
            port += 1
            return 0
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
        wrapped = ["taskset", "-c", args.cpus, *cmd]
        t0 = time.monotonic()
        rc = subprocess.run(wrapped, cwd=REPO, env=env).returncode
        mins = (time.monotonic() - t0) / 60.0
        print(f"[sens] {tag}: rc={rc}, {mins:.1f} min")
        port += 1
        return rc

    for value in values:
        value = value.strip()
        if args.axis == "cache":
            # Fixed-K=12 runtime for every ratio: the v3 artifact's protocol
            # identity pins cache_ratio=0.3125, so other ratios must run with
            # the verify model off. The dynamic-K reference point (0.3125,
            # ablation A5 rung) is kept out of this curve on purpose.
            tag = f"ratio{value.replace('.', 'p')}"
            extra = [*FIXED_K_FLAGS, "--max-draft-tokens-values", "12",
                     "--cache-ratios", value]
        else:
            tag = f"k{value}"
            extra = [*FIXED_K_FLAGS, "--max-draft-tokens-values", value]
        out_dir = root / f"{tag}_r0"
        run_tag = f"cache={value}" if args.axis == "cache" else tag
        rc = run_point(run_tag, extra, out_dir)
        if rc != 0:
            failures.append(tag)
            print(f"[sens] point {tag} FAILED; stopping sweep")
            break

    if (
        not failures
        and args.axis == "k"
        and args.with_dynamic
        and not args.dry_run
    ):
        dyn_dir = root / "k0_dynamic_r0"
        dyn_extra = [
            "--optimized-config", "k12_transfer_step",
            "--inference-mode", "spec",
            "--max-draft-tokens-values", "12",
        ]
        rc = run_point("dynamic(A5)", dyn_extra, dyn_dir)
        if rc != 0:
            failures.append("k0_dynamic")

    if failures:
        print(f"\n[sens] FAILED points: {failures}")
        return 1
    print("\n[sens] all selected points completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
