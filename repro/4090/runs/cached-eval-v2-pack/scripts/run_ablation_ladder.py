#!/usr/bin/env python3
"""E5: cumulative ablation ladder for the CACHED paper (experiment_design_v2.md §3-E5).

Six rungs on MMLU-Pro (70 samples, 512-token fixed outputs, seed 20260719),
each adding one mechanism on top of the previous rung:

  A0_offload  exact CPU-GPU offloading, no speculation   (--inference-mode heter)
  A1_draft    + cache-only drafting, no residency bias   (round_robin reroute, frozen
              prefetch, fixed K=12, reactive miss-fill cache)
  A2_reroute  + rho: entropy-gated residency bias        (entropy_cache_bias)
  A3_updater  + U: dual-horizon predictive prefetch      (predictive runtime, vpb=4)
  A4_adaptk   + kappa: transfer-aware adaptive K         (tpot stop + v3 cost model
              + acceptance predictor)
  A5_cached   full CACHED = official k12_transfer_step preset verbatim

Design notes (recorded for the paper's provenance):
  * A1/A2 keep the same static profile-weighted layout as A5 so the A3 delta
    isolates proactive updating; their cache still evolves reactively via
    miss-fill (eval_tpot does not expose a miss-policy switch), which we
    report as "reactive miss-fill" in the figure caption.
  * A5 uses the exact suite command (run_eval_workload_tpot_suite.py builder)
    so its numbers are directly comparable to the official scoring run.
  * Before each rung the resource guard must pass: idle GPU (device 2) and
    idle pinned CPUs (64-96); otherwise the script waits.

Usage:
  python scripts/run_ablation_ladder.py --smoke          # 2 samples x 64 tokens, CLI check
  python scripts/run_ablation_ladder.py                  # full ladder
  python scripts/run_ablation_ladder.py --only A1_draft,A2_reroute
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
SLOT_PROFILE_CSV = (
    "pre_exps/exp_and_figs/unique/unique_count_plot_summary_n1024.csv"
)
V3_ARTIFACT = "results/transfer_v3_artifact_20260719/verify_cost_v3.json"

# Flags shared by every rung (from the official suite command builder).
COMMON = [
    "--model-path", "/data1/models/Qwen3-30B-A3B",
    "--dataset", "mmlu_pro",
    "--request-mode", "dataset",
    "--cache-ratios", "0.3125",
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
]

RUNGS: dict[str, list[str]] = {
    "A0_offload": [
        "--optimized-config", "none",
        "--inference-mode", "heter",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "false",
        "--allocation-modes", "profile_weighted",
    ],
    "A1_draft": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "round_robin",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "false",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A2_reroute": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "false",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A3_updater": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "none",
        "--acceptance-predictor-enabled", "false",
        "--spec-enable-prefetch", "true",
        "--prefetch-runtime-kind", "predictive",
        "--verify-prefetch-max-per-boundary", "4",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    "A4_adaptk": [
        "--optimized-config", "none",
        "--inference-mode", "spec",
        "--draft-reroute-policy", "entropy_cache_bias",
        "--draft-stop-policy", "tpot",
        "--draft-tpot-stop-rule", "transfer_aware_step",
        "--draft-tpot-min-steps", "6",
        "--draft-tpot-verify-model-mode", "active",
        "--draft-tpot-verify-model-path", V3_ARTIFACT,
        "--draft-tpot-uncertainty-scale", "0.0",
        "--acceptance-predictor-enabled", "true",
        "--spec-enable-prefetch", "true",
        "--prefetch-runtime-kind", "predictive",
        "--verify-prefetch-max-per-boundary", "4",
        "--max-draft-tokens-values", "12",
        "--allocation-modes", "profile_weighted",
    ],
    # Official scoring configuration, verbatim from the suite builder.
    "A5_cached": [
        "--optimized-config", "k12_transfer_step",
        "--max-draft-tokens-values", "12",
        "--verify-prefetch-max-per-boundary", "4",
    ],
}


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
            raise SystemExit(
                f"resource guard still failing after {max_wait_min} min; aborting"
            )
        if attempt == 1:
            print("[ladder] resources busy; waiting for an idle GPU and CPUs...")
        time.sleep(60)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true",
                        help="2 samples x 64 output tokens; validates CLI per rung")
    parser.add_argument("--only", type=str, default="",
                        help="comma-separated rung names to run (default: all)")
    parser.add_argument("--datasets", type=str, default="mmlu_pro",
                        help="comma-separated datasets (mmlu_pro, mt_bench, humaneval); "
                             "used e.g. to run the A5 rung on all three workloads "
                             "for the mechanism-analysis figures")
    parser.add_argument("--gpu", type=int, default=2)
    parser.add_argument("--cpus", type=str, default="64-96")
    parser.add_argument("--wait-max-min", type=float, default=240.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    selected = list(RUNGS) if not args.only else [
        r.strip() for r in args.only.split(",") if r.strip()
    ]
    for name in selected:
        if name not in RUNGS:
            raise SystemExit(f"unknown rung {name}; choices: {list(RUNGS)}")
    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    for ds in datasets:
        if ds not in {"mmlu_pro", "mt_bench", "humaneval"}:
            raise SystemExit(f"unknown dataset {ds}")

    root = REPO / "results" / ("ablation_ladder_smoke" if args.smoke else "ablation_ladder")

    import os

    if not args.dry_run:
        gpu = pick_idle_gpu(args.cpus, args.wait_max_min)
        print(f"[ladder] using GPU {gpu} for the whole ladder")

    port = 38110
    failures: list[str] = []
    for name in selected:
        for ds in datasets:
            out_dir = root / f"{name}_{ds}_r0" if ds != "mmlu_pro" else root / f"{name}_r0"
            cmd = [
                PYTHON, str(BENCH),
                *COMMON,
                "--dataset", ds,
                *RUNGS[name],
                "--num-samples", "2" if args.smoke else "0",
                "--output-lens", "64" if args.smoke else "512",
                "--output-dir", str(out_dir),
                "--dist-port-base", str(port),
            ]
            if ds == "mmlu_pro":
                cmd.extend(["--mmlu-pro-path", str(MMLU_INPUT)])
            print(f"\n[ladder] === {name} / {ds} ===")
            print(f"[ladder] output: {out_dir}")
            print("[ladder] cmd:", " ".join(cmd))
            if args.dry_run:
                continue
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)}
            wrapped = ["taskset", "-c", args.cpus, *cmd]
            t0 = time.monotonic()
            rc = subprocess.run(wrapped, cwd=REPO, env=env).returncode
            mins = (time.monotonic() - t0) / 60.0
            print(f"[ladder] {name}/{ds}: rc={rc}, {mins:.1f} min")
            if rc != 0:
                failures.append(f"{name}/{ds}")
                print(f"[ladder] rung {name}/{ds} FAILED; stopping ladder")
                break
            port += 1
        if failures:
            break

    if failures:
        print(f"\n[ladder] FAILED rungs: {failures}")
        return 1
    print("\n[ladder] all selected rungs completed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
