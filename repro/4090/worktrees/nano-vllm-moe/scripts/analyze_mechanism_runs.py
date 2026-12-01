#!/usr/bin/env python3
"""E2/E3/E4 mechanism analysis for CACHED (experiment_design_v2.md §3).

Aggregates per-sample profile JSONs from a k12_transfer_step evaluation run
into the mechanism-analysis CSVs consumed by the paper figures:

  E2 speculative progress : per-position conditional acceptance alpha_i
                            (draft depths 1..8), selected-K distribution
                            (1..12), MAL, predictor calibration
  E3 cache behavior       : verification cache-hit rate, CPU-routed fraction,
                            PCIe MB per committed token
  E4 latency breakdown    : per-round milliseconds by component

Usage:
  python scripts/analyze_mechanism_runs.py \
      --run results/mech_a5_current_code --output results/mechanism_analysis

Expects <run>/<dataset>/<dataset>_*_profiles/sample*.json (eval_tpot layout).
Runs are CPU-only; pin to cores outside the engine's 64-96 list, e.g.
  taskset -c 0-31 python scripts/analyze_mechanism_runs.py ...
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

DATASETS = ("mt_bench", "humaneval", "mmlu_pro")
MAX_POSITION = 8
MAX_K = 12


def profile_dirs(run_dir: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for ds in DATASETS:
        cand = run_dir / ds
        if (cand / f"{ds}_profiles").is_dir():
            out[ds] = cand / f"{ds}_profiles"
            continue
        for sub in run_dir.glob(f"datasets/{ds}/*_profiles"):
            out[ds] = sub
            break
        else:
            for sub in (run_dir / ds).glob(f"{ds}_*_profiles"):
                out[ds] = sub
                break
    return out


def load_profiles(dirpath: Path) -> list[dict]:
    return [
        json.load(open(p))
        for p in sorted(dirpath.glob("sample*.json"))
        if p.stat().st_size > 0
    ]


def num(profile: dict, key: str) -> float:
    value = profile.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    value = profile.get(f"model_{key}")
    return float(value) if isinstance(value, (int, float)) else 0.0


def analyze_e2(profiles: list[dict]) -> dict:
    drafted_at_least = defaultdict(int)   # position i -> rounds with drafted >= i
    accepted_at_least = defaultdict(int)  # position i -> rounds with accepted >= i
    k_hist = defaultdict(int)
    total_rounds = 0
    total_drafted = 0
    total_accepted = 0
    calib_pred = defaultdict(list)  # position -> predicted alpha values
    for profile in profiles:
        for step in profile.get("spec_step_traces", []):
            for seq in step.get("sequences", []):
                drafted = int(seq.get("drafted_tokens", 0))
                accepted = int(seq.get("accepted_draft_tokens", 0))
                if drafted <= 0:
                    continue
                total_rounds += 1
                total_drafted += drafted
                total_accepted += accepted
                k_hist[min(drafted, MAX_K)] += 1
                for i in range(1, MAX_POSITION + 1):
                    if drafted >= i:
                        drafted_at_least[i] += 1
                        if accepted >= i:
                            accepted_at_least[i] += 1
                pred = seq.get("predicted_alpha")
                if isinstance(pred, list):
                    for i, value in enumerate(pred[:MAX_POSITION], start=1):
                        if drafted >= i and isinstance(value, (int, float)):
                            calib_pred[i].append(float(value))
    alphas = {
        i: (accepted_at_least[i] / drafted_at_least[i]) if drafted_at_least[i] else None
        for i in range(1, MAX_POSITION + 1)
    }
    return {
        "total_rounds": total_rounds,
        "drafted_mean": total_drafted / total_rounds if total_rounds else 0.0,
        "mal": total_accepted / total_rounds if total_rounds else 0.0,
        "token_acceptance": total_accepted / total_drafted if total_drafted else 0.0,
        "alphas": alphas,
        "k_hist": dict(k_hist),
        "calibration": {
            i: (sum(v) / len(v), len(v)) for i, v in calib_pred.items() if v
        },
    }


def analyze_e3(profiles: list[dict]) -> dict:
    miss = sum(num(p, "verify_pre_transfer_cache_miss_sum") for p in profiles)
    active = sum(num(p, "verify_pre_transfer_active_count_sum") for p in profiles)
    # The pre-transfer observer assigns per layer (last-layer value only) on
    # the eager path and is absent under verify CUDA graphs; a recorded miss
    # of exactly 0 with no active count means "no misses observed" -> the
    # updater covered all verify demand before execution.
    if active > 0:
        hit_rate = 1.0 - miss / active
        hit_scope = "pre_transfer_measured"
    elif miss == 0.0:
        hit_rate = 1.0
        hit_scope = "no_misses_observed"
    else:
        hit_rate = None
        hit_scope = "unknown"
    ratios = [
        float(p["model_cpu_route_ratio"])
        for p in profiles
        if isinstance(p.get("model_cpu_route_ratio"), (int, float))
    ]
    cpu_frac = sum(ratios) / len(ratios) if ratios else None
    cpu_frac_scope = "mean_model_cpu_route_ratio"
    published = sum(num(p, "prefetch_published_bytes") for p in profiles)
    committed = sum(
        num(p, "spec_accepted_tokens_total") + num(p, "spec_run_verify_calls")
        for p in profiles
    )
    return {
        "verify_hit_rate": hit_rate,
        "cpu_routed_frac": cpu_frac,
        "cpu_frac_scope": cpu_frac_scope,
        "mb_per_token": (published / 1e6 / committed) if committed > 0 else None,
        "committed_tokens": committed,
        "published_gb": published / 1e9,
    }


E4_COMPONENTS = [
    ("draft", "spec_draft_ms"),
    ("verify", "spec_verify_ms"),
    ("cpu_expert", "model_cpu_compute_ms"),
    ("prefetch_wait", "model_prefetch_wait_ms"),
    ("metadata_offload", "model_metadata_offload_ms"),
    ("accept", "spec_accept_ms"),
    ("rollback", "spec_rollback_ms"),
    ("start_draft", "spec_start_draft_ms"),
    ("prepare_verify", "spec_prepare_verify_ms"),
    ("publish", "model_publish_ms"),
]


def analyze_e4(profiles: list[dict]) -> dict:
    rounds = sum(len(p.get("spec_step_traces") or []) for p in profiles)
    comp = {
        name: sum(num(p, key) for p in profiles) / rounds if rounds else 0.0
        for name, key in E4_COMPONENTS
    }
    return {"rounds": rounds, "ms_per_round": comp}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True,
                        help="evaluation run root (contains <ds>/ or datasets/<ds>/)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", type=str, default=",".join(DATASETS))
    args = parser.parse_args()

    dirs = profile_dirs(args.run)
    selected = [d for d in args.datasets.split(",") if d.strip()]
    missing = [d for d in selected if d not in dirs]
    if missing:
        raise SystemExit(f"no profile dir for datasets {missing} under {args.run}")

    args.output.mkdir(parents=True, exist_ok=True)

    with open(args.output / "e2_spec_progress.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "position", "alpha", "n_rounds"])
        rows_k = []
        summary = []
        calib_rows = []
        for ds in selected:
            profiles = load_profiles(dirs[ds])
            r2 = analyze_e2(profiles)
            drafted_at = {}
            for i in range(1, MAX_POSITION + 1):
                # recompute denominator counts for reporting
                drafted_at[i] = sum(
                    1
                    for p in profiles
                    for st in p.get("spec_step_traces", [])
                    for s in st.get("sequences", [])
                    if int(s.get("drafted_tokens", 0)) >= i
                )
                w.writerow([ds, i, f"{r2['alphas'][i]:.4f}" if r2["alphas"][i] is not None else "", drafted_at[i]])
            total = r2["total_rounds"]
            for k in range(1, MAX_K + 1):
                rows_k.append([ds, k, f"{100.0 * r2['k_hist'].get(k, 0) / total:.3f}" if total else ""])
            summary.append([
                ds, total, f"{r2['drafted_mean']:.3f}", f"{r2['mal']:.3f}",
                f"{r2['token_acceptance']:.4f}",
            ])
            for i, (pred, n) in sorted(r2["calibration"].items()):
                actual = r2["alphas"].get(i)
                calib_rows.append([ds, i, f"{pred:.4f}",
                                   f"{actual:.4f}" if actual is not None else "", n])

    with open(args.output / "e2_k_dist.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "k", "frac_rounds_pct"])
        w.writerows(rows_k)

    with open(args.output / "e2_summary.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "rounds", "drafted_mean", "mal", "token_acceptance"])
        w.writerows(summary)

    with open(args.output / "e2_calibration.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "position", "predicted_alpha", "actual_alpha", "n"])
        w.writerows(calib_rows)

    with open(args.output / "e3_cache_behavior.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "verify_hit_rate", "cpu_routed_frac",
                    "cpu_frac_scope", "mb_per_token", "committed_tokens", "published_gb"])
        for ds in selected:
            r3 = analyze_e3(load_profiles(dirs[ds]))
            w.writerow([
                ds,
                f"{r3['verify_hit_rate']:.4f}" if r3["verify_hit_rate"] is not None else "",
                f"{r3['cpu_routed_frac']:.4f}" if r3["cpu_routed_frac"] is not None else "",
                r3["cpu_frac_scope"],
                f"{r3['mb_per_token']:.3f}" if r3["mb_per_token"] is not None else "",
                int(r3["committed_tokens"]), f"{r3['published_gb']:.2f}",
            ])

    with open(args.output / "e4_latency_breakdown.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["dataset", "rounds", "component", "ms_per_round"])
        for ds in selected:
            r4 = analyze_e4(load_profiles(dirs[ds]))
            for name, ms in r4["ms_per_round"].items():
                w.writerow([ds, int(r4["rounds"]), name, f"{ms:.4f}"])

    print(f"[mech] wrote CSVs to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
