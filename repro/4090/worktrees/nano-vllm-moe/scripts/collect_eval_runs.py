#!/usr/bin/env python3
"""Collect TPOT + speculative metrics from eval_tpot run directories.

Walks <run-root>/<dataset>/ (or <run-root>/ for single-dataset runs), reads
summary.csv (TPOT) and the per-sample profile JSONs (MAL, acceptance, rounds),
and emits one row per (label, dataset):

  label,dataset,tpot_ms_mean,tpot_ms_p50,tpot_ms_p90,tpot_ms_p99,
  rounds,drafted_mean,mal,token_acceptance,verify_hit_rate,cpu_routed_frac,
  mb_per_token

Usage:
  python scripts/collect_eval_runs.py \
      --run results/ablation_ladder --label-map "A0_offload=A0_offload_r0,..." \
      --output results/ablation_ladder/collected.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASETS = ("mmlu_pro", "mt_bench", "humaneval")


def find_dataset_dir(run_root: Path, dataset: str) -> Path | None:
    for cand in (run_root / dataset, run_root / "datasets" / dataset):
        if cand.is_dir():
            return cand
    return None


def num(profile: dict, key: str) -> float:
    value = profile.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    value = profile.get(f"model_{key}")
    return float(value) if isinstance(value, (int, float)) else 0.0


def load_profiles(ds_dir: Path) -> list[dict]:
    out: list[dict] = []
    for prof_dir in sorted(ds_dir.glob("*_profiles")):
        out.extend(
            json.load(open(p))
            for p in sorted(prof_dir.glob("sample*.json"))
            if p.stat().st_size > 0
        )
    return out


def spec_metrics(profiles: list[dict]) -> dict:
    rounds = drafted = accepted = 0
    for p in profiles:
        rounds += len(p.get("spec_step_traces") or [])
        drafted += int(num(p, "spec_draft_tokens_total"))
        accepted += int(num(p, "spec_accepted_tokens_total"))
    miss = sum(num(p, "verify_pre_transfer_cache_miss_sum") for p in profiles)
    active = sum(num(p, "verify_pre_transfer_active_count_sum") for p in profiles)
    cpu = sum(num(p, "verify_execution_cpu_routes_sum") for p in profiles)
    total = sum(num(p, "verify_execution_active_routes_sum") for p in profiles)
    published = sum(num(p, "prefetch_published_bytes") for p in profiles)
    committed = accepted + sum(num(p, "spec_run_verify_calls") for p in profiles)
    return {
        "rounds": rounds,
        "drafted_mean": drafted / rounds if rounds else 0.0,
        "mal": accepted / rounds if rounds else 0.0,
        "token_acceptance": accepted / drafted if drafted else 0.0,
        "verify_hit_rate": (1.0 - miss / active) if active > 0 else None,
        "cpu_routed_frac": (cpu / total) if total > 0 else None,
        "mb_per_token": (published / 1e6 / committed) if committed > 0 else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", type=str, default="mmlu_pro")
    args = parser.parse_args()

    datasets = [d.strip() for d in args.datasets.split(",") if d.strip()]
    args.output.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    # Label runs are subdirectories of the run root.
    labels = sorted(
        d.name for d in args.run.iterdir()
        if d.is_dir() and not d.name.startswith(".")
    )
    for label in labels:
        for ds in list(datasets):
            ds_dir = find_dataset_dir(args.run / label, ds)
            if ds_dir is None:
                flat = args.run / label
                if (flat / "summary.csv").exists():
                    with open(flat / "summary.csv") as fh:
                        rec = next(csv.DictReader(fh), {})
                    actual = rec.get("dataset", "")
                    # Flat run dirs contain one dataset; only accept the
                    # currently requested name, otherwise multi-dataset
                    # collects duplicate the same summary row.
                    if actual != ds:
                        continue
                    ds_dir = flat
                else:
                    continue
            summary = ds_dir / "summary.csv"
            tpot = {}
            if summary.exists():
                with open(summary) as fh:
                    for rec in csv.DictReader(fh):
                        if rec.get("dataset", ds) in (ds, ""):
                            tpot = rec
                            break
            sm = spec_metrics(load_profiles(ds_dir))
            rows.append([
                label, ds,
                tpot.get("tpot_ms_mean", ""),
                tpot.get("tpot_ms_p50", ""),
                tpot.get("tpot_ms_p90", ""),
                tpot.get("tpot_ms_p99", ""),
                sm["rounds"],
                f"{sm['drafted_mean']:.3f}",
                f"{sm['mal']:.3f}",
                f"{sm['token_acceptance']:.4f}",
                f"{sm['verify_hit_rate']:.4f}" if sm["verify_hit_rate"] is not None else "",
                f"{sm['cpu_routed_frac']:.4f}" if sm["cpu_routed_frac"] is not None else "",
                f"{sm['mb_per_token']:.3f}" if sm["mb_per_token"] is not None else "",
            ])

    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["label", "dataset", "tpot_ms_mean", "tpot_ms_p50", "tpot_ms_p90",
                    "tpot_ms_p99", "rounds", "drafted_mean", "mal", "token_acceptance",
                    "verify_hit_rate", "cpu_routed_frac", "mb_per_token"])
        w.writerows(rows)
    print(f"[collect] wrote {args.output} ({len(rows)} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
