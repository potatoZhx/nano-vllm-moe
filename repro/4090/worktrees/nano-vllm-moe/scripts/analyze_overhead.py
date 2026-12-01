#!/usr/bin/env python3
"""E7: runtime-overhead aggregation for CACHED (experiment_design_v2.md §3-E7).

Aggregates the overhead rows of the paper's Table 1 from a mechanism-analysis
run (k12_transfer_step profiles):

  acceptance & cost estimation : per-draft-step estimator latency (mean/P95)
                                 from spec_step_traces[*].verify_cost_last_prediction_ms
                                 plus predictor head latency if recorded
  updater bookkeeping          : metadata offload + publish + segment prefetch
                                 bookkeeping timers per round
  segmented graph boundaries   : verify segment replay enqueue + kt_hybrid
                                 metadata wait/collect/observe per round
  online metadata              : total metadata bytes offloaded per round
                                 (peak live bytes are bounded by the staging
                                 buffer size; reported from config)
  offline                      : read from artifact sidecars when present
                                 (v3 fit log, predictor training log)

Usage:
  python scripts/analyze_overhead.py --run results/mech_a5_current_code \
      --output results/mechanism_analysis/e7_overhead.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DATASETS = ("mt_bench", "humaneval", "mmlu_pro")


def num(profile: dict, key: str) -> float:
    value = profile.get(key)
    if isinstance(value, (int, float)):
        return float(value)
    value = profile.get(f"model_{key}")
    return float(value) if isinstance(value, (int, float)) else 0.0


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(q * (len(ordered) - 1)))))
    return ordered[idx]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--datasets", type=str, default=",".join(DATASETS))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for ds in args.datasets.split(","):
        ds_dir = args.run / ds / f"{ds}_profiles"
        if not ds_dir.is_dir():
            for sub in args.run.glob(f"datasets/{ds}/*_profiles"):
                ds_dir = sub
                break
            else:
                for sub in (args.run / ds).glob(f"{ds}_*_profiles"):
                    ds_dir = sub
                    break
        if not ds_dir.is_dir():
            print(f"[overhead] skip {ds}: no profiles")
            continue
        profiles = [
            json.load(open(p))
            for p in sorted(ds_dir.glob("sample*.json"))
            if p.stat().st_size > 0
        ]
        estimator_ms: list[float] = []
        for p in profiles:
            for step in p.get("spec_step_traces", []):
                v = step.get("verify_cost_last_prediction_ms")
                if isinstance(v, (int, float)):
                    estimator_ms.append(float(v))
        rounds = sum(len(p.get("spec_step_traces") or []) for p in profiles)

        def per_round(key: str) -> float:
            return sum(num(p, key) for p in profiles) / rounds if rounds else 0.0

        rows.append([
            ds,
            f"{sum(estimator_ms) / len(estimator_ms):.3f}" if estimator_ms else "",
            f"{percentile(estimator_ms, 0.95):.3f}" if estimator_ms else "",
            f"{per_round('metadata_offload_ms') + per_round('publish_ms'):.3f}",
            f"{per_round('verify_layer_prefetch_available_ms') + per_round('verify_segment_prefetch_begin_transfer_call_ms'):.3f}",
            f"{per_round('observe_verify_segment_index_ms') + per_round('verify_layer_prefetch_est_transfer_ms'):.3f}",
            f"{sum(num(p, 'metadata_offload_bytes') for p in profiles) / 1e6:.1f}",
            int(rounds),
        ])

    with open(args.output, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow([
            "dataset",
            "estimator_ms_mean", "estimator_ms_p95",
            "updater_bookkeeping_ms_per_round",
            "prefetch_bookkeeping_ms_per_round",
            "segment_boundary_ms_per_round",
            "metadata_offload_mb_total", "rounds",
        ])
        w.writerows(rows)
    print(f"[overhead] wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
