#!/usr/bin/env python3
"""Recompute recorded mean TPOT from curated per-request CSV files."""
import argparse
import csv
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from pathlib import Path
import math
import statistics

RUNS = Path(__file__).resolve().parent / "runs"
SPECS = {
    "cached_latest_three_datasets_20260918": (
        (("dataset", "dataset"),), "request_mean_tpot_ms"
    ),
    "cpu_threads_tpot_20260922": (
        (("model", "model"), ("system", "system"), ("threads", "threads")), "mean_tpot_ms"
    ),
    "cpu_threads_tpot_supplement_20260923": (
        (("variant", "variant"), ("model", "model"), ("system", "system"),
         ("threads", "threads"), ("phase", "phase")), "mean_tpot_ms"
    ),
    "mtbench_deepseek_cached_fixed_k_20260920": (
        (("hbm_budget_gib", "budget_gib"), ("fixed_k", "k")), "mean_tpot_ms"
    ),
    "mtbench_hbm_budget_20260915": (
        (("system", "system"), ("hbm_budget_gib", "hbm_budget_gib")), "request_mean_tpot_ms"
    ),
    "mtbench_legacy_config_budget_20260917": (
        (("system", "system"), ("hbm_budget_gib", "hbm_budget_gib")), "request_mean_tpot_ms"
    ),
    "mtbench_spac_ratio_minus1pp_threads16_20260918": (
        (("system", "system"), ("hbm_budget_gib", "hbm_budget_gib")), "request_mean_tpot_ms"
    ),
    "mtbench_unrestricted_20260917": (
        (("system", "system"),), "request_mean_tpot_ms"
    ),
}


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def key(row, fields):
    result = []
    for field in fields:
        value = row[field].strip()
        try:
            value = str(Decimal(value).normalize())
        except InvalidOperation:
            pass
        result.append(value)
    return tuple(result)


def verify(name):
    groups, result_field = SPECS[name]
    request_fields, summary_fields = zip(*groups)
    data = defaultdict(list)
    for row in read_rows(RUNS / name / "per_request.csv"):
        if not row["tpot_ms"] or row.get("status", "ok").lower() != "ok":
            continue
        metric = float(row["tpot_ms"])
        if math.isfinite(metric):
            data[key(row, request_fields)].append(metric)
    mismatches = []
    count = 0
    for row in read_rows(RUNS / name / "summary.csv"):
        if not row[result_field]:
            continue
        group = key(row, summary_fields)
        expected = Decimal(row[result_field])
        decimals = expected.as_tuple().exponent
        tolerance = max(1e-9, 0.501 * 10 ** decimals)
        values = data[group]
        actual = statistics.mean(values) if values else float("nan")
        count += 1
        if not math.isclose(actual, float(expected), abs_tol=tolerance, rel_tol=0):
            mismatches.append((group, str(expected), actual, len(values)))
    print(f"{name}: {count-len(mismatches)}/{count} means match")
    for group, expected, actual, size in mismatches[:4]:
        print(f"  {group}: expected {expected}, observed {actual} from {size} requests")
    return count > 0 and not mismatches


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiments", nargs="*")
    args = parser.parse_args()
    if any(name not in SPECS for name in args.experiments):
        parser.error("Unknown experiment. Omit names to check all supported runs.")
    outcomes = [verify(name) for name in args.experiments or SPECS]
    raise SystemExit(0 if all(outcomes) else 1)
