#!/usr/bin/env python3
"""Audit completed aligned runs and report paired request differences."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
import statistics

HERE = Path(__file__).resolve().parent


def read_run(tag):
    path = HERE / tag
    summary = json.loads((path / "summary.json").read_text())
    invocation = json.loads((path / "invocation.json").read_text())
    if not summary["complete"]:
        raise ValueError(f"incomplete run: {tag}")
    rows = [json.loads(p.read_text()) for p in sorted(path.glob("request_*.json"))]
    if len(rows) != summary["samples"]:
        raise ValueError(f"missing request files: {tag}")
    for row in rows:
        if row["output_validation_error"] or row["generated_output_tokens"] != invocation["protocol"]["output_tokens"]:
            raise ValueError(f"invalid output: {tag}, {row['sample_id']}")
    recomputed = 1000 * sum(r["decode_sec"] for r in rows) / sum(r["decode_token_intervals"] for r in rows)
    if abs(recomputed - summary["tpot_ms"]) > 1e-8:
        raise ValueError(f"TPOT accounting mismatch: {tag}")
    if not summary["weight_check"]["all_samples_equal"]:
        raise ValueError(f"resident weight mismatch: {tag}")
    if summary["weight_check"]["pending_transfers"] or summary["weight_check"]["pending_feedback"]:
        raise ValueError(f"undrained transfers: {tag}")
    return dict(tag=tag, invocation=invocation, summary=summary, rows=rows)


def compare(reference, candidate, allow_prefix=False):
    a, b = reference["rows"], candidate["rows"]
    if allow_prefix:
        count = min(len(a), len(b))
        a, b = a[:count], b[:count]
    if [(r["sample_id"], r["generated_output_tokens"]) for r in a] != [(r["sample_id"], r["generated_output_tokens"]) for r in b]:
        raise ValueError("comparison requires the same requests and output lengths")
    differences = [y["tpot_ms"] - x["tpot_ms"] for x, y in zip(a, b)]
    rng = random.Random(619)
    bootstrap = sorted(statistics.mean(rng.choices(differences, k=len(differences))) for _ in range(10000))
    base, new = (1000 * sum(r["decode_sec"] for r in rows) / sum(r["decode_token_intervals"] for r in rows) for rows in (a, b))
    return dict(reference=reference["tag"], candidate=candidate["tag"],
                paired_samples=len(a),
                reference_tpot_ms=base, candidate_tpot_ms=new,
                reduction_percent=100 * (1 - new / base),
                speedup=base / new, delta_ms=new - base,
                paired_request_delta_ci95_ms=[bootstrap[250], bootstrap[9749]],
                ci_scope="Resamples requests; does not quantify independent-process variance.",
                same_output_digest_count=sum(x["outputs_digest"] == y["outputs_digest"] for x, y in zip(a, b)),
                same_gpu=reference["invocation"]["environment"]["CUDA_VISIBLE_DEVICES"] == candidate["invocation"]["environment"]["CUDA_VISIBLE_DEVICES"],
                same_cpu_affinity=reference["invocation"]["cpu_affinity"] == candidate["invocation"]["cpu_affinity"])


def compare_abba(runs):
    count = min(len(run["rows"]) for run in runs)
    rows = [run["rows"][:count] for run in runs]
    keys = [[(row["sample_id"], row["decode_token_intervals"]) for row in group] for group in rows]
    if any(key != keys[0] for key in keys[1:]):
        raise ValueError("ABBA runs do not share the same request prefix")
    means = [statistics.mean(row["tpot_ms"] for row in group) for group in rows]
    baseline, optimized = statistics.mean([means[0], means[3]]), statistics.mean([means[1], means[2]])
    deltas = [(rows[1][i]["tpot_ms"] + rows[2][i]["tpot_ms"] - rows[0][i]["tpot_ms"] - rows[3][i]["tpot_ms"]) / 2 for i in range(count)]
    rng = random.Random(619)
    bootstrap = sorted(statistics.mean(rng.choices(deltas, k=count)) for _ in range(10000))
    return dict(order=[run["tag"] for run in runs], paired_requests_per_run=count,
                run_tpot_ms=means, baseline_tpot_ms=baseline,
                optimized_tpot_ms=optimized, delta_ms=optimized - baseline,
                reduction_percent=100 * (1 - optimized / baseline),
                paired_request_delta_ci95_ms=[bootstrap[250], bootstrap[9749]],
                ci_scope="Resamples per-request averages of two runs per variant; not a process-variance confidence interval.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--references", nargs="+", required=True)
    parser.add_argument("--output", default="comparison")
    parser.add_argument("--allow-prefix", action="store_true", help="Compare the common request prefix when repeat runs are shorter.")
    parser.add_argument("--abba", nargs=4, metavar=("A0", "B0", "B1", "A1"))
    args = parser.parse_args()
    runs = {tag: read_run(tag) for tag in args.runs}
    comparisons = [compare(runs[tag], runs[args.candidate], args.allow_prefix) for tag in args.references]
    columns = ["tag", "samples", "tpot_ms", "p50_ms", "p90_ms", "acceptance_rate", "mean_k", "mal", "source_hashes_match_at_end"]
    with (HERE / (args.output + ".csv")).open("w") as output:
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for tag, run in runs.items():
            writer.writerow({k: tag if k == "tag" else run["summary"][k] for k in columns})
    result = {"runs": {tag: {k: run["summary"][k] for k in columns if k != "tag"} for tag, run in runs.items()}, "comparisons": comparisons}
    if args.abba:
        result["abba"] = compare_abba([runs[tag] for tag in args.abba])
    (HERE / (args.output + ".json")).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
