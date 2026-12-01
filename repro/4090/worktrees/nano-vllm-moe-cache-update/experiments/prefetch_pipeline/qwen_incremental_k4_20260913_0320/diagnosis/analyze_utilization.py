"""Offline prefetch budget, DMA placement and queue diagnosis; no GPU required.

Reads the existing captured results and SQLite in read-only mode. Writes only
diagnosis/metrics.json, leaving the original experiment and manifest intact.
"""
import collections
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import statistics


HERE = Path(__file__).resolve().parent
RUN = HERE.parent
REPO = RUN.parents[2]


def csv_rows(name):
    with (RUN / name).open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key, value in row.items():
            try:
                row[key] = float(value)
            except (ValueError, TypeError):
                pass
    return rows


def stats(values):
    values = sorted(values)
    return dict(n=len(values), mean=statistics.mean(values),
                median=statistics.median(values),
                p95=values[int(.95 * (len(values) - 1))],
                min=min(values), max=max(values))


def overlap(a, b, c, d):
    return max(0, min(b, d) - max(a, c))


def main():
    raw = json.loads((RUN / "profile/on.json").read_text())
    config = raw["config"]
    provenance = json.loads((RUN / "provenance.json").read_text())
    records = json.loads((RUN / "profile/attributed_records.json").read_text())
    batches = csv_rows("profile/prefetch_batches.csv")
    dma = sorted(csv_rows("profile/prefetch_dma.csv"), key=lambda r: r["dma_start_ms"])
    segments = csv_rows("plots/on_segments.csv")
    batch_records = {r["id"]: r for r in records if r["kind"] == "batch"}
    segment_map = {(r["round"], r["phase"], r["draft"], r["segment"]): r
                   for r in segments}
    dma_by_batch = collections.defaultdict(list)
    for row in dma:
        dma_by_batch[row["batch_id"]].append(row)
    for batch in batches:
        assert batch["submitted"] == len(dma_by_batch[batch["batch_id"]])
    assert len(dma) == 982 and len(batches) == 308
    assert {r["bytes"] for r in dma} == {9 * 1024**2}

    source_files = ["nanovllm/expert/prefetcher/base.py",
                    "nanovllm/expert/prefetcher/predictive.py", "nanovllm/expert/cache.py",
                    "nanovllm/engine/execution/cudagraph/draft.py",
                    "nanovllm/engine/execution/cudagraph/verify.py"]
    source_matches = {name: hashlib.sha256((REPO / name).read_bytes()).hexdigest()
                      == provenance["source_sha256"][name] for name in source_files}
    total_busy = sum(r["dma_duration_ms"] for r in dma)
    graph_busy = sum(r["h2d_weights_busy_ms"] for r in segments)
    results = dict(source_matches_capture=source_matches,
                   config={k: config[k] for k in (
                       "draft_prefetch_visible_budget_ms", "draft_prefetch_min_per_boundary",
                       "draft_prefetch_max_per_boundary", "verify_prefetch_visible_budget_ms",
                       "verify_prefetch_max_per_boundary", "prefetch_step_budget",
                       "prefetch_max_inflight", "prefetch_staging_slots_per_layer",
                       "prefetch_verify_layer_transfer_bandwidth_gbps", "predictive_target_wait")},
                   weight_h2d_count=len(dma), weight_h2d_busy_ms=total_busy,
                   estimated_expert_transfer_ms=9 * 1024**2 /
                       (config["prefetch_verify_layer_transfer_bandwidth_gbps"] * 1e6),
                   actual_expert_transfer_ms=stats([r["dma_duration_ms"] for r in dma]),
                   active_dma_bandwidth_GBps=sum(r["bytes"] for r in dma) / total_busy / 1e6,
                   h2d_inside_any_segment_ms=graph_busy,
                   h2d_outside_all_segments_ms=total_busy - graph_busy,
                   h2d_outside_all_segments_fraction=1 - graph_busy / total_busy)

    previous_end = {}
    residual = []
    raw_delay = []
    for row in dma:
        raw_delay.append(max(0, row["dma_start_ms"] - row["host_api_end_ms"]))
        residual.append(max(0, row["dma_start_ms"] - max(
            row["host_api_end_ms"], previous_end.get(row["stream"], 0))))
        previous_end[row["stream"]] = row["dma_end_ms"]
    results["api_end_to_dma_start_ms"] = stats(raw_delay)
    results["dma_start_after_api_and_previous_dma_ms"] = stats(residual)

    for phase, source in (("draft", "draft_boundary"), ("verify", "verify_boundary")):
        group = [r for r in batches if r["source"] == source]
        audits = [batch_records[r["batch_id"]] for r in group]
        phase_segments = [r for r in segments if r["phase"] == phase]
        deltas = collections.Counter()
        for row in audits:
            deltas.update(row["profile_delta"])
        placement = collections.Counter()
        batch_busy = []
        batch_span = []
        gaps = []
        slack = []
        for row in group:
            seg = segment_map[(row["round"], phase, row["draft"], row["source_segment"])]
            copies = dma_by_batch[row["batch_id"]]
            before = sum(overlap(c["dma_start_ms"], c["dma_end_ms"],
                                 row["host_start_ms"], seg["start_ms"]) for c in copies)
            inside = sum(overlap(c["dma_start_ms"], c["dma_end_ms"],
                                 seg["start_ms"], seg["end_ms"]) for c in copies)
            after = sum(max(0, c["dma_end_ms"] - max(c["dma_start_ms"], seg["end_ms"]))
                        for c in copies)
            placement.update(before_source_graph_ms=before, inside_source_graph_ms=inside,
                             after_source_graph_ms=after,
                             batches_done_before_source_graph=int(row["dma_last_ms"] <= seg["start_ms"]))
            busy = sum(c["dma_duration_ms"] for c in copies)
            assert abs(before + inside + after - busy) < 1e-8
            batch_busy.append(busy)
            batch_span.append(row["dma_last_ms"] - row["dma_first_ms"])
            slack.append(seg["end_ms"] - row["dma_last_ms"])
            gaps.extend(max(0, b["dma_start_ms"] - a["dma_end_ms"])
                        for a, b in zip(copies, copies[1:]))
        results[phase] = dict(
            boundaries=len(group), submitted=sum(r["submitted"] for r in group),
            submission_histogram=dict(collections.Counter(r["submitted"] for r in group)),
            adaptive_histogram=dict(collections.Counter(r["adaptive_budget"] for r in group)),
            inflight_before_histogram=dict(collections.Counter(r["inflight_before"] for r in group)),
            iterator_exhausted=sum(r["iterator_exhausted"] for r in audits),
            profile_deltas=dict(deltas), source_batch_dma_placement=dict(placement),
            source_batch_dma_busy_ms=stats(batch_busy), source_batch_dma_span_ms=stats(batch_span),
            within_batch_dma_gaps_ms=stats(gaps),
            batch_host_ms=stats([r["host_end_ms"] - r["host_start_ms"] for r in group]),
            source_graph_end_minus_batch_dma_end_ms=stats(slack),
            graph_duration_ms=stats([r["elapsed_ms"] for r in phase_segments]),
            any_weight_h2d_in_phase_segments_ms=sum(r["h2d_weights_busy_ms"] for r in phase_segments))

    results["verify_full_k4_by_segment"] = []
    for segment in range(4):
        group = [r for r in segments if r["phase"] == "verify" and
                 r["bucket"] == 5 and r["segment"] == segment]
        results["verify_full_k4_by_segment"].append(dict(
            segment=segment, n=len(group),
            graph_ms=statistics.mean(r["elapsed_ms"] for r in group),
            weight_h2d_ms=statistics.mean(r["h2d_weights_busy_ms"] for r in group),
            zero_weight_h2d_segments=sum(r["h2d_weights_busy_ms"] == 0 for r in group)))

    db = sqlite3.connect(f"file:{RUN / 'profile/on.sqlite'}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    results["synchronization_by_stream"] = [dict(r) for r in db.execute(
        "SELECT streamId,syncType,count(*) n,sum(end-start)/1e6 recorded_ms "
        "FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION GROUP BY streamId,syncType")]
    transfer_streams = {r["stream"] for r in dma}
    results["transfer_streams"] = sorted(transfer_streams)
    results["transfer_stream_sync_rows"] = [r for r in results["synchronization_by_stream"]
                                           if r["streamId"] in transfer_streams]
    db.close()
    (HERE / "metrics.json").write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: results[k] for k in (
        "weight_h2d_count", "estimated_expert_transfer_ms", "actual_expert_transfer_ms",
        "active_dma_bandwidth_GBps", "h2d_outside_all_segments_fraction",
        "dma_start_after_api_and_previous_dma_ms", "verify_full_k4_by_segment")}, indent=2))


if __name__ == "__main__":
    main()
