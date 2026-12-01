#!/usr/bin/env python3
"""Extract and plot the adaptive-budget fixed-K=4 OFF/ON pipeline comparison.

The extraction path reads the already captured diagnostic timeline once and
writes a self-contained CSV snapshot. Subsequent plotting uses only that
snapshot, so the paper figure can be regenerated without a GPU or Nsight.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import sys


LANES = ("GPU kernels", "CPU experts", "H2D", "D2H")
COLORS = {
    "GPU kernels": "#2166ac",
    "CPU experts": "#1b9850",
    "H2D": "#e08214",
    "D2H": "#8c6bb1",
}
SOURCE_LANES = {
    # ``plot.load`` has already mapped the raw timeline categories GPU/CPU
    # to these paper-facing lane names.
    "GPU kernels": {"GPU kernels"},
    "CPU experts": {"CPU experts"},
    "H2D": {"H2D weights", "H2D other"},
    "D2H": {"D2H"},
}


def load_source_plot(path: Path):
    # The source plotting module imports its sibling ``analyze.py``.
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    spec = importlib.util.spec_from_file_location("prefetch_source_plot", path / "plot.py")
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot import source plot module: {path / 'plot.py'}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"No rows to write: {path}")
    fields = list(rows[0])
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def extract(source: Path, output: Path) -> None:
    source = source.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source_plot = load_source_plot(source)
    source_profile = source / "profile"
    selected = json.loads((source_profile / "selected_pairs.json").read_text())
    pair = selected["both_accept_4"]
    # This pair is deliberately selected by equal accepted K=4 tokens. It is
    # a post-hoc illustrative pair; its starting contexts are recorded below.
    assert pair["off_accepted"] == pair["on_accepted"] == 4
    assert pair["off_new_tokens"] == pair["on_new_tokens"] == 5
    data = {
        mode: source_plot.load(source_profile, mode, f"Adaptive budget {mode.upper()} (profile)", mode == "on")
        for mode in ("off", "on")
    }
    interval_rows: list[dict] = []
    segment_rows: list[dict] = []
    windows: dict[str, dict] = {}
    for mode in ("off", "on"):
        round_id = int(pair[f"{mode}_round"])
        # Enclose all four draft calls and the following verify call.
        window = source_plot.window(data[mode], round_id, "all")
        windows[mode] = {
            "round": round_id,
            "phase": "full_round",
            "start_ms_absolute": window["a"],
            "end_ms_absolute": window["b"],
            "duration_ms": window["b"] - window["a"],
        }
        for segment in data[mode]["segments"]:
            if segment["round"] != round_id:
                continue
            segment_rows.append({
                "mode": mode,
                "round": round_id,
                "phase": segment["phase"],
                "draft": segment["draft"],
                "segment": segment["segment"],
                "layer_start": segment["layer_start"],
                "layer_end": segment["layer_end"],
                "start_ms": segment["a"] - window["a"],
                "end_ms": segment["b"] - window["a"],
                "duration_ms": segment["b"] - segment["a"],
            })
        for event in data[mode]["events"]:
            source_lane = event["lane"]
            lane = next((name for name, source_names in SOURCE_LANES.items()
                         if source_lane in source_names), None)
            if lane is None or event["b"] <= window["a"] or event["a"] >= window["b"]:
                continue
            start = max(event["a"], window["a"])
            end = min(event["b"], window["b"])
            if end <= start:
                continue
            interval_rows.append({
                "mode": mode,
                "round": round_id,
                "resource": lane,
                "source_lane": source_lane,
                "start_ms": start - window["a"],
                "end_ms": end - window["a"],
                "duration_ms": end - start,
                "bytes": event.get("bytes", 0),
                "target_segment": event.get("target"),
                "event_name": event.get("name", ""),
            })
    write_csv(output / "pipeline_intervals.csv", interval_rows)
    write_csv(output / "pipeline_segments.csv", segment_rows)
    totals = {}
    for mode in ("off", "on"):
        rows = [row for row in interval_rows if row["mode"] == mode]
        totals[mode] = {
            resource: {
                "event_count": sum(row["resource"] == resource for row in rows),
                "busy_ms_sum": sum(float(row["duration_ms"]) for row in rows if row["resource"] == resource),
            }
            for resource in LANES
        }
    selection = {
        "selection_rule": "selected_pairs.json:both_accept_4",
        "source_experiment": str(source),
        "source_profile": "qwen_adaptive_budget_k4_20260913_122250/profile",
        "source_pair": pair,
        "windows": windows,
        "resource_totals": totals,
        "notes": [
            "Both modes accepted four draft tokens and emitted five new tokens in the selected full round.",
            "The two runs are independent and their starting contexts differ; this is an illustrative pipeline figure, not a paired causal estimate.",
            "GPU kernels include mapped CPU-output reads. H2D is the actual CUPTI device interval and includes weight plus small input/metadata copies.",
            "The OFF side disables the four prefetch-only adaptive dependency flags required by config validation.",
        ],
    }
    (output / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def plot(output: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    intervals = read_csv(output / "pipeline_intervals.csv")
    segments = read_csv(output / "pipeline_segments.csv")
    selection = json.loads((output / "selection.json").read_text())
    max_window = max(float(value["duration_ms"]) for value in selection["windows"].values())
    fig, axes = plt.subplots(2, 1, figsize=(13.5, 6.9), sharex=False)
    if not hasattr(axes, "__iter__"):
        axes = [axes]
    for ax, mode in zip(axes, ("off", "on")):
        mode_intervals = [row for row in intervals if row["mode"] == mode]
        mode_segments = [row for row in segments if row["mode"] == mode]
        duration = float(selection["windows"][mode]["duration_ms"])
        y_positions = {lane: len(LANES) - 1 - index for index, lane in enumerate(LANES)}
        for lane in LANES:
            y = y_positions[lane]
            ax.broken_barh([(0, duration)], (y - 0.32, 0.64), facecolors="#f0f1f3", linewidth=0)
            rows = [row for row in mode_intervals if row["resource"] == lane]
            spans = [(float(row["start_ms"]), float(row["duration_ms"])) for row in rows]
            if spans:
                ax.broken_barh(spans, (y - 0.23, 0.46), facecolors=COLORS[lane], linewidth=0)
            busy = sum(float(row["duration_ms"]) for row in rows)
            ax.text(1.006, y, f"{busy:.3f} ms", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5)
        # Segment execution envelopes and labels sit above the four resource lanes.
        top = len(LANES) + 0.05
        segment_colors = ("#3978b8", "#16a6b3", "#55a463", "#9565b5")
        for row in mode_segments:
            start = float(row["start_ms"]); end = float(row["end_ms"])
            ax.broken_barh([(start, end - start)], (top - 0.22, 0.44),
                           facecolors=segment_colors[int(row["segment"])], alpha=.65, linewidth=0)
            label = (f"D{row['draft']}·S{row['segment']}"
                     if row["phase"] == "draft" else f"V·S{row['segment']}")
            ax.text((start + end) / 2, top + .31, label, ha="center", fontsize=7,
                    rotation=35 if row["phase"] == "draft" else 0)
        ax.set_yticks(list(y_positions.values()), LANES)
        ax.set_ylim(-0.65, top + 0.75)
        ax.set_xlim(0, max_window * 1.01)
        ax.grid(axis="x", alpha=.18)
        pair = selection["source_pair"]
        ax.set_title(
            f"{mode.upper()} · R{pair[f'{mode}_round']} full round (D1–D4 + V) · "
            f"full call {duration:.3f} ms · accepted {pair[f'{mode}_accepted']} draft tokens",
            loc="left", fontsize=11, fontweight="bold",
        )
        ax.set_xlabel("Time from round start (ms)")
        ax.text(-0.012, top, "GPU segment span", transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=8)
    handles = [Patch(facecolor=COLORS[lane], label=lane) for lane in LANES]
    fig.suptitle("Adaptive-budget prefetch · fixed K=4 · full-round pipeline", fontsize=14, fontweight="bold")
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .965), ncol=4, frameon=False)
    fig.text(.015, .018,
             "Top strip shows four draft calls followed by one verify call. GPU bars are all recorded GPU kernels; "
             "CPU bars are native expert forward bodies. H2D/D2H widths are actual CUPTI device intervals. "
             "Windows are independent runs with different contexts.",
             fontsize=8.5)
    fig.tight_layout(rect=(0, .055, .96, .90), h_pad=1.7)
    for extension in ("png", "pdf", "svg"):
        fig.savefig(output / f"adaptive_budget_k4_pipeline.{extension}", dpi=220)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path,
                        help="Existing qwen_adaptive_budget_k4 experiment directory; required with --extract")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--extract", action="store_true", help="Create the local data snapshot before plotting")
    args = parser.parse_args()
    output = args.output.resolve()
    if args.extract:
        if args.source is None:
            parser.error("--extract requires --source")
        extract(args.source, output)
    if not (output / "pipeline_intervals.csv").exists() or not (output / "selection.json").exists():
        parser.error("No local data snapshot; run with --extract --source first")
    plot(output)
    print(json.dumps(json.loads((output / "selection.json").read_text()), indent=2))


if __name__ == "__main__":
    main()
