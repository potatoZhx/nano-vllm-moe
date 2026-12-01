#!/usr/bin/env python3
"""Render repository-local CACHED E1--E7 figures as PNG and PDF.

The plotter reads only explicit CSV paths, imports matplotlib lazily, and writes
all generated artifacts below one ignored output directory. Missing numeric
measurements remain absent from figures instead of becoming zero-height bars.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Callable


PLOT_NAMES = (
    "e1",
    "spec",
    "cache",
    "ablation",
    "breakdown",
    "sensitivity",
    "overhead",
    "boundary",
)
DATASETS = ("mt_bench", "humaneval", "mmlu_pro")
DATASET_LABELS = {
    "mt_bench": "MT-Bench",
    "humaneval": "HumanEval",
    "mmlu_pro": "MMLU-Pro",
}
DATASET_COLORS = {
    "mt_bench": "#0077BB",
    "humaneval": "#EE7733",
    "mmlu_pro": "#009988",
}
DATASET_MARKERS = {"mt_bench": "o", "humaneval": "s", "mmlu_pro": "^"}
RUNG_ORDER = (
    "A0_offload",
    "A1_draft",
    "A2_reroute",
    "A3_updater",
    "A4_adaptk",
    "A5_cached",
)
RUNG_LABELS = {
    "A0_offload": "Offload",
    "A1_draft": "+Draft",
    "A2_reroute": "+Reroute",
    "A3_updater": "+Updater",
    "A4_adaptk": "+AdaptK",
    "A5_cached": "CACHED",
}


def csv_names(specification: str) -> list[str]:
    values = [item.strip() for item in specification.split(",") if item.strip()]
    if not values:
        raise ValueError("plot selection must not be empty")
    unknown = sorted(set(values) - set(PLOT_NAMES) - {"auto"})
    if unknown or ("auto" in values and len(values) != 1):
        raise ValueError(f"invalid plot selection: {values}")
    if len(values) != len(set(values)):
        raise ValueError("plot selection must not contain duplicates")
    return values


def read_rows(path: Path, required: set[str]) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"missing or empty plot input: {path}")
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields = set(reader.fieldnames or [])
        missing = sorted(required - fields)
        if missing:
            raise ValueError(f"plot input {path} is missing columns: {missing}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"plot input has no data rows: {path}")
    return rows


def optional_float(row: dict[str, str], key: str) -> float | None:
    value = str(row.get(key, "")).strip()
    if not value:
        return None
    try:
        number = float(value)
    except ValueError as error:
        raise ValueError(f"invalid numeric value for {key}: {value!r}") from error
    if not math.isfinite(number):
        raise ValueError(f"non-finite numeric value for {key}: {value!r}")
    return number


def dataset_order(rows: list[dict[str, str]]) -> list[str]:
    present = {str(row.get("dataset", "")) for row in rows}
    known = [dataset for dataset in DATASETS if dataset in present]
    return known + sorted(present - set(known) - {""})


def input_paths(args: argparse.Namespace) -> dict[str, list[Path]]:
    mechanism = Path(args.mechanism_dir)
    return {
        "e1": [Path(args.e1_csv)],
        "spec": [mechanism / "e2_spec_progress.csv", mechanism / "e2_k_dist.csv"],
        "cache": [mechanism / "e3_cache_behavior.csv"],
        "ablation": [Path(args.ablation_csv)],
        "breakdown": [mechanism / "e4_latency_breakdown.csv"],
        "sensitivity": [Path(args.cache_csv), Path(args.k_csv)],
        "overhead": [Path(args.overhead_csv)],
        "boundary": [Path(args.boundary_csv)],
    }


def selected_plots(args: argparse.Namespace) -> list[str]:
    selected = csv_names(str(args.only))
    paths = input_paths(args)
    if selected != ["auto"]:
        return selected
    return [name for name in PLOT_NAMES if all(path.is_file() for path in paths[name])]


def plotting_backend():
    try:
        import matplotlib as mpl

        mpl.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError as error:
        raise RuntimeError(
            "CACHED plotting requires matplotlib and numpy; install the "
            "'experiments' optional dependencies or use --plot-python"
        ) from error
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 7.0,
            "axes.labelsize": 7.5,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.3,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#BBBBBB",
            "grid.alpha": 0.28,
            "grid.linewidth": 0.4,
            "grid.linestyle": "--",
            "legend.frameon": False,
            "pdf.fonttype": 42,
        }
    )
    return plt, np


def plot_e1(paths: list[Path], plt, np):
    rows = read_rows(paths[0], {"dataset", "method", "tpot_ms_mean"})
    order = dataset_order(rows)
    methods = list(dict.fromkeys(row["method"] for row in rows if row["method"]))
    if not order or not methods:
        raise ValueError("E1 comparison CSV has no dataset/method rows")
    values: dict[tuple[str, str], float] = {}
    for row in rows:
        value = optional_float(row, "tpot_ms_mean")
        key = (row["dataset"], row["method"])
        if value is None or value <= 0:
            raise ValueError(f"E1 TPOT must be positive for {key}")
        if key in values:
            raise ValueError(f"duplicate E1 dataset/method row: {key}")
        values[key] = value
    missing = [
        (dataset, method)
        for dataset in order
        for method in methods
        if (dataset, method) not in values
    ]
    if missing:
        raise ValueError(f"incomplete E1 dataset/method matrix: {missing}")
    fig, (latency, throughput) = plt.subplots(1, 2, figsize=(5.1, 2.2))
    x = np.arange(len(order))
    width = 0.82 / len(methods)
    palette = ("#4E79A7", "#F28E2B", "#59A14F", "#B07AA1", "#E15759", "#76B7B2")
    all_tpot = list(values.values())
    for index, method in enumerate(methods):
        positions = x - 0.41 + width * (index + 0.5)
        tpot = [values[(dataset, method)] for dataset in order]
        color = palette[index % len(palette)]
        latency.bar(positions, tpot, width=width * 0.92, color=color, label=method)
        throughput.bar(
            positions,
            [1000.0 / value for value in tpot],
            width=width * 0.92,
            color=color,
            label=method,
        )
    if max(all_tpot) / min(all_tpot) >= 4.0:
        latency.set_yscale("log")
        latency.set_ylabel("TPOT (ms, log scale)")
    else:
        latency.set_ylabel("TPOT (ms)")
    throughput.set_ylabel("Decode throughput (tokens/s)")
    for axis in (latency, throughput):
        axis.set_xticks(x, [DATASET_LABELS.get(item, item) for item in order], rotation=15)
        axis.grid(axis="x", visible=False)
    handles, labels = latency.get_legend_handles_labels()
    fig.legend(handles, labels, ncol=min(3, len(labels)), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.82))
    return fig


def plot_spec(paths: list[Path], plt, np):
    alpha = read_rows(
        paths[0],
        {"dataset", "position", "conditional_acceptance"},
    )
    kdist = read_rows(paths[1], {"dataset", "k", "frac_rounds_pct"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.68, 2.15))
    order = dataset_order(alpha)
    for dataset in order:
        current = sorted(
            (row for row in alpha if row["dataset"] == dataset),
            key=lambda row: float(row["position"]),
        )
        points = [
            (float(row["position"]), optional_float(row, "conditional_acceptance"))
            for row in current
        ]
        measured = [(x, y) for x, y in points if y is not None]
        if measured:
            left.plot(
                [item[0] for item in measured],
                [item[1] for item in measured],
                marker=DATASET_MARKERS.get(dataset, "o"),
                ms=2.8,
                lw=1.1,
                color=DATASET_COLORS.get(dataset),
                label=DATASET_LABELS.get(dataset, dataset),
            )
        current_k = sorted(
            (row for row in kdist if row["dataset"] == dataset),
            key=lambda row: float(row["k"]),
        )
        offset = 0.25 * (order.index(dataset) - (len(order) - 1) / 2)
        measured_k = [
            (float(row["k"]) + offset, optional_float(row, "frac_rounds_pct"))
            for row in current_k
        ]
        measured_k = [(x, y) for x, y in measured_k if y is not None]
        if measured_k:
            right.bar(
                [item[0] for item in measured_k],
                [item[1] for item in measured_k],
                width=0.24,
                color=DATASET_COLORS.get(dataset),
                label=DATASET_LABELS.get(dataset, dataset),
            )
    left.set(xlabel="Draft position i", ylabel="Conditional acceptance", ylim=(0, 1.0))
    right.set(xlabel="Selected draft length K", ylabel="Rounds (%)")
    left.grid(axis="x", visible=False)
    right.grid(axis="x", visible=False)
    handles, labels = left.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, ncol=max(1, len(labels)), loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    return fig


def plot_cache(paths: list[Path], plt, np):
    rows = read_rows(paths[0], {"dataset", "verify_hit_rate", "cpu_routed_frac"})
    order = dataset_order(rows)
    fig, axis = plt.subplots(figsize=(3.33, 1.95))
    x = np.arange(len(order))
    for offset, key, label, color in (
        (-0.21, "verify_hit_rate", "Updater coverage", "#0077BB"),
        (0.21, "cpu_routed_frac", "CPU-routed fraction", "#EE7733"),
    ):
        axis.bar(-10, 0, color=color, label=label)
        for index, dataset in enumerate(order):
            row = next(item for item in rows if item["dataset"] == dataset)
            value = optional_float(row, key)
            if value is not None:
                axis.bar(index + offset, 100.0 * value, width=0.4, color=color)
            else:
                axis.text(index + offset, 2.0, "N/A", rotation=90,
                          ha="center", va="bottom", fontsize=5.4)
    axis.set_xticks(x, [DATASET_LABELS.get(item, item) for item in order])
    axis.set_xlim(-0.6, len(order) - 0.4)
    axis.set_ylabel("Share of routes (%)")
    axis.set_ylim(0, 108)
    axis.grid(axis="x", visible=False)
    axis.legend(loc="best")
    fig.subplots_adjust(left=0.18, right=0.98, bottom=0.22, top=0.98, hspace=0.12)
    return fig


def plot_ablation(paths: list[Path], plt, np):
    rows = read_rows(paths[0], {"label", "dataset", "tpot_ms_mean", "mal"})
    dataset = "mmlu_pro" if any(row["dataset"] == "mmlu_pro" for row in rows) else rows[0]["dataset"]
    chosen: list[tuple[str, dict[str, str]]] = []
    for rung in RUNG_ORDER:
        matches = [
            row for row in rows
            if row["dataset"] == dataset and row["label"].startswith(rung)
        ]
        if matches:
            chosen.append((rung, matches[0]))
    if not chosen:
        raise ValueError(f"ablation CSV has no usable rows for {dataset}")
    tpot = [optional_float(row, "tpot_ms_mean") for _, row in chosen]
    mal = [optional_float(row, "mal") for _, row in chosen]
    if any(value is None for value in tpot):
        raise ValueError("ablation TPOT values must be present")
    x = np.arange(len(chosen))
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(3.33, 2.75), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.12},
    )
    values = [float(value) for value in tpot if value is not None]
    colors = ["#6699CC"] * len(chosen)
    if chosen[-1][0] == "A5_cached":
        colors[-1] = "#CC3311"
    top.bar(x, values, width=0.62, color=colors)
    top.set_ylabel("TPOT (ms)")
    top.set_ylim(0, max(values) * 1.18 if max(values) > 0 else 1)
    bottom.plot(x, [value if value is not None else np.nan for value in mal], marker="D", ms=3.6,
                lw=1.1, color="#EE3377")
    bottom.set_ylabel("Accepted / round")
    mal_max = max([value for value in mal if value is not None] + [0.0])
    bottom.set_ylim(0, mal_max * 1.32 if mal_max > 0 else 1)
    bottom.set_xticks(x, [RUNG_LABELS[rung] for rung, _ in chosen], rotation=26,
                        ha="right")
    top.grid(axis="x", visible=False)
    bottom.grid(axis="x", visible=False)
    fig.subplots_adjust(left=0.2, right=0.98, bottom=0.24, top=0.98, hspace=0.12)
    return fig


def plot_breakdown(paths: list[Path], plt, np):
    rows = read_rows(paths[0], {"dataset", "component", "busy_ms_per_round"})
    order = dataset_order(rows)
    components = (
        ("draft", "Draft", "#0077BB"),
        ("verify", "Verify", "#33BBEE"),
        ("cpu_expert", "CPU experts", "#009988"),
        ("metadata_offload", "Metadata", "#EE7733"),
        ("publish", "Publish", "#EE3377"),
        ("prefetch_wait", "Prefetch wait", "#CC3311"),
        ("accept", "Accept", "#BBBBBB"),
    )
    fig, axis = plt.subplots(figsize=(3.33, 2.0))
    width = 0.8 / len(components)
    for index, (key, label, color) in enumerate(components):
        measured: list[tuple[float, float]] = []
        for dataset_index, dataset in enumerate(order):
            matches = [row for row in rows if row["dataset"] == dataset and row["component"] == key]
            value = optional_float(matches[0], "busy_ms_per_round") if matches else None
            if value is not None:
                measured.append(
                    (dataset_index - 0.4 + width * (index + 0.5), value)
                )
        if measured:
            axis.bar(
                [item[0] for item in measured],
                [item[1] for item in measured],
                width=width * 0.92,
                color=color,
                label=label,
            )
    axis.set_xticks(np.arange(len(order)), [DATASET_LABELS.get(item, item) for item in order])
    axis.set_ylabel("Busy time / round (ms)")
    axis.grid(axis="x", visible=False)
    axis.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.2), fontsize=5.4)
    fig.tight_layout()
    return fig


def completed_rows(path: Path, axis_name: str) -> list[dict[str, str]]:
    rows = read_rows(path, {"axis", "kind", "value", "status", "tpot_ms_mean"})
    return [
        row for row in rows
        if row["axis"] == axis_name and row["status"] == "completed"
        and optional_float(row, "tpot_ms_mean") is not None
    ]


def plot_sensitivity(paths: list[Path], plt, np):
    cache = completed_rows(paths[0], "cache")
    k_rows = completed_rows(paths[1], "k")
    if not cache and not k_rows:
        raise ValueError("sensitivity CSVs contain no completed numeric points")
    fig, (left, right) = plt.subplots(1, 2, figsize=(3.75, 2.0))
    cache_points = sorted(
        (100.0 * float(row["value"]), float(row["tpot_ms_mean"])) for row in cache
    )
    if cache_points:
        left.plot([x for x, _ in cache_points], [y for _, y in cache_points],
                  marker="o", ms=3, lw=1.2, color="#0077BB")
    left.set(xlabel="Expert cache ratio (%)", ylabel="TPOT (ms)")
    fixed = sorted(
        (float(row["value"]), float(row["tpot_ms_mean"]))
        for row in k_rows if row["kind"] == "fixed"
    )
    dynamic = [float(row["tpot_ms_mean"]) for row in k_rows if row["kind"] == "dynamic"]
    if fixed:
        right.plot([x for x, _ in fixed], [y for _, y in fixed], marker="o",
                   ms=3, lw=1.2, color="#0077BB", label="Fixed K")
    if dynamic:
        if fixed:
            right.axhline(dynamic[0], linestyle="--", lw=1.1, color="#CC3311",
                          label="Dynamic")
        else:
            right.scatter([0], [dynamic[0]], marker="*", s=55, color="#CC3311",
                          label="Dynamic")
    right.set(xlabel="Draft length K", ylabel="TPOT (ms)")
    if fixed or dynamic:
        right.legend(loc="best")
    left.grid(axis="x", visible=False)
    right.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_overhead(paths: list[Path], plt, np):
    rows = read_rows(
        paths[0],
        {
            "dataset",
            "draft_prefetch_visible_ms_per_round",
            "verify_prefetch_visible_ms_per_round",
            "verify_prefetch_bookkeeping_ms_per_round",
            "background_update_busy_ms_per_round",
        },
    )
    order = dataset_order(rows)
    metrics = (
        ("draft_prefetch_visible_ms_per_round", "Draft visible", "#0077BB"),
        ("verify_prefetch_visible_ms_per_round", "Verify visible", "#33BBEE"),
        ("verify_prefetch_bookkeeping_ms_per_round", "Verify bookkeeping", "#EE7733"),
        ("background_update_busy_ms_per_round", "Background busy", "#009988"),
    )
    fig, axis = plt.subplots(figsize=(3.33, 2.1))
    width = 0.8 / len(metrics)
    for metric_index, (key, label, color) in enumerate(metrics):
        for dataset_index, dataset in enumerate(order):
            row = next(item for item in rows if item["dataset"] == dataset)
            value = optional_float(row, key)
            if value is not None:
                axis.bar(
                    dataset_index - 0.4 + width * (metric_index + 0.5),
                    value,
                    width=width * 0.92,
                    color=color,
                    label=label if dataset_index == 0 else None,
                )
    axis.set_xticks(np.arange(len(order)), [DATASET_LABELS.get(item, item) for item in order])
    axis.set_ylabel("Measured time / round (ms)")
    axis.grid(axis="x", visible=False)
    axis.legend(ncol=2, loc="best")
    fig.tight_layout()
    return fig


def plot_boundary(paths: list[Path], plt, np):
    rows = read_rows(
        paths[0],
        {"prefetch_on_k", "verify_off_k", "verify_delta_ms", "cpu_work_delta_pct"},
    )
    values = [optional_float(row, "verify_delta_ms") for row in rows]
    if any(value is None for value in values):
        raise ValueError("boundary verify deltas must be numeric")
    labels = [f"K{row['prefetch_on_k']} / K{row['verify_off_k']}" for row in rows]
    fig, axis = plt.subplots(figsize=(3.33, 2.0))
    bars = axis.bar(range(len(rows)), [float(value) for value in values if value is not None],
                    color="#CC3311")
    for bar, row in zip(bars, rows):
        work = optional_float(row, "cpu_work_delta_pct")
        if work is not None:
            axis.annotate(f"CPU {work:+.1f}%", (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                          textcoords="offset points", xytext=(0, 3), ha="center", fontsize=5.5)
    axis.set_xticks(range(len(rows)), labels, rotation=25, ha="right")
    axis.set_ylabel("Verify delta (ms)")
    axis.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


PLOTTERS: dict[str, Callable[..., Any]] = {
    "e1": plot_e1,
    "spec": plot_spec,
    "cache": plot_cache,
    "ablation": plot_ablation,
    "breakdown": plot_breakdown,
    "sensitivity": plot_sensitivity,
    "overhead": plot_overhead,
    "boundary": plot_boundary,
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def render(args: argparse.Namespace) -> dict[str, Any]:
    selected = selected_plots(args)
    if not selected:
        raise ValueError("no complete plot input set was found")
    paths = input_paths(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    plt, np = plotting_backend()
    records: list[dict[str, Any]] = []
    skipped: list[dict[str, str]] = []
    for name in selected:
        missing = [path for path in paths[name] if not path.is_file()]
        if missing:
            if args.allow_missing:
                skipped.append({"plot": name, "reason": f"missing inputs: {missing}"})
                continue
            raise FileNotFoundError(f"missing inputs for {name}: {missing}")
        try:
            figure = PLOTTERS[name](paths[name], plt, np)
        except (FileNotFoundError, ValueError) as error:
            if args.allow_missing:
                skipped.append({"plot": name, "reason": str(error)})
                continue
            raise
        outputs = []
        for suffix in ("png", "pdf"):
            output = output_dir / f"{name}.{suffix}"
            figure.savefig(output, bbox_inches="tight", dpi=300)
            if not output.is_file() or output.stat().st_size <= 0:
                raise RuntimeError(f"plot output is missing or empty: {output}")
            outputs.append(
                {"path": str(output), "sha256": sha256(output), "bytes": output.stat().st_size}
            )
        plt.close(figure)
        records.append(
            {
                "plot": name,
                "inputs": [
                    {"path": str(path.resolve()), "sha256": sha256(path)}
                    for path in paths[name]
                ],
                "outputs": outputs,
            }
        )
        print(f"[plot] wrote {name}.png/.pdf", flush=True)
    manifest = {
        "schema_version": 1,
        "output_dir": str(output_dir),
        "plots_requested": selected,
        "plots_written": [record["plot"] for record in records],
        "plots_skipped": skipped,
        "records": records,
    }
    manifest_path = output_dir / "figure_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mechanism-dir", type=Path, default=Path("results/cached/analysis/mechanism"))
    parser.add_argument("--e1-csv", type=Path, default=Path("results/cached/analysis/e1_comparison.csv"))
    parser.add_argument("--ablation-csv", type=Path, default=Path("results/cached/analysis/e1_e5_collected.csv"))
    parser.add_argument("--cache-csv", type=Path, default=Path("results/cached/e6_cache/collected.csv"))
    parser.add_argument("--k-csv", type=Path, default=Path("results/cached/e6_k/collected.csv"))
    parser.add_argument("--overhead-csv", type=Path, default=Path("results/cached/analysis/e7/e7_overhead.csv"))
    parser.add_argument("--boundary-csv", type=Path, default=Path("results/cached/analysis/e7/e7_boundary.csv"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--only", default="auto", help=f"auto or CSV subset of {','.join(PLOT_NAMES)}")
    parser.add_argument("--allow-missing", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = render(args)
    except (FileNotFoundError, RuntimeError, ValueError, csv.Error) as error:
        print(f"[plot] FAILED: {error}")
        return 1
    print(
        f"[plot] completed {len(manifest['plots_written'])} figures; "
        f"output={manifest['output_dir']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
