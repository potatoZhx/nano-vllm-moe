#!/usr/bin/env python3
"""Generate CACHED evaluation figures (conference style, ARS visualization
standards: Tol colorblind-safe palette, shape+color coding, no dual y-axes,
spine-free axes, subtle grid, 7-8pt type hierarchy, PDF+PNG at 300 dpi).

Outputs to BOTH the paper repo (figs/, for LaTeX) and the engine repo
(results/figures/, PNG for the experiment report):
  spec_progress.pdf  - E2: per-position acceptance | selected-K distribution
  cache_behavior.pdf - E3: updater coverage + CPU-routed fraction
  ablation.pdf       - E5: cumulative ladder, TPOT (top) + MAL (bottom)
  breakdown.pdf      - E4: per-round component busy times (overlap-aware)
  sensitivity.pdf    - E6: cache-ratio (left) + fixed-K vs dynamic (right)

Usage:
  python figs/plot_eval_figs.py --repo /home/linke/nano-vllm-moe [--only spec,cache,ablation,breakdown,sens]

Inputs (produced by the engine repo scripts):
  results/mechanism_analysis/{e2_*,e3_*,e4_*}.csv
  results/ablation_ladder/collected.csv
  results/sensitivity_cache/collected.csv  results/sensitivity_k/collected.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent

# ---- style ----------------------------------------------------------------
mpl.rcParams.update({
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
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "axes.grid": True,
    "grid.color": "#BBBBBB",
    "grid.alpha": 0.28,
    "grid.linewidth": 0.4,
    "grid.linestyle": "--",
    "legend.frameon": False,
    "pdf.fonttype": 42,
})

# Tol bright palette (colorblind-safe), shapes double-encode groups.
DATASETS = ["mt_bench", "humaneval", "mmlu_pro"]
DATASET_LABELS = {"mt_bench": "MT-Bench", "humaneval": "HumanEval", "mmlu_pro": "MMLU-Pro"}
DATASET_COLOR = {"mt_bench": "#0077BB", "humaneval": "#EE7733", "mmlu_pro": "#009988"}
DATASET_MARKER = {"mt_bench": "o", "humaneval": "s", "mmlu_pro": "^"}
ACCENT = "#CC3311"      # CACHED / dynamic reference
NEUTRAL = "#BBBBBB"

W1 = 3.33               # single-column width (inches)


def save(fig, name, outdirs):
    for d in outdirs:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight", dpi=300)
        fig.savefig(d / f"{name}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[fig] wrote {name}.pdf/.png")


def annotate_bars(ax, rects, fmt="{:.1f}", dy_frac=0.012, fontsize=5.6, color="#333333"):
    top = ax.get_ylim()[1]
    for r in rects:
        h = r.get_height()
        ax.text(r.get_x() + r.get_width() / 2, h + top * dy_frac, fmt.format(h),
                ha="center", va="bottom", fontsize=fontsize, color=color)


# ---- E2: speculative progress ---------------------------------------------
def plot_spec_progress(mech: Path, outdirs):
    alpha = pd.read_csv(mech / "e2_spec_progress.csv")
    kdist = pd.read_csv(mech / "e2_k_dist.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W1 + 0.35, 2.15))
    for ds in DATASETS:
        sub = alpha[alpha["dataset"] == ds].sort_values("position")
        ax1.plot(sub["position"], sub["alpha"],
                 marker=DATASET_MARKER[ds], ms=2.8, lw=1.1,
                 color=DATASET_COLOR[ds], label=DATASET_LABELS[ds])
        subk = kdist[kdist["dataset"] == ds].sort_values("k")
        off = 0.25 * (DATASETS.index(ds) - 1)
        ax2.bar(subk["k"] + off, subk["frac_rounds_pct"], width=0.24,
                color=DATASET_COLOR[ds],
                hatch={0: "", 1: "//", 2: "xx"}[DATASETS.index(ds)],
                edgecolor="white", linewidth=0.3,
                label=DATASET_LABELS[ds])
    ax1.set_xlabel(r"Draft position $i$")
    ax1.set_ylabel(r"Conditional acceptance $\hat{\alpha}_i$")
    ax1.set_xticks([1, 2, 4, 6, 8])
    ax1.set_ylim(0, 1.0)
    ax2.set_xlabel(r"Selected draft length $K$")
    ax2.set_ylabel("Rounds (%)")
    ax2.set_xticks([1, 2, 4, 6, 8, 10, 12])
    ax2.grid(axis="x", visible=False)
    ax1.grid(axis="x", visible=False)
    fig.legend(*ax1.get_legend_handles_labels(), ncol=3, loc="upper center",
               bbox_to_anchor=(0.5, 1.04), columnspacing=1.0, handlelength=1.4)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    save(fig, "spec_progress", outdirs)


# ---- E3: cache behavior ----------------------------------------------------
def plot_cache_behavior(mech: Path, outdirs):
    cb = pd.read_csv(mech / "e3_cache_behavior.csv").set_index("dataset")
    order = [d for d in DATASETS if d in cb.index]
    x = np.arange(len(order))
    fig, ax = plt.subplots(figsize=(W1, 1.95))
    hit = ax.bar(x - 0.21, 100 * cb.loc[order, "verify_hit_rate"], width=0.4,
                 color="#0077BB", label="Updater coverage (pre-transfer)")
    cpu = ax.bar(x + 0.21, 100 * cb.loc[order, "cpu_routed_frac"], width=0.4,
                 color="#EE7733", hatch="//", edgecolor="white", linewidth=0.4,
                 label="CPU-routed fraction")
    annotate_bars(ax, hit, "{:.0f}")
    annotate_bars(ax, cpu, "{:.0f}")
    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS[d] for d in order])
    ax.set_ylabel("Share of routes (%)")
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.grid(axis="x", visible=False)
    ax.legend(loc="lower right", bbox_to_anchor=(1.0, -0.02))
    fig.tight_layout()
    save(fig, "cache_behavior", outdirs)


# ---- E5: cumulative ablation ladder ----------------------------------------
RUNG_ORDER = ["A0_offload", "A1_draft", "A2_reroute", "A3_updater", "A4_adaptk", "A5_cached"]
RUNG_LABELS = ["Offload", "+Draft", "+Reroute", "+Updater", "+AdaptK", "CACHED"]


def plot_ablation(collected: Path, outdirs, dataset="mmlu_pro"):
    df = pd.read_csv(collected)
    df = df[df["dataset"] == dataset].set_index("label")
    rungs, labels = [], []
    for r, rlabel in zip(RUNG_ORDER, RUNG_LABELS):
        match = [idx for idx in df.index if str(idx).startswith(r)]
        if match:
            rungs.append(match[0])
            labels.append(rlabel)
    tpot = [float(df.loc[r, "tpot_ms_mean"]) for r in rungs]
    mal = [float(df.loc[r, "mal"]) for r in rungs]
    x = np.arange(len(rungs))

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(W1, 2.75), sharex=True,
        gridspec_kw={"height_ratios": [2.1, 1.0], "hspace": 0.12})
    colors = [mpl.colors.to_hex(c) for c in
              plt.cm.Blues(np.linspace(0.42, 0.78, len(rungs)))]
    colors[-1] = ACCENT
    rects = ax1.bar(x, tpot, width=0.62, color=colors, edgecolor="white", linewidth=0.4)
    annotate_bars(ax1, rects, "{:.1f}")
    ax1.set_ylabel("TPOT (ms)")
    ax1.set_ylim(0, max(tpot) * 1.14)
    ax1.grid(axis="x", visible=False)
    speedups = [f"{tpot[0] / t:.2f}x" for t in tpot]
    for xi, s in zip(x, speedups):
        ax1.text(xi, 3.0, s, ha="center", fontsize=5.2, color="#555555")

    ax2.plot(x, mal, marker="D", ms=3.6, lw=1.1, color="#EE3377")
    for xi, v in zip(x, mal):
        ax2.annotate(f"{v:.1f}", (xi, v), textcoords="offset points",
                     xytext=(0, 4.5), ha="center", fontsize=5.6, color="#333333")
    ax2.set_ylabel("Accepted\nper round", fontsize=6.8)
    ax2.set_ylim(0, max(mal) * 1.32)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=26, ha="right", fontsize=6.3)
    ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "ablation", outdirs)


# ---- E4: per-round component busy times ------------------------------------
E4_COMPONENTS = [
    ("draft", "Draft compute", "#0077BB"),
    ("verify", "Verify compute", "#33BBEE"),
    ("cpu_expert", "CPU experts", "#009988"),
    ("metadata_offload", "Metadata offload", "#EE7733"),
    ("publish", "Cache publish", "#EE3377"),
    ("prefetch_wait", "Prefetch wait", "#CC3311"),
    ("accept", "Accept/correct", "#BBBBBB"),
]


def plot_breakdown(mech: Path, outdirs):
    df = pd.read_csv(mech / "e4_latency_breakdown.csv")
    order = [d for d in DATASETS if d in set(df["dataset"])]
    fig, ax = plt.subplots(figsize=(W1, 2.0))
    n_comp = len(E4_COMPONENTS)
    width = 0.8 / n_comp
    for j, (key, label, color) in enumerate(E4_COMPONENTS):
        vals = []
        for ds in order:
            row = df[(df["dataset"] == ds) & (df["component"] == key)]
            vals.append(float(row["ms_per_round"].iloc[0]) if len(row) else 0.0)
        pos = np.arange(len(order)) - 0.4 + width * (j + 0.5)
        ax.bar(pos, vals, width=width * 0.92, color=color, label=label)
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels([DATASET_LABELS[d] for d in order])
    ax.set_ylabel("Busy time / round (ms)")
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.19),
              columnspacing=0.7, handlelength=1.1, fontsize=5.4)
    fig.tight_layout()
    save(fig, "breakdown", outdirs)


# ---- E6: sensitivity --------------------------------------------------------
def plot_sensitivity(cache_csv: Path, k_csv: Path, outdirs):
    has_k = k_csv.exists()
    if has_k:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W1 + 0.4, 2.0))
    else:
        fig, ax1 = plt.subplots(figsize=(W1, 2.0))
        ax2 = None

    cache = pd.read_csv(cache_csv)
    cache = cache[cache["dataset"] == "mmlu_pro"].copy()
    ratio = cache["label"].str.extract(r"ratio(\d+p\d+)", expand=False)
    cache["ratio_pct"] = 100 * ratio.str.replace("p", ".").astype(float)
    cache = cache.sort_values("ratio_pct")
    ax1.plot(cache["ratio_pct"], cache["tpot_ms_mean"], marker="o", ms=3,
             lw=1.2, color="#0077BB")
    for _, row in cache.iterrows():
        ax1.annotate(f"{row['tpot_ms_mean']:.1f}",
                     (row["ratio_pct"], row["tpot_ms_mean"]),
                     textcoords="offset points", xytext=(0, 4),
                     ha="center", fontsize=5.6, color="#333333")
    ax1.set_xlabel("Expert cache ratio (%)")
    ax1.set_ylabel("TPOT (ms)")
    ax1.set_xticks([12.5, 18.75, 25, 31.25, 37.5, 43.75])
    ax1.set_xticklabels(["12.5", "18.8", "25", "31.2", "37.5", "43.8"])

    if ax2 is not None:
        kdf = pd.read_csv(k_csv)
        kdf = kdf[kdf["dataset"] == "mmlu_pro"].copy()
        # Labels are directory names like k12_r0 / k0_dynamic.
        kdf["k"] = kdf["label"].str.extract(r"k(\d+)").iloc[:, 0].astype(float)
        kdf = kdf.sort_values("k")
        fixed = kdf[kdf["k"] > 0]
        ax2.plot(fixed["k"], fixed["tpot_ms_mean"], marker="o", ms=3, lw=1.2,
                 color="#0077BB", label="Fixed $K$")
        dyn = kdf[kdf["k"] == 0]
        if len(dyn):
            ax2.scatter([0.35], dyn["tpot_ms_mean"], marker="*", s=55, color=ACCENT,
                        zorder=5, label="Dynamic (full)")
            ax2.annotate(f"{dyn['tpot_ms_mean'].iloc[0]:.1f}",
                         (0.35, dyn["tpot_ms_mean"].iloc[0]),
                         textcoords="offset points", xytext=(4, 3), fontsize=5.6,
                         color=ACCENT)
        ax2.set_xlabel("Draft length $K$")
        ax2.set_ylabel("TPOT (ms)")
        ax2.set_xticks([2, 4, 6, 8, 10, 12])
        ax2.legend(loc="best")
        axes = (ax1, ax2)
    else:
        axes = (ax1,)
    for ax in axes:
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "sensitivity", outdirs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("/home/linke/nano-vllm-moe"))
    parser.add_argument("--only", type=str,
                        default="spec,cache,ablation,breakdown")
    args = parser.parse_args()
    wanted = set(args.only.split(","))
    mech = args.repo / "results" / "mechanism_analysis"
    outdirs = [FIG_DIR, args.repo / "results" / "figures"]

    if "spec" in wanted:
        plot_spec_progress(mech, outdirs)
    if "cache" in wanted:
        plot_cache_behavior(mech, outdirs)
    if "ablation" in wanted:
        plot_ablation(args.repo / "results" / "ablation_ladder" / "collected.csv", outdirs)
    if "breakdown" in wanted:
        plot_breakdown(mech, outdirs)
    if "sens" in wanted:
        plot_sensitivity(args.repo / "results" / "sensitivity_cache" / "collected.csv",
                         args.repo / "results" / "sensitivity_k" / "collected.csv",
                         outdirs)


if __name__ == "__main__":
    main()
