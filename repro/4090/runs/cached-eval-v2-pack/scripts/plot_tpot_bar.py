#!/usr/bin/env python3
"""Plot grouped bar chart: TPOT / throughput across datasets and methods."""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd

FIG_DIR = Path(__file__).resolve().parent

DATASETS = ["mt_bench", "humaneval", "mmlu_pro"]
DATASET_LABELS = ["MT-Bench", "HumanEval", "MMLU-Pro"]

METHODS = [
    "mixtral_offloading",
    "hybrimoe",
    "ktransformers",
    "MoE-SpAc",
    "ours",
]
METHOD_LABELS = [
    "Mixtral-Offloading",
    "HybriMoE",
    "KTransformers",
    "MoE-SpAc",
    "CACHED",
]
LEGEND_LABELS = [
    "Mixtral-Off.",
    "HybriMoE",
    "KTransformers",
    "MoE-SpAc",
    "CACHED",
]

# Colorblind-friendly palette (Tableau 10 inspired)
COLORS = ["#4E79A7", "#F28E2B", "#59A14F", "#B07AA1", "#E15759"]

SINGLE_COL = {
    "figsize": (3.33, 2.45),
    "bar_width": 0.13,
    "legend_ncol": 5,
    "legend_fontsize": 6.2,
    "label_fontsize": 5.5,
    "legend_below": False,
}

TPOT_TOP_YLIM = (272, 306)
TPOT_BOT_YLIM = (0, 78)

def load_data() -> pd.DataFrame:
    early = pd.read_csv(FIG_DIR / "early-stop.csv")
    hybri = pd.read_csv(FIG_DIR / "hybrimoe+mixtral.csv")
    kt = pd.read_csv(FIG_DIR / "kt.csv")
    spac = pd.read_csv(FIG_DIR / "MoE-SpAc.csv")

    rows = []

    for ds in DATASETS:
        rows.append(
            {
                "dataset": ds,
                "method": "ours",
                "tpot_ms_mean": float(
                    early.loc[early["dataset"] == ds, "tpot_ms_mean"].iloc[0]
                ),
            }
        )

        for baseline in ("mixtral_offloading", "hybrimoe"):
            val = hybri.loc[
                (hybri["baseline"] == baseline) & (hybri["dataset"] == ds),
                "decode_tpot_ms_mean",
            ].iloc[0]
            rows.append({"dataset": ds, "method": baseline, "tpot_ms_mean": float(val)})

        rows.append(
            {
                "dataset": ds,
                "method": "ktransformers",
                "tpot_ms_mean": float(
                    kt.loc[kt["dataset"] == ds, "decode_tpot_ms_mean"].iloc[0]
                ),
            }
        )
        rows.append(
            {
                "dataset": ds,
                "method": "MoE-SpAc",
                "tpot_ms_mean": float(
                    spac.loc[spac["dataset"] == ds, "decode_tpot_ms_mean"].iloc[0]
                ),
            }
        )

    return pd.DataFrame(rows)


def setup_style(*, legend_fontsize: float) -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8.5,
            "axes.labelsize": 8.5,
            "axes.titlesize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": legend_fontsize,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _style_axes(ax: plt.Axes) -> None:
    ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.45, zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def _add_axis_break_marks(ax_top: plt.Axes, ax_bot: plt.Axes) -> None:
    kwargs = dict(color="#333333", clip_on=False, linewidth=0.7, solid_capstyle="butt")
    d = 0.012
    for x0, x1 in ((-d, +d), (1 - d, 1 + d)):
        ax_top.plot((x0, x1), (-0.04, +0.04), transform=ax_top.transAxes, **kwargs)
        ax_bot.plot((x0, x1), (1.03, 0.97), transform=ax_bot.transAxes, **kwargs)


def _grouped_bar_chart(
    df: pd.DataFrame,
    value_col: str,
    ylabel: str,
    ylim: float,
    label_fn,
    label_min: float,
    stem: str,
    *,
    figsize: tuple[float, float],
    bar_width: float,
    legend_ncol: int,
    legend_fontsize: float,
    label_fontsize: float,
    legend_below: bool,
    show_value_labels: bool = True,
) -> None:
    setup_style(legend_fontsize=legend_fontsize)

    n_datasets = len(DATASETS)
    n_methods = len(METHODS)
    x = np.arange(n_datasets)
    offsets = (np.arange(n_methods) - (n_methods - 1) / 2) * bar_width

    fig, ax = plt.subplots(figsize=figsize)

    for i, color in enumerate(COLORS):
        values = [
            df.loc[(df["dataset"] == ds) & (df["method"] == METHODS[i]), value_col].iloc[0]
            for ds in DATASETS
        ]
        bars = ax.bar(
            x + offsets[i],
            values,
            bar_width,
            label=LEGEND_LABELS[i],
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        if show_value_labels:
            for bar, val in zip(bars, values):
                if val >= label_min:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + ylim * 0.012,
                        label_fn(val),
                        ha="center",
                        va="bottom",
                        fontsize=label_fontsize,
                        color="#444444",
                    )

    ax.set_xlabel("Dataset")
    ax.set_ylabel(ylabel)
    ax.set_xticks(x)
    ax.set_xticklabels(DATASET_LABELS)
    ax.set_ylim(0, ylim)
    _style_axes(ax)

    legend_kwargs = dict(
        ncol=legend_ncol,
        frameon=False,
        columnspacing=0.7,
        handlelength=1.0,
        handletextpad=0.35,
        borderpad=0.2,
    )
    if legend_below:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            **legend_kwargs,
        )
        fig.subplots_adjust(top=0.96, bottom=0.26, left=0.16, right=0.98)
    else:
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            **legend_kwargs,
        )
        fig.subplots_adjust(top=0.78, bottom=0.18, left=0.16, right=0.98)

    pdf_path = FIG_DIR / f"{stem}.pdf"
    png_path = FIG_DIR / f"{stem}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    print("\nData used:")
    pivot = df.pivot(index="dataset", columns="method", values=value_col)
    pivot = pivot.reindex(index=DATASETS, columns=METHODS)
    pivot.columns = METHOD_LABELS
    print(pivot.to_string(float_format=lambda x: f"{x:.2f}"))


def plot_tpot_bar(df: pd.DataFrame) -> None:
    setup_style(legend_fontsize=SINGLE_COL["legend_fontsize"])

    bar_width = SINGLE_COL["bar_width"]
    label_fontsize = SINGLE_COL["label_fontsize"]
    n_datasets = len(DATASETS)
    x = np.arange(n_datasets)
    offsets = (np.arange(len(METHODS)) - (len(METHODS) - 1) / 2) * bar_width

    fig, (ax_top, ax_bot) = plt.subplots(
        2,
        1,
        figsize=(3.33, 2.65),
        sharex=True,
        gridspec_kw={"height_ratios": [0.85, 2.15], "hspace": 0.04},
    )

    bar_artists = []
    for i, color in enumerate(COLORS):
        values = [
            df.loc[(df["dataset"] == ds) & (df["method"] == METHODS[i]), "tpot_ms_mean"].iloc[
                0
            ]
            for ds in DATASETS
        ]
        bars_top = ax_top.bar(
            x + offsets[i],
            values,
            bar_width,
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        bars_bot = ax_bot.bar(
            x + offsets[i],
            values,
            bar_width,
            label=LEGEND_LABELS[i],
            color=color,
            edgecolor="white",
            linewidth=0.5,
            zorder=3,
        )
        bar_artists.append((bars_top, bars_bot, values))

    ax_top.set_ylim(*TPOT_TOP_YLIM)
    ax_bot.set_ylim(*TPOT_BOT_YLIM)

    bot_span = TPOT_BOT_YLIM[1] - TPOT_BOT_YLIM[0]
    top_span = TPOT_TOP_YLIM[1] - TPOT_TOP_YLIM[0]
    for bars_top, bars_bot, values in bar_artists:
        for bar_top, bar_bot, val in zip(bars_top, bars_bot, values):
            if val >= TPOT_TOP_YLIM[0]:
                ax_top.text(
                    bar_top.get_x() + bar_top.get_width() / 2,
                    val + top_span * 0.03,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=label_fontsize,
                    color="#444444",
                )
            elif val >= 30:
                ax_bot.text(
                    bar_bot.get_x() + bar_bot.get_width() / 2,
                    val + bot_span * 0.025,
                    f"{val:.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=label_fontsize,
                    color="#444444",
                )

    ax_top.spines["bottom"].set_visible(False)
    ax_bot.spines["top"].set_visible(False)
    ax_top.tick_params(axis="x", which="both", length=0, labelbottom=False)
    ax_top.tick_params(axis="y", labelsize=7.5)
    ax_bot.tick_params(axis="y", labelsize=7.5)

    _style_axes(ax_top)
    _style_axes(ax_bot)
    _add_axis_break_marks(ax_top, ax_bot)

    ax_bot.set_xticks(x)
    ax_bot.set_xticklabels(DATASET_LABELS)
    ax_bot.set_xlabel("Dataset")
    fig.supylabel("TPOT (ms)", x=0.02, y=0.52, fontsize=8.5)

    ax_bot.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=SINGLE_COL["legend_ncol"],
        frameon=False,
        columnspacing=0.65,
        handlelength=1.0,
        handletextpad=0.3,
        borderpad=0.15,
    )

    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.17, right=0.98, hspace=0.04)

    pdf_path = FIG_DIR / "tpot_bar.pdf"
    png_path = FIG_DIR / "tpot_bar.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path)
    plt.close(fig)

    print(f"Saved: {pdf_path}")
    print(f"Saved: {png_path}")
    print("\nData used:")
    pivot = df.pivot(index="dataset", columns="method", values="tpot_ms_mean")
    pivot = pivot.reindex(index=DATASETS, columns=METHODS)
    pivot.columns = METHOD_LABELS
    print(pivot.to_string(float_format=lambda x: f"{x:.2f}"))


def plot_tokens_per_sec_bar(df: pd.DataFrame) -> None:
    df = df.copy()
    df["tokens_per_sec"] = 1000.0 / df["tpot_ms_mean"]

    _grouped_bar_chart(
        df=df,
        value_col="tokens_per_sec",
        ylabel="Decode throughput (tokens/s)",
        ylim=35,
        label_fn=lambda v: f"{v:.1f}",
        label_min=0,
        stem="tps_bar",
        show_value_labels=True,
        **SINGLE_COL,
    )


if __name__ == "__main__":
    data = load_data()
    plot_tpot_bar(data)
    print()
    plot_tokens_per_sec_bar(data)
