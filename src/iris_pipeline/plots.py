"""Generate publication-quality matplotlib figures from processed Iris outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import pandas as pd

SPECIES_COLORS: dict[str, str] = {
    "setosa": "#ac0e31",      # Spengergasse crimson
    "versicolor": "#2b5c8f",  # Slate blue
    "virginica": "#2e7d6f",   # Deep teal
}


def plot_petal_scatter_and_area(df: pd.DataFrame, output_path: Path) -> Path:
    """Create a two-panel figure: petal scatter with centroids + petal area boxplots."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_scatter, ax_box) = plt.subplots(
        1, 2, figsize=(10.0, 4.0), dpi=300, constrained_layout=True
    )

    for species, group in df.groupby("species", observed=True):
        color = SPECIES_COLORS.get(str(species), "#555555")
        ax_scatter.scatter(
            group["petal_length_cm"],
            group["petal_width_cm"],
            label=f"Iris {species} (n={len(group)})",
            color=color,
            alpha=0.72,
            edgecolors="white",
            linewidth=0.4,
            s=36,
        )
        ax_scatter.scatter(
            group["petal_length_cm"].mean(),
            group["petal_width_cm"].mean(),
            color=color,
            marker="X",
            s=110,
            edgecolors="#111111",
            linewidth=0.8,
            zorder=5,
        )

    ax_scatter.set_title(
        "Petal Dimensions by Species (X = Centroid)", fontsize=10, fontweight="bold"
    )
    ax_scatter.set_xlabel("Petal length (cm)", fontsize=9)
    ax_scatter.set_ylabel("Petal width (cm)", fontsize=9)
    ax_scatter.grid(True, linestyle="--", alpha=0.35)
    ax_scatter.legend(frameon=True, fontsize=8, loc="upper left")

    order = ["setosa", "versicolor", "virginica"]
    box_data = [df.loc[df["species"] == sp, "petal_area_cm2"].to_numpy() for sp in order]
    bp = ax_box.boxplot(
        box_data,
        tick_labels=[f"Iris\n{sp}" for sp in order],
        patch_artist=True,
        widths=0.52,
        medianprops={"color": "#111111", "linewidth": 1.4},
    )
    for patch, sp in zip(bp["boxes"], order):
        patch.set_facecolor(SPECIES_COLORS[sp])
        patch.set_alpha(0.72)

    ax_box.set_title("Engineered Petal Area Distribution", fontsize=10, fontweight="bold")
    ax_box.set_ylabel("Petal area (cm²)", fontsize=9)
    ax_box.grid(True, axis="y", linestyle="--", alpha=0.35)

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_vectorization_benchmark(bench_df: pd.DataFrame, output_path: Path) -> Path:
    """Create a horizontal bar chart (log scale) comparing pandas execution styles."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8.2, 3.0), dpi=300, constrained_layout=True)

    ordered = bench_df.sort_values("best_ms", ascending=True)
    colors = ["#2e7d6f", "#2b5c8f", "#ac0e31"]
    bars = ax.barh(
        ordered["method"], ordered["best_ms"], color=colors[: len(ordered)], height=0.55
    )

    ax.set_xscale("log")
    rows = int(ordered["rows"].iloc[0])
    ax.set_title(
        f"Execution Time on {rows:,} Rows (Lower Is Better, Log Scale)",
        fontsize=10,
        fontweight="bold",
    )
    ax.set_xlabel("Best runtime across 3 runs (milliseconds, log scale)", fontsize=9)
    ax.grid(True, axis="x", which="both", linestyle="--", alpha=0.35)
    ax.set_xlim(left=ordered["best_ms"].min() * 0.4, right=ordered["best_ms"].max() * 80)

    for bar, (_, row) in zip(bars, ordered.iterrows()):
        ms = row["best_ms"]
        mult = row["slowdown_vs_vectorized"]
        label = (
            f" {ms:,.2f} ms ({mult:,.0f}x)"
            if mult > 1.0
            else f" {ms:.3f} ms (1x baseline)"
        )
        ax.text(
            bar.get_width() * 1.18,
            bar.get_y() + bar.get_height() / 2,
            label,
            va="center",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#222222",
        )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_pandas_architecture(output_path: Path) -> Path:
    """Render a clean architectural overview of pandas data structures and backends."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9.5, 4.3), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.7)
    ax.axis("off")

    def box(
        x: float,
        y: float,
        w: float,
        h: float,
        title: str,
        body: str,
        facecolor: str,
        edgecolor: str,
        title_color: str = "#1a1a1a",
    ) -> None:
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=facecolor,
            edgecolor=edgecolor,
            linewidth=1.5,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.14,
            title,
            ha="center",
            va="top",
            fontsize=9.5,
            fontweight="bold",
            color=title_color,
        )
        ax.text(
            x + w / 2,
            y + (h - 0.34) / 2,
            body,
            ha="center",
            va="center",
            fontsize=8.1,
            color="#333333",
            linespacing=1.35,
        )

    box(
        0.3,
        3.62,
        9.4,
        0.88,
        "High-Level Tabular API (Python)",
        "I/O (CSV, Parquet, SQL)   |   Cleaning & Indexing (.loc, .query)   |   Split-Apply-Combine (groupby)   |   Joins (merge)",
        facecolor="#fdf2f4",
        edgecolor="#ac0e31",
        title_color="#ac0e31",
    )

    box(
        0.3,
        1.92,
        2.9,
        1.28,
        "Index",
        "Immutable axis labels\nFast hash lookup & alignment\n(RangeIndex, DatetimeIndex,\nMultiIndex)",
        facecolor="#f2f6fa",
        edgecolor="#2b5c8f",
        title_color="#2b5c8f",
    )
    box(
        3.55,
        1.92,
        2.9,
        1.28,
        "Series (1D)",
        "Single typed column\nIndex + 1D data buffer\nVectorized arithmetic &\nmissing-value propagation",
        facecolor="#f2f6fa",
        edgecolor="#2b5c8f",
        title_color="#2b5c8f",
    )
    box(
        6.80,
        1.92,
        2.9,
        1.28,
        "DataFrame (2D)",
        "Dict-like collection of Series\nShared row Index + Columns\nHeterogeneous column dtypes\nCopy-on-Write (pandas 3.0+)",
        facecolor="#f2f6fa",
        edgecolor="#2b5c8f",
        title_color="#2b5c8f",
    )

    box(
        0.3,
        0.22,
        4.45,
        1.26,
        "NumPy & Cython Compute Layer",
        "Contiguous C arrays (float64, int64, bool)\nSIMD/C-speed elementwise math & aggregations\nZero Python-loop overhead per element",
        facecolor="#f1f8f6",
        edgecolor="#2e7d6f",
        title_color="#2e7d6f",
    )
    box(
        5.25,
        0.22,
        4.45,
        1.26,
        "Apache Arrow / PyArrow Backend",
        "Columnar memory layout & zero-copy interchange\nDedicated str dtype (default in pandas 3.0+)\nNullable dtypes & fast Parquet I/O",
        facecolor="#f1f8f6",
        edgecolor="#2e7d6f",
        title_color="#2e7d6f",
    )

    arrow_kw = dict(arrowstyle="-|>", color="#555555", lw=1.3, mutation_scale=12)
    for cx in (1.75, 5.0, 8.25):
        ax.annotate("", xy=(cx, 3.26), xytext=(cx, 3.56), arrowprops=arrow_kw)
    ax.annotate("", xy=(2.50, 1.54), xytext=(2.50, 1.86), arrowprops=arrow_kw)
    ax.annotate("", xy=(4.15, 1.54), xytext=(4.70, 1.86), arrowprops=arrow_kw)
    ax.annotate("", xy=(5.85, 1.54), xytext=(5.30, 1.86), arrowprops=arrow_kw)
    ax.annotate("", xy=(7.50, 1.54), xytext=(7.50, 1.86), arrowprops=arrow_kw)

    ax.annotate(
        "",
        xy=(3.48, 2.56),
        xytext=(3.26, 2.56),
        arrowprops=dict(arrowstyle="-|>", color="#2b5c8f", lw=1.2, mutation_scale=10),
    )
    ax.annotate(
        "",
        xy=(6.73, 2.56),
        xytext=(6.51, 2.56),
        arrowprops=dict(arrowstyle="-|>", color="#2b5c8f", lw=1.2, mutation_scale=10),
    )

    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output_path
