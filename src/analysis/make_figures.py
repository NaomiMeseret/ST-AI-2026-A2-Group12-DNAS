"""Generate SVG plots for Figure 3 (HV convergence) and Figure 4 (final HV boxplots)."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

VARIANTS: tuple[str, ...] = ("main", "mutation_off")
VARIANT_LABELS: dict[str, str] = {
    "main": "Main (with mutation)",
    "mutation_off": "Mutation-Off (no mutation)",
}
VARIANT_TICK_LABELS: dict[str, str] = {
    "main": "Main\n(n=30, with mutation)",
    "mutation_off": "Mutation-Off\n(n=30, no mutation)",
}
VARIANT_COLORS: dict[str, str] = {
    "main": "#1f77b4",
    "mutation_off": "#d95f02",
}


def plot_figure3_convergence(
    gen_summary_csv: Path,
    out_svg: Path,
    band: str = "iqr",
) -> Path:
    """Plot per-generation HV fraction convergence (median + band) zoomed to active range."""
    df = pd.read_csv(gen_summary_csv)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "svg.fonttype": "path",
        }
    )

    fig, ax = plt.subplots(figsize=(7.4, 4.8))

    for variant in VARIANTS:
        sub = df[df["variant"] == variant].sort_values("generation")
        if sub.empty:
            continue

        gens = sub["generation"].to_numpy()
        med = sub["median"].to_numpy(dtype=float)

        if band == "ci95" and {"ci95_low", "ci95_high"}.issubset(sub.columns):
            low = sub["ci95_low"].to_numpy(dtype=float)
            high = sub["ci95_high"].to_numpy(dtype=float)
            band_label = "95% bootstrap CI"
        else:
            low = sub["q1"].to_numpy(dtype=float)
            high = sub["q3"].to_numpy(dtype=float)
            band_label = "Middle 50% (IQR)"

        color = VARIANT_COLORS.get(variant, None)
        label = VARIANT_LABELS.get(variant, variant)

        ax.plot(
            gens,
            med,
            marker="o",
            markersize=4,
            linewidth=2.2,
            color=color,
            label=f"{label} — Median",
        )
        ax.fill_between(
            gens,
            low,
            high,
            color=color,
            alpha=0.22,
            label=f"{label} — {band_label}",
        )

    ax.set_title("HV Fraction Over Generations")
    ax.set_xlabel("Generation (step)")
    ax.set_ylabel("HV Fraction (HV_run / HV_exact)")
    ax.set_ylim(0.968, 1.0005)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True)

    fig.tight_layout()
    fig.savefig(out_svg, format="svg")
    plt.close(fig)
    return out_svg


def plot_figure4_boxplots(
    final_hv_csv: Path,
    out_svg: Path,
) -> Path:
    """Plot boxplots comparing final HV fraction across variants zoomed to active range."""
    df = pd.read_csv(final_hv_csv)
    out_svg.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.5,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "svg.fonttype": "path",
        }
    )

    data_by_variant: list[np.ndarray] = []
    tick_labels: list[str] = []
    colors: list[str] = []

    for variant in VARIANTS:
        vals = (
            df[df["variant"] == variant]["final_hv_fraction"]
            .dropna()
            .to_numpy(dtype=float)
        )
        data_by_variant.append(vals)
        tick_labels.append(VARIANT_TICK_LABELS.get(variant, f"{variant}\n(n={len(vals)})"))
        colors.append(VARIANT_COLORS.get(variant, "#4c72b0"))

    fig, ax = plt.subplots(figsize=(6.6, 4.8))

    box = ax.boxplot(
        data_by_variant,
        labels=tick_labels,
        patch_artist=True,
        widths=0.45,
        showfliers=True,
        medianprops={"color": "#111111", "linewidth": 2.2},
        whiskerprops={"color": "#222222", "linewidth": 1.4},
        capprops={"color": "#222222", "linewidth": 1.4},
        flierprops={"marker": "o", "markersize": 5, "alpha": 0.6},
    )

    for patch, color in zip(box["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.38)
        patch.set_edgecolor(color)
        patch.set_linewidth(1.8)

    rng = np.random.default_rng(42)
    for idx, (vals, color) in enumerate(zip(data_by_variant, colors), start=1):
        if len(vals) > 0:
            jitter = rng.uniform(-0.08, 0.08, size=len(vals))
            ax.scatter(
                np.full(len(vals), idx, dtype=float) + jitter,
                vals,
                color=color,
                alpha=0.82,
                s=28,
                edgecolors="white",
                linewidths=0.5,
                zorder=4,
            )

    ax.set_title("Final HV Fraction Across 30 Seeds")
    ax.set_ylabel("Final HV Fraction (HV_run / HV_exact)")
    ax.set_ylim(0.9895, 1.0005)
    ax.grid(True, axis="y", linestyle="--", linewidth=0.6, alpha=0.5)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_svg, format="svg")
    plt.close(fig)
    return out_svg


def generate_figures(
    processed_dir: Path,
    figures_dir: Path,
    band: str = "iqr",
) -> tuple[Path, Path]:
    """Generate both Figure 3 and Figure 4 SVGs from processed analysis CSVs."""
    fig3_path = plot_figure3_convergence(
        gen_summary_csv=processed_dir / "generation_hv_summary.csv",
        out_svg=figures_dir / "fig3_hv_convergence.svg",
        band=band,
    )
    fig4_path = plot_figure4_boxplots(
        final_hv_csv=processed_dir / "final_hv_fractions.csv",
        out_svg=figures_dir / "fig4_hv_boxplots.svg",
    )
    return fig3_path, fig4_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Figure 3 and Figure 4 SVG plots from processed HV results."
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("results/processed"),
        help="Directory containing generation_hv_summary.csv and final_hv_fractions.csv.",
    )
    parser.add_argument(
        "--figures-dir",
        type=Path,
        default=Path("results/figures"),
        help="Output directory for generated .svg files.",
    )
    parser.add_argument(
        "--band",
        choices=("iqr", "ci95"),
        default="iqr",
        help="Shaded band on Figure 3 convergence plot (default: iqr).",
    )
    args = parser.parse_args()

    fig3, fig4 = generate_figures(
        processed_dir=args.processed_dir,
        figures_dir=args.figures_dir,
        band=args.band,
    )
    print(f"Wrote {fig3}")
    print(f"Wrote {fig4}")


if __name__ == "__main__":
    main()