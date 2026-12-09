#!/usr/bin/env python3
"""
Canonical 2-Panel Figure 2 Generator (Llama-3.1-8B FP16, matched alpha = 15):
- Panel (a): Happy -> Computer (alpha = 15)
- Panel (b): Brain -> Symphony Cap-A (alpha = 15)
Uses the unified 7-state Gemma-4 palette and axis styling from Figure 6.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from plot_fig6_70b import (
    STATE_COLORS,
    STATE_ORDER,
    _set_grid_axes,
    load_phenotype_grid,
)


def generate_figure2_2panel(
    csv_a: str,
    csv_b: str,
    out_prefix: str,
    paper_png: str | None = None,
) -> None:
    """Render Figure 2 (2-panel phenotype comparison at alpha=15) PNG and PDF."""
    panels = [
        (csv_a, r"(a) Happy $\rightarrow$ Computer ($\alpha = 15$)"),
        (csv_b, r"(b) Brain $\rightarrow$ Symphony ($\alpha = 15$)"),
    ]

    cmap_p = ListedColormap([STATE_COLORS[s] for s in STATE_ORDER])
    bounds_p = np.arange(-0.5, len(STATE_ORDER) + 0.5, 1.0)
    norm_p = BoundaryNorm(bounds_p, cmap_p.N)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(13.6, 4.25), dpi=300)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.11)

    axes = []
    for idx, (csv_path, caption_label) in enumerate(panels):
        mus, sigmas, grid = load_phenotype_grid(csv_path)
        d_mu = (mus[1] - mus[0]) / 2.0
        d_sig = (sigmas[1] - sigmas[0]) / 2.0
        extent = [mus[0] - d_mu, mus[-1] + d_mu, sigmas[0] - d_sig, sigmas[-1] + d_sig]

        ax = fig.add_subplot(gs[0, idx], sharey=axes[0] if idx > 0 else None)
        axes.append(ax)
        ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap=cmap_p,
            norm=norm_p,
            interpolation="nearest",
        )
        _set_grid_axes(ax, show_ylabel=(idx == 0))
        if idx > 0:
            plt.setp(ax.get_yticklabels(), visible=False)

        ax.text(
            0.5,
            -0.21,
            caption_label,
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=11.8,
            fontweight="bold",
        )

    state_handles = [mpatches.Patch(color=STATE_COLORS[s], label=s) for s in STATE_ORDER]
    axes[-1].legend(
        handles=state_handles,
        title="State",
        title_fontsize=10,
        loc="center left",
        bbox_to_anchor=(1.03, 0.5),
        fontsize=9.5,
        framealpha=0.95,
        handlelength=1.15,
        borderpad=0.45,
    )

    plt.subplots_adjust(bottom=0.22, right=0.92)
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"
    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved 2-panel Figure 2 to {png_path} / {pdf_path}")

    if paper_png:
        Path(paper_png).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, paper_png)
        print(f"Copied manuscript PNG to {paper_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate clean 2-panel Figure 2 for ALife-J")
    parser.add_argument(
        "--csv_a",
        type=str,
        default="data/alife_j/sweep_computer_llama8b_a15_pro.csv",
    )
    parser.add_argument(
        "--csv_b",
        type=str,
        default="data/alife_j/sweep_symphony_llama8b_a15_pro.csv",
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        default="assets/alife_fig2_phenotype_comparison",
    )
    parser.add_argument(
        "--paper_png",
        type=str,
        default=None,
    )
    args = parser.parse_args()
    generate_figure2_2panel(
        csv_a=args.csv_a,
        csv_b=args.csv_b,
        out_prefix=args.out_prefix,
        paper_png=args.paper_png,
    )
