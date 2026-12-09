#!/usr/bin/env python3
"""
Canonical 2-Panel Figure 1 Generator (Llama-3.1-8B FP16, matched alpha = 15):
- Panel (a): Happy -> Computer (alpha = 15)
- Panel (b): Brain -> Symphony Cap-A (alpha = 15)
Renders clean symmetric mean normalized semantic similarity (U_bar) heatmaps
with unified coolwarm scaling [0.42, 0.57] and axis styling.
"""

from __future__ import annotations

import argparse
import os
import shutil
from pathlib import Path

import matplotlib.pyplot as plt

from plot_fig6_70b import _set_grid_axes, load_mean_u_grid


def generate_figure1_2panel(
    jsonl_a: str,
    jsonl_b: str,
    out_prefix: str,
    paper_png: str | None = None,
) -> None:
    """Render Figure 1 (2-panel mean U_bar comparison at alpha=15) PNG and PDF."""
    panels = [
        (jsonl_a, r"(a) Llama-3.1-8B (Happy-Computer, $\alpha = 15$)"),
        (jsonl_b, r"(b) Llama-3.1-8B (Brain-Symphony, $\alpha = 15$)"),
    ]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(13.6, 4.25), dpi=300)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 0.04], wspace=0.14)

    axes = []
    im_last = None
    for idx, (jsonl_path, caption_label) in enumerate(panels):
        mus, sigmas, grid = load_mean_u_grid(jsonl_path)
        d_mu = (mus[1] - mus[0]) / 2.0
        d_sig = (sigmas[1] - sigmas[0]) / 2.0
        extent = [mus[0] - d_mu, mus[-1] + d_mu, sigmas[0] - d_sig, sigmas[-1] + d_sig]

        ax = fig.add_subplot(gs[0, idx], sharey=axes[0] if idx > 0 else None)
        axes.append(ax)
        im_last = ax.imshow(
            grid,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="coolwarm",
            vmin=0.42,
            vmax=0.57,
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

    cax = fig.add_subplot(gs[0, 2])
    cbar = fig.colorbar(im_last, cax=cax)
    cbar.set_label(r"$\bar{U}$", fontsize=12)
    cbar.ax.tick_params(labelsize=9.5)

    plt.subplots_adjust(bottom=0.22, right=0.92)
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"
    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved 2-panel Figure 1 to {png_path} / {pdf_path}")

    if paper_png:
        Path(paper_png).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, paper_png)
        print(f"Copied manuscript PNG to {paper_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate clean 2-panel Figure 1 (alpha=15) for ALife-J"
    )
    parser.add_argument(
        "--jsonl_a",
        type=str,
        default="data/alife_j/sweep_computer_llama8b_a15_pro.jsonl",
    )
    parser.add_argument(
        "--jsonl_b",
        type=str,
        default="data/alife_j/sweep_symphony_llama8b_a15_pro.jsonl",
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        default="assets/alife_fig1_mean_u",
    )
    parser.add_argument(
        "--paper_png",
        type=str,
        default=None,
    )
    args = parser.parse_args()
    generate_figure1_2panel(
        jsonl_a=args.jsonl_a,
        jsonl_b=args.jsonl_b,
        out_prefix=args.out_prefix,
        paper_png=args.paper_png,
    )
