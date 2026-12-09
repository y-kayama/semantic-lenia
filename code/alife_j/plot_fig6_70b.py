#!/usr/bin/env python3
"""
Canonical 4-Panel ALife-J Figure 6 Generator (Llama-3.1-70B NF4, alpha = 30):
- Row 0 (Happy -> Computer, alpha = 30): Panel (a) mean U_bar, Panel (b) phenotype matrix
- Row 1 (Brain -> Symphony Cap-A, alpha = 30): Panel (c) mean U_bar, Panel (d) phenotype matrix
Uses unified coolwarm scaling [0.42, 0.57] and canonical 7-state Gemma-4 palette (#C2185B for State 5).
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Optional

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

STATE_ORDER = ["1", "2a", "2b", "3", "4", "5", "6"]
STATE_COLORS = {
    "1": "#B0BEC5",
    "2a": "#39FF14",
    "2b": "#78AD3B",
    "3": "#3F819B",
    "4": "#5555AA",
    "5": "#C2185B",
    "6": "#FF0000",
}
STATE_TO_INT = {s: i for i, s in enumerate(STATE_ORDER)}


def load_mean_u_grid(jsonl_path: str):
    """Load 2D grid of mean_u values from raw sweep JSONL."""
    records = []
    with open(jsonl_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    df = pd.DataFrame(records)
    df["mu_r"] = df["mu"].round(5)
    df["sigma_r"] = df["sigma"].round(5)
    mus = np.sort(df["mu_r"].unique())
    sigmas = np.sort(df["sigma_r"].unique())
    grid = np.full((len(sigmas), len(mus)), np.nan)
    for _, row in df.iterrows():
        m_i = np.where(np.isclose(mus, row["mu_r"]))[0][0]
        s_i = np.where(np.isclose(sigmas, row["sigma_r"]))[0][0]
        grid[s_i, m_i] = float(row["mean_u"])
    return mus, sigmas, grid


def load_phenotype_grid(csv_path: str):
    """Load 2D integer-encoded phenotype matrix from Gemma-4 evaluated CSV."""
    df = pd.read_csv(csv_path)
    df["mu_r"] = df["mu"].round(5)
    df["sigma_r"] = df["sigma"].round(5)
    df["state_str"] = df["phenotype_state_gemma"].astype(str).str.strip().str.lower()
    df["state_int"] = df["state_str"].map(lambda x: STATE_TO_INT.get(x, 0))
    mus = np.sort(df["mu_r"].unique())
    sigmas = np.sort(df["sigma_r"].unique())
    grid = np.full((len(sigmas), len(mus)), np.nan)
    for _, row in df.iterrows():
        m_i = np.where(np.isclose(mus, row["mu_r"]))[0][0]
        s_i = np.where(np.isclose(sigmas, row["sigma_r"]))[0][0]
        grid[s_i, m_i] = row["state_int"]
    return mus, sigmas, grid


def _set_grid_axes(ax, show_ylabel: bool = True):
    ax.set_xticks([0.4, 0.45, 0.5, 0.55, 0.6])
    ax.set_xticklabels(["0.4", "0.45", "0.5", "0.55", "0.6"], fontsize=10.5)
    yticks = np.arange(0.01, 0.105, 0.01)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:g}" for y in yticks], fontsize=10)
    ax.set_xlabel(r"$\mu$", fontsize=12)
    if show_ylabel:
        ax.set_ylabel(r"$\sigma$", fontsize=12)


def generate_figure6(
    hc_jsonl_path: str,
    hc_csv_path: str,
    bs_jsonl_path: str,
    bs_csv_path: str,
    out_prefix: str,
    paper_png: Optional[str] = None,
):
    """Render 4-panel Figure 6 (Happy->Computer and Brain->Symphony, 70B NF4 alpha=30) PNG and PDF."""
    rows_spec = [
        (
            hc_jsonl_path,
            hc_csv_path,
            r"(a) Llama-3.1-70B (Happy-Computer $\bar{U}$, $\alpha = 30$)",
            r"(b) Llama-3.1-70B (Happy-Computer Phenotype, $\alpha = 30$)",
        ),
        (
            bs_jsonl_path,
            bs_csv_path,
            r"(c) Llama-3.1-70B (Brain-Symphony $\bar{U}$, $\alpha = 30$)",
            r"(d) Llama-3.1-70B (Brain-Symphony Phenotype, $\alpha = 30$)",
        ),
    ]

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(15.6, 8.6), dpi=300)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 0.032, 1.0], wspace=0.25, hspace=0.40)

    cmap_p = ListedColormap([STATE_COLORS[s] for s in STATE_ORDER])
    bounds_p = np.arange(-0.5, len(STATE_ORDER) + 0.5, 1.0)
    norm_p = BoundaryNorm(bounds_p, cmap_p.N)

    ax1_top = None
    for row_idx, (j_path, c_path, title_u, title_p) in enumerate(rows_spec):
        mus_u, sigmas_u, grid_u = load_mean_u_grid(j_path)
        mus_p, sigmas_p, grid_p = load_phenotype_grid(c_path)

        d_mu = (mus_u[1] - mus_u[0]) / 2.0
        d_sig = (sigmas_u[1] - sigmas_u[0]) / 2.0
        extent_u = [mus_u[0] - d_mu, mus_u[-1] + d_mu, sigmas_u[0] - d_sig, sigmas_u[-1] + d_sig]
        extent_p = [mus_p[0] - d_mu, mus_p[-1] + d_mu, sigmas_p[0] - d_sig, sigmas_p[-1] + d_sig]

        ax0 = fig.add_subplot(gs[row_idx, 0])
        cax = fig.add_subplot(gs[row_idx, 1])
        ax1 = fig.add_subplot(gs[row_idx, 2], sharey=ax0)
        if row_idx == 0:
            ax1_top = ax1

        im_u = ax0.imshow(
            grid_u,
            origin="lower",
            aspect="auto",
            extent=extent_u,
            cmap="coolwarm",
            vmin=0.42,
            vmax=0.57,
            interpolation="nearest",
        )
        _set_grid_axes(ax0, show_ylabel=True)
        cbar = fig.colorbar(im_u, cax=cax)
        cbar.set_label(r"$\bar{U}$", fontsize=12)
        cbar.ax.tick_params(labelsize=9.5)
        ax0.text(
            0.5,
            -0.21,
            title_u,
            transform=ax0.transAxes,
            ha="center",
            va="top",
            fontsize=11.8,
            fontweight="bold",
        )

        ax1.imshow(
            grid_p,
            origin="lower",
            aspect="auto",
            extent=extent_p,
            cmap=cmap_p,
            norm=norm_p,
            interpolation="nearest",
        )
        _set_grid_axes(ax1, show_ylabel=False)
        plt.setp(ax1.get_yticklabels(), visible=False)
        ax1.text(
            0.5,
            -0.21,
            title_p,
            transform=ax1.transAxes,
            ha="center",
            va="top",
            fontsize=11.8,
            fontweight="bold",
        )

    state_handles = [
        mpatches.Patch(color=STATE_COLORS[s], label=s) for s in STATE_ORDER
    ]
    ax1_top.legend(
        handles=state_handles,
        title="State",
        title_fontsize=10.5,
        loc="center left",
        bbox_to_anchor=(1.02, -0.20),
        fontsize=10,
        framealpha=0.95,
        handlelength=1.2,
        borderpad=0.45,
    )

    plt.subplots_adjust(bottom=0.12, right=0.92)
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    png_path = f"{out_prefix}.png"
    pdf_path = f"{out_prefix}.pdf"
    plt.savefig(pdf_path, bbox_inches="tight", dpi=300)
    plt.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved 4-panel Figure 6 to {png_path} / {pdf_path}")

    if paper_png:
        Path(paper_png).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(png_path, paper_png)
        print(f"Copied manuscript PNG to {paper_png}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Render 4-panel ALife-J Figure 6 for Meta-Llama-3.1-70B (4-bit NF4, alpha = 30)."
    )
    parser.add_argument(
        "--hc_jsonl",
        type=str,
        default="data/alife_j/sweep_computer_llama70b_a30_nf4.jsonl",
    )
    parser.add_argument(
        "--hc_csv",
        type=str,
        default="data/alife_j/sweep_computer_llama70b_a30_nf4.csv",
    )
    parser.add_argument(
        "--bs_jsonl",
        type=str,
        default="data/alife_j/sweep_symphony_llama70b_a30_nf4.jsonl",
    )
    parser.add_argument(
        "--bs_csv",
        type=str,
        default="data/alife_j/sweep_symphony_llama70b_a30_nf4.csv",
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        default="assets/alife_fig6_70b_phase",
    )
    parser.add_argument(
        "--paper_png",
        type=str,
        default=None,
    )
    args = parser.parse_args()
    generate_figure6(
        args.hc_jsonl,
        args.hc_csv,
        args.bs_jsonl,
        args.bs_csv,
        args.out_prefix,
        args.paper_png,
    )
