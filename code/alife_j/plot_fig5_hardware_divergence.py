#!/usr/bin/env python3
"""
Canonical Figure 5 Generator (Cross-Hardware Replication & Trajectory Divergence):
- Primary criterion: exact full-text string comparison (output_text_A != output_text_B).
- Separates hardware-induced token divergence (146/779: 136 same-state + 10 state-transition)
  from inter-run Gemma-4-31B label variability on identical strings (17/633).
- Eliminates legacy ppl_var > 1% fallback that misclassified FP16 probability rounding on identical tokens.
"""

import argparse
import json
import os

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, ListedColormap

STATE_ORDER = ["1", "2a", "2b", "3", "4", "5", "6"]
STATE_LABELS = {
    "1": "State 1: Baseline Drift",
    "2a": "State 2a: Deep Isomorphism",
    "2b": "State 2b: Superficial Isomorphism",
    "3": "State 3: Creative Leap",
    "4": "State 4: Context Hijack",
    "5": "State 5: Limit-Cycle Degeneracy",
    "6": "State 6: Syntactic Shock",
}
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


def load_full_texts_from_jsonl(jsonl_path: str) -> dict:
    """Load (mu, sigma) -> full output_text mapping from a raw sweep JSONL file."""
    txt_map = {}
    if not jsonl_path or not os.path.exists(jsonl_path):
        return txt_map
    with open(jsonl_path, "r", encoding="utf-8-sig") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
                key = (round(float(d["mu"]), 5), round(float(d["sigma"]), 5))
                txt_map[key] = str(
                    d.get("output_text", "") or d.get("full_text", "")
                ).strip()
            except Exception:
                pass
    return txt_map


def _resolve_companion_jsonl(csv_path: str) -> str:
    """Locate the matching <stem>.jsonl file next to an evaluated CSV."""
    for candidate in (
        csv_path.replace("_evaluated.csv", ".jsonl"),
        csv_path.replace(".csv", ".jsonl"),
    ):
        if candidate != csv_path and os.path.exists(candidate):
            return candidate
    return None


def load_grid_matrix(csv_path: str, jsonl_path: str = None):
    """Load phenotype grid matrix and full generated strings indexed by (sigma_idx, mu_idx)."""
    df = pd.read_csv(csv_path)
    df["state_str"] = df["phenotype_state_gemma"].astype(str).str.strip().str.lower()
    df["state_int"] = df["state_str"].map(lambda x: STATE_TO_INT.get(x, 0))

    if jsonl_path is None:
        jsonl_path = _resolve_companion_jsonl(csv_path)
    jsonl_txt_map = load_full_texts_from_jsonl(jsonl_path)

    mus = np.sort(df["mu"].round(5).unique())
    sigmas = np.sort(df["sigma"].round(5).unique())

    grid = np.full((len(sigmas), len(mus)), np.nan)
    text_grid = {}

    for _, row in df.iterrows():
        m_val = round(float(row["mu"]), 5)
        s_val = round(float(row["sigma"]), 5)
        m_idx = np.where(np.isclose(mus, m_val))[0][0]
        s_idx = np.where(np.isclose(sigmas, s_val))[0][0]

        grid[s_idx, m_idx] = row["state_int"]

        full_t = jsonl_txt_map.get((m_val, s_val), "")
        if not full_t and "output_text" in row and pd.notna(row["output_text"]):
            full_t = str(row["output_text"]).strip()
        if not full_t and "text_snippet" in row and pd.notna(row["text_snippet"]):
            full_t = str(row["text_snippet"]).strip()
        text_grid[(s_idx, m_idx)] = full_t

    return mus, sigmas, grid, text_grid, df


def plot_phase_panel(ax, mus, sigmas, grid, alpha_val: float = 1.0):
    """Render a discrete 7-state phenotype matrix onto ax."""
    cmap = ListedColormap([STATE_COLORS[s] for s in STATE_ORDER])
    bounds = np.arange(-0.5, len(STATE_ORDER) + 0.5, 1.0)
    norm = BoundaryNorm(bounds, cmap.N)

    d_mu = (mus[1] - mus[0]) / 2.0 if len(mus) > 1 else 0.0025
    d_sigma = (sigmas[1] - sigmas[0]) / 2.0 if len(sigmas) > 1 else 0.0025
    extent = [mus[0] - d_mu, mus[-1] + d_mu, sigmas[0] - d_sigma, sigmas[-1] + d_sigma]

    im = ax.imshow(
        grid,
        origin="lower",
        aspect="auto",
        extent=extent,
        cmap=cmap,
        norm=norm,
        alpha=alpha_val,
        interpolation="nearest",
    )
    ax.set_xticks([0.4, 0.45, 0.5, 0.55, 0.6])
    ax.set_xticklabels(["0.4", "0.45", "0.5", "0.55", "0.6"], fontsize=10.5)
    yticks = np.arange(0.01, 0.105, 0.01)
    ax.set_yticks(yticks)
    ax.set_yticklabels([f"{y:g}" for y in yticks], fontsize=10)
    ax.set_xlabel(r"$\mu$", fontsize=12)
    ax.set_ylabel(r"$\sigma$", fontsize=12)
    return im, extent


def generate_figure5_hardware_divergence(
    hc_pro_csv: str,
    hc_3090_csv: str,
    pro_label: str = "RTX PRO 4500",
    out_prefix: str = "assets/alife_fig5_hardware_divergence",
):
    """Compare cross-GPU sweeps by exact string matching and export Figure 5 PNG/PDF."""
    mus_p, sigmas_p, grid_pro, txt_pro, _ = load_grid_matrix(hc_pro_csv)
    mus_3, sigmas_3, grid_3090, txt_3090, _ = load_grid_matrix(hc_3090_csv)

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 4.35), sharey=True)

    # (a) RTX 3090 Phase Diagram
    plot_phase_panel(axes[0], mus_3, sigmas_3, grid_3090)
    state_handles = [
        mpatches.Patch(color=STATE_COLORS[s], label=s) for s in STATE_ORDER
    ]
    axes[0].legend(
        handles=state_handles,
        title="State",
        title_fontsize=10,
        loc="upper left",
        fontsize=9,
        framealpha=0.92,
        handlelength=1.1,
        borderpad=0.35,
    )
    axes[0].text(
        0.5,
        -0.21,
        r"(a) RTX 3090 Phase Diagram (Happy $\rightarrow$ Computer, $\alpha = 15$)",
        transform=axes[0].transAxes,
        ha="center",
        va="top",
        fontsize=12.5,
        fontweight="bold",
    )

    # (b) Translucent PRO background + exact string-divergence overlay
    _, extent = plot_phase_panel(
        axes[1], mus_p, sigmas_p, grid_pro, alpha_val=0.25
    )
    axes[1].set_ylabel("")

    n_rows, n_cols = grid_pro.shape
    exact_match = 0
    judge_flip_identical = 0
    same_state_diverged = 0
    state_changed = 0

    same_state_x, same_state_y = [], []
    state_change_x, state_change_y = [], []

    for s_i in range(n_rows):
        for m_i in range(n_cols):
            st_p = grid_pro[s_i, m_i]
            st_3 = grid_3090[s_i, m_i]
            t_p = txt_pro.get((s_i, m_i), "")
            t_3 = txt_3090.get((s_i, m_i), "")

            text_diff = t_p != t_3
            if not text_diff:
                exact_match += 1
                if st_p != st_3:
                    judge_flip_identical += 1
            else:
                if st_p != st_3:
                    state_changed += 1
                    state_change_x.append(mus_p[m_i])
                    state_change_y.append(sigmas_p[s_i])
                else:
                    same_state_diverged += 1
                    same_state_x.append(mus_p[m_i])
                    same_state_y.append(sigmas_p[s_i])

    total_pts = n_rows * n_cols
    total_diverged = same_state_diverged + state_changed

    if same_state_x:
        axes[1].scatter(
            same_state_x,
            same_state_y,
            c="#F39C12",
            edgecolors="black",
            linewidths=0.6,
            s=40,
            marker="o",
            zorder=3,
            label=f"Same State ({same_state_diverged}/{total_pts})",
        )
    if state_change_x:
        axes[1].scatter(
            state_change_x,
            state_change_y,
            c="#E74C3C",
            edgecolors="black",
            linewidths=0.8,
            s=56,
            marker="s",
            zorder=4,
            label=f"State-Transition ({state_changed}/{total_pts})",
        )

    axes[1].set_xlim(extent[0], extent[1])
    axes[1].set_ylim(extent[2], extent[3])
    axes[1].legend(loc="lower right", fontsize=9.5, framealpha=0.92)
    axes[1].text(
        0.5,
        -0.21,
        f"(b) Hardware Trajectory Divergence ({pro_label} vs. RTX 3090)",
        transform=axes[1].transAxes,
        ha="center",
        va="top",
        fontsize=12.5,
        fontweight="bold",
    )

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.06, bottom=0.22)
    out_dir = os.path.dirname(out_prefix)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f"{out_prefix}.pdf", bbox_inches="tight", dpi=300)
    plt.savefig(f"{out_prefix}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)

    print("\n" + "=" * 80)
    print(f"CROSS-HARDWARE EXACT-TEXT DIVERGENCE SUMMARY ({pro_label} vs. RTX 3090)")
    print("=" * 80)
    print(f"  Total Grid Points                  : {total_pts}")
    print(
        f"  Identical Texts                    : {exact_match} ({exact_match/total_pts*100:.2f}%)"
    )
    print(
        f"    └─ Judge-Only Label Variance     : {judge_flip_identical}/{exact_match} ({judge_flip_identical/exact_match*100:.2f}% of identical)"
    )
    print(
        f"  Hardware-Diverged Texts            : {total_diverged} ({total_diverged/total_pts*100:.2f}%)"
    )
    print(
        f"    ├─ Same State (orange circles)   : {same_state_diverged} ({same_state_diverged/total_pts*100:.2f}%)"
    )
    print(
        f"    └─ State-Transition (red squares): {state_changed} ({state_changed/total_pts*100:.2f}%)"
    )
    print("=" * 80)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hc_pro", type=str, required=True, help="Evaluated CSV for PRO GPU"
    )
    parser.add_argument(
        "--hc_3090", type=str, required=True, help="Evaluated CSV for RTX 3090"
    )
    parser.add_argument(
        "--pro_label",
        type=str,
        default="RTX PRO 4500",
        help="Label for PRO GPU in title",
    )
    parser.add_argument(
        "--out_prefix",
        type=str,
        default="assets/alife_fig5_hardware_divergence",
        help="Output path prefix (without .png/.pdf extension)",
    )
    args = parser.parse_args()

    generate_figure5_hardware_divergence(
        args.hc_pro,
        args.hc_3090,
        pro_label=args.pro_label,
        out_prefix=args.out_prefix,
    )
