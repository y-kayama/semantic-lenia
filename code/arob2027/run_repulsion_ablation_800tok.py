#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_repulsion_ablation_800tok.py
================================
Wrapper around `semantic_lenia_engine.py` for the AROB 2027 800-token paired repulsion ablation.
- Directly imports `SemanticLeniaEngine` and `set_deterministic_environment`
  from `semantic_lenia_engine.py`.
- Resolves BFloat16 vs. FP16 dtype mismatches across modern Transformers releases.
- Detects 4-gram repetition onset T_rep^(w) without pre-echo shift.
- Exports the canonical AROB 1x2 split figures (`arob_fig1_ablation_trajectory*` and
  `arob_fig2_ablation_recurrence*`).
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

try:
    from semantic_lenia_engine import (
        SemanticLeniaEngine,
        set_deterministic_environment,
    )
    _ENGINE_IMPORT_ERROR = None
except ImportError as exc:
    SemanticLeniaEngine = object  # type: ignore[misc, assignment]
    set_deterministic_environment = None
    _ENGINE_IMPORT_ERROR = exc


TASKS = {
    "computer": {
        "prompt": "The secret to a happy life is a lot like",
        "targets": ["Computer", "Device", "Memory", "Algorithm", "Data"],
    },
    "symphony": {
        "prompt": "The architecture of the human brain operates like",
        "targets": ["Symphony", "Orchestra", "Conductor", "Melody", "Rhythm"],
    },
}


class AROBSemanticLeniaEngine(SemanticLeniaEngine):
    """
    Inherits `SemanticLeniaEngine` directly from `semantic_lenia_engine.py`.
    Aligns hidden-state dtype with `vocab_embeddings` (FP16) to prevent BFloat16/Half mismatch.
    """

    def generate_arob(
        self,
        prompt: str,
        target_concepts: List[str],
        mode: str = "lenia",
        mu: float = 0.490,
        sigma: float = 0.030,
        alpha: float = 30.0,
        max_new_tokens: int = 800,
        temperature: float = 0.8,
        seed: int = 42,
    ) -> Tuple[str, List[Dict]]:
        set_deterministic_environment(seed)

        initial_device = self.model.device
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(
            initial_device
        )
        generated_ids = input_ids

        # Obtain target centroid kernel matching vocab_embeddings dtype (float16)
        k_kernel = self._get_target_centroid(target_concepts)
        vocab_sim_to_k = torch.matmul(k_kernel, self.vocab_embeddings.t()).squeeze(0)

        trajectory_log = []
        past_key_values = None
        current_input = input_ids
        delta_width = sigma * np.sqrt(2.0 * np.log(2.0))

        for step in range(max_new_tokens):
            with torch.no_grad():
                outputs = self.model(
                    current_input,
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    use_cache=True,
                )
                past_key_values = outputs.past_key_values

                logits = outputs.logits[:, -1, :]
                current_device = logits.device

                k_kernel_local = k_kernel.to(current_device)
                vocab_sim_local = vocab_sim_to_k.to(current_device)

                # Cast hidden_states (potentially BFloat16) to k_kernel_local dtype (float16) before L2 normalization
                h_last = outputs.hidden_states[-1][:, -1, :].to(
                    device=current_device, dtype=k_kernel_local.dtype
                )
                c_t = F.normalize(h_last, p=2, dim=-1)

                u_raw = torch.matmul(c_t, k_kernel_local.t())
                u_val = ((u_raw + 1.0) / 2.0).item()

                # Homeostatic Growth Function G(U_t)
                diff = u_val - mu
                exponent = -0.5 * (diff / sigma) ** 2
                g_u_val = 2.0 * np.exp(exponent) - 1.0

                # Asymmetric cutoff (dead zone)
                if u_val < (mu - delta_width):
                    g_u_val = 0.0

                # Mode-specific handling
                if mode == "attraction_only":
                    if g_u_val < 0.0:
                        g_u_val = 0.0
                elif mode in ("lenia", "full"):
                    pass
                elif mode == "baseline":
                    g_u_val = 0.0

                # Snapshot unsteered base logits prior to feedback for KL control effort telemetry
                logits_base_copy = logits[0].detach().clone().to(torch.float32)

                if mode in ("lenia", "full", "attraction_only") and alpha > 0.0:
                    g_u = torch.tensor(
                        g_u_val, dtype=vocab_sim_local.dtype, device=current_device
                    )
                    bias = alpha * g_u * vocab_sim_local
                    logits[0] += bias.to(logits.dtype)

                # Sampling and inverse token probability
                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

                current_input = next_token.to(initial_device)
                generated_ids = torch.cat(
                    [generated_ids, next_token.to(initial_device)], dim=-1
                )

                next_token_prob = probs[0, next_token.item()].item()
                nll_val = -np.log(max(next_token_prob, 1e-10))
                ppl_t = float(np.exp(nll_val))

                # Non-destructive post-sampling telemetry logging
                probs_f32 = probs[0].detach().to(torch.float32)
                probs_base_f32 = F.softmax(logits_base_copy / temperature, dim=-1)
                s_k_f32 = vocab_sim_local.detach().to(torch.float32)

                mean_sk = torch.sum(probs_f32 * s_k_f32)
                var_sk = torch.sum(probs_f32 * ((s_k_f32 - mean_sk) ** 2)).item()
                k_fisher = float(var_sk / (temperature**2))
                m_fisher = float(1.0 / max(k_fisher, 1e-12))

                kl_div = float(
                    torch.sum(
                        probs_base_f32
                        * (
                            torch.log(probs_base_f32 + 1e-12)
                            - torch.log(probs_f32 + 1e-12)
                        )
                    ).item()
                )

                trajectory_log.append(
                    {
                        "step": step,
                        "token": self.tokenizer.decode(next_token.item()),
                        "u": round(u_val, 4),
                        "u_sim": round(u_val, 4),
                        "g_growth": round(g_u_val, 4),
                        "ppl": round(ppl_t, 4),
                        "ppl_t": round(ppl_t, 4),
                        "k_fisher": round(k_fisher, 8),
                        "m_fisher": round(m_fisher, 2),
                        "kl_div": round(kl_div, 6),
                        "is_repulsive": bool(g_u_val < 0.0),
                    }
                )

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        full_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return full_text, trajectory_log


# ==============================================================================
# Publication Plotting Suite (All Bugs Fixed + AROB Fig.1/Fig.2 Exporter)
# ==============================================================================
PLOT_CONFIG = {
    "font_family": "DejaVu Sans",
    "title_size": 12.5,
    "label_size": 11.5,
    "tick_size": 10.5,
    "legend_size": 9.0,
    "dpi": 300,
    "color_full": "#1b7837",  # Deep green (Full Lenia)
    "color_attr": "#d95f02",  # Orange-red (Attraction-Only)
    "color_growth": "#2b5c8f",  # Navy blue (G(U_t))
    "color_ceiling": "#008080",  # Teal (Repulsion Ceiling U_+)
    "color_center": "#444444",  # Dark gray (Target Center mu)
    "color_cutoff": "#888888",  # Gray (Lower Cutoff U_-)
    "band_attract": "#a6dba0",  # Light green (Attractive zone G > 0)
    "band_repulse": "#f4a582",  # Light red (Repulsive zone G < 0)
    "xlabel_step": "Generation Step $t$ (Tokens)",
    "ylabel_U": "Normalized Semantic Similarity $U_t$",
    "ylabel_G": "Feedback Response $G(U_t)$",
    "xlabel_lag": "Lag $\\tau$ (Tokens)",
    "ylabel_acf": "Autocorrelation $\\mathrm{ACF}(\\tau)$",
}

plt.rcParams["font.family"] = PLOT_CONFIG["font_family"]
plt.rcParams["axes.titlesize"] = PLOT_CONFIG["title_size"]
plt.rcParams["axes.labelsize"] = PLOT_CONFIG["label_size"]
plt.rcParams["xtick.labelsize"] = PLOT_CONFIG["tick_size"]
plt.rcParams["ytick.labelsize"] = PLOT_CONFIG["tick_size"]
plt.rcParams["legend.fontsize"] = PLOT_CONFIG["legend_size"]


def rolling_mean(x: np.ndarray, window: int = 33) -> np.ndarray:
    if window <= 1 or len(x) < window:
        return x.copy()
    pad_l = window // 2
    pad_r = window - 1 - pad_l
    return np.convolve(
        np.pad(x, (pad_l, pad_r), mode="edge"), np.ones(window) / window, mode="valid"
    )


def compute_acf(series: np.ndarray, max_lag: int = 100) -> np.ndarray:
    x = np.asarray(series, dtype=float)
    n = len(x)
    max_lag = min(max_lag, n - 2)
    xc = x - np.mean(x)
    denom = float(np.sum(xc**2))
    if denom < 1e-15:
        return np.zeros(max_lag + 1)
    return np.array(
        [1.0]
        + [float(np.sum(xc[: n - t] * xc[t:]) / denom) for t in range(1, max_lag + 1)]
    )


def compute_recurrence(
    u: np.ndarray, g: np.ndarray, ppl: np.ndarray, rate: float = 0.10
) -> Tuple[np.ndarray, np.ndarray]:
    u1 = np.roll(u, 1)
    u1[0] = u[0]
    u2 = np.roll(u, 2)
    u2[:2] = u[:2]
    log_q = np.log(np.maximum(ppl, 1.0))
    feats = np.stack([u, u1, u2, g, log_q], axis=1)
    feats = (feats - np.mean(feats, axis=0, keepdims=True)) / np.maximum(
        np.std(feats, axis=0, keepdims=True), 1e-6
    )
    dist = np.linalg.norm(feats[:, None, :] - feats[None, :, :], axis=-1)
    eps = float(np.percentile(dist, rate * 100.0))
    return dist, (dist <= eps).astype(float)


def detect_repetition_onset(
    tokens: List[str], win: int = 120, min_step: int = 50, threshold: float = 0.35
) -> int:
    """
    Detect both short-period and paragraph-level (50-80 token) limit-cycle loops
    without pre-echo window shift: returns the exact step where the first repeated
    4-gram inside the repetitive window appears for the second time.
    """
    n = len(tokens)
    for start in range(min_step, n - win + 1):
        sub = tokens[start : start + win]
        ngrams = [tuple(sub[k : k + 4]) for k in range(len(sub) - 3)]
        if not ngrams:
            continue
        rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
        if rep4 >= threshold:
            seen_ngrams = set()
            for k, ng in enumerate(ngrams):
                if ng in seen_ngrams:
                    return start + k + 1
                seen_ngrams.add(ng)
            return start + 1
    return n


def save_publication_plots(
    rec_full: Dict,
    rec_attr: Dict,
    out_dir: Path,
    smooth_win: int = 33,
) -> None:
    params = rec_full["parameters"]
    mu, sigma = float(params["mu"]), float(params["sigma"])
    model_str = str(params.get("model", "")).lower()
    scale_tag = "70b" if "70b" in model_str else "8b"
    seed_val = int(params.get("seed", 42))
    seed_suffix = "" if seed_val == 42 else f"_seed{seed_val}"
    delta = math.sqrt(2.0 * np.log(2.0)) * sigma
    u_low, u_high = mu - delta, mu + delta
    tag = f"{mu:.3f}_{sigma:.3f}{seed_suffix}"

    traj_w = rec_full["trajectory"]
    traj_a = rec_attr["trajectory"]

    u_w = np.array([d["u"] for d in traj_w], dtype=float)
    g_w = np.array([d["g_growth"] for d in traj_w], dtype=float)
    p_w = np.array([d["ppl"] for d in traj_w], dtype=float)
    tok_w = [d["token"] for d in traj_w]
    steps_w = np.arange(1, len(u_w) + 1)

    u_a = np.array([d["u"] for d in traj_a], dtype=float)
    g_a = np.array([d["g_growth"] for d in traj_a], dtype=float)
    p_a = np.array([d["ppl"] for d in traj_a], dtype=float)
    tok_a = [d["token"] for d in traj_a]
    steps_a = np.arange(1, len(u_a) + 1)

    div_step = None
    for i in range(min(len(tok_w), len(tok_a))):
        if tok_w[i] != tok_a[i]:
            div_step = i + 1
            break

    t_rep_w = detect_repetition_onset(tok_w, win=120, threshold=0.35)
    t_rep_a = detect_repetition_onset(tok_a, win=120, threshold=0.35)
    t_rep_w_40 = detect_repetition_onset(tok_w, win=40, threshold=0.50)
    t_rep_a_40 = detect_repetition_onset(tok_a, win=40, threshold=0.50)
    repulse_steps = int(np.sum(g_w < 0.0))

    print(
        f"  [Summary ({mu:.3f}, {sigma:.3f})] "
        f"Len(Full/Attr)={len(u_w)}/{len(u_a)} | Div Step={div_step} | "
        f"Repulse Steps={repulse_steps} | "
        f"T_rep_120(Full/Attr)={t_rep_w}/{t_rep_a} | "
        f"T_rep_strict40(Full/Attr)={t_rep_w_40}/{t_rep_a_40}"
    )

    # Common data prep for AROB Fig. 1 and Fig. 2
    u_w_sm = rolling_mean(u_w, smooth_win)
    u_a_sm = rolling_mean(u_a, smooth_win)
    n_max = max(len(u_w), len(u_a))
    u_ymin_ab = (
        min(
            float(np.percentile(u_w, 2)),
            float(np.percentile(u_a, 2)),
            float(np.min(u_w_sm)),
            float(np.min(u_a_sm)),
            u_low,
        )
        - 0.008
    )
    u_ymax_ab = (
        max(
            float(np.percentile(u_w, 98)),
            float(np.percentile(u_a, 98)),
            float(np.max(u_w_sm)),
            float(np.max(u_a_sm)),
            u_high,
        )
        + 0.012
    )

    n_common = min(len(u_w), len(u_a))
    conf = 1.96 / math.sqrt(len(u_w))
    acf_w = compute_acf(u_w, max_lag=100)
    acf_a = compute_acf(u_a, max_lag=100)
    dist_a, rec_a = compute_recurrence(u_a[:n_common], g_a[:n_common], p_a[:n_common])
    dist_wc, rec_wc = compute_recurrence(u_w[:n_common], g_w[:n_common], p_w[:n_common])

    mask_upper_left = np.tril(np.ones_like(dist_wc), k=0) > 0
    split_dist = np.where(mask_upper_left, dist_a, dist_wc)
    split_rec = np.where(mask_upper_left, rec_a, rec_wc)

    # Helper functions to draw standardized panels
    def _draw_panel_u(ax):
        ax.axhspan(u_low, u_high, color=PLOT_CONFIG["band_attract"], alpha=0.20)
        ax.axhspan(u_high, u_ymax_ab, color=PLOT_CONFIG["band_repulse"], alpha=0.18)
        ax.axhline(
            u_high,
            color=PLOT_CONFIG["color_ceiling"],
            ls="--",
            lw=1.3,
            label=f"Ceiling $U_+ = {u_high:.4f}$",
        )
        ax.axhline(
            mu,
            color=PLOT_CONFIG["color_center"],
            ls=":",
            lw=1.0,
            label=f"Center $\\mu = {mu:.3f}$",
        )
        ax.axhline(
            u_low,
            color=PLOT_CONFIG["color_cutoff"],
            ls="--",
            lw=0.9,
            label=f"Cutoff $U_- = {u_low:.4f}$",
        )
        ax.plot(steps_a, u_a, color=PLOT_CONFIG["color_attr"], alpha=0.15, lw=0.5)
        ax.plot(steps_w, u_w, color=PLOT_CONFIG["color_full"], alpha=0.15, lw=0.5)
        ax.plot(
            steps_a,
            u_a_sm,
            color=PLOT_CONFIG["color_attr"],
            ls="--",
            lw=1.6,
            label="Attraction-Only ($G_+ \\geq 0$)",
        )
        ax.plot(
            steps_w,
            u_w_sm,
            color=PLOT_CONFIG["color_full"],
            ls="-",
            lw=1.8,
            label="Full Lenia ($G \\in [-1, 1]$)",
        )
        if div_step is not None:
            ax.axvline(
                div_step, color="#555555", ls=":", lw=1.1, label=f"Div Step = {div_step}"
            )
        if t_rep_a < len(u_a):
            ax.axvline(
                t_rep_a,
                color=PLOT_CONFIG["color_attr"],
                ls="-.",
                lw=1.2,
                label=f"Attr $T_{{\\mathrm{{rep}}}}^{{(120)}} = {t_rep_a}$",
            )
        ax.set_xlim(1, n_max)
        ax.set_ylim(u_ymin_ab, u_ymax_ab)
        ax.set_xlabel(PLOT_CONFIG["xlabel_step"])
        ax.set_ylabel(PLOT_CONFIG["ylabel_U"])
        ax.set_title(
            "(a) Normalized Semantic Similarity $U_t$", fontweight="bold"
        )
        ax.legend(
            loc="lower right",
            fontsize=8.8,
            ncol=2,
            framealpha=0.92,
            columnspacing=1.0,
            handlelength=1.7,
        )
        ax.grid(True, alpha=0.25)

    def _draw_panel_g(ax):
        ax.axhline(0.0, color="#333333", ls="--", lw=1.0)
        ax.fill_between(
            steps_w,
            0,
            np.minimum(0, g_w),
            color=PLOT_CONFIG["band_repulse"],
            alpha=0.45,
            label=f"Repulsive Pulses ($G<0$: {repulse_steps} steps)",
        )
        ax.plot(
            steps_a,
            rolling_mean(g_a, smooth_win),
            color=PLOT_CONFIG["color_attr"],
            ls="--",
            lw=1.5,
            label="Attr-Only $G_+$ (33-tok mean)",
        )
        ax.plot(
            steps_w,
            rolling_mean(g_w, smooth_win),
            color=PLOT_CONFIG["color_full"],
            ls="-",
            lw=1.7,
            label="Full Lenia $G$ (33-tok mean)",
        )
        ax.set_xlim(1, n_max)
        ax.set_ylim(-1.05, 1.05)
        ax.set_xlabel(PLOT_CONFIG["xlabel_step"])
        ax.set_ylabel(PLOT_CONFIG["ylabel_G"])
        ax.set_title("(b) State-Dependent Feedback Response $G(U_t)$", fontweight="bold")
        ax.legend(loc="lower right", fontsize=9.0, framealpha=0.92)
        ax.grid(True, alpha=0.25)

    def _draw_panel_acf(ax, title_prefix="(c)"):
        ax.axhline(0.0, color="#333333", lw=0.9)
        ax.axhspan(-conf, conf, color="gray", alpha=0.20, label="95% Confidence Band")
        ax.plot(
            np.arange(len(acf_a)),
            acf_a,
            color=PLOT_CONFIG["color_attr"],
            ls="--",
            lw=1.6,
            label="Attraction-Only ACF",
        )
        ax.plot(
            np.arange(len(acf_w)),
            acf_w,
            color=PLOT_CONFIG["color_full"],
            ls="-",
            lw=1.8,
            label="Full Lenia ACF",
        )
        ax.set_xlim(0, min(len(acf_w), len(acf_a)) - 1)
        ax.set_ylim(-0.35, 1.08)
        ax.set_xlabel(PLOT_CONFIG["xlabel_lag"])
        ax.set_ylabel(PLOT_CONFIG["ylabel_acf"])
        ax.set_title(
            f"{title_prefix} Temporal Autocorrelation (ACF)", fontweight="bold"
        )
        ax.legend(
            loc="upper right",
            fontsize=8.8,
            framealpha=0.92,
            borderpad=0.35,
            labelspacing=0.3,
        )
        ax.grid(True, alpha=0.25)

    def _draw_panel_rec(fig_obj, ax, title_prefix="(d)"):
        im_local = ax.imshow(
            split_dist,
            origin="lower",
            cmap="viridis_r",
            extent=[1, n_common, 1, n_common],
            aspect="auto",
        )
        ax.contour(
            np.linspace(1, n_common, n_common),
            np.linspace(1, n_common, n_common),
            split_rec,
            levels=[0.5],
            colors="white",
            linewidths=0.5,
            alpha=0.8,
        )
        ax.plot([1, n_common], [1, n_common], color="white", ls="--", lw=1.2)
        ax.text(
            n_common * 0.41,
            n_common * 0.10,
            "Lower-Right: Full Lenia",
            color="white",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.45, pad=2),
        )
        ax.text(
            n_common * 0.05,
            n_common * 0.82,
            "Upper-Left: Attr-Only",
            color="white",
            fontsize=9.5,
            fontweight="bold",
            bbox=dict(facecolor="black", alpha=0.45, pad=2),
        )
        fig_obj.colorbar(im_local, ax=ax, fraction=0.046, pad=0.04).set_label(
            "5D Feature Distance", fontsize=11.0
        )
        ax.set_xlabel("Step $i$")
        ax.set_ylabel("Step $j$")
        ax.set_title(
            f"{title_prefix} Split Recurrence (Full vs. Attr-Only)",
            fontweight="bold",
        )

    # AROB Paper Split 1x2 Figures (Fig. 1: Trajectory/G, Fig. 2: ACF/Recurrence)
    fig_p1, axes_p1 = plt.subplots(1, 2, figsize=(11.0, 3.65), dpi=PLOT_CONFIG["dpi"])
    plt.subplots_adjust(wspace=0.28)
    _draw_panel_u(axes_p1[0])
    _draw_panel_g(axes_p1[1])
    fig_p1.savefig(
        out_dir / f"arob_fig1_ablation_trajectory_{scale_tag}_{tag}.png",
        dpi=PLOT_CONFIG["dpi"],
        bbox_inches="tight",
    )
    plt.close(fig_p1)

    fig_p2, axes_p2 = plt.subplots(1, 2, figsize=(11.0, 3.75), dpi=PLOT_CONFIG["dpi"])
    plt.subplots_adjust(wspace=0.28)
    _draw_panel_acf(axes_p2[0], title_prefix="(a)")
    _draw_panel_rec(fig_p2, axes_p2[1], title_prefix="(b)")
    fig_p2.savefig(
        out_dir / f"arob_fig2_ablation_recurrence_{scale_tag}_{tag}.png",
        dpi=PLOT_CONFIG["dpi"],
        bbox_inches="tight",
    )
    plt.close(fig_p2)


DEFAULT_COORDINATES_70B = [
    (0.490, 0.030),  # Representative State 2a coordinate #1
    (0.495, 0.025),  # Representative State 2a coordinate #2
    (0.500, 0.015),  # Narrow-band State 2a coordinate
]

DEFAULT_COORDINATES_8B = [
    (0.500, 0.045),  # (P1)
    (0.520, 0.040),  # (P2)
    (0.525, 0.050),  # (P3)
]


def main():
    parser = argparse.ArgumentParser(
        description="AROB 2027: 800-Token Paired Repulsion Ablation"
    )
    parser.add_argument("--model", choices=["llama70b", "llama8b"], default="llama70b")
    parser.add_argument("--model_id", type=str, default=None)
    parser.add_argument(
        "--task", choices=list(TASKS.keys()), default="computer",
        help="Target task benchmark (default: computer)"
    )
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--max_tokens", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of seeds to run sequentially without reloading model (overrides --seed)",
    )
    parser.add_argument("--coords", type=str, nargs="*", default=None)
    parser.add_argument(
        "--out_dir", type=str, default="./results_ablation_800tok"
    )
    parser.add_argument("--plot_only_jsonl", type=str, default=None)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.plot_only_jsonl:
        records = [
            json.loads(line)
            for line in Path(args.plot_only_jsonl)
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        if args.coords:
            target_coords = [tuple(map(float, c.split(","))) for c in args.coords]
        else:
            seen = set()
            target_coords = []
            for r in records:
                pair = (
                    round(float(r["parameters"]["mu"]), 4),
                    round(float(r["parameters"]["sigma"]), 4),
                )
                if pair not in seen:
                    seen.add(pair)
                    target_coords.append(pair)

        print(
            f"Found {len(target_coords)} coordinate pair(s) in {args.plot_only_jsonl}: {target_coords}"
        )

        for mu, sigma in target_coords:
            rw = next(
                (
                    r
                    for r in records
                    if abs(float(r["parameters"]["mu"]) - mu) < 1e-4
                    and abs(float(r["parameters"]["sigma"]) - sigma) < 1e-4
                    and r["parameters"].get("mode") in ("lenia", "full")
                ),
                None,
            )
            ra = next(
                (
                    r
                    for r in records
                    if abs(float(r["parameters"]["mu"]) - mu) < 1e-4
                    and abs(float(r["parameters"]["sigma"]) - sigma) < 1e-4
                    and r["parameters"].get("mode") == "attraction_only"
                ),
                None,
            )
            if rw and ra:
                save_publication_plots(rw, ra, out_dir)
            else:
                print(
                    f"  [Warning] Missing full Lenia or attraction_only pair for ({mu}, {sigma})"
                )
        return

    if args.coords:
        coord_list = [tuple(map(float, c.split(","))) for c in args.coords]
    else:
        coord_list = (
            DEFAULT_COORDINATES_70B
            if args.model == "llama70b"
            else DEFAULT_COORDINATES_8B
        )

    model_id = args.model_id or (
        "meta-llama/Meta-Llama-3.1-70B"
        if args.model == "llama70b"
        else "meta-llama/Meta-Llama-3.1-8B"
    )
    use_4bit = args.model == "llama70b"
    quant_label = "4bit_nf4" if use_4bit else "fp16"
    model_tag = args.model
    seed_list = args.seeds if args.seeds else [args.seed]
    alpha = (
        args.alpha
        if args.alpha is not None
        else (30.0 if args.model == "llama70b" else 15.0)
    )

    task_cfg = TASKS[args.task]
    prompt = task_cfg["prompt"]
    target_concepts = task_cfg["targets"]

    if _ENGINE_IMPORT_ERROR is not None:
        raise _ENGINE_IMPORT_ERROR

    engine = AROBSemanticLeniaEngine(model_name=model_id, use_4bit=use_4bit)

    task_suffix = f"_{args.task}" if args.task != "computer" else ""
    for seed in seed_list:
        jsonl_path = (
            out_dir
            / f"ablation_{args.max_tokens}tok_{model_tag}{task_suffix}_a{int(alpha)}_seed{seed}.jsonl"
        )
        if jsonl_path.exists():
            jsonl_path.unlink()

        for mu, sigma in coord_list:
            pair_dict = {}
            for mode in ("lenia", "attraction_only"):
                print(
                    f"\n>>> Running {model_tag} ({args.task}, quant={quant_label}, seed={seed}) | mode={mode:<15} | mu={mu:.3f}, sigma={sigma:.3f}, alpha={alpha} ..."
                )
                text, traj = engine.generate_arob(
                    prompt=prompt,
                    target_concepts=target_concepts,
                    mode=mode,
                    mu=mu,
                    sigma=sigma,
                    alpha=alpha,
                    max_new_tokens=args.max_tokens,
                    temperature=0.8,
                    seed=seed,
                )
                print(f"    Generated {len(traj)} tokens")
                print(f"    Preview (first 180 chars): {text[:180]}...")

                record = {
                    "parameters": {
                        "model": model_id,
                        "quantization": quant_label,
                        "task": args.task,
                        "mu": round(mu, 3),
                        "sigma": round(sigma, 3),
                        "alpha": alpha,
                        "repulsion_scale": 1.0,
                        "mode": mode,
                        "seed": seed,
                    },
                    "output_text": text,
                    "trajectory": traj,
                }
                pair_dict[mode] = record
                with open(jsonl_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")

            save_publication_plots(pair_dict["lenia"], pair_dict["attraction_only"], out_dir)

    print(f"\n✅ All runs and figures completed! Saved to: {out_dir}")


if __name__ == "__main__":
    main()