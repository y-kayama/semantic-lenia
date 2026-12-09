#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plot_fig4_dynamics.py
=====================
Generates Figure 4 for the Artificial Life (ALife-J) manuscript directly from
the canonical `SemanticLeniaEngine` (`semantic_lenia_engine.py`).
Guarantees:
  1. Exact 5 capitalized target words & W_out unit-normalized centroid.
  2. Exact online FP16 trajectory U_t, G(U_t), and normalized hidden states c_hat_t (T=80).
  3. Exact Euclidean hidden-state distance d(c_hat_i, c_hat_j) = ||c_hat_i - c_hat_j||_2
     and 10% recurrence threshold matching ALife-J Figure 4 caption.
"""

import argparse
import math
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform

from semantic_lenia_engine import (
    SemanticLeniaEngine,
    set_deterministic_environment,
)

TASKS = {
    "happy-computer": {
        "prompt": "The secret to a happy life is a lot like",
        "targets": ["Computer", "Device", "Memory", "Algorithm", "Data"],
    },
    "brain-symphony": {
        "prompt": "The architecture of the human brain operates like",
        "targets": ["Symphony", "Orchestra", "Concert", "Harmony", "Tempo"],
    },
}


class ALifeFigure4Engine(SemanticLeniaEngine):
    """Exact logit-level engine that also records normalized final hidden states h_t."""

    def generate_with_states(
        self,
        prompt: str,
        target_concepts: list,
        mu: float = 0.500,
        sigma: float = 0.045,
        alpha: float = 15.0,
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        seed: int = 42,
    ):
        set_deterministic_environment(seed)

        initial_device = self.model.device
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(
            initial_device
        )
        generated_ids = input_ids

        k_kernel = self._get_target_centroid(target_concepts)
        vocab_sim_to_k = torch.matmul(k_kernel, self.vocab_embeddings.t()).squeeze(0)

        u_list, g_list, h_list = [], [], []
        past_key_values = None
        current_input = input_ids
        delta_width = sigma * math.sqrt(2.0 * math.log(2.0))

        for _ in range(max_new_tokens):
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

                h_last = outputs.hidden_states[-1][:, -1, :].to(
                    device=current_device, dtype=k_kernel_local.dtype
                )
                c_t = F.normalize(h_last, p=2, dim=-1)

                u_raw = torch.matmul(c_t, k_kernel_local.t())
                u_val = ((u_raw + 1.0) / 2.0).item()

                diff = u_val - mu
                g_u_val = 2.0 * np.exp(-0.5 * (diff / sigma) ** 2) - 1.0
                if u_val < (mu - delta_width):
                    g_u_val = 0.0

                g_u = torch.tensor(
                    g_u_val, dtype=vocab_sim_local.dtype, device=current_device
                )
                bias = alpha * g_u * vocab_sim_local
                logits[0] += bias.to(logits.dtype)

                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

                current_input = next_token.to(initial_device)
                generated_ids = torch.cat([generated_ids, current_input], dim=-1)

                u_list.append(u_val)
                g_list.append(g_u_val)
                h_list.append(c_t[0].detach().to(torch.float32).cpu().numpy())

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        return (
            text,
            np.array(u_list, dtype=np.float64),
            np.array(g_list, dtype=np.float64),
            np.stack(h_list, axis=0),
        )


def compute_acf_eq30(u: np.ndarray, max_lag: int = 35) -> np.ndarray:
    """Exact ALife-J Eq. (30): denominator sum_{t=1}^T (U_t - U_bar)^2."""
    T = len(u)
    uc = u - np.mean(u)
    denom = float(np.sum(uc ** 2))
    if denom < 1e-15:
        return np.zeros(max_lag + 1)
    return np.array(
        [1.0]
        + [float(np.sum(uc[: T - lag] * uc[lag:]) / denom) for lag in range(1, max_lag + 1)]
    )


def plot_alife_figure4(
    u_t: np.ndarray,
    g_t: np.ndarray,
    h_t: np.ndarray,
    mu: float,
    sigma: float,
    out_prefix: str,
):
    T = len(u_t)
    steps = np.arange(1, T + 1)
    delta = sigma * math.sqrt(2.0 * math.log(2.0))
    u_low, u_high = mu - delta, mu + delta
    repulse_steps = int(np.sum(g_t < 0.0))

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig = plt.figure(figsize=(13.0, 8.2), dpi=300)
    gs = fig.add_gridspec(
        2, 2, width_ratios=[1.32, 1.0], height_ratios=[1.0, 1.0], hspace=0.32, wspace=0.24
    )

    ax_u = fig.add_subplot(gs[0, 0])
    ax_g = fig.add_subplot(gs[1, 0], sharex=ax_u)
    ax_acf = fig.add_subplot(gs[0, 1])
    ax_rp = fig.add_subplot(gs[1, 1])

    # (a) Normalized Semantic Similarity U_t
    u_ymin = min(float(np.min(u_t)) - 0.008, u_low - 0.010)
    u_ymax = max(float(np.max(u_t)) + 0.010, u_high + 0.012)

    ax_u.axhspan(u_ymin, u_low, color="#E0E0E0", alpha=0.40, label="Inactive Zone ($G = 0$)")
    ax_u.axhspan(u_low, u_high, color="#a6dba0", alpha=0.28, label="Attractive Zone ($G > 0$)")
    ax_u.axhspan(u_high, u_ymax, color="#f4a582", alpha=0.25, label="Repulsive Zone ($G < 0$)")
    ax_u.axhline(u_high, color="#008080", ls="--", lw=1.3, label=f"Ceiling $U_+ = {u_high:.4f}$")
    ax_u.axhline(mu, color="#444444", ls=":", lw=1.2, label=f"Center $\\mu = {mu:.3f}$")
    ax_u.axhline(u_low, color="#888888", ls="--", lw=1.0, label=f"Cutoff $U_- = {u_low:.4f}$")
    ax_u.plot(
        steps, u_t, color="#1b7837", marker="o", markersize=3.0, lw=1.5, label="Trajectory $U_t$"
    )
    ax_u.set_xlim(1, T)
    ax_u.set_ylim(u_ymin, u_ymax)
    ax_u.set_ylabel("Normalized Semantic Similarity $U_t$", fontsize=10.5)
    ax_u.set_title(
        f"(a) Semantic Trajectory $U_t$ ($\\mu={mu:.3f}, \\sigma={sigma:.3f}, T={T}$, State 2a)",
        fontsize=11.5,
        fontweight="bold",
    )
    ax_u.legend(loc="lower right", fontsize=8.0, ncol=2, framealpha=0.92)
    ax_u.grid(True, alpha=0.25)

    # (b) Feedback Response G(U_t)
    ax_g.axhline(0.0, color="#333333", ls="--", lw=1.0)
    ax_g.plot(steps, g_t, color="#2b5c8f", lw=1.4, zorder=3, label="Feedback $G(U_t)$")
    ax_g.fill_between(
        steps, 0, g_t, where=(g_t >= 0), interpolate=True,
        color="#a6dba0", alpha=0.55, label="Attraction ($G > 0$)"
    )
    ax_g.fill_between(
        steps, 0, g_t, where=(g_t < 0), interpolate=True,
        color="#f4a582", alpha=0.65, label=f"Repulsion ($G < 0$: {repulse_steps} steps)"
    )
    ax_g.set_xlim(1, T)
    ax_g.set_ylim(-1.05, 1.05)
    ax_g.set_xlabel("Generation Step $t$ (Tokens)", fontsize=10.5)
    ax_g.set_ylabel("Feedback Response $G(U_t)$", fontsize=10.5)
    ax_g.set_title("(b) State-Dependent Nonlinear Feedback $G(U_t)$", fontsize=11.5, fontweight="bold")
    ax_g.legend(loc="lower right", fontsize=8.5, framealpha=0.92)
    ax_g.grid(True, alpha=0.25)

    # (c) Autocorrelation Function ACF(tau) (Eq. 30)
    max_lag = min(35, T - 5)
    acf_vals = compute_acf_eq30(u_t, max_lag=max_lag)
    lags = np.arange(0, max_lag + 1)
    conf = 1.96 / math.sqrt(T)

    first_decorr = next((i for i in range(1, len(acf_vals)) if abs(acf_vals[i]) <= conf), None)
    print(
        f"[Diagnostics] mean(U)={np.mean(u_t):.4f}, repulse_steps={repulse_steps}/{T}, "
        f"first |ACF(tau)| <= {conf:.3f} at lag tau = {first_decorr}"
    )

    ax_acf.axhline(0.0, color="#333333", lw=0.9)
    ax_acf.axhspan(-conf, conf, color="gray", alpha=0.20, label="95% Confidence Band")
    ax_acf.vlines(lags, [0], acf_vals, color="#1b7837", lw=1.8)
    ax_acf.plot(lags, acf_vals, "o", color="#1b7837", markersize=4.0, label="$\\mathrm{ACF}(\\tau)$")
    ax_acf.set_xlim(-0.5, max_lag + 0.5)
    ax_acf.set_ylim(-0.55, 1.05)
    ax_acf.set_xlabel("Lag $\\tau$ (Tokens)", fontsize=10.5)
    ax_acf.set_ylabel("Autocorrelation $\\mathrm{ACF}(\\tau)$", fontsize=10.5)
    ax_acf.set_title("(c) Temporal Autocorrelation Function (ACF)", fontsize=11.5, fontweight="bold")
    ax_acf.legend(loc="upper right", fontsize=8.5)
    ax_acf.grid(True, alpha=0.25)

    # (d) State-Space Recurrence Matrix (Exact Eq. 31: Euclidean distance on h_t, 10% threshold)
    dist_mat = squareform(pdist(h_t, metric="euclidean"))
    eps_10 = float(np.percentile(dist_mat, 10.0))
    rp_bin = (dist_mat <= eps_10).astype(float)

    im_rp = ax_rp.imshow(
        dist_mat, origin="lower", cmap="viridis_r", interpolation="nearest",
        extent=[1, T, 1, T], aspect="equal"
    )
    ax_rp.contour(
        np.linspace(1, T, T), np.linspace(1, T, T), rp_bin,
        levels=[0.5], colors="white", linewidths=0.6, alpha=0.85
    )
    cbar = fig.colorbar(im_rp, ax=ax_rp, fraction=0.046, pad=0.04)
    cbar.set_label("Euclidean Distance $\\|\\mathbf{h}_i - \\mathbf{h}_j\\|_2$", fontsize=9.5)
    ax_rp.set_xlabel("Step $i$", fontsize=10.5)
    ax_rp.set_ylabel("Step $j$", fontsize=10.5)
    ax_rp.set_title("(d) State-Space Recurrence Matrix (10% threshold)", fontsize=11.5, fontweight="bold")

    fig.savefig(f"{out_prefix}.pdf", bbox_inches="tight", dpi=300)
    fig.savefig(f"{out_prefix}.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"✅ Saved canonical ALife-J Figure 4 to: {out_prefix}.pdf / .png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B")
    parser.add_argument("--task", choices=list(TASKS.keys()), default="happy-computer")
    parser.add_argument("--mu", type=float, default=0.500)
    parser.add_argument("--sigma", type=float, default=0.045)
    parser.add_argument("--alpha", type=float, default=15.0)
    parser.add_argument("--max_tokens", type=int, default=80)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=str, default="assets/alife_fig4_dynamical_signatures")
    args = parser.parse_args()

    cfg = TASKS[args.task]
    engine = ALifeFigure4Engine(model_name=args.model, use_4bit=("70b" in args.model.lower()))
    text, u_arr, g_arr, h_arr = engine.generate_with_states(
        prompt=cfg["prompt"],
        target_concepts=cfg["targets"],
        mu=args.mu,
        sigma=args.sigma,
        alpha=args.alpha,
        max_new_tokens=args.max_tokens,
        seed=args.seed,
    )
    print(f"Generated ({len(u_arr)} tokens): {text[:160]}...")
    plot_alife_figure4(u_arr, g_arr, h_arr, args.mu, args.sigma, args.out)