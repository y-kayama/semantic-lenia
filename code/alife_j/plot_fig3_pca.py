#!/usr/bin/env python3
"""
Canonical Figure 3 Generator (2D Trajectory-Only SVD PCA Projections):
- Generates canonical Figure 3 2D trajectory-only SVD PCA projections.
- Uses SemanticLeniaEngine from semantic_lenia_engine.py (Llama-3.1-8B FP16,
  Happy -> Computer, alpha = 15.0, T = 0.8, seed = 42, T_max = 80).
- Fits PCA strictly on the stacked normalized trajectory states c_hat_t (excluding k
  from the SVD fit, matching Section 4.7), then projects both c_hat_t and k.
- Uses canonical state labels: State 1 (Baseline Drift), State 2a (Deep Isomorphism),
  State 3 (Creative Leap), and State 4 (Context Hijack), with full axis labels and legends.
"""

import argparse
import math
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection

PROMPT = "The secret to a happy life is a lot like"
TARGET_CONCEPTS = ["Computer", "Device", "Memory", "Algorithm", "Data"]

TRAJECTORIES = [
    {
        "id": "drift",
        "label": "Baseline Drift (State 1)",
        "mode": "baseline",
        "mu": 0.580,
        "sigma": 0.070,
        "cmap": "Greys",
        "marker": "s",
    },
    {
        "id": "iso",
        "label": "Deep Isomorphism (State 2a)",
        "mode": "lenia",
        "mu": 0.530,
        "sigma": 0.060,
        "cmap": "Greens",
        "marker": "o",
    },
    {
        "id": "leap",
        "label": "Creative Leap (State 3)",
        "mode": "lenia",
        "mu": 0.400,
        "sigma": 0.030,
        "cmap": "cool",
        "marker": "D",
    },
    {
        "id": "hijack",
        "label": "Context Hijack (State 4)",
        "mode": "lenia",
        "mu": 0.460,
        "sigma": 0.100,
        "cmap": "Blues",
        "marker": "^",
    },
]


def calc_dist_n(text: str, n: int = 3) -> float:
    """Compute Dist-n lexical diversity over prompt plus generated sequence."""
    tokens = text.split()
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(ngrams)) / len(ngrams) if ngrams else 1.0


def fit_svd_pca(trajectory_matrix: np.ndarray, n_components: int = 2):
    """Fit centered SVD PCA strictly on trajectory states (excluding target k)."""
    mean_vec = np.mean(trajectory_matrix, axis=0, keepdims=True)
    centered = trajectory_matrix - mean_vec
    _, s_vals, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    total_var = float(np.sum(s_vals**2))
    explained_ratio = (s_vals[:n_components] ** 2) / max(total_var, 1e-15)
    return mean_vec[0], components, explained_ratio


def project_pca(vecs: np.ndarray, mean_vec: np.ndarray, components: np.ndarray) -> np.ndarray:
    """Project vectors onto the fitted PCA subspace."""
    return (vecs - mean_vec) @ components.T


def run_gpu_trajectories(model_name: str, alpha: float, max_tokens: int, temperature: float, seed: int):
    """Run canonical Llama-3.1-8B trajectories and record L2-normalized final states."""
    import torch
    import torch.nn.functional as F
    from semantic_lenia_engine import (
        SemanticLeniaEngine,
        set_deterministic_environment,
    )

    class ALifeFigure3Engine(SemanticLeniaEngine):
        def generate_with_states(
            self, prompt, target_concepts, mode, mu, sigma, alpha_val, max_new_tokens, temp
        ):
            initial_device = self.model.device
            input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(initial_device)
            generated_ids = input_ids
            k_kernel = self._get_target_centroid(target_concepts)
            vocab_sim_to_k = torch.matmul(k_kernel, self.vocab_embeddings.t()).squeeze(0)

            c_list = []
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

                    k_local = k_kernel.to(current_device)
                    sim_local = vocab_sim_to_k.to(current_device)
                    h_last = outputs.hidden_states[-1][:, -1, :].to(
                        device=current_device, dtype=k_local.dtype
                    )
                    c_t = F.normalize(h_last, p=2, dim=-1)
                    c_list.append(c_t[0].detach().to(torch.float32).cpu().numpy())

                    if mode in ("lenia", "full"):
                        u_val = ((torch.matmul(c_t, k_local.t()) + 1.0) / 2.0).item()
                        diff = u_val - mu
                        g_u_val = 2.0 * np.exp(-0.5 * (diff / sigma) ** 2) - 1.0
                        if u_val < (mu - delta_width):
                            g_u_val = 0.0
                        g_u = torch.tensor(g_u_val, dtype=sim_local.dtype, device=current_device)
                        logits[0] += (alpha_val * g_u * sim_local).to(logits.dtype)

                    probs = F.softmax(logits / temp, dim=-1)
                    next_token = torch.multinomial(probs, 1)
                    current_input = next_token.to(initial_device)
                    generated_ids = torch.cat([generated_ids, current_input], dim=-1)
                    if next_token.item() == self.tokenizer.eos_token_id:
                        break

            text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            k_np = k_kernel[0].detach().to(torch.float32).cpu().numpy()
            return text, np.stack(c_list, axis=0), k_np

    engine = ALifeFigure3Engine(model_name=model_name, use_4bit=("70b" in model_name.lower()))
    results = []
    k_vec = None
    for cfg in TRAJECTORIES:
        set_deterministic_environment(seed)
        text, vecs, k_np = engine.generate_with_states(
            PROMPT, TARGET_CONCEPTS, cfg["mode"], cfg["mu"], cfg["sigma"], alpha, max_tokens, temperature
        )
        k_vec = k_np
        dists = np.linalg.norm(vecs - k_np[None, :], axis=1)
        print(
            f"  {cfg['label']}: T={len(vecs)}, r_bar={np.mean(dists):.4f}, "
            f"V_r={np.var(dists):.5f}, Dist-3={calc_dist_n(text, 3):.3f}"
        )
        results.append({"config": cfg, "vectors": vecs})
    return results, k_vec


def run_dry_trajectories(dim: int = 128, n_steps: int = 80):
    """Generate synthetic unit-hypersphere trajectories to verify PCA and plotting on CPU."""
    rng = np.random.default_rng(42)
    k_vec = rng.normal(size=dim)
    k_vec /= np.linalg.norm(k_vec)
    centers = {
        "drift": np.roll(k_vec, 10) * 0.8 + k_vec * 0.2,
        "iso": k_vec * 0.9 + rng.normal(scale=0.1, size=dim),
        "leap": np.roll(k_vec, 25) * 0.7 - k_vec * 0.3,
        "hijack": k_vec * 0.95 + rng.normal(scale=0.06, size=dim),
    }
    results = []
    for cfg in TRAJECTORIES:
        base = centers[cfg["id"]]
        base = base / np.linalg.norm(base)
        state = base.copy()
        seq = []
        for _ in range(n_steps):
            state = 0.85 * state + 0.15 * base + rng.normal(scale=0.06, size=dim)
            state /= np.linalg.norm(state)
            seq.append(state.copy())
        results.append({"config": cfg, "vectors": np.stack(seq, axis=0)})
    return results, k_vec


def plot_gradient_line(ax, x, y, cmap_name: str, lw: float = 2.2):
    """Plot trajectory with light-to-dark color progression over generation steps."""
    points = np.array([x, y]).T.reshape(-1, 1, 2)
    segments = np.concatenate([points[:-1], points[1:]], axis=1)
    colors = np.linspace(0.30, 1.0, len(segments))
    lc = LineCollection(segments, cmap=cmap_name, norm=plt.Normalize(0.0, 1.0))
    lc.set_array(colors)
    lc.set_linewidth(lw)
    ax.add_collection(lc)


def create_pca_figure(results, k_vec, target_ids, fig_size, output_path: str, tag: str):
    """Fit trajectory-only SVD PCA on target_ids and render multi-panel Figure 3."""
    plot_results = [r for r in results if r["config"]["id"] in target_ids]
    stacked = np.vstack([r["vectors"] for r in plot_results])
    mean_vec, components, exp_var = fit_svd_pca(stacked, n_components=2)
    print(
        f"[{tag}] Explained variance: PC1={exp_var[0]*100:.2f}%, PC2={exp_var[1]*100:.2f}%"
    )

    k_2d = project_pca(k_vec[None, :], mean_vec, components)[0]
    proj_list = [project_pca(r["vectors"], mean_vec, components) for r in plot_results]
    all_pts = np.vstack(proj_list + [k_2d[None, :]])

    x_span = all_pts[:, 0].max() - all_pts[:, 0].min()
    y_span = all_pts[:, 1].max() - all_pts[:, 1].min()
    x_min, x_max = all_pts[:, 0].min() - 0.10 * x_span, all_pts[:, 0].max() + 0.10 * x_span
    y_min, y_max = all_pts[:, 1].min() - 0.10 * y_span, all_pts[:, 1].max() + 0.10 * y_span

    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(1, len(plot_results), figsize=fig_size, dpi=300, sharey=True)
    if len(plot_results) == 1:
        axes = [axes]

    for i, (res, vecs_2d) in enumerate(zip(plot_results, proj_list)):
        ax = axes[i]
        cfg = res["config"]

        for r_ring in np.linspace(0.08, 0.36, 4):
            ax.add_patch(
                plt.Circle(
                    (k_2d[0], k_2d[1]),
                    r_ring,
                    color="gray",
                    fill=False,
                    alpha=0.18,
                    linestyle=":",
                )
            )
        ax.scatter(
            k_2d[0],
            k_2d[1],
            color="gold",
            marker="*",
            s=420,
            edgecolor="black",
            linewidth=0.9,
            zorder=10,
            label=r"Projected target $\mathbf{x}^*$" if i == 0 else None,
        )
        plot_gradient_line(ax, vecs_2d[:, 0], vecs_2d[:, 1], cmap_name=cfg["cmap"], lw=2.3)

        ax.scatter(
            vecs_2d[0, 0],
            vecs_2d[0, 1],
            color="black",
            marker="o",
            s=100,
            edgecolor="white",
            linewidth=1.2,
            zorder=15,
            label="Start (Prompt)" if i == 0 else None,
        )
        end_color = plt.get_cmap(cfg["cmap"])(1.0)
        ax.scatter(
            vecs_2d[-1, 0],
            vecs_2d[-1, 1],
            color=end_color,
            marker=cfg["marker"],
            s=170,
            edgecolor="black",
            linewidth=1.0,
            zorder=15,
            label="End (t=80)" if i == 0 else None,
        )

        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_xlabel(f"PC1 ({exp_var[0]*100:.1f}%)", fontsize=11.5)
        if i == 0:
            ax.set_ylabel(f"PC2 ({exp_var[1]*100:.1f}%)", fontsize=11.5)
            ax.legend(loc="lower left", fontsize=9.0, framealpha=0.92)
        ax.tick_params(labelsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.text(
            0.5,
            -0.18,
            f"({i + 1}) {cfg['label']}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=12.0,
            fontweight="bold",
        )

    plt.tight_layout()
    plt.subplots_adjust(wspace=0.06, bottom=0.22)
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="meta-llama/Meta-Llama-3.1-8B")
    parser.add_argument("--alpha", type=float, default=15.0)
    parser.add_argument("--max_tokens", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--out_dir",
        type=str,
        default=None,
        help="Output directory (defaults to /tmp/fig3_dry_run when --dry_run is set, otherwise assets)",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Run CPU synthetic verification without loading LLM weights",
    )
    args = parser.parse_args()

    repo_assets = (Path(__file__).resolve().parents[2] / "assets").resolve()
    if args.out_dir is None:
        args.out_dir = "/tmp/fig3_dry_run" if args.dry_run else "assets"
    if args.dry_run and Path(args.out_dir).resolve() == repo_assets:
        parser.error(
            f"Refusing to run --dry_run against canonical publication directory {repo_assets}; "
            "pass a scratch --out_dir such as /tmp/fig3_dry_run."
        )

    if args.dry_run:
        res_list, k_centroid = run_dry_trajectories(n_steps=args.max_tokens)
    else:
        res_list, k_centroid = run_gpu_trajectories(
            args.model, args.alpha, args.max_tokens, args.temperature, args.seed
        )

    create_pca_figure(
        res_list,
        k_centroid,
        ["drift", "iso", "leap", "hijack"],
        fig_size=(18.5, 4.6),
        output_path=os.path.join(args.out_dir, "alife_fig3a_pca_global.png"),
        tag="Step1-Global",
    )
    create_pca_figure(
        res_list,
        k_centroid,
        ["iso", "leap"],
        fig_size=(10.5, 4.8),
        output_path=os.path.join(args.out_dir, "alife_fig3b_pca_local.png"),
        tag="Step2-Subspace",
    )
