# --- START OF FILE compute_table3_metrics_70b.py ---
import os
import numpy as np
import torch
import torch.nn.functional as F
import gc

# Import canonical engine from semantic_lenia_engine.py
from semantic_lenia_engine import (
    set_deterministic_environment,
    SemanticLeniaEngine,
)

# ==========================================
# ALife-J Table 3: 70B Full-D Orbital Metrics Configuration
# ==========================================
MODEL_KEY = "llama70b"
MODELS_DIR = {
    "llama70b": "meta-llama/Meta-Llama-3.1-70B",
}

PROMPT = "The secret to a happy life is a lot like"
TARGET_CONCEPTS = ["Computer", "Device", "Memory", "Algorithm", "Data"]
GLOBAL_SEED = 42

# Canonical ALife-J Table 3 coordinates (150-token horizon, alpha = 50.0):
#   "state_2a"        -> Deep Isomorphism (mu=0.460, sigma=0.055)
#   "outer_deflected" -> Repulsively Deflected outer boundary (mu=0.410, sigma=0.080)
TABLE3_PRESETS = {
    "state_2a": (0.460, 0.055),
    "outer_deflected": (0.410, 0.080),
}
PRESET = "outer_deflected"
MU, SIGMA = TABLE3_PRESETS[PRESET]
ALPHA = 50.0

# Extended 150-token horizon for trajectory metrics
MAX_TOKENS = 150


def calc_dist_n(text, n=3):
    """Standard NLP metric: N-gram lexical diversity (Dist-n) over prompt + continuation."""
    tokens = text.split()
    if len(tokens) < n:
        return 1.0
    ngrams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not ngrams:
        return 1.0
    return len(set(ngrams)) / len(ngrams)


class OrbitalMetricsEngine(SemanticLeniaEngine):
    """
    Extends SemanticLeniaEngine to record L2-normalized final hidden states
    and evaluate unsteered baseline, constant linear steering (G = 1), and Semantic Lenia.
    """

    def generate_with_metrics(
        self,
        prompt,
        target_concepts,
        mode="lenia",
        mu=0.5,
        sigma=0.1,
        alpha=30.0,
        max_new_tokens=150,
        temperature=0.8,
    ):
        initial_device = self.model.device
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(
            initial_device
        )
        generated_ids = input_ids

        k_kernel = self._get_target_centroid(target_concepts)
        vocab_sim_to_k = torch.matmul(k_kernel, self.vocab_embeddings.t()).squeeze(0)

        c_t_history = []
        past_key_values = None
        current_input = input_ids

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

                c_t = F.normalize(outputs.hidden_states[-1][:, -1, :], p=2, dim=-1)
                c_t_history.append(c_t.squeeze().cpu())  # Move to CPU for full-D radial metrics

                k_kernel_local = k_kernel.to(current_device)
                vocab_sim_local = vocab_sim_to_k.to(current_device)

                u_raw = torch.matmul(c_t, k_kernel_local.t())
                u_val = ((u_raw + 1.0) / 2.0).item()

                bias = 0.0

                if mode == "baseline":
                    bias = 0.0
                elif mode == "linear":
                    # Constant linear steering baseline (G(U_t) = 1)
                    bias = alpha * vocab_sim_local
                elif mode in ("lenia", "full"):
                    # Semantic Lenia closed-loop nonlinear feedback with lower cutoff
                    diff = u_val - mu
                    exponent = -0.5 * (diff / sigma) ** 2
                    g_u_val = 2.0 * np.exp(exponent) - 1.0

                    delta_width = sigma * np.sqrt(2.0 * np.log(2.0))
                    if u_val < (mu - delta_width):
                        g_u_val = 0.0

                    g_u = torch.tensor(
                        g_u_val, dtype=logits.dtype, device=current_device
                    )
                    bias = alpha * g_u * vocab_sim_local

                logits[0] += bias

                probs = F.softmax(logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, 1)

                current_input = next_token.to(initial_device)
                generated_ids = torch.cat(
                    [generated_ids, next_token.to(initial_device)], dim=-1
                )

                if next_token.item() == self.tokenizer.eos_token_id:
                    break

        text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
        c_history_tensor = torch.stack(c_t_history)

        # Compute full-D spherical radial metrics and angular velocity
        k_kernel_cpu = k_kernel.squeeze().cpu()
        distances = torch.norm(c_history_tensor - k_kernel_cpu, p=2, dim=-1).numpy()
        mean_radius = np.mean(distances)
        radius_var = np.var(distances)

        if len(c_history_tensor) > 1:
            cos_sims = torch.sum(c_history_tensor[:-1] * c_history_tensor[1:], dim=-1)
            cos_sims = torch.clamp(cos_sims, -1.0, 1.0)
            ang_vels = torch.acos(cos_sims).numpy()
            mean_ang_vel = np.mean(ang_vels)
        else:
            mean_ang_vel = 0.0

        dist_3 = calc_dist_n(text, n=3)

        return {
            "Method": mode.capitalize(),
            "Steps": len(c_history_tensor),
            "Mean_Radius": mean_radius,
            "Radius_Var": radius_var,
            "Ang_Vel": mean_ang_vel,
            "Dist_3": dist_3,
            "Text": text,
        }


def main():
    print(f"🚀 Starting Orbital Metrics Evaluation on {MODEL_KEY}...")
    engine = OrbitalMetricsEngine(model_name=MODELS_DIR[MODEL_KEY], use_4bit=True)

    print("\n" + "=" * 80)
    print(f"🎯 TASK: Happy -> Computer (preset={PRESET}, mu={MU}, sigma={SIGMA}, alpha={ALPHA})")
    print("=" * 80)

    results = []

    modes_to_test = ["baseline", "linear", "lenia"]

    for mode in modes_to_test:
        print(f"\n⚡ Running Mode: {mode.upper()}...")

        # Clear GPU memory and garbage collect between runs
        torch.cuda.empty_cache()
        gc.collect()

        set_deterministic_environment(GLOBAL_SEED)

        try:
            res = engine.generate_with_metrics(
                prompt=PROMPT,
                target_concepts=TARGET_CONCEPTS,
                mode=mode,
                mu=MU,
                sigma=SIGMA,
                alpha=ALPHA,
                max_new_tokens=MAX_TOKENS,
            )
            results.append(res)
            print(
                f"   => Steps: {res['Steps']} | Dist-3: {res['Dist_3']:.3f} | Ang.Vel: {res['Ang_Vel']:.4f}"
            )
            print(f"   => Generated Text: {res['Text']}")
        except Exception as e:
            print(f"   ❌ Error in {mode.upper()}: {e}")

    # Summary table output
    print("\n\n" + "=" * 85)
    print(
        f"{'Method':<12} | {'Steps':<5} | {'Mean Radius':<11} | {'Radius Var':<10} | {'Ang. Vel':<8} | {'Dist-3':<7}"
    )
    print("-" * 85)
    for r in results:
        print(
            f"{r['Method']:<12} | {r['Steps']:<5} | {r['Mean_Radius']:.4f}      | {r['Radius_Var']:.5f}    | {r['Ang_Vel']:.4f}   | {r['Dist_3']:.3f}"
        )
    print("=" * 85)


if __name__ == "__main__":
    main()
