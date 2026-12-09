#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
profile_baseline_800tok.py
==========================
AROB 2027 Unsteered Baseline Logit-Manifold Profiler (Canonical Edition)
Target Model: Meta-Llama-3.1-8B (FP16) or Meta-Llama-3.1-70B (4-bit NF4)
Description:
  - Executes unsteered (alpha = 0) natural generation up to 800 tokens to measure
    long-horizon evolution and autoregressive senescence at the logit boundary.
  - Precomputes the output-head unit-normalized target centroid k_hat
    (matching semantic_lenia_engine.py and AROB Eq. 3).
  - Stops naturally on EOS without EOS masking to prevent document-boundary resets.
  - Exports AROB Table 1 window summaries (W1-W4, S_attn^(L)/ln(L_kv), median V_q,
    and lag-1 autocorrelation r_1(U)) to a summary JSON file.
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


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


def set_deterministic_environment(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def compute_lag1_autocorr(series: List[float]) -> float:
    """Lag-1 autocorrelation r_1 = Corr(U_t, U_{t+1})."""
    if len(series) < 3:
        return 0.0
    x = np.asarray(series, dtype=np.float64)
    x0, x1 = x[:-1], x[1:]
    s0, s1 = np.std(x0), np.std(x1)
    if s0 < 1e-15 or s1 < 1e-15:
        return 0.0
    return float(np.mean((x0 - np.mean(x0)) * (x1 - np.mean(x1))) / (s0 * s1))


class LogitManifoldProfiler:
    def __init__(
        self,
        model_id: str = "meta-llama/Meta-Llama-3.1-8B",
        dtype: torch.dtype = torch.float16,
        use_4bit: bool = False,
        temperature: float = 0.8,
        top_k_fisher: int = 128,
    ):
        self.model_id = model_id
        self.dtype = dtype
        self.use_4bit = use_4bit
        self.temperature = temperature
        self.top_k_fisher = top_k_fisher

        print(
            f"[Init] Loading tokenizer & model: {model_id} "
            f"(dtype={dtype}, 4bit={use_4bit}) ..."
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model_id)

        if use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
            )
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                quantization_config=bnb_config,
                device_map="auto",
                attn_implementation="eager",
            )
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                model_id,
                torch_dtype=dtype,
                device_map="auto",
                attn_implementation="eager",
            )
        self.model.eval()

        self.input_device = self.model.get_input_embeddings().weight.device
        self.head_device = self.model.lm_head.weight.device

    @torch.no_grad()
    def compute_target_centroids(
        self, concept_words: List[str]
    ) -> Dict[str, torch.Tensor]:
        """
        Logit-level definition (exact match to semantic_lenia_engine.py & AROB Eq. 3):
        Individually L2-normalize the first-subword output weight row W_i(w) for each
        target word to v_w = W_i(w) / ||W_i(w)||_2, average across words, and L2-normalize
        the resulting mean to obtain k_hat.
        """
        w_out_weight = self.model.lm_head.weight.detach()  # [N, D] on head_device
        e_vecs = []

        for word in concept_words:
            tok_ids = self.tokenizer.encode(" " + word.strip(), add_special_tokens=False)
            if not tok_ids:
                raise ValueError(f"Failed to tokenize target concept word: {word}")

            first_id = tok_ids[0]
            v_w = F.normalize(
                w_out_weight[first_id].to(self.head_device, dtype=torch.float32),
                p=2,
                dim=-1,
            )
            e_vecs.append(v_w)

        k_hat = F.normalize(torch.stack(e_vecs, dim=0).mean(dim=0), p=2, dim=-1)

        # Compute S_k = W_out_norm @ k_hat and W_k = W_out @ k_hat in chunks to save VRAM
        vocab_size = w_out_weight.shape[0]
        s_k = torch.empty(vocab_size, device=self.head_device, dtype=torch.float32)
        w_k = torch.empty(vocab_size, device=self.head_device, dtype=torch.float32)

        chunk_size = 16384
        for start in range(0, vocab_size, chunk_size):
            end = min(start + chunk_size, vocab_size)
            w_chunk = w_out_weight[start:end].to(self.head_device, dtype=torch.float32)
            w_k[start:end] = torch.matmul(w_chunk, k_hat)
            w_chunk_norm = F.normalize(w_chunk, p=2, dim=-1)
            s_k[start:end] = torch.matmul(w_chunk_norm, k_hat)

        return {
            "k_hat": k_hat,  # [D] Canonical output-weight unit centroid
            "s_k": s_k,      # [N] Normalized cosine similarity structure vector [-1, 1]
            "w_k": w_k,      # [N] Unnormalized logit projection (pullback metric units)
        }

    @torch.no_grad()
    def compute_terminal_pullback_metrics(
        self, probs: torch.Tensor, top_k: int = 128
    ) -> Dict[str, float]:
        """
        Compute lower-bound eigenvalues of the pullback Fisher information matrix
        F_h = (1 / T^2) * W_out^T (diag(p) - p p^T) W_out with respect to the final-layer
        hidden state h_t over the top-K probability mass: K_max^(L), trace, participation
        ratio (PR), and covered probability mass.
        """
        p_vals, p_idx = torch.topk(probs, k=min(top_k, probs.numel()))
        w_sub = self.model.lm_head.weight[p_idx].to(
            self.head_device, dtype=torch.float32
        )  # [K, D]

        p_sum = p_vals.sum().clamp(min=1e-12)
        mu_w = torch.matmul(p_vals, w_sub) / p_sum  # [D]

        w_centered = w_sub - mu_w.unsqueeze(0)
        x_mat = torch.sqrt(p_vals).unsqueeze(1) * w_centered  # [K, D]

        gram_k = torch.matmul(x_mat, x_mat.T) / (self.temperature ** 2)  # [K, K]
        eigvals = torch.linalg.eigvalsh(gram_k).clamp(min=0.0)  # Ascending order [K]

        k_max = float(eigvals[-1].item())
        k_second = float(eigvals[-2].item()) if eigvals.numel() >= 2 else 0.0
        trace_f = float(eigvals.sum().item())
        sum_sq = float((eigvals ** 2).sum().item())
        participation_ratio = (trace_f ** 2 / sum_sq) if sum_sq > 1e-20 else 1.0

        return {
            "K_max_terminal": k_max,
            "K_second_terminal": k_second,
            "Fisher_trace_terminal": trace_f,
            "Fisher_PR_terminal": participation_ratio,
            "topk_prob_mass": float(p_sum.item()),
        }

    @staticmethod
    @torch.no_grad()
    def compute_attention_entropy(attentions: tuple) -> Dict[str, float]:
        """
        Compute multi-head attention Shannon entropy of the latest query token (index -1)
        over the preceding KV context:
        - S_attn_terminal_norm: final-layer S_attn^(L) / ln(L_kv) [AROB Table 1 primary metric]
        - S_attn_all_norm: all-layer mean / ln(L_kv)
        """
        all_entropies = []

        for attn_tensor in attentions:
            attn_last_q = attn_tensor[0, :, -1, :].float()  # [H, kv_len]
            ent_heads = -(
                attn_last_q * torch.log(attn_last_q.clamp(min=1e-12))
            ).sum(dim=-1)
            all_entropies.append(float(ent_heads.mean().item()))

        kv_len = attentions[0].shape[-1]
        norm_denom = math.log(kv_len) if kv_len > 1 else 1.0

        s_attn_all_raw = float(np.mean(all_entropies))
        s_attn_terminal_raw = float(all_entropies[-1])

        return {
            "S_attn_all_norm": (s_attn_all_raw / norm_denom) if kv_len > 1 else 0.0,
            "S_attn_terminal_norm": (s_attn_terminal_raw / norm_denom) if kv_len > 1 else 0.0,
            "S_attn_terminal_raw": s_attn_terminal_raw,
            "kv_len": kv_len,
        }

    @staticmethod
    def _summarize_window(records_slice: List[Dict]) -> Dict:
        """Compute Table 1 statistics over a trajectory window slice."""
        if not records_slice:
            return {
                "count": 0,
                "U_mean": None,
                "U_std": None,
                "K_k_mean": None,
                "V_q_median": None,
                "S_attn_terminal_norm_mean": None,
            }
        u_s = [r["U_t"] for r in records_slice]
        kk_s = [r["K_k_sensitivity"] for r in records_slice]
        vq_s = [r["V_q"] for r in records_slice]
        st_s = [r["S_attn_terminal_norm"] for r in records_slice]
        return {
            "count": len(records_slice),
            "U_mean": float(np.mean(u_s)),
            "U_std": float(np.std(u_s)),
            "K_k_mean": float(np.mean(kk_s)),
            "V_q_median": float(np.median(vq_s)),
            "S_attn_terminal_norm_mean": float(np.mean(st_s)),
            "r1_U": compute_lag1_autocorr(u_s),
        }

    @torch.no_grad()
    def run_baseline_manifold_profiling(
        self,
        prompt: str,
        concept_words: List[str],
        max_new_tokens: int = 800,
        seed: int = 42,
        deterministic_greedy: bool = False,
        window_vq: int = 33,
        output_dir: str = "./results_baseline_800tok",
    ) -> Dict:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        # 1. Precompute canonical W_out target centroid vector before setting sampling seeds
        target_info = self.compute_target_centroids(concept_words)
        k_hat = target_info["k_hat"]
        s_k = target_info["s_k"]
        w_k = target_info["w_k"]

        # 2. Initialize deterministic PRNG and cuDNN flags immediately before generation
        set_deterministic_environment(seed)

        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(
            self.input_device
        )
        prompt_len = input_ids.shape[1]

        outputs = self.model(
            input_ids=input_ids,
            output_hidden_states=True,
            output_attentions=True,
            use_cache=True,
        )
        past_key_values = outputs.past_key_values

        h_prompt_all = outputs.hidden_states[-1][0].to(
            self.head_device, dtype=torch.float32
        )
        mu_ctx = h_prompt_all.mean(dim=0)
        mu_ctx_hat = F.normalize(mu_ctx, p=2, dim=-1)

        h_prev = None
        v_prev = None
        q_history: List[float] = []
        records: List[Dict] = []
        generated_ids: List[int] = []
        stopped_by_eos = False

        t_start = time.time()

        for step in range(1, max_new_tokens + 1):
            h_t = outputs.hidden_states[-1][0, -1, :].to(
                self.head_device, dtype=torch.float32
            )
            h_norm_val = float(torch.norm(h_t, p=2).item())
            h_hat = h_t / max(h_norm_val, 1e-12)

            z_t = outputs.logits[0, -1, :].to(self.head_device, dtype=torch.float32)
            probs = F.softmax(z_t / self.temperature, dim=-1)

            # Normalized semantic similarity U_t with respect to canonical W_out centroid
            cos_k = float(torch.dot(h_hat, k_hat).item())
            u_t = 0.5 * (cos_k + 1.0)

            cos_ctx = float(torch.dot(h_hat, mu_ctx_hat).item())
            dist_from_ctx = float(torch.norm(h_t - mu_ctx, p=2).item())

            # (A) Directional Fisher sensitivity under logit perturbation: Var_{p_t}(S_k) / T^2
            expected_sk = float(torch.dot(probs, s_k).item())
            expected_sk2 = float(torch.dot(probs, s_k ** 2).item())
            var_sk = max(0.0, expected_sk2 - expected_sk ** 2)
            k_k_sensitivity = var_sk / (self.temperature ** 2)

            # (B) Target-aligned pullback Fisher metric with respect to hidden state: k_hat^T F_h k_hat
            expected_wk = float(torch.dot(probs, w_k).item())
            expected_wk2 = float(torch.dot(probs, w_k ** 2).item())
            var_wk = max(0.0, expected_wk2 - expected_wk ** 2)
            k_k_hidden_pullback = var_wk / (self.temperature ** 2)

            # Maximum terminal pullback eigenvalue K_max^(L)(t)
            pullback_stats = self.compute_terminal_pullback_metrics(
                probs, top_k=self.top_k_fisher
            )

            # Hidden-state step displacement kinematics
            if h_prev is not None:
                v_t = h_t - h_prev
                v_norm = float(torch.norm(v_t, p=2).item())
                cos_v_k = float(
                    torch.dot(v_t / max(v_norm, 1e-12), k_hat).item()
                )
                if v_prev is not None:
                    v_prev_norm = float(torch.norm(v_prev, p=2).item())
                    cos_v_turn = float(
                        torch.dot(v_t, v_prev).item()
                        / max(v_norm * v_prev_norm, 1e-12)
                    )
                    cos_v_turn = max(-1.0, min(1.0, cos_v_turn))
                    turn_angle_deg = math.degrees(math.acos(cos_v_turn))
                else:
                    turn_angle_deg = 0.0
                v_prev = v_t.clone()
            else:
                v_norm = 0.0
                cos_v_k = 0.0
                turn_angle_deg = 0.0
            h_prev = h_t.clone()

            # Multi-head attention Shannon entropy S_attn(t)
            attn_stats = self.compute_attention_entropy(outputs.attentions)

            # Next-token selection
            if deterministic_greedy:
                next_token_id = int(torch.argmax(probs).item())
            else:
                next_token_id = int(torch.multinomial(probs, num_samples=1).item())

            is_eos = next_token_id == self.tokenizer.eos_token_id

            p_chosen = max(float(probs[next_token_id].item()), 1e-12)
            q_t = 1.0 / p_chosen
            q_history.append(q_t)
            v_q = float(np.var(q_history[-window_vq:])) if len(q_history) >= 2 else 0.0

            p_nonzero = probs.clamp(min=1e-12)
            logit_entropy = float(-(probs * torch.log(p_nonzero)).sum().item())

            token_piece = self.tokenizer.decode([next_token_id])
            if not is_eos:
                generated_ids.append(next_token_id)

            k_max_term = pullback_stats["K_max_terminal"]
            anisotropy_alignment = (
                k_k_hidden_pullback / k_max_term if k_max_term > 1e-20 else 0.0
            )

            step_record = {
                "step": step,
                "token_id": next_token_id,
                "token_piece": token_piece,
                "is_eos": is_eos,
                "U_t": u_t,
                "cos_k": cos_k,
                "cos_ctx": cos_ctx,
                "dist_from_ctx": dist_from_ctx,
                "h_norm": h_norm_val,
                "v_norm": v_norm,
                "cos_v_k": cos_v_k,
                "turn_angle_deg": turn_angle_deg,
                "expected_S_k": expected_sk,
                "Var_S_k": var_sk,
                "K_k_sensitivity": k_k_sensitivity,
                "K_k_hidden_pullback": k_k_hidden_pullback,
                "K_max_terminal": k_max_term,
                "K_anisotropy_ratio": anisotropy_alignment,
                "K_second_terminal": pullback_stats["K_second_terminal"],
                "Fisher_trace_terminal": pullback_stats["Fisher_trace_terminal"],
                "Fisher_PR_terminal": pullback_stats["Fisher_PR_terminal"],
                "topk_prob_mass": pullback_stats["topk_prob_mass"],
                "p_chosen": p_chosen,
                "q_t": q_t,
                "V_q": v_q,
                "logit_entropy": logit_entropy,
                **attn_stats,
            }
            records.append(step_record)

            if is_eos:
                stopped_by_eos = True
                elapsed = time.time() - t_start
                print(
                    f"[EOS] Natural termination at step {step}/{max_new_tokens} "
                    f"({elapsed:.1f}s)"
                )
                break

            if step < max_new_tokens:
                next_input = torch.tensor(
                    [[next_token_id]], device=self.input_device
                )
                del outputs
                outputs = self.model(
                    input_ids=next_input,
                    past_key_values=past_key_values,
                    output_hidden_states=True,
                    output_attentions=True,
                    use_cache=True,
                )
                past_key_values = outputs.past_key_values

            if step % 100 == 0 or step == max_new_tokens:
                elapsed = time.time() - t_start
                print(
                    f"[Step {step:4d}/{max_new_tokens}] "
                    f"U_t={u_t:.4f} | K_k={k_k_sensitivity:.6f} | "
                    f"S_attn^(L)={attn_stats['S_attn_terminal_norm']:.3f} | "
                    f"V_q={v_q:.1f} | ({elapsed:.1f}s)"
                )

        full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)

        model_tag = "llama70b" if "70b" in self.model_id.lower() else "llama8b"
        jsonl_file = out_path / f"baseline_{max_new_tokens}tok_{model_tag}_seed{seed}.jsonl"
        with open(jsonl_file, "w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        n_rec = len(records)
        early_end = min(150, n_rec)
        late_start = max(0, n_rec - 200)

        u_vals = [r["U_t"] for r in records]
        kk_vals = [r["K_k_sensitivity"] for r in records]
        kmax_vals = [r["K_max_terminal"] for r in records]
        sattn_term_vals = [r["S_attn_terminal_norm"] for r in records]

        # Aggregate four temporal windows matching AROB Table 1 (W1: 1-150, W2: 151-400, W3: 401-600, W4: 601-800)
        windows_table1 = {
            "W1_1_150": self._summarize_window(records[0:150]),
            "W2_151_400": self._summarize_window(records[150:400]),
            "W3_401_600": self._summarize_window(records[400:600]),
            "W4_601_800": self._summarize_window(records[600:800]),
        }

        r1_all = compute_lag1_autocorr(u_vals)
        r1_w1 = compute_lag1_autocorr(u_vals[:early_end])

        summary = {
            "model_id": self.model_id,
            "dtype": "4bit_nf4" if self.use_4bit else str(self.dtype),
            "prompt": prompt,
            "concept_words": concept_words,
            "seed": seed,
            "temperature": self.temperature,
            "max_new_tokens": max_new_tokens,
            "actual_steps": n_rec,
            "stopped_by_eos": stopped_by_eos,
            "early_window_slice": [1, early_end],
            "late_window_slice": [late_start + 1, n_rec],
            "windows_overlap": early_end > late_start,
            "prompt_token_length": prompt_len,
            "r1_U_all": r1_all,
            "r1_U_W1": r1_w1,
            "natural_center_mu0_mean": float(np.mean(u_vals)),
            "natural_center_mu0_std": float(np.std(u_vals)),
            "natural_center_mu0_early": float(np.mean(u_vals[:early_end])),
            "natural_center_mu0_late": float(np.mean(u_vals[late_start:])),
            "K_k_sensitivity_mean": float(np.mean(kk_vals)),
            "K_k_sensitivity_early": float(np.mean(kk_vals[:early_end])),
            "K_k_sensitivity_late": float(np.mean(kk_vals[late_start:])),
            "K_k_collapse_steps_lt_1e5": int(sum(1 for k in kk_vals if k < 1e-5)),
            "K_k_sensitivity_min": float(min(kk_vals)) if kk_vals else None,
            "K_max_terminal_mean": float(np.mean(kmax_vals)),
            "K_max_terminal_early": float(np.mean(kmax_vals[:early_end])),
            "K_max_terminal_late": float(np.mean(kmax_vals[late_start:])),
            "S_attn_terminal_norm_mean": float(np.mean(sattn_term_vals)),
            "S_attn_terminal_norm_early": float(np.mean(sattn_term_vals[:early_end])),
            "S_attn_terminal_norm_late": float(np.mean(sattn_term_vals[late_start:])),
            "windows_W1_to_W4": windows_table1,
            "generated_text": full_text,
        }

        summary_file = out_path / f"baseline_{max_new_tokens}tok_{model_tag}_seed{seed}_summary.json"
        with open(summary_file, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print(f"\n[Done] Saved JSONL to {jsonl_file}")
        print(f"[Done] Saved Summary to {summary_file}")
        print(
            f"  -> Steps = {n_rec}/{max_new_tokens} (EOS={stopped_by_eos}) | "
            f"r1(W1) = {r1_w1:.4f}, r1(All) = {r1_all:.4f}"
        )
        print("  -> [AROB Table 1 Window Summary]")
        for w_name, w_stat in windows_table1.items():
            if w_stat["count"] > 0:
                print(
                    f"     {w_name:<11} (n={w_stat['count']:3d}): "
                    f"U = {w_stat['U_mean']:.4f} ± {w_stat['U_std']:.4f} | "
                    f"K_k = {w_stat['K_k_mean']:.6f} | "
                    f"S_attn^(L) = {w_stat['S_attn_terminal_norm_mean']:.3f} | "
                    f"V_q(med) = {w_stat['V_q_median']:.1f}"
                )
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="AROB 2027 Logit Baseline Manifold Profiler"
    )
    parser.add_argument("--model_id", type=str, default="meta-llama/Meta-Llama-3.1-8B")
    parser.add_argument("--task", type=str, choices=list(TASKS.keys()), default="computer")
    parser.add_argument("--max_new_tokens", type=int, default=800)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of seeds to run sequentially without reloading the model (overrides --seed)",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--dtype", type=str, choices=["fp16", "bf16"], default="fp16")
    parser.add_argument("--use_4bit", action="store_true")
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--output_dir", type=str, default="./results_baseline_800tok")
    args = parser.parse_args()

    selected_dtype = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    use_4bit_flag = args.use_4bit or ("70b" in args.model_id.lower())
    task_cfg = TASKS[args.task]
    seed_list = args.seeds if args.seeds else [args.seed]

    profiler = LogitManifoldProfiler(
        model_id=args.model_id,
        dtype=selected_dtype,
        use_4bit=use_4bit_flag,
        temperature=args.temperature,
        top_k_fisher=128,
    )

    for s in seed_list:
        print(f"\n=== Running seed={s} ===")
        profiler.run_baseline_manifold_profiling(
            prompt=task_cfg["prompt"],
            concept_words=task_cfg["targets"],
            max_new_tokens=args.max_new_tokens,
            seed=s,
            deterministic_greedy=args.greedy,
            output_dir=args.output_dir,
        )