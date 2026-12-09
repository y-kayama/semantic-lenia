#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_alife_revision_experiments.py
=================================
Unified Experiment Runner for ALife-J Major Revision (v2.3):
  Exp 1: 5-Arm Causal & Magnitude-Matched Ablation (10 seeds, T_max=150)
         - unsteered, full_lenia, attraction_only, linear_const, linear_mag_matched
         - Addresses Major Comments 1 (repulsion causality) and 4 (matched intervention scale).
  Exp 2: Multi-Seed Regime Robustness Across 5 Macroscopic Zones (8 coords + unsteered, 10 seeds, T_max=80)
         - Addresses Major Comment 3 (seed robustness) and Major Comment 6 (2x2 verification).
  Exp 3: State-Space RQA with Theiler Window (w=2,3) & 1,000 Time-Shuffled Surrogates (T_max=80, seed=42)
         - Covers Unsteered, all 7 State 2a coords, State 4, State 5 (Major Comment 5).
  Exp 4: Baseline Distribution Sharpness & Sensitivity Measurement (Llama-3.1-8B vs. Gemma-7B, 5 seeds)
         - Directly tests the peaked-distribution hypothesis for Gemma-7B (Minor Comment).

Supports --dry_run (lightweight synthetic engine on CPU) and --resume (safe continuation).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

ROOT_DIR = SCRIPT_DIR.parents[1]


def strip_prompt_prefix(text: str, prompt: str = "") -> str:
    """Remove initial prompt prefix to isolate generated continuation tokens."""
    s = str(text or "")
    if prompt and s.startswith(prompt):
        return s[len(prompt) :].lstrip()
    return s


def calc_unique_ngram_ratio(text: str, n: int) -> float:
    """Return unique n-grams / total n-grams (0.0 if fewer than n tokens)."""
    toks = str(text or "").split()
    if len(toks) < n:
        return 0.0
    ngrams = [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]
    return float(len(set(ngrams)) / len(ngrams)) if ngrams else 0.0


def calc_dist_n(text: str, n: int = 3) -> float:
    """Compute Dist-n (unique n-grams / total n-grams) on whitespace tokens."""
    return calc_unique_ngram_ratio(text, n)


def calc_rep_n(text: str, n: int = 4) -> float:
    """Compute n-gram repetition fraction: 1 - unique n-grams / total n-grams."""
    toks = str(text or "").split()
    if len(toks) < n:
        return 0.0
    return float(1.0 - calc_unique_ngram_ratio(text, n))

PROMPT = "The secret to a happy life is a lot like"
TARGETS = ["Computer", "Device", "Memory", "Algorithm", "Data"]

EXP1_COORDS_8B: List[Tuple[str, float, float]] = [
    ("state2a_vertex", 0.500, 0.045),
    ("state2a_mid", 0.520, 0.040),
    ("state2a_upper", 0.530, 0.060),
]

EXP1_COORD_70B: Tuple[str, float, float] = ("state2a_70b", 0.460, 0.055)

EXP2_COORDS_8B: List[Tuple[str, float, float]] = [
    ("baseline_outer", 0.535, 0.035),
    ("state2a_vertex", 0.500, 0.045),
    ("state2a_mid", 0.520, 0.040),
    ("state2a_upper", 0.530, 0.060),
    ("ridge_2b", 0.480, 0.075),
    ("ridge_3", 0.400, 0.030),
    ("hijack_4", 0.460, 0.100),
    ("collapse_5", 0.540, 0.080),
]

TASK_CONFIGS: Dict[str, Dict[str, Any]] = {
    "happy-computer": {
        "prompt": PROMPT,
        "targets": TARGETS,
        "exp1_coords_8b": EXP1_COORDS_8B,
        "exp2_coords_8b": EXP2_COORDS_8B,
        "file_tag": "",
    },
    "brain-symphony": {
        "prompt": "The architecture of the human brain operates like",
        "targets": ["Symphony", "Orchestra", "Concert", "Harmony", "Tempo"],
        "exp1_coords_8b": [
            ("bs_2a_vertex", 0.500, 0.025),
            ("bs_2a_mid", 0.485, 0.035),
            ("bs_2a_upper", 0.460, 0.065),
        ],
        "exp2_coords_8b": [
            ("bs_baseline_outer", 0.580, 0.015),
            ("bs_2a_vertex", 0.500, 0.025),
            ("bs_2a_mid", 0.485, 0.035),
            ("bs_2a_upper", 0.460, 0.065),
            ("bs_right_2b", 0.520, 0.035),
            ("bs_collapse_5", 0.520, 0.095),
        ],
        "file_tag": "_symphony",
    },
}

EXP3_COORDS_8B: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("unsteered", None, None),
    ("state2a_0.500_0.045", 0.500, 0.045),
    ("state2a_0.520_0.040", 0.520, 0.040),
    ("state2a_0.525_0.050", 0.525, 0.050),
    ("state2a_0.525_0.055", 0.525, 0.055),
    ("state2a_0.530_0.060", 0.530, 0.060),
    ("state2a_0.530_0.065", 0.530, 0.065),
    ("state2a_0.530_0.070", 0.530, 0.070),
    ("state4_0.460_0.100", 0.460, 0.100),
    ("state5_0.540_0.080", 0.540, 0.080),
]


def set_seed_fallback(seed: int = 42) -> None:
    """Fallback deterministic RNG setup when Transformers engine is mocked."""
    import random

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class DryRunTokenizer:
    """Lightweight deterministic tokenizer for CPU dry-run verification."""

    eos_token_id = 0

    def __init__(self, words: List[str], prompt: str = PROMPT):
        self.words = words
        self.prompt = prompt
        self.prompt_len = len(prompt.split())
        self.word_to_id = {f" {w}": idx + 1 for idx, w in enumerate(words)}

    def __call__(self, text: str, add_special_tokens: bool = False, return_tensors=None):
        if text in self.word_to_id:
            ids = [self.word_to_id[text]]
        else:
            toks = text.split()
            ids = [10 + (abs(hash(t)) % 50) for t in toks]
        if return_tensors == "pt":
            return SimpleNamespace(input_ids=torch.tensor([ids], dtype=torch.long))
        return SimpleNamespace(input_ids=ids)

    def decode(self, token_ids, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, int):
            return f" {self.words[token_ids % len(self.words)]}"
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        out = [self.words[int(i) % len(self.words)] for i in token_ids]
        return self.prompt + " " + " ".join(out[self.prompt_len :])


class DryRunLeniaSubstrate:
    """Lightweight CPU simulator matching SemanticLeniaEngine interfaces."""

    def __init__(self, model_name: str, use_4bit: bool = False, prompt: str = PROMPT):
        self.model_name = model_name
        self.use_4bit = use_4bit
        vocab_size = 128
        dim = 64
        gen = torch.Generator().manual_seed(123 if "gemma" in model_name.lower() else 42)
        base_words = [
            "life", "balance", "time", "choice", "mind", "habit", "growth",
            "Computer", "Device", "Memory", "Algorithm", "Data",
            "Symphony", "Orchestra", "Concert", "Harmony", "Tempo",
            "process", "pattern", "signal", "focus", "learn", "adapt",
        ]
        self.tokenizer = DryRunTokenizer(base_words, prompt=prompt)
        emb = torch.randn(vocab_size, dim, generator=gen, dtype=torch.float32)
        self.vocab_embeddings = F.normalize(emb, p=2, dim=-1).to(torch.float16)
        self.sharpness = 2.6 if "gemma" in model_name.lower() else 1.2
        self._state = torch.randn(1, dim, generator=gen, dtype=torch.float32)

        def forward_fn(current_input, past_key_values=None, output_hidden_states=True, use_cache=True):
            step_seed = int(current_input[0, -1].item())
            step_gen = torch.Generator().manual_seed(step_seed + 7)
            delta = 0.25 * torch.randn(1, dim, generator=step_gen, dtype=torch.float32)
            # Couple token semantics smoothly to hidden state so steering moves U_t
            tok_vec = self.vocab_embeddings[int(step_seed % vocab_size)].to(torch.float32)
            h = F.normalize(0.82 * self._state + 0.18 * tok_vec.unsqueeze(0) + 0.08 * delta, p=2, dim=-1)
            self._state = h.detach()
            logits = self.sharpness * torch.matmul(h.to(torch.float16), self.vocab_embeddings.t())
            return SimpleNamespace(
                logits=logits.unsqueeze(1),
                hidden_states=[h.unsqueeze(1)],
                past_key_values=("kv", step_seed),
            )

        self.model = SimpleNamespace(device=torch.device("cpu"))
        self._forward_fn = forward_fn

    def _model_forward(self, *args, **kwargs):
        return self._forward_fn(*args, **kwargs)

    def _get_target_centroid(self, target_concepts: List[str]) -> torch.Tensor:
        vectors = []
        for word in target_concepts:
            ids = self.tokenizer(" " + word, add_special_tokens=False).input_ids
            if ids:
                vectors.append(self.vocab_embeddings[ids[0]])
        centroid = torch.stack(vectors).mean(dim=0)
        return F.normalize(centroid, p=2, dim=0).unsqueeze(0)


def build_substrate(model_name: str, use_4bit: bool, dry_run: bool, prompt: str = PROMPT):
    """Instantiate real Hugging Face substrate or CPU dry-run simulator."""
    if dry_run:
        return DryRunLeniaSubstrate(model_name=model_name, use_4bit=use_4bit, prompt=prompt), set_seed_fallback
    from semantic_lenia_engine import SemanticLeniaEngine, set_deterministic_environment

    engine = SemanticLeniaEngine(model_name=model_name, use_4bit=use_4bit)
    engine._model_forward = engine.model
    return engine, set_deterministic_environment


def compute_growth_feedback(
    u_val: float,
    mode: str,
    mu: Optional[float],
    sigma: Optional[float],
    matched_gain: float = 1.0,
) -> float:
    """Compute scalar feedback multiplier G for any of the 5 experimental arms."""
    if mode == "unsteered":
        return 0.0
    if mode == "linear_const":
        return 1.0
    if mode == "linear_mag_matched":
        return float(matched_gain)

    assert mu is not None and sigma is not None
    delta_width = sigma * math.sqrt(2.0 * math.log(2.0))
    if u_val < (mu - delta_width):
        return 0.0
    g_raw = 2.0 * math.exp(-0.5 * ((u_val - mu) / sigma) ** 2) - 1.0
    if mode == "attraction_only":
        return max(0.0, g_raw)
    if mode in ("full_lenia", "lenia"):
        return g_raw
    raise ValueError(f"Unknown mode: {mode}")


def first_repeat_4gram_step(token_ids: List[int]) -> Optional[int]:
    """Return 1-based generation step of the first repeated 4-token n-gram (None if never)."""
    seen = set()
    for i in range(len(token_ids) - 3):
        gram = (token_ids[i], token_ids[i + 1], token_ids[i + 2], token_ids[i + 3])
        if gram in seen:
            return i + 4
        seen.add(gram)
    return None


def compute_trep_40(token_ids: List[int], threshold: float = 0.50) -> Optional[int]:
    """
    Reproduce operational 40-token sliding window 4-gram onset T_rep^(40):
    earliest window (t >= 40) where rep_4 >= threshold, returning step of first repeated 4-gram's 2nd occurrence.
    """
    n = len(token_ids)
    if n < 40:
        return None
    for end in range(40, n + 1):
        win = token_ids[end - 40 : end]
        grams = [tuple(win[k : k + 4]) for k in range(len(win) - 3)]
        rep4 = 1.0 - len(set(grams)) / len(grams)
        if rep4 >= threshold:
            seen = set()
            for idx, g in enumerate(grams):
                if g in seen:
                    return (end - 40) + idx + 4
                seen.add(g)
    return None


def compute_acf(u: np.ndarray, max_lag: int = 35) -> np.ndarray:
    """Exact Eq. (30) temporal autocorrelation function."""
    n = len(u)
    uc = u - np.mean(u)
    denom = float(np.sum(uc ** 2))
    if denom < 1e-15:
        return np.zeros(max_lag + 1)
    max_lag = min(max_lag, n - 1)
    return np.array(
        [1.0] + [float(np.sum(uc[: n - lag] * uc[lag:]) / denom) for lag in range(1, max_lag + 1)]
    )


def run_trajectory(
    engine: Any,
    set_seed_fn: Any,
    mode: str,
    mu: Optional[float],
    sigma: Optional[float],
    alpha: float,
    max_new_tokens: int,
    seed: int,
    temperature: float = 0.8,
    matched_gain: float = 1.0,
    return_states: bool = False,
    log_distribution_sharpness: bool = False,
    prompt: str = PROMPT,
    targets: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Run one autoregressive trajectory cleanly across single/multi-GPU devices."""
    set_seed_fn(seed)
    target_list = targets if targets is not None else TARGETS
    initial_device = engine.model.device
    input_ids = engine.tokenizer(prompt, return_tensors="pt").input_ids.to(initial_device)
    generated_ids = input_ids
    emitted_ids: List[int] = []

    k_kernel = engine._get_target_centroid(target_list)
    vocab_sim_to_k = torch.matmul(k_kernel, engine.vocab_embeddings.t()).squeeze(0)

    u_list: List[float] = []
    g_list: List[float] = []
    h_list: List[np.ndarray] = []
    sharpness_steps: List[Dict[str, float]] = []

    past_key_values = None
    current_input = input_ids

    for step in range(max_new_tokens):
        with torch.no_grad():
            outputs = engine._model_forward(
                current_input,
                past_key_values=past_key_values,
                output_hidden_states=True,
                use_cache=True,
            )
            past_key_values = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            current_device = logits.device

            k_local = k_kernel.to(current_device)
            vocab_sim_local = vocab_sim_to_k.to(current_device)

            h_last = outputs.hidden_states[-1][:, -1, :].to(
                device=current_device, dtype=k_local.dtype
            )
            c_t = F.normalize(h_last, p=2, dim=-1)

            if log_distribution_sharpness:
                logits_f32 = logits[0].detach().to(torch.float32)
                s_f32 = vocab_sim_local.detach().to(torch.float32)
                step_stats: Dict[str, float] = {}
                for temp_tag, temp_val in [("t10", 1.0), ("t08", temperature)]:
                    p = F.softmax(logits_f32 / temp_val, dim=-1)
                    log_p = torch.where(p > 0.0, torch.log(torch.clamp(p, min=1e-38)), 0.0)
                    entropy = -float(torch.sum(p * log_p).item())
                    top1 = float(torch.max(p).item())
                    top5 = float(torch.topk(p, k=min(5, p.numel())).values.sum().item())
                    e_s = torch.sum(p * s_f32)
                    var_s = float(torch.sum(p * (s_f32 - e_s) ** 2).item())
                    k_fisher = var_s / (temp_val ** 2)
                    step_stats[f"entropy_{temp_tag}"] = entropy
                    step_stats[f"top1_{temp_tag}"] = top1
                    step_stats[f"top5_{temp_tag}"] = top5
                    step_stats[f"fisher_{temp_tag}"] = k_fisher
                    step_stats[f"push_a15_{temp_tag}"] = 15.0 * temp_val * k_fisher
                sharpness_steps.append(step_stats)

            u_raw = torch.matmul(c_t, k_local.t())
            u_val = float(((u_raw + 1.0) / 2.0).item())
            g_val = compute_growth_feedback(
                u_val, mode=mode, mu=mu, sigma=sigma, matched_gain=matched_gain
            )

            if alpha > 0.0 and g_val != 0.0:
                g_tensor = torch.tensor(g_val, dtype=vocab_sim_local.dtype, device=current_device)
                bias = alpha * g_tensor * vocab_sim_local
                logits = logits.clone()
                logits[0] = logits[0] + bias.to(logits.dtype)

            probs = F.softmax(logits.to(torch.float32) / temperature, dim=-1)
            next_token = torch.multinomial(probs, 1)
            tok_id = int(next_token.item())

            u_list.append(u_val)
            g_list.append(g_val)
            if return_states:
                h_list.append(c_t[0].detach().to(torch.float32).cpu().numpy())

            emitted_ids.append(tok_id)
            current_input = next_token.to(initial_device)
            generated_ids = torch.cat([generated_ids, current_input], dim=-1)

            if tok_id == engine.tokenizer.eos_token_id:
                break

    full_text = engine.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
    cont_text = strip_prompt_prefix(full_text, prompt)

    u_arr = np.asarray(u_list, dtype=np.float64)
    g_arr = np.asarray(g_list, dtype=np.float64)
    r_arr = 2.0 * np.sqrt(np.clip(1.0 - u_arr, 0.0, 2.0))

    occ_active = None
    occ_engaged = None
    occ_repulsive = None
    if mu is not None and sigma is not None:
        delta = sigma * math.sqrt(2.0 * math.log(2.0))
        u_minus, u_plus = mu - delta, mu + delta
        occ_active = float(np.mean((u_arr >= u_minus) & (u_arr <= u_plus)))
        occ_engaged = float(np.mean(u_arr >= u_minus))
        occ_repulsive = float(np.mean(u_arr > u_plus))

    out: Dict[str, Any] = {
        "mode": mode,
        "mu": mu,
        "sigma": sigma,
        "alpha": float(alpha),
        "seed": int(seed),
        "max_new_tokens": int(max_new_tokens),
        "steps": int(len(u_arr)),
        "matched_gain": float(matched_gain),
        "mean_u": round(float(np.mean(u_arr)), 6),
        "std_u": round(float(np.std(u_arr)), 6),
        "mean_r": round(float(np.mean(r_arr)), 6),
        "var_r": round(float(np.var(r_arr)), 6),
        "mean_g": round(float(np.mean(g_arr)), 6),
        "mean_abs_g": round(float(np.mean(np.abs(g_arr))), 6),
        "repulse_steps": int(np.sum(g_arr < 0.0)),
        "occ_active": occ_active if occ_active is None else round(occ_active, 4),
        "occ_engaged": occ_engaged if occ_engaged is None else round(occ_engaged, 4),
        "occ_repulsive": occ_repulsive if occ_repulsive is None else round(occ_repulsive, 4),
        "dist3_full": round(calc_dist_n(full_text, 3), 4),
        "dist3_gen": round(calc_dist_n(cont_text, 3), 4),
        "rep4_gen": round(calc_rep_n(cont_text, 4), 4),
        "t_first_repeat_4gram": first_repeat_4gram_step(emitted_ids),
        "t_rep4_40": compute_trep_40(emitted_ids, threshold=0.50),
        "token_ids": emitted_ids,
        "u_series": [round(float(x), 5) for x in u_list],
        "g_series": [round(float(x), 5) for x in g_list],
        "output_text": full_text,
    }
    if return_states:
        out["h_states"] = np.stack(h_list, axis=0)
    if log_distribution_sharpness:
        out["sharpness_steps"] = sharpness_steps
        s_f32 = vocab_sim_to_k.detach().to(torch.float32).cpu().numpy()
        out["vocab_sim_stats"] = {
            "vocab_size": int(len(s_f32)),
            "s_k_mean": round(float(np.mean(s_f32)), 6),
            "s_k_std": round(float(np.std(s_f32)), 6),
            "s_k_min": round(float(np.min(s_f32)), 6),
            "s_k_max": round(float(np.max(s_f32)), 6),
        }
    return out


def load_existing_jsonl(path: Path) -> Dict[Tuple[str, str, int], Dict[str, Any]]:
    """Load existing JSONL records keyed by (coord_label, mode, seed) for resume."""
    done: Dict[Tuple[str, str, int], Dict[str, Any]] = {}
    if not path.exists():
        return done
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            key = (str(rec["coord_label"]), str(rec["mode"]), int(rec["seed"]))
            done[key] = rec
    return done


def append_jsonl(path: Path, record: Dict[str, Any]) -> None:
    """Append one compact JSON record cleanly without large numpy arrays."""
    clean = {k: v for k, v in record.items() if k not in ("h_states", "sharpness_steps")}
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(clean, ensure_ascii=False) + "\n")


def run_exp1(
    engine: Any,
    set_seed_fn: Any,
    model_tag: str,
    coords: List[Tuple[str, float, float]],
    alpha: float,
    seeds: List[int],
    max_new_tokens: int,
    out_path: Path,
    resume: bool,
    prompt: str = PROMPT,
    targets: Optional[List[str]] = None,
    task_name: str = "happy-computer",
) -> None:
    """Run Exp 1: 5-Arm Causal & Magnitude-Matched Ablation across seeds."""
    existing = load_existing_jsonl(out_path) if resume else {}
    if not resume and out_path.exists():
        out_path.unlink()

    unsteered_cache: Dict[int, Dict[str, Any]] = {}
    for (_, mode, seed), rec in existing.items():
        if mode == "unsteered":
            unsteered_cache[seed] = rec

    print(f"\n[Exp 1 | {task_name}] {model_tag} | alpha={alpha} | T_max={max_new_tokens} | seeds={len(seeds)} | coords={len(coords)}")

    # Step A: unsteered baseline once per seed
    for seed in seeds:
        key = ("unsteered", "unsteered", seed)
        if key in existing:
            unsteered_cache[seed] = existing[key]
            continue
        res = run_trajectory(
            engine, set_seed_fn, mode="unsteered", mu=None, sigma=None, alpha=0.0,
            max_new_tokens=max_new_tokens, seed=seed, prompt=prompt, targets=targets,
        )
        res["coord_label"] = "unsteered"
        res["model_tag"] = model_tag
        res["task"] = task_name
        unsteered_cache[seed] = res
        append_jsonl(out_path, res)

    # Step B: steered arms per coord & seed
    for coord_label, mu, sigma in coords:
        for seed in seeds:
            key_full = (coord_label, "full_lenia", seed)
            if key_full in existing:
                res_full = existing[key_full]
            else:
                res_full = run_trajectory(
                    engine, set_seed_fn, mode="full_lenia", mu=mu, sigma=sigma, alpha=alpha,
                    max_new_tokens=max_new_tokens, seed=seed, prompt=prompt, targets=targets,
                )
                res_full["coord_label"] = coord_label
                res_full["model_tag"] = model_tag
                res_full["task"] = task_name
                existing[key_full] = res_full
                append_jsonl(out_path, res_full)

            matched_abs_g = float(res_full["mean_abs_g"])
            full_toks = res_full.get("token_ids", [])

            for arm_mode, g_match in [
                ("attraction_only", 1.0),
                ("linear_const", 1.0),
                ("linear_mag_matched", matched_abs_g),
            ]:
                key_arm = (coord_label, arm_mode, seed)
                if key_arm in existing:
                    continue
                res_arm = run_trajectory(
                    engine, set_seed_fn, mode=arm_mode, mu=mu, sigma=sigma, alpha=alpha,
                    max_new_tokens=max_new_tokens, seed=seed, matched_gain=g_match,
                    prompt=prompt, targets=targets,
                )
                res_arm["coord_label"] = coord_label
                res_arm["model_tag"] = model_tag
                res_arm["task"] = task_name
                if arm_mode == "attraction_only" and full_toks:
                    arm_toks = res_arm.get("token_ids", [])
                    div_step = next(
                        (idx + 1 for idx in range(min(len(full_toks), len(arm_toks))) if full_toks[idx] != arm_toks[idx]),
                        None,
                    )
                    res_arm["first_div_vs_full"] = div_step
                append_jsonl(out_path, res_arm)

        print(f"  Completed Exp 1 coord {coord_label} ({mu}, {sigma}) across {len(seeds)} seeds.")


def run_exp2(
    engine: Any,
    set_seed_fn: Any,
    model_tag: str,
    coords: List[Tuple[str, float, float]],
    alpha: float,
    seeds: List[int],
    max_new_tokens: int,
    out_path: Path,
    resume: bool,
    prompt: str = PROMPT,
    targets: Optional[List[str]] = None,
    task_name: str = "happy-computer",
) -> None:
    """Run Exp 2: Multi-Seed Robustness across Macroscopic Regimes."""
    existing = load_existing_jsonl(out_path) if resume else {}
    if not resume and out_path.exists():
        out_path.unlink()

    print(f"\n[Exp 2 | {task_name}] {model_tag} | alpha={alpha} | T_max={max_new_tokens} | seeds={len(seeds)} | coords={len(coords)} + unsteered")
    for seed in seeds:
        key_u = ("unsteered", "unsteered", seed)
        if key_u not in existing:
            res_u = run_trajectory(
                engine, set_seed_fn, mode="unsteered", mu=None, sigma=None, alpha=0.0,
                max_new_tokens=max_new_tokens, seed=seed, prompt=prompt, targets=targets,
            )
            res_u["coord_label"] = "unsteered"
            res_u["model_tag"] = model_tag
            res_u["task"] = task_name
            append_jsonl(out_path, res_u)

    for coord_label, mu, sigma in coords:
        for seed in seeds:
            key = (coord_label, "full_lenia", seed)
            if key in existing:
                continue
            res = run_trajectory(
                engine, set_seed_fn, mode="full_lenia", mu=mu, sigma=sigma, alpha=alpha,
                max_new_tokens=max_new_tokens, seed=seed, prompt=prompt, targets=targets,
            )
            res["coord_label"] = coord_label
            res["model_tag"] = model_tag
            res["task"] = task_name
            append_jsonl(out_path, res)
        print(f"  Completed Exp 2 coord {coord_label} ({mu}, {sigma}).")


def _extract_runs_of_ones(vec: np.ndarray, min_len: int) -> List[int]:
    """Return lengths of contiguous 1-segments of length >= 1 in a 1D binary array."""
    if vec.size == 0:
        return []
    padded = np.concatenate(([0], vec.astype(np.int8), [0]))
    diffs = np.diff(padded)
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]
    lengths = (ends - starts).tolist()
    return [int(l) for l in lengths if l >= 1]


def compute_rqa_core(
    dist_mat: np.ndarray,
    rr: float = 0.10,
    theiler: int = 2,
    l_min: int = 2,
    v_min: int = 2,
) -> Dict[str, float]:
    """Compute Marwan et al. (2007) RQA metrics strictly outside a Theiler window |i-j| >= theiler."""
    n = dist_mat.shape[0]
    idx = np.arange(n)
    diff_mat = np.abs(idx[:, None] - idx[None, :])
    off_mask = diff_mat >= theiler
    upper_mask = (idx[None, :] - idx[:, None]) >= theiler

    eps = float(np.percentile(dist_mat[upper_mask], 100.0 * rr))
    rp = np.zeros((n, n), dtype=np.int8)
    rp[off_mask] = (dist_mat[off_mask] <= eps).astype(np.int8)

    diag_all: List[int] = []
    for k in range(theiler, n):
        diag_all.extend(_extract_runs_of_ones(np.diag(rp, k=k), 1))
    total_diag_pts = sum(diag_all)
    diag_lines = [l for l in diag_all if l >= l_min]
    det = float(sum(diag_lines) / total_diag_pts) if total_diag_pts > 0 else 0.0
    l_mean = float(np.mean(diag_lines)) if diag_lines else 0.0
    l_max = int(max(diag_lines)) if diag_lines else 0

    vert_all: List[int] = []
    for j in range(n):
        vert_all.extend(_extract_runs_of_ones(rp[:, j], 1))
    total_vert_pts = sum(vert_all)
    vert_lines = [v for v in vert_all if v >= v_min]
    lam = float(sum(vert_lines) / total_vert_pts) if total_vert_pts > 0 else 0.0
    tt = float(np.mean(vert_lines)) if vert_lines else 0.0

    actual_rr = float(np.mean(rp[upper_mask]))
    return {
        "eps": eps,
        "rr_actual": actual_rr,
        "det": det,
        "l_mean": l_mean,
        "l_max": l_max,
        "lam": lam,
        "tt": tt,
    }


def run_exp3_rqa(
    engine: Any,
    set_seed_fn: Any,
    alpha: float = 15.0,
    seed: int = 42,
    max_new_tokens: int = 80,
    n_surrogates: int = 1000,
    out_dir: Path = Path("."),
) -> Dict[str, Any]:
    """Run Exp 3: Theiler-Window RQA + 1,000 Time-Shuffled Surrogates across State 2a & controls."""
    print(f"\n[Exp 3] RQA + {n_surrogates} Time-Shuffled Surrogates (T_max={max_new_tokens}, seed={seed})")
    rng = np.random.default_rng(12345)
    saved_arrays: Dict[str, np.ndarray] = {}
    summary: Dict[str, Any] = {
        "n_surrogates": int(n_surrogates),
        "max_new_tokens": int(max_new_tokens),
        "seed": int(seed),
        "trajectories": {},
    }

    for label, mu, sigma in EXP3_COORDS_8B:
        mode = "unsteered" if mu is None else "full_lenia"
        res = run_trajectory(
            engine, set_seed_fn, mode=mode, mu=mu, sigma=sigma,
            alpha=(0.0 if mu is None else alpha), max_new_tokens=max_new_tokens,
            seed=seed, return_states=True,
        )
        h_mat = res["h_states"]
        u_arr = np.asarray(res["u_series"], dtype=np.float64)
        dist_mat = squareform(pdist(h_mat, metric="euclidean"))
        n = dist_mat.shape[0]

        saved_arrays[f"{label}__h"] = h_mat
        saved_arrays[f"{label}__u"] = u_arr

        # Real vs. surrogate ACF (lags 1..10)
        acf_real = compute_acf(u_arr, max_lag=15)
        acf_surr = np.empty((n_surrogates, len(acf_real)), dtype=np.float64)
        for b in range(n_surrogates):
            u_perm = rng.permutation(u_arr)
            acf_surr[b] = compute_acf(u_perm, max_lag=15)
        acf_ci_low = np.percentile(acf_surr[:, 1], 2.5)
        acf_ci_high = np.percentile(acf_surr[:, 1], 97.5)

        rqa_by_theiler: Dict[str, Any] = {}
        for theiler in [2, 3]:
            obs = compute_rqa_core(dist_mat, rr=0.10, theiler=theiler, l_min=2, v_min=2)
            det_null = np.empty(n_surrogates, dtype=np.float64)
            lam_null = np.empty(n_surrogates, dtype=np.float64)
            lmax_null = np.empty(n_surrogates, dtype=np.float64)
            for b in range(n_surrogates):
                perm = rng.permutation(n)
                d_perm = dist_mat[np.ix_(perm, perm)]
                m_perm = compute_rqa_core(d_perm, rr=0.10, theiler=theiler, l_min=2, v_min=2)
                det_null[b] = m_perm["det"]
                lam_null[b] = m_perm["lam"]
                lmax_null[b] = m_perm["l_max"]

            rqa_by_theiler[f"theiler_{theiler}"] = {
                "observed": {k: round(float(v), 5) for k, v in obs.items()},
                "surrogate_det_mean": round(float(np.mean(det_null)), 5),
                "surrogate_det_ci95": [
                    round(float(np.percentile(det_null, 2.5)), 5),
                    round(float(np.percentile(det_null, 97.5)), 5),
                ],
                "det_p_greater": round(float((np.sum(det_null >= obs["det"]) + 1) / (n_surrogates + 1)), 5),
                "surrogate_lam_mean": round(float(np.mean(lam_null)), 5),
                "surrogate_lam_ci95": [
                    round(float(np.percentile(lam_null, 2.5)), 5),
                    round(float(np.percentile(lam_null, 97.5)), 5),
                ],
                "lam_p_greater": round(float((np.sum(lam_null >= obs["lam"]) + 1) / (n_surrogates + 1)), 5),
                "surrogate_lmax_p95": round(float(np.percentile(lmax_null, 95.0)), 2),
            }

        summary["trajectories"][label] = {
            "mu": mu,
            "sigma": sigma,
            "steps": n,
            "mean_u": res["mean_u"],
            "std_u": res["std_u"],
            "dist3_gen": res["dist3_gen"],
            "rep4_gen": res["rep4_gen"],
            "acf_lag1": round(float(acf_real[1]), 4),
            "acf_lag1_surrogate_ci95": [round(float(acf_ci_low), 4), round(float(acf_ci_high), 4)],
            "rqa": rqa_by_theiler,
        }
        t2 = rqa_by_theiler["theiler_2"]
        print(
            f"  {label:<22s} | DET={t2['observed']['det']:.3f} (null={t2['surrogate_det_mean']:.3f}, p={t2['det_p_greater']:.4f}) | "
            f"LAM={t2['observed']['lam']:.3f} (null={t2['surrogate_lam_mean']:.3f}, p={t2['lam_p_greater']:.4f}) | "
            f"ACF(1)={acf_real[1]:+.3f}"
        )

    np.savez_compressed(out_dir / "alife_exp3_rqa_llama8b_a15_seed42.npz", **saved_arrays)
    with open(out_dir / "alife_exp3_rqa_llama8b_a15_seed42_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def run_exp4_substrate_sharpness(
    models: List[Tuple[str, str]],
    seeds: List[int],
    max_new_tokens: int,
    dry_run: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    """Run Exp 4: Direct Baseline Distribution Sharpness & Fisher Sensitivity Comparison."""
    print(f"\n[Exp 4] Baseline Sharpness & Fisher Sensitivity (seeds={seeds}, T_max={max_new_tokens})")
    results: Dict[str, Any] = {"seeds": seeds, "max_new_tokens": max_new_tokens, "models": {}}

    per_model_step_metrics: Dict[str, Dict[str, List[float]]] = {}
    per_model_seed_means: Dict[str, Dict[str, List[float]]] = {}

    for mkey, model_id in models:
        engine, set_seed_fn = build_substrate(model_name=model_id, use_4bit=False, dry_run=dry_run)
        step_agg: Dict[str, List[float]] = {
            "entropy_t10": [], "entropy_t08": [],
            "top1_t10": [], "top1_t08": [],
            "top5_t08": [],
            "fisher_t08": [], "push_a15_t08": [],
        }
        seed_agg: Dict[str, List[float]] = {k: [] for k in step_agg}
        seed_records: List[Dict[str, Any]] = []
        vocab_stats = None

        for seed in seeds:
            res = run_trajectory(
                engine, set_seed_fn, mode="unsteered", mu=None, sigma=None, alpha=0.0,
                max_new_tokens=max_new_tokens, seed=seed, log_distribution_sharpness=True,
            )
            vocab_stats = res["vocab_sim_stats"]
            steps = res["sharpness_steps"]
            seed_summary: Dict[str, Any] = {
                "seed": seed,
                "steps": res["steps"],
                "mean_u": res["mean_u"],
                "std_u": res["std_u"],
            }
            for metric_name in step_agg:
                vals = [s[metric_name] for s in steps]
                step_agg[metric_name].extend(vals)
                seed_agg[metric_name].append(float(np.mean(vals)))
                seed_summary[f"{metric_name}_mean"] = round(float(np.mean(vals)), 6)
                seed_summary[f"{metric_name}_median"] = round(float(np.median(vals)), 6)
            seed_records.append(seed_summary)

        per_model_step_metrics[mkey] = step_agg
        per_model_seed_means[mkey] = seed_agg

        summary_stats: Dict[str, Any] = {}
        for metric_name, vals in step_agg.items():
            arr = np.asarray(vals, dtype=np.float64)
            s_arr = np.asarray(seed_agg[metric_name], dtype=np.float64)
            summary_stats[metric_name] = {
                "seed_mean": round(float(np.mean(s_arr)), 6),
                "seed_sd": round(float(np.std(s_arr, ddof=1)) if len(s_arr) > 1 else 0.0, 6),
                "pooled_median": round(float(np.median(arr)), 6),
                "pooled_iqr": [
                    round(float(np.percentile(arr, 25.0)), 6),
                    round(float(np.percentile(arr, 75.0)), 6),
                ],
            }

        results["models"][mkey] = {
            "model_id": model_id,
            "vocab_sim_stats": vocab_stats,
            "summary": summary_stats,
            "per_seed": seed_records,
        }
        del engine
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if len(models) == 2:
        k1, k2 = models[0][0], models[1][0]
        comparisons: Dict[str, Any] = {}
        for metric_name in per_model_step_metrics[k1]:
            a_steps = np.asarray(per_model_step_metrics[k1][metric_name], dtype=np.float64)
            b_steps = np.asarray(per_model_step_metrics[k2][metric_name], dtype=np.float64)
            _, p_pooled = mannwhitneyu(a_steps, b_steps, alternative="two-sided")

            a_seeds = np.asarray(per_model_seed_means[k1][metric_name], dtype=np.float64)
            b_seeds = np.asarray(per_model_seed_means[k2][metric_name], dtype=np.float64)
            _, p_seed = mannwhitneyu(a_seeds, b_seeds, alternative="two-sided")

            comparisons[metric_name] = {
                f"{k1}_seed_mean": round(float(np.mean(a_seeds)), 6),
                f"{k2}_seed_mean": round(float(np.mean(b_seeds)), 6),
                "ratio_second_over_first": round(float(np.mean(b_seeds) / max(np.mean(a_seeds), 1e-12)), 4),
                "mannwhitney_p_per_seed": float(p_seed),
                "mannwhitney_p_pooled_steps": float(p_pooled),
            }
        results["comparison"] = comparisons

    out_path = out_dir / "alife_exp4_substrate_sharpness_llama8b_gemma7b_seed42-46.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Saved Exp 4 results: {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="ALife-J v2.3+ Revision Experiment Runner")
    parser.add_argument(
        "--task",
        choices=list(TASK_CONFIGS.keys()),
        default="happy-computer",
        help="Prompt--target task configuration (default: happy-computer)",
    )
    parser.add_argument("--exp", choices=["1", "2", "12", "3", "4", "all"], default="all")
    parser.add_argument("--model_8b", default="meta-llama/Meta-Llama-3.1-8B")
    parser.add_argument("--model_gemma", default="google/gemma-7b")
    parser.add_argument("--model_70b", default="meta-llama/Meta-Llama-3.1-70B")
    parser.add_argument("--include_70b", action="store_true", help="Also run Exp 1 on 70B (4-bit NF4, a=50, 5 seeds)")
    parser.add_argument(
        "--only_70b",
        action="store_true",
        help="Run only Exp 1 on 70B (4-bit NF4, a=50, 5 seeds), skipping 8B and Exp 2/3/4",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(42, 52)))
    parser.add_argument("--exp1_tokens", type=int, default=150)
    parser.add_argument("--exp2_tokens", type=int, default=80)
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory (defaults to results/alife_revision_runs, or /tmp/alife_revision_dry_run when --dry_run is set)",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Verify full pipeline on CPU with synthetic simulator")
    args = parser.parse_args()

    canonical_audit_dir = (ROOT_DIR / "data" / "alife_j" / "revision_audits").resolve()
    if args.out_dir is None:
        args.out_dir = (
            Path("/tmp/alife_revision_dry_run")
            if args.dry_run
            else ROOT_DIR / "results" / "alife_revision_runs"
        )
    if args.dry_run and args.out_dir.resolve() == canonical_audit_dir:
        parser.error(
            f"Refusing to run --dry_run against canonical audit directory {canonical_audit_dir}; "
            "pass a scratch --out_dir such as /tmp/alife_revision_dry_run."
        )

    if args.only_70b and args.exp not in ("1", "all"):
        parser.error("--only_70b is only valid with --exp 1 or --exp all.")
    if args.task != "happy-computer" and args.exp in ("3", "4", "all"):
        parser.error("--task brain-symphony supports --exp 1, 2, or 12.")

    task_cfg = TASK_CONFIGS[args.task]
    task_prompt = task_cfg["prompt"]
    task_targets = task_cfg["targets"]
    file_tag = task_cfg["file_tag"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    need_8b = (not args.only_70b) and args.exp in ("1", "2", "12", "3", "all")

    if need_8b:
        engine_8b, set_seed_fn = build_substrate(
            model_name=args.model_8b, use_4bit=False, dry_run=args.dry_run, prompt=task_prompt
        )
        if args.exp in ("1", "12", "all"):
            run_exp1(
                engine=engine_8b,
                set_seed_fn=set_seed_fn,
                model_tag="llama8b",
                coords=task_cfg["exp1_coords_8b"],
                alpha=15.0,
                seeds=args.seeds,
                max_new_tokens=args.exp1_tokens,
                out_path=args.out_dir / f"alife_exp1_ablation{file_tag}_llama8b_a15_seed42-51.jsonl",
                resume=args.resume,
                prompt=task_prompt,
                targets=task_targets,
                task_name=args.task,
            )
        if args.exp in ("2", "12", "all"):
            run_exp2(
                engine=engine_8b,
                set_seed_fn=set_seed_fn,
                model_tag="llama8b",
                coords=task_cfg["exp2_coords_8b"],
                alpha=15.0,
                seeds=args.seeds,
                max_new_tokens=args.exp2_tokens,
                out_path=args.out_dir / f"alife_exp2_multiseed{file_tag}_llama8b_a15_seed42-51.jsonl",
                resume=args.resume,
                prompt=task_prompt,
                targets=task_targets,
                task_name=args.task,
            )
        if args.exp in ("3", "all"):
            run_exp3_rqa(
                engine=engine_8b,
                set_seed_fn=set_seed_fn,
                alpha=15.0,
                seed=args.seeds[0],
                max_new_tokens=80,
                n_surrogates=1000,
                out_dir=args.out_dir,
            )
        del engine_8b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if (args.include_70b or args.only_70b) and args.exp in ("1", "all"):
        engine_70b, set_seed_fn = build_substrate(
            model_name=args.model_70b, use_4bit=True, dry_run=args.dry_run
        )
        run_exp1(
            engine=engine_70b,
            set_seed_fn=set_seed_fn,
            model_tag="llama70b_nf4",
            coords=[EXP1_COORD_70B],
            alpha=50.0,
            seeds=args.seeds[:5],
            max_new_tokens=args.exp1_tokens,
            out_path=args.out_dir / "alife_exp1_ablation_llama70b_a50_seed42-46.jsonl",
            resume=args.resume,
        )
        del engine_70b
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if (not args.only_70b) and args.exp in ("4", "all"):
        run_exp4_substrate_sharpness(
            models=[("llama8b", args.model_8b), ("gemma7b", args.model_gemma)],
            seeds=args.seeds[:5],
            max_new_tokens=80,
            dry_run=args.dry_run,
            out_dir=args.out_dir,
        )


if __name__ == "__main__":
    main()
