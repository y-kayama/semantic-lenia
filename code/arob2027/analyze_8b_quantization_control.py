#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
analyze_8b_quantization_control.py
==================================
CPU-only analyzer for the AROB 2027 5-seed Llama-3.1-8B 4-bit NF4 vs. FP16
quantization control (Section 3 and Section 6 scaling comparison).

Reads normalized public logs under `data/arob2027/quant_control_8b_nf4/`
(`fp16/` and `nf4/` step JSONLs and summaries for seeds 42--46), the canonical
Llama-3.1-70B seed=42 baseline (`data/arob2027/baseline_800tok_llama70b_seed42.jsonl`),
and optional 800-token paired repulsion ablation JSONLs (`8B-FP16` vs. `8B-NF4`).
"""

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_WINDOWS: List[Tuple[str, int, int]] = [
    ("W1 (1-150)", 0, 150),
    ("W2 (151-400)", 150, 400),
    ("W3 (401-600)", 400, 600),
    ("W4 (601-800)", 600, 800),
]


def compute_lag1_autocorr(series: Sequence[float]) -> Optional[float]:
    """Return lag-1 Pearson autocorrelation Corr(U_t, U_{t+1})."""
    if len(series) < 3:
        return None
    x = np.asarray(series, dtype=np.float64)
    x0, x1 = x[:-1], x[1:]
    s0, s1 = float(np.std(x0)), float(np.std(x1))
    if s0 < 1e-15 or s1 < 1e-15:
        return 0.0
    return float(np.mean((x0 - np.mean(x0)) * (x1 - np.mean(x1))) / (s0 * s1))


def detect_repetition_onset(
    tokens: List[str], win: int = 120, min_step: int = 50, threshold: float = 0.35
) -> int:
    """
    Locate 1-based step of the second occurrence of the first repeated 4-gram
    inside the earliest sliding window where rep_4 >= threshold.
    """
    n = len(tokens)
    for start in range(min_step, n - win + 1):
        sub = tokens[start : start + win]
        ngrams = [tuple(sub[k : k + 4]) for k in range(len(sub) - 3)]
        if not ngrams:
            continue
        rep4 = 1.0 - (len(set(ngrams)) / len(ngrams))
        if rep4 >= threshold:
            seen = set()
            for k, ng in enumerate(ngrams):
                if ng in seen:
                    return start + k + 1
                seen.add(ng)
            return start + 1
    return n


def _paired_ttest_p(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Two-sided paired t-test p-value (uses scipy.stats when available)."""
    try:
        from scipy import stats as scipy_stats  # type: ignore

        _, p_val = scipy_stats.ttest_rel(a, b)
        return None if math.isnan(float(p_val)) else float(p_val)
    except Exception:
        return None


def _welch_ttest_p(a: Sequence[float], b: Sequence[float]) -> Optional[float]:
    """Two-sided Welch t-test p-value (uses scipy.stats when available)."""
    try:
        from scipy import stats as scipy_stats  # type: ignore

        _, p_val = scipy_stats.ttest_ind(a, b, equal_var=False)
        return None if math.isnan(float(p_val)) else float(p_val)
    except Exception:
        return None


def _extract_seed_from_name(path: Path) -> Optional[int]:
    m = re.search(r"seed(\d+)", path.name)
    return int(m.group(1)) if m else None


def discover_seed_files(group_dir: Path) -> Dict[int, Dict[str, Path]]:
    """Map seed -> {'jsonl': Path, 'summary': Path} inside a baseline subfolder."""
    by_seed: Dict[int, Dict[str, Path]] = {}
    if not group_dir.exists():
        return by_seed
    for p in sorted(group_dir.glob("*seed*.jsonl")):
        seed = _extract_seed_from_name(p)
        if seed is not None:
            by_seed.setdefault(seed, {})["jsonl"] = p
    for p in sorted(group_dir.glob("*seed*_summary.json")):
        seed = _extract_seed_from_name(p)
        if seed is not None:
            by_seed.setdefault(seed, {})["summary"] = p
    return by_seed


def summarize_baseline_jsonl(
    jsonl_path: Path, summary_path: Optional[Path] = None
) -> Dict[str, Any]:
    """Compute canonical W1--W4 metrics directly from a step JSONL log."""
    with jsonl_path.open("r", encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    summary = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if summary_path and summary_path.exists()
        else None
    )

    u_all = [float(r["U_t"]) for r in recs]
    kk_all = [float(r["K_k_sensitivity"]) for r in recs]
    sa_term_all = [float(r["S_attn_terminal_norm"]) for r in recs]
    stopped_by_eos = bool(recs and recs[-1].get("is_eos", False))
    if summary is not None and "stopped_by_eos" in summary:
        stopped_by_eos = bool(summary["stopped_by_eos"])

    windows: Dict[str, Dict[str, Any]] = {}
    for wname, start, end in DEFAULT_WINDOWS:
        sl = recs[start:end]
        if not sl:
            windows[wname] = {"count": 0}
            continue
        u_s = [float(r["U_t"]) for r in sl]
        kk_s = [float(r["K_k_sensitivity"]) for r in sl]
        vq_s = [float(r["V_q"]) for r in sl]
        sat_s = [float(r["S_attn_terminal_norm"]) for r in sl]
        windows[wname] = {
            "count": len(sl),
            "U_mean": float(np.mean(u_s)),
            "U_std": float(np.std(u_s)),
            "K_k_mean": float(np.mean(kk_s)),
            "V_q_median": float(np.median(vq_s)),
            "S_attn_terminal_norm_mean": float(np.mean(sat_s)),
            "r1_U": compute_lag1_autocorr(u_s),
        }

    return {
        "jsonl_file": jsonl_path.name,
        "summary_file": summary_path.name if summary_path else None,
        "dtype": summary.get("dtype") if summary else None,
        "n_steps": len(recs),
        "stopped_by_eos": stopped_by_eos,
        "U_mean_all": float(np.mean(u_all)),
        "U_std_all": float(np.std(u_all)),
        "r1_all": compute_lag1_autocorr(u_all),
        "K_k_mean_all": float(np.mean(kk_all)),
        "K_k_min_all": float(np.min(kk_all)),
        "K_k_lt_1e5_count": int(sum(1 for k in kk_all if k < 1e-5)),
        "S_attn_term_mean_all": float(np.mean(sa_term_all)),
        "windows": windows,
    }


def aggregate_seeds(per_seed: Dict[int, Dict[str, Any]], seeds: Sequence[int]) -> Dict[str, Any]:
    """Compute cross-seed mean +/- std across baseline runs."""
    w1_u_mean, w1_u_std, w1_kk, w1_r1, w1_sat = [], [], [], [], []
    eos_steps, collapse_fracs, sat_w4 = [], [], []
    for s in seeds:
        d = per_seed[s]
        w1 = d["windows"]["W1 (1-150)"]
        if w1.get("count", 0) > 0:
            w1_u_mean.append(w1["U_mean"])
            w1_u_std.append(w1["U_std"])
            w1_kk.append(w1["K_k_mean"])
            if w1.get("r1_U") is not None:
                w1_r1.append(w1["r1_U"])
            w1_sat.append(w1["S_attn_terminal_norm_mean"])
        eos_steps.append(d["n_steps"])
        collapse_fracs.append(d["K_k_lt_1e5_count"] / max(1, d["n_steps"]))
        w4 = d["windows"]["W4 (601-800)"]
        if w4.get("count", 0) > 0:
            sat_w4.append(w4["S_attn_terminal_norm_mean"])

    def _ms(arr: List[float]) -> Optional[Dict[str, float]]:
        if not arr:
            return None
        return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "n": len(arr)}

    return {
        "seeds": list(seeds),
        "W1_U_mean": _ms(w1_u_mean),
        "W1_sigma0": _ms(w1_u_std),
        "W1_K_k_mean": _ms(w1_kk),
        "W1_r1": _ms(w1_r1),
        "W1_S_attn_term": _ms(w1_sat),
        "W4_S_attn_term_reaching": _ms(sat_w4),
        "steps_mean_sd": _ms([float(x) for x in eos_steps]),
        "collapse_frac": _ms(collapse_fracs),
    }


def compute_precision_control_stats(
    fp16_per_seed: Dict[int, Dict[str, Any]],
    nf4_per_seed: Dict[int, Dict[str, Any]],
) -> Dict[str, Any]:
    """Compute paired 5-seed and W4 EOS-reaching statistics (8B-FP16 vs. 8B-NF4)."""
    common_seeds = sorted(set(fp16_per_seed.keys()) & set(nf4_per_seed.keys()))
    metrics_spec: List[Tuple[str, Any]] = [
        ("W1 sigma0", lambda d: float(d["windows"]["W1 (1-150)"]["U_std"])),
        ("W1 U_mean", lambda d: float(d["windows"]["W1 (1-150)"]["U_mean"])),
        ("W1 K_k_mean", lambda d: float(d["windows"]["W1 (1-150)"]["K_k_mean"])),
        ("W1 (1 - r1)", lambda d: 1.0 - float(d["windows"]["W1 (1-150)"]["r1_U"])),
        ("W1 S_attn^(L)", lambda d: float(d["windows"]["W1 (1-150)"]["S_attn_terminal_norm_mean"])),
        (
            "Collapse frac (K_k < 1e-5)",
            lambda d: float(d["K_k_lt_1e5_count"]) / max(1, int(d["n_steps"])),
        ),
    ]

    paired_metrics: List[Dict[str, Any]] = []
    for name, getter in metrics_spec:
        a = np.asarray([getter(fp16_per_seed[s]) for s in common_seeds], dtype=np.float64)
        b = np.asarray([getter(nf4_per_seed[s]) for s in common_seeds], dtype=np.float64)
        b_mean = float(np.mean(b))
        paired_metrics.append(
            {
                "metric": name,
                "n": len(common_seeds),
                "fp16_mean": float(np.mean(a)),
                "fp16_std": float(np.std(a)),
                "nf4_mean": b_mean,
                "nf4_std": float(np.std(b)),
                "ratio_fp16_over_nf4": (float(np.mean(a)) / b_mean) if abs(b_mean) > 1e-18 else None,
                "paired_p": _paired_ttest_p(a, b),
                "welch_p": _welch_ttest_p(a, b),
            }
        )

    w4_fp16 = [
        float(d["windows"]["W4 (601-800)"]["S_attn_terminal_norm_mean"])
        for _, d in sorted(fp16_per_seed.items())
        if d["windows"]["W4 (601-800)"].get("count", 0) > 0
    ]
    w4_nf4 = [
        float(d["windows"]["W4 (601-800)"]["S_attn_terminal_norm_mean"])
        for _, d in sorted(nf4_per_seed.items())
        if d["windows"]["W4 (601-800)"].get("count", 0) > 0
    ]
    nf4_m = float(np.mean(w4_nf4))
    w4_stat = {
        "metric": "W4 S_attn^(L) (EOS-reaching subset)",
        "n_fp16": len(w4_fp16),
        "fp16_mean": float(np.mean(w4_fp16)),
        "fp16_std": float(np.std(w4_fp16)),
        "n_nf4": len(w4_nf4),
        "nf4_mean": nf4_m,
        "nf4_std": float(np.std(w4_nf4)),
        "ratio_fp16_over_nf4": (float(np.mean(w4_fp16)) / nf4_m) if abs(nf4_m) > 1e-18 else None,
        "welch_p": _welch_ttest_p(w4_fp16, w4_nf4),
    }

    return {
        "common_seeds": common_seeds,
        "paired_metrics": paired_metrics,
        "w4_s_attn_terminal": w4_stat,
    }


def _w1_point_from_seed(seed_rec: Dict[str, Any]) -> Dict[str, float]:
    w1 = seed_rec["windows"]["W1 (1-150)"]
    return {
        "sigma0": float(w1["U_std"]),
        "K_k": float(w1["K_k_mean"]),
        "r1": float(w1["r1_U"]),
    }


def _w1_point_from_agg(agg: Dict[str, Any]) -> Dict[str, float]:
    return {
        "sigma0": float(agg["W1_sigma0"]["mean"]),
        "K_k": float(agg["W1_K_k_mean"]["mean"]),
        "r1": float(agg["W1_r1"]["mean"]),
    }


def compute_factorization(
    s_8b_fp16: Dict[str, float],
    s_8b_nf4: Dict[str, float],
    s_70b_nf4: Dict[str, float],
) -> Dict[str, float]:
    """Telescoping factorization of the AROB Section 6 one-step push ratio."""
    sig_quant = s_8b_fp16["sigma0"] / s_8b_nf4["sigma0"]
    sig_cap = s_8b_nf4["sigma0"] / s_70b_nf4["sigma0"]
    sig_total = s_8b_fp16["sigma0"] / s_70b_nf4["sigma0"]

    kk_quant = s_8b_fp16["K_k"] / s_8b_nf4["K_k"]
    kk_cap = s_8b_nf4["K_k"] / s_70b_nf4["K_k"]
    kk_total = s_8b_fp16["K_k"] / s_70b_nf4["K_k"]

    return {
        "sigma_ratio_quant": sig_quant,
        "sigma_ratio_cap": sig_cap,
        "sigma_ratio_total": sig_total,
        "kk_ratio_quant": kk_quant,
        "kk_ratio_cap": kk_cap,
        "kk_ratio_total": kk_total,
        "alpha_step_ratio_quant": sig_quant * kk_quant,
        "alpha_step_ratio_cap": sig_cap * kk_cap,
        "alpha_step_ratio_total": sig_total * kk_total,
        "alpha_70b_est": 15.0 * (sig_total * kk_total),
    }


def summarize_ablation_jsonl(path: Path) -> List[Dict[str, Any]]:
    """Pair full Lenia vs. attraction-only trajectories per (mu, sigma)."""
    recs = [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    grouped: Dict[Tuple[float, float], Dict[str, Dict[str, Any]]] = {}
    for r in recs:
        p = r["parameters"]
        key = (round(float(p["mu"]), 4), round(float(p["sigma"]), 4))
        mode = p["mode"]
        grouped.setdefault(key, {})[mode] = r

    rows: List[Dict[str, Any]] = []
    delta_c = math.sqrt(2.0 * math.log(2.0))
    for (mu, sigma), pair in sorted(grouped.items()):
        rl = pair.get("lenia")
        ra = pair.get("attraction_only")
        if not rl or not ra:
            continue
        tl = rl["trajectory"]
        ta = ra["trajectory"]
        tok_l = [d["token"] for d in tl]
        tok_a = [d["token"] for d in ta]
        div_step: Optional[int] = None
        for i in range(min(len(tok_l), len(tok_a))):
            if tok_l[i] != tok_a[i]:
                div_step = i + 1
                break

        trep120_l = detect_repetition_onset(tok_l, win=120, threshold=0.35)
        trep120_a = detect_repetition_onset(tok_a, win=120, threshold=0.35)
        trep40_l = detect_repetition_onset(tok_l, win=40, threshold=0.50)
        trep40_a = detect_repetition_onset(tok_a, win=40, threshold=0.50)

        mf_l = [float(d["m_fisher"]) for d in tl]
        mf_a = [float(d["m_fisher"]) for d in ta]
        med_l = float(np.median(mf_l))
        med_a = float(np.median(mf_a))
        common_len = min(len(tl), len(ta))
        w_start = max(0, min(trep120_l, trep120_a, common_len) - 1)
        w_end = max(w_start + 1, min(max(trep120_l, trep120_a), common_len))
        med_l_div = float(np.median(mf_l[w_start:w_end]))
        med_a_div = float(np.median(mf_a[w_start:w_end]))

        rows.append(
            {
                "mu": mu,
                "sigma": sigma,
                "U_plus": mu + delta_c * sigma,
                "len_full": len(tl),
                "len_attr": len(ta),
                "div_step": div_step,
                "repulse_steps": int(sum(1 for d in tl if float(d["g_growth"]) < 0.0)),
                "T_rep_120_full": trep120_l,
                "T_rep_120_attr": trep120_a,
                "T_rep_40_full": trep40_l,
                "T_rep_40_attr": trep40_a,
                "M_fisher_ratio_all": med_a / med_l if med_l > 0 else float("inf"),
                "M_fisher_ratio_div": med_a_div / med_l_div if med_l_div > 0 else float("inf"),
                "W_bar_full": float(np.mean([float(d["kl_div"]) for d in tl])),
                "W_bar_attr": float(np.mean([float(d["kl_div"]) for d in ta])),
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Analyze AROB 2027 5-seed 8B-NF4 vs. 8B-FP16 quantization control (CPU-only)."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/arob2027/quant_control_8b_nf4",
        help="Root directory containing fp16/ and nf4/ 5-seed logs plus 8B-NF4 ablation JSONL.",
    )
    parser.add_argument(
        "--baseline_70b",
        type=str,
        default="data/arob2027/baseline_800tok_llama70b_seed42.jsonl",
        help="Path to canonical 70B seed=42 baseline step JSONL.",
    )
    parser.add_argument(
        "--ablation_8b_fp16",
        type=str,
        default="data/arob2027/ablation_800tok_llama8b_a15_seed42.jsonl",
        help="Path to canonical 8B-FP16 800-token paired ablation JSONL.",
    )
    parser.add_argument(
        "--out_json",
        type=str,
        default=None,
        help="Optional output path to save structured JSON summary.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    fp16_files = discover_seed_files(data_dir / "fp16")
    nf4_files = discover_seed_files(data_dir / "nf4")
    if len(fp16_files) != 5 or len(nf4_files) != 5:
        raise FileNotFoundError(
            f"Expected 5 seeds each under {data_dir}/fp16 and {data_dir}/nf4; "
            f"found {len(fp16_files)} and {len(nf4_files)}."
        )

    fp16_per_seed = {
        s: summarize_baseline_jsonl(p["jsonl"], p.get("summary"))
        for s, p in sorted(fp16_files.items())
    }
    nf4_per_seed = {
        s: summarize_baseline_jsonl(p["jsonl"], p.get("summary"))
        for s, p in sorted(nf4_files.items())
    }

    p_70b = Path(args.baseline_70b)
    sum_70b_cand = p_70b.with_name(p_70b.stem + "_summary.json")
    s_70b = summarize_baseline_jsonl(p_70b, sum_70b_cand if sum_70b_cand.exists() else None)

    fp16_agg = aggregate_seeds(fp16_per_seed, sorted(fp16_per_seed.keys()))
    nf4_agg = aggregate_seeds(nf4_per_seed, sorted(nf4_per_seed.keys()))
    pstats = compute_precision_control_stats(fp16_per_seed, nf4_per_seed)
    fac_seed42 = compute_factorization(
        _w1_point_from_seed(fp16_per_seed[42]),
        _w1_point_from_seed(nf4_per_seed[42]),
        _w1_point_from_seed(s_70b),
    )
    fac_mean5 = compute_factorization(
        _w1_point_from_agg(fp16_agg),
        _w1_point_from_agg(nf4_agg),
        _w1_point_from_seed(s_70b),
    )

    ablation_comparison: Dict[str, List[Dict[str, Any]]] = {}
    p_ab_fp16 = Path(args.ablation_8b_fp16)
    p_ab_nf4 = data_dir / "ablation_800tok_llama8b_nf4_a15_seed42.jsonl"
    if p_ab_fp16.exists():
        ablation_comparison["8B-FP16"] = summarize_ablation_jsonl(p_ab_fp16)
    if p_ab_nf4.exists():
        ablation_comparison["8B-NF4"] = summarize_ablation_jsonl(p_ab_nf4)

    print("=== AROB 2027 5-Seed Llama-3.1-8B NF4 Quantization Control ===")
    for label, pmap in [("8B-FP16", fp16_per_seed), ("8B-NF4", nf4_per_seed)]:
        print(f"\n[{label}]")
        for s, rec in sorted(pmap.items()):
            w1 = rec["windows"]["W1 (1-150)"]
            w4 = rec["windows"]["W4 (601-800)"]
            w4_str = (
                f"{w4['S_attn_terminal_norm_mean']:.4f} (n_tok={w4['count']})"
                if w4.get("count", 0) > 0
                else "not reached (EOS)"
            )
            print(
                f"  seed={s}: steps={rec['n_steps']} ({'EOS' if rec['stopped_by_eos'] else 'MAX'}) | "
                f"W1 U={w1['U_mean']:.4f} +/- {w1['U_std']:.4f} | "
                f"W1 S_attn={w1['S_attn_terminal_norm_mean']:.4f} | W4 S_attn={w4_str}"
            )

    print("\n[Paired 5-Seed Comparison (8B-FP16 vs. 8B-NF4)]")
    for row in pstats["paired_metrics"]:
        print(
            f"  {row['metric']:<28s}: FP16={row['fp16_mean']:.6f} vs NF4={row['nf4_mean']:.6f} "
            f"| paired p={row['paired_p']:.4f}"
            if row["paired_p"] is not None
            else f"  {row['metric']:<28s}: FP16={row['fp16_mean']:.6f} vs NF4={row['nf4_mean']:.6f}"
        )
    w4s = pstats["w4_s_attn_terminal"]
    print(
        f"  {w4s['metric']:<28s}: FP16={w4s['fp16_mean']:.3f} (n={w4s['n_fp16']}) "
        f"vs NF4={w4s['nf4_mean']:.3f} (n={w4s['n_nf4']})"
    )

    print("\n[Section 6 One-Step Push Factorization (seed=42 / mean n=5)]")
    print(
        f"  seed=42 total ratio={fac_seed42['alpha_step_ratio_total']:.2f} "
        f"(quant={fac_seed42['alpha_step_ratio_quant']:.3f}x * cap={fac_seed42['alpha_step_ratio_cap']:.3f}x) "
        f"-> alpha_est*(70B)={fac_seed42['alpha_70b_est']:.1f}"
    )
    print(
        f"  mean n=5 total ratio={fac_mean5['alpha_step_ratio_total']:.2f} "
        f"(quant={fac_mean5['alpha_step_ratio_quant']:.3f}x * cap={fac_mean5['alpha_step_ratio_cap']:.3f}x) "
        f"-> alpha_est*(70B)={fac_mean5['alpha_70b_est']:.1f}"
    )

    # Assert exact concordance with AROB Section 3 (p.3)
    w1_sig = next(r for r in pstats["paired_metrics"] if r["metric"] == "W1 sigma0")
    assert round(w1_sig["nf4_mean"], 4) == 0.0133
    assert round(w1_sig["fp16_mean"], 4) == 0.0138
    if w1_sig["paired_p"] is not None:
        assert abs(w1_sig["paired_p"] - 0.6739) < 0.01
    assert w4s["n_nf4"] == 3 and w4s["n_fp16"] == 4
    assert round(w4s["nf4_mean"], 3) == 0.362
    assert round(w4s["fp16_mean"], 3) == 0.306

    payload = {
        "fp16_per_seed": fp16_per_seed,
        "nf4_per_seed": nf4_per_seed,
        "fp16_aggregate": fp16_agg,
        "nf4_aggregate": nf4_agg,
        "baseline_70b_seed42": s_70b,
        "precision_control_stats": pstats,
        "factorization": {"seed42": fac_seed42, "mean_n5": fac_mean5},
        "ablation_comparison": ablation_comparison,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nSaved JSON summary to {out_p}")

    print("\nPASS: 5-seed 8B-NF4 vs. 8B-FP16 metrics match AROB 2027 Section 3 & Section 6.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
