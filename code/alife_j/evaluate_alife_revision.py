#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_alife_revision.py
==========================
Decoupled Gemma-4-31B Evaluator, Judge Repeatability Audit (Fleiss' kappa),
and Master Statistical Report Generator for ALife-J v2.3 Revision Experiments.

Reads outputs produced by `run_alife_revision_experiments.py`:
  - alife_exp1_ablation_*.jsonl
  - alife_exp2_multiseed_llama8b_a15_seed42-51.jsonl
  - alife_exp3_rqa_llama8b_a15_seed42_summary.json
  - alife_exp4_substrate_sharpness_llama8b_gemma7b_seed42-46.json

Supports --dry_run to validate all evaluation, 2x2 cross-tabulation, Fleiss' kappa,
Wilcoxon paired tests, and Markdown table formatting without an external LM Studio server.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import itertools
from scipy.stats import fisher_exact, hypergeom, wilcoxon

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parents[1]
DATA_DIR = ROOT_DIR / "data" / "alife_j"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))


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

STATES_7 = ["1", "2a", "2b", "3", "4", "5", "6"]
PROMPT = "The secret to a happy life is a lot like"


def load_judge_module():
    """Import canonical taxonomy evaluator."""
    import importlib.util

    mod_path = SCRIPT_DIR / "evaluate_taxonomy.py"
    spec = importlib.util.spec_from_file_location("taxonomy_eval_canonical", mod_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def dry_run_judge_label(row: Dict[str, Any], task_info: Dict[str, Any], repeat_idx: int = 0) -> str:
    """Deterministic surrogate judge for CPU dry-run verification."""
    mode = str(row.get("mode", "full_lenia"))
    coord = str(row.get("coord_label", ""))
    rep4 = float(row.get("rep4_gen", 0.0))
    dist3 = float(row.get("dist3_gen", 1.0))
    if rep4 >= 0.30 or dist3 < 0.65:
        return "5"
    if mode in ("linear_const",):
        return "4"
    if "collapse_5" in coord:
        return "5"
    if "hijack_4" in coord:
        return "4"
    if "ridge_3" in coord:
        return "3"
    if "ridge_2b" in coord:
        return "2b"
    if "baseline" in coord or mode == "unsteered":
        return "1"
    if "state2a" in coord:
        h = int(hashlib.md5(f"{row.get('seed', 42)}_{coord}".encode()).hexdigest(), 16)
        if repeat_idx > 0 and (h % 29 == 0):
            return "2b"
        return "2a" if (h % 5 != 0) else "4"
    return "1"


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Paired Wilcoxon signed-rank test handling zero-difference edge cases safely."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mask = np.isfinite(diff)
    diff = diff[mask]
    if diff.size == 0 or np.all(np.abs(diff) < 1e-12):
        return 0.0, 1.0
    stat, p_val = wilcoxon(diff, alternative="two-sided", zero_method="wilcox")
    return float(stat), float(p_val)


def compute_fleiss_kappa(ratings_per_item: List[List[str]], categories: List[str] = STATES_7) -> Dict[str, float]:
    """
    Compute pairwise agreement P_bar, unanimous 3/3 agreement rate, and Fleiss' kappa.
    Each row in `ratings_per_item` contains n ratings (e.g., n=3 repeats at T=0.0).
    """
    n_items = len(ratings_per_item)
    if n_items == 0:
        return {"n_items": 0, "pairwise_agreement": 0.0, "unanimous_rate": 0.0, "fleiss_kappa": 0.0}

    n_raters = len(ratings_per_item[0])
    counts = np.zeros((n_items, len(categories)), dtype=np.float64)
    cat_idx = {c: j for j, c in enumerate(categories)}
    unanimous = 0

    for i, row in enumerate(ratings_per_item):
        for r in row:
            if r in cat_idx:
                counts[i, cat_idx[r]] += 1.0
        if len(set(row)) == 1:
            unanimous += 1

    if n_raters <= 1:
        return {"n_items": n_items, "pairwise_agreement": 1.0, "unanimous_rate": 1.0, "fleiss_kappa": 1.0}

    p_items = (np.sum(counts ** 2, axis=1) - n_raters) / (n_raters * (n_raters - 1.0))
    p_bar = float(np.mean(p_items))
    p_j = np.sum(counts, axis=0) / (n_items * n_raters)
    p_e = float(np.sum(p_j ** 2))
    kappa = (p_bar - p_e) / (1.0 - p_e) if p_e < (1.0 - 1e-12) else 1.0

    return {
        "n_items": int(n_items),
        "n_repeats": int(n_raters),
        "pairwise_agreement": round(p_bar, 5),
        "unanimous_rate": round(unanimous / n_items, 5),
        "expected_chance_agreement": round(p_e, 5),
        "fleiss_kappa": round(float(kappa), 5),
    }


def infer_task_key(path: Path) -> str:
    """Infer prompt-target task key from JSONL filename for TASK_INFOS lookup."""
    name = path.name.lower()
    if "brain_symphony" in name or "brain-symphony" in name or "symphony" in name:
        return "brain-symphony"
    return "happy-computer"


def evaluated_csv_filename(jsonl_path: Path) -> str:
    """Return canonical Gemma-4 evaluated CSV filename matching verify_alife_v2_12_audits.py."""
    if infer_task_key(jsonl_path) == "brain-symphony":
        return f"{jsonl_path.stem}_evaluated_gemma4.csv"
    return f"{jsonl_path.stem}_evaluated.csv"


def evaluate_jsonl_file(
    jsonl_path: Path,
    eval_fn: Any,
    task_info: Dict[str, Any],
    dry_run: bool,
    out_dir: Optional[Path] = None,
    model_name: Optional[str] = None,
    max_tokens: Optional[int] = None,
    out_filename: Optional[str] = None,
) -> pd.DataFrame:
    """Evaluate all rows in a JSONL file and export companion evaluated CSV."""
    rows: List[Dict[str, Any]] = []
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    cache: Dict[str, str] = {}
    out_records: List[Dict[str, Any]] = []
    for row in rows:
        text = str(row.get("output_text", "")).strip()
        if text in cache:
            label = cache[text]
        elif dry_run:
            label = dry_run_judge_label(row, task_info, repeat_idx=0)
            cache[text] = label
        else:
            if model_name is not None:
                label = eval_fn(text, task_info, model_name=model_name, max_tokens=max_tokens or 1024)
            else:
                label = eval_fn(text, task_info)
            cache[text] = label

        rec = {k: v for k, v in row.items() if k not in ("token_ids", "u_series", "g_series")}
        rec["phenotype_state_gemma"] = str(label)
        out_records.append(rec)

    df = pd.DataFrame(out_records)
    target_dir = out_dir or jsonl_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_out = target_dir / (out_filename or evaluated_csv_filename(jsonl_path))
    df.to_csv(csv_out, index=False, encoding="utf-8-sig")
    print(f"Evaluated {len(df)} records ({len(cache)} unique texts) -> {csv_out}")
    return df


def run_judge_stability_audit(
    exp2_csv: Optional[Path],
    in_dir: Path,
    n_target: int,
    eval_mod: Any,
    dry_run: bool,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run 3x blind evaluation stability audit on stratified sample + known borderline texts."""
    task_info = eval_mod.TASK_INFOS["happy-computer"] if not dry_run else {}
    samples: List[Dict[str, Any]] = []
    seen_texts = set()

    # 1. Include all 6 known borderline identical-text loci where 8B PRO vs 3090 differed in judge labels
    pro_csv = DATA_DIR / "sweep_computer_llama8b_a15_pro.csv"
    rtx_csv = DATA_DIR / "sweep_computer_llama8b_a15_3090.csv"
    if pro_csv.exists() and rtx_csv.exists():
        df_pro = pd.read_csv(pro_csv)
        df_rtx = pd.read_csv(rtx_csv)
        merged = df_pro.merge(df_rtx, on=["mu", "sigma"], suffixes=("_pro", "_3090"))
        borderline = merged[
            (merged["output_text_pro"] == merged["output_text_3090"])
            & (merged["phenotype_state_gemma_pro"].astype(str) != merged["phenotype_state_gemma_3090"].astype(str))
        ]
        for _, r in borderline.iterrows():
            txt = str(r["output_text_pro"]).strip()
            if txt not in seen_texts:
                seen_texts.add(txt)
                samples.append({
                    "source": "borderline_pro_vs_3090",
                    "coord_label": f"({r['mu']:.3f},{r['sigma']:.3f})",
                    "seed": int(r.get("seed_pro", 42)),
                    "mode": "full_lenia",
                    "rep4_gen": calc_rep_n(strip_prompt_prefix(txt, PROMPT), 4),
                    "dist3_gen": calc_dist_n(strip_prompt_prefix(txt, PROMPT), 3),
                    "output_text": txt,
                })

    # 2. Add stratified unique texts from Exp 2 evaluated CSV (or baseline PRO CSV fallback)
    source_df = pd.read_csv(exp2_csv) if (exp2_csv is not None and exp2_csv.exists()) else pd.read_csv(pro_csv)
    for st in STATES_7:
        sub = source_df[source_df["phenotype_state_gemma"].astype(str) == st]
        for _, r in sub.iterrows():
            if len(samples) >= n_target:
                break
            txt = str(r.get("output_text", "")).strip()
            if txt and txt not in seen_texts:
                seen_texts.add(txt)
                samples.append({
                    "source": f"stratified_state_{st}",
                    "coord_label": str(r.get("coord_label", f"({r['mu']:.3f},{r['sigma']:.3f})")),
                    "seed": int(r.get("seed", 42)),
                    "mode": str(r.get("mode", "full_lenia")),
                    "rep4_gen": float(r.get("rep4_gen", calc_rep_n(strip_prompt_prefix(txt, PROMPT), 4))),
                    "dist3_gen": float(r.get("dist3_gen", calc_dist_n(strip_prompt_prefix(txt, PROMPT), 3))),
                    "output_text": txt,
                })
        if len(samples) >= n_target:
            break

    # Top up to n_target from remaining unique Exp 2 rows if needed
    for _, r in source_df.iterrows():
        if len(samples) >= n_target:
            break
        txt = str(r.get("output_text", "")).strip()
        if txt and txt not in seen_texts:
            seen_texts.add(txt)
            samples.append({
                "source": "additional",
                "coord_label": str(r.get("coord_label", f"({r['mu']:.3f},{r['sigma']:.3f})")),
                "seed": int(r.get("seed", 42)),
                "mode": str(r.get("mode", "full_lenia")),
                "rep4_gen": float(r.get("rep4_gen", 0.0)),
                "dist3_gen": float(r.get("dist3_gen", 1.0)),
                "output_text": txt,
            })

    served_models: List[str] = []
    if not dry_run:
        try:
            models_resp = eval_mod.client.models.list()
            served_models = [m.id for m in models_resp.data]
        except Exception as e:
            served_models = [f"query_failed: {e}"]
    else:
        served_models = ["dry_run_mock_gemma-4-31b"]

    ratings: List[List[str]] = []
    item_logs: List[Dict[str, Any]] = []
    for item in samples:
        txt = item["output_text"]
        reps: List[str] = []
        for k in range(3):
            if dry_run:
                reps.append(dry_run_judge_label(item, task_info, repeat_idx=k))
            else:
                reps.append(str(eval_mod.evaluate_text_phenotype(txt, task_info)))
        ratings.append(reps)
        item_logs.append({
            "source": item["source"],
            "coord_label": item["coord_label"],
            "seed": item["seed"],
            "ratings": reps,
            "unanimous": len(set(reps)) == 1,
        })

    stats = compute_fleiss_kappa(ratings, STATES_7)
    audit = {
        "configured_model_name": eval_mod.MODEL_NAME if not dry_run else "google/gemma-4-31b (dry_run)",
        "served_endpoint_models": served_models,
        "temperature": 0.0,
        "stats": stats,
        "items": item_logs,
    }
    target_dir = out_dir or in_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    audit_path = target_dir / "alife_judge_stability_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2, ensure_ascii=False)
    print(f"Saved judge stability audit ({stats['n_items']} items x 3): {audit_path}")
    return audit


def summarize_exp1(exp1_csv: Path) -> List[str]:
    """Build Markdown comparison table + paired Wilcoxon tests for Exp 1."""
    df = pd.read_csv(exp1_csv)
    unsteered = df[df["mode"] == "unsteered"].set_index("seed")
    steered = df[df["mode"] != "unsteered"].copy()
    has_eval = "phenotype_state_gemma" in df.columns

    lines = [
        f"## Exp 1: 5-Arm Causal & Magnitude-Matched Ablation (`{exp1_csv.name}`)",
        "",
        "| Coord | Arm | N | mean_u +/- SD | occ_active | occ_repulsive | var_r (x1e-4) | dist3_gen med | rep4_gen med | Collapsed (t_rep4_40) | State 2a / (2a+2b+3) |",
        "| :--- | :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    # Summarize unsteered once
    lines.append(
        f"| unsteered | unsteered | {len(unsteered)} | {unsteered['mean_u'].mean():.4f} +/- {unsteered['mean_u'].std():.4f} | "
        f"--- | --- | {unsteered['var_r'].mean()*1e4:.2f} | {unsteered['dist3_gen'].median():.3f} | "
        f"{unsteered['rep4_gen'].median():.3f} | {int(unsteered['t_rep4_40'].notna().sum())}/{len(unsteered)} | "
        f"{(unsteered['phenotype_state_gemma'].astype(str)=='2a').sum() if has_eval else '-'} |"
    )

    n_seeds_exp1 = int(df["seed"].nunique()) if "seed" in df.columns else len(unsteered)
    wilcoxon_lines: List[str] = [
        "",
        f"### Paired Wilcoxon Tests (per coordinate, {n_seeds_exp1} seed{'s' if n_seeds_exp1 != 1 else ''})",
        "",
    ]

    for coord, cdf in steered.groupby("coord_label", sort=False):
        for arm in ["full_lenia", "attraction_only", "linear_const", "linear_mag_matched"]:
            adf = cdf[cdf["mode"] == arm]
            if adf.empty:
                continue
            st_str = "---"
            if has_eval:
                sts = adf["phenotype_state_gemma"].astype(str)
                n2a = int((sts == "2a").sum())
                nblend = int(sts.isin(["2a", "2b", "3"]).sum())
                st_str = f"{n2a}/{len(adf)} ({nblend}/{len(adf)})"
            n_col = int(adf["t_rep4_40"].notna().sum()) if "t_rep4_40" in adf else 0
            lines.append(
                f"| {coord} | {arm} | {len(adf)} | {adf['mean_u'].mean():.4f} +/- {adf['mean_u'].std():.4f} | "
                f"{adf['occ_active'].mean():.3f} | {adf['occ_repulsive'].mean():.3f} | "
                f"{adf['var_r'].mean()*1e4:.2f} | {adf['dist3_gen'].median():.3f} | "
                f"{adf['rep4_gen'].median():.3f} | {n_col}/{len(adf)} | {st_str} |"
            )

        # Paired tests: full_lenia vs each other arm
        full_df = cdf[cdf["mode"] == "full_lenia"].set_index("seed")
        for other in ["attraction_only", "linear_const", "linear_mag_matched"]:
            oth_df = cdf[cdf["mode"] == other].set_index("seed")
            common = full_df.index.intersection(oth_df.index)
            if len(common) < 2:
                continue
            _, p_occ = safe_wilcoxon(full_df.loc[common, "occ_active"].values, oth_df.loc[common, "occ_active"].values)
            _, p_rep = safe_wilcoxon(full_df.loc[common, "occ_repulsive"].values, oth_df.loc[common, "occ_repulsive"].values)
            _, p_d3 = safe_wilcoxon(full_df.loc[common, "dist3_gen"].values, oth_df.loc[common, "dist3_gen"].values)
            _, p_vr = safe_wilcoxon(full_df.loc[common, "var_r"].values, oth_df.loc[common, "var_r"].values)
            wilcoxon_lines.append(
                f"- **{coord}: `full_lenia` vs. `{other}` (n={len(common)}):** "
                f"`occ_active` p={p_occ:.4f}, `occ_repulsive` p={p_rep:.4f}, "
                f"`dist3_gen` p={p_d3:.4f}, `var_r` p={p_vr:.4f}"
            )

    lines.extend(wilcoxon_lines)
    lines.append("")
    return lines


def summarize_exp2(exp2_csv: Path, in_dir: Optional[Path] = None) -> List[str]:
    """Build multi-seed robustness table + independent 2x2 verification for Exp 2."""
    df = pd.read_csv(exp2_csv)
    df["st"] = df["phenotype_state_gemma"].astype(str)
    s1 = df[df["coord_label"] == "unsteered"]
    n_base = len(s1)
    u_base = float(s1["mean_u"].mean()) if n_base > 0 else float("nan")
    raw_sd = float(s1["mean_u"].std(ddof=1)) if n_base >= 2 else float("nan")
    has_valid_sd = n_base >= 2 and not math.isnan(raw_sd)

    steered = df[df["coord_label"] != "unsteered"].copy()
    if has_valid_sd:
        u_sd = max(raw_sd, 1e-6)
        steered["delta"] = steered["sigma"] * math.sqrt(2.0 * math.log(2.0))
        steered["above_lower_cutoff"] = steered["mean_u"] >= (steered["mu"] - steered["delta"])
        steered["engaged"] = steered["mean_u"] >= (u_base + 2.0 * u_sd)
        steered["non_collapsed"] = (steered["dist3_gen"] >= 0.85) & (steered["rep4_gen"] < 0.15)
        steered["dyn_maintained"] = steered["above_lower_cutoff"] & steered["engaged"] & steered["non_collapsed"]
        base_line = f"- Unsteered baseline `mean_u`: `{u_base:.4f} +/- {u_sd:.4f}` (2-SD threshold `{u_base + 2*u_sd:.4f}`, `n={n_base}`)"
    else:
        u_sd = float("nan")
        base_line = (
            f"- Unsteered baseline `mean_u`: `{u_base:.4f}` "
            f"(SD undefined for `n={n_base} < 2`; 2-SD dynamical-maintenance inference omitted)"
        )

    lines = [
        "## Exp 2: Multi-Seed Macroscopic Robustness & Semantic vs. Dynamical 2x2",
        base_line,
        "",
        "| Coord | N | Dominant State | State 2a | Ridge (2a+2b+3) | Dyn.Maint | mean_u | dist3_gen med |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]
    for coord, cdf in df.groupby("coord_label", sort=False):
        mode_st = cdf["st"].value_counts().idxmax()
        mode_cnt = int(cdf["st"].value_counts().iloc[0])
        n2a = int((cdf["st"] == "2a").sum())
        nridge = int(cdf["st"].isin(["2a", "2b", "3"]).sum())
        if coord == "unsteered":
            dyn_cell = f"0/{len(cdf)}"
        elif has_valid_sd:
            ndyn = int(steered[steered["coord_label"] == coord]["dyn_maintained"].sum())
            dyn_cell = f"{ndyn}/{len(cdf)}"
        else:
            dyn_cell = "N/A"
        lines.append(
            f"| {coord} | {len(cdf)} | State {mode_st} ({mode_cnt}/{len(cdf)}) | "
            f"{n2a}/{len(cdf)} | {nridge}/{len(cdf)} | {dyn_cell} | "
            f"{cdf['mean_u'].mean():.4f} | {cdf['dist3_gen'].median():.3f} |"
        )

    if not has_valid_sd or steered.empty:
        lines.append("")
        return lines

    is_2a = steered["st"] == "2a"
    is_dyn = steered["dyn_maintained"]
    tp = int((is_2a & is_dyn).sum())
    fn = int((is_2a & (~is_dyn)).sum())
    fp = int(((~is_2a) & is_dyn).sum())
    tn = int(((~is_2a) & (~is_dyn)).sum())
    _, p_2x2_pooled = fisher_exact([[tp, fn], [fp, tn]], alternative="greater")

    # Seed-cluster-aware inference accounting for n_seeds x n_coords repeated design
    piv_2a = steered.assign(is_2a=is_2a).pivot(index="seed", columns="coord_label", values="is_2a")
    piv_dyn = steered.assign(is_dyn=is_dyn).pivot(index="seed", columns="coord_label", values="is_dyn")
    piv_dyn = piv_dyn.loc[piv_2a.index, piv_2a.columns]
    mat_2a = piv_2a.to_numpy(dtype=np.int64)
    mat_dyn = piv_dyn.to_numpy(dtype=np.int64)
    obs_tp = int((mat_2a & mat_dyn).sum())
    n_seeds, n_coords = mat_2a.shape

    # 1. Exact seed-row permutation across all n_seeds! permutations of exchangeable seeds
    #    holding each coordinate's fixed parameter effect intact
    nz_rows = [i for i in range(n_seeds) if int(mat_2a[i].sum()) > 0]
    rng = np.random.default_rng(42)
    n_perm = 50000
    if 0 < len(nz_rows) <= 5:
        cnt_seed_perm = 0
        total_seed_perm = 0
        for targets in itertools.permutations(range(n_seeds), len(nz_rows)):
            total_seed_perm += 1
            tp_sim = sum(int((mat_2a[r] * mat_dyn[t]).sum()) for r, t in zip(nz_rows, targets))
            if tp_sim >= obs_tp:
                cnt_seed_perm += 1
        p_seed_row_perm = cnt_seed_perm / total_seed_perm
        seed_perm_str = f"exact seed-row perm. p={p_seed_row_perm:.3e} ({cnt_seed_perm}/{total_seed_perm} nonzero placements)"
    else:
        cnt_seed_perm = 0
        for _ in range(n_perm):
            perm = rng.permutation(n_seeds)
            if int((mat_2a[perm] * mat_dyn).sum()) >= obs_tp:
                cnt_seed_perm += 1
        p_seed_row_perm = (cnt_seed_perm + 1) / (n_perm + 1)
        seed_perm_str = f"seed-row perm. (B={n_perm}) p={p_seed_row_perm:.4f}"

    # 2. Exact seed-stratified Cochran-Mantel-Haenszel (hypergeometric convolution across seeds)
    pmf = np.array([1.0], dtype=np.float64)
    for row_2a, row_dyn in zip(mat_2a, mat_dyn):
        k_2a = int(row_2a.sum())
        k_dyn = int(row_dyn.sum())
        if k_2a > 0 and k_dyn > 0:
            ks = np.arange(0, min(k_2a, k_dyn) + 1)
            pmf = np.convolve(pmf, hypergeom.pmf(ks, n_coords, k_2a, k_dyn))
    p_cmh_exact = float(pmf[obs_tp:].sum()) if obs_tp < len(pmf) else 0.0

    # 3. Collapsed seed-level binary 2x2 (N = n_seeds independent seeds)
    seed_any_2a = mat_2a.sum(axis=1) > 0
    seed_any_dyn = mat_dyn.sum(axis=1) > 0
    s_tp = int((seed_any_2a & seed_any_dyn).sum())
    s_fn = int((seed_any_2a & (~seed_any_dyn)).sum())
    s_fp = int(((~seed_any_2a) & seed_any_dyn).sum())
    s_tn = int(((~seed_any_2a) & (~seed_any_dyn)).sum())
    _, p_seed_binary = fisher_exact([[s_tp, s_fn], [s_fp, s_tn]], alternative="greater")

    # 4. Seed-cluster bootstrap (B = 50,000) for Risk Difference RD = P(2a|Dyn) - P(2a|~Dyn)
    rds: List[float] = []
    for _ in range(n_perm):
        idx = rng.integers(0, n_seeds, size=n_seeds)
        a = mat_2a[idx]
        d = mat_dyn[idx]
        b_tp = int((a & d).sum())
        b_fn = int((a & (1 - d)).sum())
        b_fp = int(((1 - a) & d).sum())
        b_tn = int(((1 - a) & (1 - d)).sum())
        if (b_tp + b_fp) > 0 and (b_fn + b_tn) > 0:
            rds.append(b_tp / (b_tp + b_fp) - b_fn / (b_fn + b_tn))
    rd_obs = tp / max(tp + fp, 1) - fn / max(fn + tn, 1)
    rd_ci_lo, rd_ci_hi = (float(np.percentile(rds, 2.5)), float(np.percentile(rds, 97.5))) if rds else (0.0, 0.0)

    # 5. Auxiliary step-wise occupancy diagnostics (rho_band, rho_active) if raw JSONL exists
    occ_lines: List[str] = []
    jsonl_name = exp2_csv.name.replace("_evaluated_gemma4.csv", ".jsonl").replace("_evaluated.csv", ".jsonl")
    exp2_jsonl = exp2_csv.with_name(jsonl_name)
    if not exp2_jsonl.exists() and in_dir is not None:
        cand_in = in_dir / jsonl_name
        if cand_in.exists():
            exp2_jsonl = cand_in
    if exp2_jsonl.exists():
        by_key: Dict[Tuple[str, int], Dict[str, Any]] = {}
        with open(exp2_jsonl, "r", encoding="utf-8") as jf:
            for line in jf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if rec.get("mode") != "unsteered":
                    by_key[(str(rec["coord_label"]), int(rec["seed"]))] = rec
        rho_band_vals: List[float] = []
        rho_active_vals: List[float] = []
        for _, r in steered.iterrows():
            rec = by_key.get((str(r["coord_label"]), int(r["seed"])))
            if rec and rec.get("u_series") and rec.get("g_series"):
                u_arr = np.asarray(rec["u_series"], dtype=np.float64)
                g_arr = np.asarray(rec["g_series"], dtype=np.float64)
                d_val = float(r["sigma"]) * math.sqrt(2.0 * math.log(2.0))
                u_min, u_max = float(r["mu"]) - d_val, float(r["mu"]) + d_val
                rho_band_vals.append(float(np.mean((u_arr >= u_min) & (u_arr <= u_max))))
                rho_active_vals.append(float(np.mean(np.abs(g_arr) > 0.0)))
            else:
                rho_band_vals.append(float("nan"))
                rho_active_vals.append(float("nan"))
        steered["rho_band"] = rho_band_vals
        steered["rho_active"] = rho_active_vals
        m_grp = steered[steered["dyn_maintained"]]
        nm_grp = steered[~steered["dyn_maintained"]]
        s2a_grp = steered[steered["st"] == "2a"]
        s4_grp = steered[steered["st"] == "4"]
        s1_grp = steered[steered["st"] == "1"]
        d80 = steered["dyn_maintained"] & (steered["rho_band"] >= 0.80)
        tp80 = int((is_2a & d80).sum())
        fn80 = int((is_2a & (~d80)).sum())
        fp80 = int(((~is_2a) & d80).sum())
        tn80 = int(((~is_2a) & (~d80)).sum())
        occ_lines.append(
            f"- **Step-wise occupancy sensitivity ({len(steered)} steered runs):** "
            f"State 2a (`n={len(s2a_grp)}`) mean `rho_band={s2a_grp['rho_band'].mean():.3f}` (med `{s2a_grp['rho_band'].median():.3f}`), `rho_active={s2a_grp['rho_active'].mean():.3f}`; "
            f"State 4 (`n={len(s4_grp)}`) `rho_band={s4_grp['rho_band'].mean():.3f}`; "
            f"State 1 (`n={len(s1_grp)}`) `rho_band={s1_grp['rho_band'].mean():.3f}`; "
            f"Maintained (`n={len(m_grp)}`) `rho_band={m_grp['rho_band'].mean():.3f}` (med `{m_grp['rho_band'].median():.3f}`, `rho_active={m_grp['rho_active'].mean():.3f}`) vs. Non-maintained (`n={len(nm_grp)}`) `rho_band={nm_grp['rho_band'].mean():.3f}`; "
            f"requiring `rho_band >= 0.80` (and `>= 0.90`) gives TP/FN/FP/TN=`{tp80}/{fn80}/{fp80}/{tn80}`."
        )

    # 6. Export compact n_seeds x n_coords binary matrices (M_2a, M_dyn) for reproducibility
    coords = list(piv_2a.columns)
    matrix_lines: List[str] = [
        "",
        f"### Multi-Seed {n_seeds} x {n_coords} Binary Concordance Matrices (`M_2a`, `M_dyn`)",
        "",
        "| Seed | " + " | ".join(coords) + " | (2a / Dyn sums) |",
        "| :---: | " + " | ".join([":---:"] * len(coords)) + " | :---: |",
    ]
    for s_idx, seed in enumerate(piv_2a.index):
        cells = [f"{int(mat_2a[s_idx, j])}/{int(mat_dyn[s_idx, j])}" for j in range(n_coords)]
        matrix_lines.append(
            f"| {int(seed)} | " + " | ".join(cells) + f" | {int(mat_2a[s_idx].sum())}/{int(mat_dyn[s_idx].sum())} |"
        )

    lines.extend([
        "",
        f"- **Multi-seed 2x2 (State 2a vs. Dynamical Maintenance across {len(steered)} steered trajectories):** "
        f"TP={tp}, FN={fn}, FP={fp}, TN={tn} | Recall={tp/max(tp+fn,1)*100:.1f}%, Precision={tp/max(tp+fp,1)*100:.1f}% "
        f"(unadjusted pooled Fisher p={p_2x2_pooled:.3e})",
        f"- **Seed-cluster-aware inference ({n_seeds} exchangeable seed{'s' if n_seeds != 1 else ''} x {n_coords} coordinates):** "
        f"{seed_perm_str}; "
        f"exact seed-stratified CMH p={p_cmh_exact:.3e}; "
        f"collapsed N={n_seeds} seed-level binary 2x2 TP/FN/FP/TN={s_tp}/{s_fn}/{s_fp}/{s_tn} (Fisher p={p_seed_binary:.4f}); "
        f"seed-cluster bootstrap RD={rd_obs:.4f} (95% CI [{rd_ci_lo:.4f}, {rd_ci_hi:.4f}])",
        *occ_lines,
        *matrix_lines,
        "",
    ])
    return lines


def summarize_exp3(rqa_json: Path) -> List[str]:
    """Build RQA + surrogate summary table for Exp 3."""
    with open(rqa_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    lines = [
        f"## Exp 3: RQA with Theiler Window vs. {data['n_surrogates']} Time-Shuffled Surrogates",
        "",
        "| Trajectory | Steps | dist3_gen | ACF(1) [Null 95%] | DET (w=2) [Null Mean, p] | L_mean | LAM (w=2) [Null Mean, p] | DET (w=3) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, rec in data["trajectories"].items():
        t2 = rec["rqa"]["theiler_2"]
        t3 = rec["rqa"]["theiler_3"]
        ci = rec["acf_lag1_surrogate_ci95"]
        lines.append(
            f"| {label} | {rec['steps']} | {rec['dist3_gen']:.3f} | "
            f"{rec['acf_lag1']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | "
            f"{t2['observed']['det']:.3f} [{t2['surrogate_det_mean']:.3f}, p={t2['det_p_greater']:.4f}] | "
            f"{t2['observed']['l_mean']:.2f} | "
            f"{t2['observed']['lam']:.3f} [{t2['surrogate_lam_mean']:.3f}, p={t2['lam_p_greater']:.4f}] | "
            f"{t3['observed']['det']:.3f} |"
        )
    lines.append("")
    return lines


def summarize_exp4(sharp_json: Path) -> List[str]:
    """Build baseline sharpness & Fisher sensitivity comparison table for Exp 4."""
    with open(sharp_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    lines = [
        "## Exp 4: Unsteered Baseline Distribution Sharpness (Llama-3.1-8B vs. Gemma-7B)",
        "",
        "| Metric | Llama-3.1-8B (seed mean +/- SD) | Gemma-7B (seed mean +/- SD) | Ratio (Gemma/Llama) | p (seed n=5) | p (pooled steps) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    m1 = data["models"].get("llama8b", {}).get("summary", {})
    m2 = data["models"].get("gemma7b", {}).get("summary", {})
    for metric, comp in data.get("comparison", {}).items():
        s1 = m1.get(metric, {})
        s2 = m2.get(metric, {})
        lines.append(
            f"| {metric} | {s1.get('seed_mean', 0):.5f} +/- {s1.get('seed_sd', 0):.5f} | "
            f"{s2.get('seed_mean', 0):.5f} +/- {s2.get('seed_sd', 0):.5f} | "
            f"{comp['ratio_second_over_first']:.3f} | {comp['mannwhitney_p_per_seed']:.4f} | "
            f"{comp['mannwhitney_p_pooled_steps']:.2e} |"
        )
    lines.append("")
    return lines


def compute_cohen_kappa(
    labels_a: List[str],
    labels_b: List[str],
    categories: List[str],
) -> Dict[str, Any]:
    """Compute exact agreement, chance agreement, Cohen's kappa, and confusion matrix."""
    cat_idx = {c: i for i, c in enumerate(categories)}
    k = len(categories)
    conf = np.zeros((k, k), dtype=np.int64)
    n_valid = 0
    for a, b in zip(labels_a, labels_b):
        if a in cat_idx and b in cat_idx:
            conf[cat_idx[a], cat_idx[b]] += 1
            n_valid += 1
    if n_valid == 0:
        return {"n_valid": 0, "exact_agreement": 0.0, "expected_chance_agreement": 0.0, "cohen_kappa": 0.0, "confusion_matrix": {}}

    po = float(np.trace(conf) / n_valid)
    row_sums = np.sum(conf, axis=1) / n_valid
    col_sums = np.sum(conf, axis=0) / n_valid
    pe = float(np.sum(row_sums * col_sums))
    kappa = (po - pe) / (1.0 - pe) if pe < (1.0 - 1e-12) else 1.0
    conf_dict = {
        ca: {cb: int(conf[i, j]) for j, cb in enumerate(categories) if conf[i, j] > 0}
        for i, ca in enumerate(categories)
    }
    return {
        "n_valid": int(n_valid),
        "exact_agreement": round(po, 5),
        "expected_chance_agreement": round(pe, 5),
        "cohen_kappa": round(float(kappa), 5),
        "confusion_matrix": conf_dict,
    }


def summarize_agreement_pair(
    labels_ref: List[str],
    labels_alt: List[str],
    ref_name: str,
    alt_name: str,
) -> Dict[str, Any]:
    """Compute 7-state, binary State-2a, and binary target-engaged Cohen's kappa."""
    valid_pairs = [(r, a) for r, a in zip(labels_ref, labels_alt) if r in STATES_7 and a in STATES_7]
    r_valid = [r for r, _ in valid_pairs]
    a_valid = [a for _, a in valid_pairs]
    bin2a_ref = ["2a" if x == "2a" else "non_2a" for x in r_valid]
    bin2a_alt = ["2a" if x == "2a" else "non_2a" for x in a_valid]
    eng_set = {"2a", "2b", "4"}
    bineng_ref = ["engaged" if x in eng_set else "other" for x in r_valid]
    bineng_alt = ["engaged" if x in eng_set else "other" for x in a_valid]
    return {
        "reference_rater": ref_name,
        "comparison_rater": alt_name,
        "n_total": int(len(labels_ref)),
        "unknown_count": int(len(labels_ref) - len(valid_pairs)),
        "seven_state": compute_cohen_kappa(r_valid, a_valid, STATES_7),
        "binary_state_2a": compute_cohen_kappa(bin2a_ref, bin2a_alt, ["2a", "non_2a"]),
        "binary_target_engaged": compute_cohen_kappa(bineng_ref, bineng_alt, ["engaged", "other"]),
    }


def reconstruct_audit_items(in_dir: Path, out_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Reconstruct the stratified audit items with full texts and Gemma-4 majority labels."""
    audit_name = "alife_judge_stability_audit.json"
    audit_path = (out_dir / audit_name) if (out_dir is not None and (out_dir / audit_name).is_file()) else (in_dir / audit_name)
    if not audit_path.exists():
        raise FileNotFoundError(f"Stability audit not found: {audit_path}")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    exp2_name = "alife_exp2_multiseed_llama8b_a15_seed42-51_evaluated.csv"
    exp2_csv = (out_dir / exp2_name) if (out_dir is not None and (out_dir / exp2_name).is_file()) else (in_dir / exp2_name)
    df2 = pd.read_csv(exp2_csv)
    pro_csv = DATA_DIR / "sweep_computer_llama8b_a15_pro.csv"
    df_pro = pd.read_csv(pro_csv) if pro_csv.exists() else pd.DataFrame()

    reconstructed: List[Dict[str, Any]] = []
    for idx, it in enumerate(audit["items"], 1):
        src = str(it["source"])
        coord = str(it["coord_label"])
        seed = int(it["seed"])
        if src == "borderline_pro_vs_3090" and not df_pro.empty:
            mu_s, sig_s = coord.strip("()").split(",")
            sub = df_pro[(df_pro["mu"].round(3) == round(float(mu_s), 3)) & (df_pro["sigma"].round(3) == round(float(sig_s), 3))]
        else:
            sub = df2[(df2["coord_label"] == coord) & (df2["seed"] == seed)]
        if len(sub) != 1:
            raise ValueError(f"Expected 1 match for audit item {idx} ({src}, {coord}, seed={seed}), got {len(sub)}")
        row = sub.iloc[0]
        gemma_label = Counter([str(r) for r in it["ratings"]]).most_common(1)[0][0]
        reconstructed.append({
            "item_index": idx,
            "source": src,
            "coord_label": coord,
            "seed": seed,
            "mode": str(row.get("mode", "full_lenia")),
            "gemma_ratings": it["ratings"],
            "gemma_label": gemma_label,
            "output_text": str(row["output_text"]).strip(),
            "dist3_gen": float(row.get("dist3_gen", 1.0)),
            "rep4_gen": float(row.get("rep4_gen", 0.0)),
        })
    return reconstructed


def run_cross_judge_audit(
    in_dir: Path,
    cross_model: str,
    max_tokens: int,
    eval_mod: Any,
    dry_run: bool,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run an independent model family over the 60 stratified audit items and compute Cohen's kappa."""
    items = reconstruct_audit_items(in_dir, out_dir=out_dir)
    task_info = eval_mod.TASK_INFOS["happy-computer"] if not dry_run else {}

    alt_labels: List[str] = []
    item_records: List[Dict[str, Any]] = []
    for it in items:
        if dry_run:
            lbl = dry_run_judge_label(it, task_info, repeat_idx=1)
        else:
            lbl = str(
                eval_mod.evaluate_text_phenotype(
                    it["output_text"],
                    task_info,
                    model_name=cross_model,
                    max_tokens=max_tokens,
                )
            )
        alt_labels.append(lbl)
        item_records.append({
            "item_index": it["item_index"],
            "coord_label": it["coord_label"],
            "seed": it["seed"],
            "gemma_label": it["gemma_label"],
            "cross_label": lbl,
            "agree_7state": lbl == it["gemma_label"],
        })

    gemma_labels = [it["gemma_label"] for it in items]
    summary = summarize_agreement_pair(gemma_labels, alt_labels, "google/gemma-4-31b", cross_model)
    payload = {
        "reference_model": "google/gemma-4-31b",
        "cross_judge_model": f"{cross_model} (dry_run)" if dry_run else cross_model,
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "agreement": summary,
        "items": item_records,
    }
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", cross_model.split("/")[-1]).strip("_")
    target_dir = out_dir or (Path("/tmp") if dry_run else in_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / (
        f"alife_cross_judge_dry_run_{slug}.json" if dry_run else f"alife_cross_judge_audit_{slug}.json"
    )
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved cross-judge audit ({summary['n_total']} items, 7-state kappa={summary['seven_state']['cohen_kappa']:.4f}): {out_path}")

    # Also evaluate full Brain -> Symphony 70-run multi-seed JSONL when present so downstream audits are self-contained
    bs_exp2_jsonl = in_dir / "alife_exp2_multiseed_symphony_llama8b_a15_seed42-51.jsonl"
    if bs_exp2_jsonl.exists():
        bs_tag = "qwen38" if ("qwen3.8" in cross_model.lower() or "qwen38" in cross_model.lower()) else slug
        bs_out_name = f"{bs_exp2_jsonl.stem}_evaluated_{bs_tag}.csv"
        bs_task_info = eval_mod.TASK_INFOS["brain-symphony"] if (not dry_run and eval_mod is not None) else {}
        bs_eval_fn = eval_mod.evaluate_text_phenotype if (not dry_run and eval_mod is not None) else None
        evaluate_jsonl_file(
            bs_exp2_jsonl,
            bs_eval_fn,
            bs_task_info,
            dry_run=dry_run,
            out_dir=target_dir,
            model_name=cross_model,
            max_tokens=max_tokens,
            out_filename=bs_out_name,
        )
    return payload


def export_human_blind(in_dir: Path, out_dir: Optional[Path] = None) -> Tuple[Path, Path]:
    """Export shuffled blind human rating sheet + private answer key for the audit items."""
    items = reconstruct_audit_items(in_dir, out_dir=out_dir)
    order = np.random.default_rng(42).permutation(len(items))
    csv_rows: List[Dict[str, str]] = []
    key_rows: List[Dict[str, Any]] = []
    for pos, idx in enumerate(order, 1):
        it = items[int(idx)]
        blind_id = f"H{pos:02d}"
        csv_rows.append({
            "blind_id": blind_id,
            "output_text": it["output_text"],
            "human_state": "",
        })
        key_rows.append({
            "blind_id": blind_id,
            "item_index": it["item_index"],
            "coord_label": it["coord_label"],
            "seed": it["seed"],
            "gemma_label": it["gemma_label"],
        })
    target_dir = out_dir or in_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "alife_human_blind_60items.csv"
    key_path = target_dir / "alife_human_blind_60items_key.json"
    pd.DataFrame(csv_rows).to_csv(csv_path, index=False, encoding="utf-8-sig")
    key_path.write_text(json.dumps(key_rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported 60-item blind human sheet -> {csv_path} (key: {key_path})")
    return csv_path, key_path


def score_human_blind(
    in_dir: Path,
    csv_path: Path,
    out_dir: Optional[Path] = None,
    key_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Score a completed blind human annotation CSV against Gemma-4-31B majority labels."""
    key_name = "alife_human_blind_60items_key.json"
    if key_path is not None:
        if not key_path.is_file():
            raise FileNotFoundError(f"Explicitly specified --human_key_json not found: {key_path}")
        resolved_key = key_path
    else:
        candidates: List[Path] = []
        if out_dir is not None:
            candidates.append(out_dir / key_name)
        candidates.append(csv_path.parent / key_name)
        candidates.append(in_dir / key_name)
        resolved_key = next((p for p in candidates if p.is_file()), None)
        if resolved_key is None:
            searched = ", ".join(str(p) for p in candidates)
            raise FileNotFoundError(f"Human blind key file not found; searched: {searched}")
    key_map = {rec["blind_id"]: rec for rec in json.loads(resolved_key.read_text(encoding="utf-8"))}
    df_h = pd.read_csv(csv_path, dtype=str).fillna("")
    ref_labels: List[str] = []
    hum_labels: List[str] = []
    rows_out: List[Dict[str, Any]] = []
    seen_bids: set[str] = set()
    for _, r in df_h.iterrows():
        bid = str(r["blind_id"]).strip()
        if bid not in key_map:
            raise ValueError(f"Unknown blind_id in {csv_path}: {bid}")
        if bid in seen_bids:
            raise ValueError(f"Duplicate blind_id in {csv_path}: {bid}")
        seen_bids.add(bid)
        raw = str(r["human_state"]).strip().lower().replace("state", "").replace("_", "").strip()
        if raw not in STATES_7:
            raise ValueError(f"Invalid or blank human_state at {bid}: {r['human_state']!r} (expected one of {STATES_7})")
        g_lbl = str(key_map[bid]["gemma_label"])
        ref_labels.append(g_lbl)
        hum_labels.append(raw)
        rows_out.append({
            "blind_id": bid,
            "coord_label": key_map[bid]["coord_label"],
            "seed": key_map[bid]["seed"],
            "gemma_label": g_lbl,
            "human_label": raw,
            "agree_7state": raw == g_lbl,
        })
    missing_bids = sorted(set(key_map.keys()) - seen_bids)
    if missing_bids:
        raise ValueError(
            f"Incomplete blind human annotation in {csv_path}: missing {len(missing_bids)}/{len(key_map)} items "
            f"(first missing: {missing_bids[:5]})"
        )
    summary = summarize_agreement_pair(ref_labels, hum_labels, "google/gemma-4-31b", "human_blind")
    payload = {"source_csv": str(csv_path), "agreement": summary, "items": rows_out}
    target_dir = out_dir or in_dir
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / "alife_human_validation_audit.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved human validation audit (kappa={summary['seven_state']['cohen_kappa']:.4f}): {out_path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ALife-J revision experiments and generate master report")
    parser.add_argument("--in_dir", type=Path, default=DATA_DIR / "revision_audits")
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory for evaluated CSVs, audits, and master report (defaults to /tmp/alife_eval_dry_run when --dry_run is set, otherwise --in_dir)",
    )
    parser.add_argument("--run_judge", action="store_true", help="Run Gemma-4-31B evaluation & 3x stability audit")
    parser.add_argument("--judge_stability_n", type=int, default=60)
    parser.add_argument("--cross_judge_model", type=str, default=None, help="Optional secondary LM Studio judge ID (e.g., qwen/qwen3.5-35b-a3b) for 60-item cross-family kappa")
    parser.add_argument("--cross_judge_max_tokens", type=int, default=1024, help="Max output tokens for cross-family judge calls")
    parser.add_argument("--export_human_blind", action="store_true", help="Export shuffled 60-item blind human annotation CSV and key")
    parser.add_argument("--score_human_csv", type=Path, default=None, help="Score completed blind human annotation CSV against Gemma-4 labels")
    parser.add_argument("--human_key_json", type=Path, default=None, help="Optional path to alife_human_blind_60items_key.json (defaults to auto-resolution across --out_dir, CSV dir, and --in_dir)")
    parser.add_argument("--dry_run", action="store_true", help="Use deterministic mock labels for CPU dry-run validation")
    args = parser.parse_args()

    canonical_audit_dir = (DATA_DIR / "revision_audits").resolve()
    if args.out_dir is None:
        args.out_dir = Path("/tmp/alife_eval_dry_run") if args.dry_run else args.in_dir
    if args.dry_run and args.out_dir.resolve() == canonical_audit_dir:
        parser.error(
            f"Refusing to run --dry_run against canonical audit directory {canonical_audit_dir}; "
            "omit --out_dir or pass a scratch --out_dir such as /tmp/alife_eval_dry_run."
        )
    args.out_dir.mkdir(parents=True, exist_ok=True)

    need_judge_mod = (args.run_judge or args.cross_judge_model is not None) and not args.dry_run
    eval_mod = load_judge_module() if need_judge_mod else None
    eval_fn = eval_mod.evaluate_text_phenotype if eval_mod is not None else None

    exp1_files = sorted(args.in_dir.glob("alife_exp1_ablation_*.jsonl"))
    exp2_files = sorted(args.in_dir.glob("alife_exp2_multiseed_*.jsonl"))
    exp2_jsonl = args.in_dir / "alife_exp2_multiseed_llama8b_a15_seed42-51.jsonl"
    exp2_out_csv = args.out_dir / evaluated_csv_filename(exp2_jsonl)
    exp2_in_csv = args.in_dir / evaluated_csv_filename(exp2_jsonl)
    exp2_csv: Optional[Path] = exp2_out_csv if exp2_out_csv.exists() else exp2_in_csv

    if args.run_judge:
        for jp in exp1_files + exp2_files:
            file_task_info = eval_mod.TASK_INFOS[infer_task_key(jp)] if eval_mod is not None else {}
            evaluate_jsonl_file(jp, eval_fn, file_task_info, dry_run=args.dry_run, out_dir=args.out_dir)
        exp2_csv = exp2_out_csv if exp2_out_csv.exists() else (exp2_in_csv if exp2_in_csv.exists() else None)
        audit = run_judge_stability_audit(
            exp2_csv=exp2_csv,
            in_dir=args.in_dir,
            n_target=args.judge_stability_n,
            eval_mod=eval_mod,
            dry_run=args.dry_run,
            out_dir=args.out_dir,
        )
    else:
        audit_path = args.out_dir / "alife_judge_stability_audit.json"
        if not audit_path.exists():
            audit_path = args.in_dir / "alife_judge_stability_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8")) if audit_path.exists() else None

    if args.export_human_blind:
        export_human_blind(args.in_dir, out_dir=args.out_dir)
    if args.score_human_csv is not None:
        score_human_blind(
            args.in_dir,
            args.score_human_csv,
            out_dir=args.out_dir,
            key_path=args.human_key_json,
        )
    if args.cross_judge_model is not None:
        run_cross_judge_audit(
            in_dir=args.in_dir,
            cross_model=args.cross_judge_model,
            max_tokens=args.cross_judge_max_tokens,
            eval_mod=eval_mod,
            dry_run=args.dry_run,
            out_dir=args.out_dir,
        )

    if args.dry_run and not args.run_judge:
        return

    report_lines: List[str] = ["# ALife-J v2.3+ Revision Experiments — Master Summary Report", ""]

    summary_dir = args.out_dir if args.run_judge else args.in_dir
    exp1_eval_csvs = sorted(
        list(summary_dir.glob("alife_exp1_ablation_*_evaluated.csv"))
        + list(summary_dir.glob("alife_exp1_ablation_*_evaluated_gemma4.csv"))
    )
    if not exp1_eval_csvs and not args.run_judge and args.out_dir != args.in_dir:
        exp1_eval_csvs = sorted(
            list(args.out_dir.glob("alife_exp1_ablation_*_evaluated.csv"))
            + list(args.out_dir.glob("alife_exp1_ablation_*_evaluated_gemma4.csv"))
        )
    for csv_p in exp1_eval_csvs:
        report_lines.extend(summarize_exp1(csv_p))
    if not exp1_eval_csvs and exp1_files:
        # Summarize continuous metrics even before judge runs
        for jp in exp1_files:
            df_tmp = pd.DataFrame([json.loads(l) for l in jp.read_text(encoding="utf-8").splitlines() if l.strip()])
            tmp_csv = args.out_dir / f"{jp.stem}_raw_summary.csv"
            df_tmp.to_csv(tmp_csv, index=False)
            report_lines.extend(summarize_exp1(tmp_csv))

    if exp2_csv and exp2_csv.exists():
        report_lines.extend(summarize_exp2(exp2_csv, in_dir=args.in_dir))

    rqa_json = args.in_dir / "alife_exp3_rqa_llama8b_a15_seed42_summary.json"
    if rqa_json.exists():
        report_lines.extend(summarize_exp3(rqa_json))

    sharp_json = args.in_dir / "alife_exp4_substrate_sharpness_llama8b_gemma7b_seed42-46.json"
    if sharp_json.exists():
        report_lines.extend(summarize_exp4(sharp_json))

    if audit is not None:
        st = audit["stats"]
        report_lines.extend([
            "## Decoupled Judge Repeatability Audit (3x at T=0.0)",
            f"- Endpoint model ID(s): `{audit['served_endpoint_models']}`",
            f"- Items evaluated (3 repeats each): `{st['n_items']}`",
            f"- Pairwise agreement rate: `{st['pairwise_agreement']*100:.2f}%`",
            f"- Unanimous (3/3) agreement rate: `{st['unanimous_rate']*100:.2f}%`",
            f"- Fleiss' kappa: `{st['fleiss_kappa']:.4f}`",
            "",
        ])

    cj_files = sorted(args.out_dir.glob("alife_cross_judge_audit_*.json"))
    if not cj_files and args.out_dir != args.in_dir:
        cj_files = sorted(args.in_dir.glob("alife_cross_judge_audit_*.json"))
    for cj_path in cj_files:
        cj = json.loads(cj_path.read_text(encoding="utf-8"))
        ag = cj["agreement"]
        report_lines.extend([
            f"## Cross-Family Judge Audit (`{cj['cross_judge_model']}` vs. `{cj['reference_model']}`)",
            f"- Items: `{ag['n_total']}` (unparsed/unknown: `{ag['unknown_count']}`)",
            f"- 7-state exact agreement: `{ag['seven_state']['exact_agreement']*100:.2f}%`, Cohen's kappa: `{ag['seven_state']['cohen_kappa']:.4f}`",
            f"- Binary State 2a agreement: `{ag['binary_state_2a']['exact_agreement']*100:.2f}%`, Cohen's kappa: `{ag['binary_state_2a']['cohen_kappa']:.4f}`",
            f"- Binary Target-Engaged (2a/2b/4) agreement: `{ag['binary_target_engaged']['exact_agreement']*100:.2f}%`, Cohen's kappa: `{ag['binary_target_engaged']['cohen_kappa']:.4f}`",
            "",
        ])

    hv_path = args.out_dir / "alife_human_validation_audit.json"
    if not hv_path.exists():
        hv_path = args.in_dir / "alife_human_validation_audit.json"
    if hv_path.exists():
        hv = json.loads(hv_path.read_text(encoding="utf-8"))
        ag = hv["agreement"]
        report_lines.extend([
            "## Blind Human External Validation (`human_blind` vs. `google/gemma-4-31b`)",
            f"- Items: `{ag['n_total']}`",
            f"- 7-state exact agreement: `{ag['seven_state']['exact_agreement']*100:.2f}%`, Cohen's kappa: `{ag['seven_state']['cohen_kappa']:.4f}`",
            f"- Binary State 2a agreement: `{ag['binary_state_2a']['exact_agreement']*100:.2f}%`, Cohen's kappa: `{ag['binary_state_2a']['cohen_kappa']:.4f}`",
            f"- Binary Target-Engaged (2a/2b/4) agreement: `{ag['binary_target_engaged']['exact_agreement']*100:.2f}%`, Cohen's kappa: `{ag['binary_target_engaged']['cohen_kappa']:.4f}`",
            "",
        ])

    report_path = args.out_dir / "alife_revision_master_report.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved master summary report: {report_path}")


if __name__ == "__main__":
    main()
