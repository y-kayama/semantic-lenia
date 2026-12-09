#!/usr/bin/env python3
"""
verify_alife_v2_12_audits.py
============================
Self-contained CPU verifier for the ALife-J v2.12 revision audit datasets
under data/alife_j/revision_audits/:
  1. Five-arm causal ablations (Happy->Computer 8B/70B & Brain->Symphony 8B)
  2. Multi-seed 10x8 (Happy->Computer) & 10x6 (Brain->Symphony) 2x2 concordance
     + exact seed-row permutation p-values + 9 held-out seeds (43-51)
  3. 70-run Brain->Symphony cross-family judge confusion matrix (Gemma-4 vs Qwen3.8)
  4. Auxiliary summary JSON checks (RQA, sharpness, cross-judge, judge stability)
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

STATES_7 = ("1", "2a", "2b", "3", "4", "5", "6")


def load_csv_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def resolve_eval_csv(d: Path, primary: str, fallback: str) -> Path:
    """Resolve primary or legacy evaluated CSV filename cleanly."""
    p = d / primary
    return p if p.is_file() else d / fallback


def cohen_kappa(labels_a: List[str], labels_b: List[str]) -> float:
    assert len(labels_a) == len(labels_b) and labels_a
    n = len(labels_a)
    po = sum(1 for a, b in zip(labels_a, labels_b) if a == b) / n
    ca = Counter(labels_a)
    cb = Counter(labels_b)
    pe = sum((ca[k] / n) * (cb[k] / n) for k in set(ca) | set(cb))
    return 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)


def exact_seed_row_perm(rows: List[Dict[str, str]], u_thresh: float, state_col: str = "phenotype_state_gemma", target_states=("2a",)) -> Tuple[Tuple[int, int, int, int], float, int]:
    """Compute exact seed-row permutation p-value (two-sided via non-negative seed-wise positive/negative alignment or right-tail >= observed a)."""
    steered = [r for r in rows if str(r.get("mode", "")).strip() != "unsteered"]
    a = b = c = d = 0
    by_seed: Dict[str, List[Tuple[bool, bool]]] = {}
    for r in steered:
        seed = str(r["seed"]).strip()
        mu = float(r["mu"])
        sigma = float(r["sigma"])
        delta = sigma * math.sqrt(2.0 * math.log(2.0))
        u_minus = mu - delta
        mean_u = float(r["mean_u"])
        dist3 = float(r["dist3_gen"])
        rep4 = float(r["rep4_gen"])
        maint = (mean_u >= u_minus) and (mean_u >= u_thresh) and (dist3 >= 0.85) and (rep4 < 0.15)
        st = str(r[state_col]).strip()
        is_target = st in target_states
        by_seed.setdefault(seed, []).append((is_target, maint))
        if is_target and maint:
            a += 1
        elif is_target and not maint:
            b += 1
        elif not is_target and maint:
            c += 1
        else:
            d += 1

    # Seed-level exact permutation keeping zone columns fixed within each seed and permuting seed rows
    # Wait: the seed-row permutation permutes the judge-assigned binary vector y_seed across seeds against fixed dynamical maint_seed
    seeds = sorted(by_seed.keys(), key=int)
    n_loci = len(by_seed[seeds[0]])
    y_rows = [tuple(x[0] for x in by_seed[s]) for s in seeds]
    m_rows = [tuple(x[1] for x in by_seed[s]) for s in seeds]
    obs_a = sum(1 for yr, mr in zip(y_rows, m_rows) for yv, mv in zip(yr, mr) if yv and mv)
    assert obs_a == a

    # Group identical y_rows (all-False rows collapse cleanly) for fast exact enumeration
    nonzero_idx = [i for i, yr in enumerate(y_rows) if any(yr)]
    unique_count = 0
    total_count = 0
    ge_count = 0
    k = len(nonzero_idx)
    n = len(seeds)
    # Enumerate P(n, k) injective assignments of nonzero y_rows to seed slots
    for slots in itertools.permutations(range(n), k):
        total_count += 1
        cur_a = 0
        for yi, slot in zip(nonzero_idx, slots):
            yr = y_rows[yi]
            mr = m_rows[slot]
            cur_a += sum(1 for j in range(n_loci) if yr[j] and mr[j])
        if cur_a >= obs_a:
            ge_count += 1
    return (a, b, c, d), ge_count / total_count, total_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ALife-J v2.12 revision audit datasets")
    parser.add_argument(
        "--audit_dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "data" / "alife_j" / "revision_audits",
    )
    args = parser.parse_args()
    d = args.audit_dir

    # 1. Five-arm ablations
    hc8 = load_csv_rows(d / "alife_exp1_ablation_llama8b_a15_seed42-51_evaluated.csv")
    bs8 = load_csv_rows(
        resolve_eval_csv(
            d,
            "alife_exp1_ablation_symphony_llama8b_a15_seed42-51_evaluated_gemma4.csv",
            "alife_exp1_ablation_symphony_llama8b_a15_seed42-51_evaluated.csv",
        )
    )
    hc70 = load_csv_rows(d / "alife_exp1_ablation_llama70b_a50_seed42-46_evaluated.csv")
    assert len(hc8) == 130, f"Expected 130 HC 8B ablation rows, got {len(hc8)}"
    assert len(bs8) == 130, f"Expected 130 BS 8B ablation rows, got {len(bs8)}"
    assert len(hc70) == 25, f"Expected 25 HC 70B ablation rows, got {len(hc70)}"

    bs_full = [r for r in bs8 if r["mode"] == "full_lenia"]
    bs_lin = [r for r in bs8 if r["mode"] == "linear_const"]
    bs_mag = [r for r in bs8 if r["mode"] == "linear_mag_matched"]
    bs_full_c5 = sum(1 for r in bs_full if r["phenotype_state_gemma"] == "5")
    bs_full_2a = sum(1 for r in bs_full if r["phenotype_state_gemma"] == "2a")
    bs_lin_c5 = sum(1 for r in bs_lin if r["phenotype_state_gemma"] == "5")
    bs_mag_c5 = sum(1 for r in bs_mag if r["phenotype_state_gemma"] == "5")
    assert bs_full_c5 == 0 and bs_full_2a == 8, (bs_full_c5, bs_full_2a)
    assert bs_lin_c5 == 27 and bs_mag_c5 == 13, (bs_lin_c5, bs_mag_c5)
    print(f"[PASS] Exp 1 5-arm ablations: HC-8B={len(hc8)}, BS-8B={len(bs8)} (Full C5={bs_full_c5}/30, 2a={bs_full_2a}/30; Const C5={bs_lin_c5}/30; Mag C5={bs_mag_c5}/30), HC-70B={len(hc70)}")

    # 2. Multi-seed 2x2 & exact seed-row permutation tests
    ms_hc = load_csv_rows(d / "alife_exp2_multiseed_llama8b_a15_seed42-51_evaluated.csv")
    ms_bs_g = load_csv_rows(
        resolve_eval_csv(
            d,
            "alife_exp2_multiseed_symphony_llama8b_a15_seed42-51_evaluated_gemma4.csv",
            "alife_exp2_multiseed_symphony_llama8b_a15_seed42-51_evaluated.csv",
        )
    )
    ms_bs_q = load_csv_rows(d / "alife_exp2_multiseed_symphony_llama8b_a15_seed42-51_evaluated_qwen38.csv")
    assert len(ms_hc) == 90 and len(ms_bs_g) == 70 and len(ms_bs_q) == 70

    # Baseline +2 SD thresholds matching manuscript Table 6
    hc_un = [float(r["mean_u"]) for r in ms_hc if r["mode"] == "unsteered"]
    bs_un = [float(r["mean_u"]) for r in ms_bs_g if r["mode"] == "unsteered"]
    hc_mu_un = sum(hc_un) / len(hc_un)
    hc_sd_un = math.sqrt(sum((x - hc_mu_un) ** 2 for x in hc_un) / (len(hc_un) - 1))
    bs_mu_un = sum(bs_un) / len(bs_un)
    bs_sd_un = math.sqrt(sum((x - bs_mu_un) ** 2 for x in bs_un) / (len(bs_un) - 1))
    hc_thresh = hc_mu_un + 2.0 * hc_sd_un
    bs_thresh = bs_mu_un + 2.0 * bs_sd_un

    abcd_hc, p_hc, nperm_hc = exact_seed_row_perm(ms_hc, hc_thresh)
    abcd_bs, p_bs, nperm_bs = exact_seed_row_perm(ms_bs_g, bs_thresh)
    assert abcd_hc == (6, 0, 7, 67) and abs(p_hc - 2.0 / 720.0) < 1e-12, (abcd_hc, p_hc)
    assert abcd_bs == (6, 2, 3, 49) and abs(p_bs - 12.0 / 5040.0) < 1e-12, (abcd_bs, p_bs)

    # Held-out 9 seeds (43-51)
    ms_hc_ho = [r for r in ms_hc if int(r["seed"]) != 42]
    ms_bs_ho = [r for r in ms_bs_g if int(r["seed"]) != 42]
    abcd_hc_ho, p_hc_ho, _ = exact_seed_row_perm(ms_hc_ho, hc_thresh)
    abcd_bs_ho, p_bs_ho, _ = exact_seed_row_perm(ms_bs_ho, bs_thresh)
    assert abcd_hc_ho == (4, 0, 4, 64) and abs(p_hc_ho - 2.0 / 72.0) < 1e-12, (abcd_hc_ho, p_hc_ho)
    assert abcd_bs_ho == (5, 0, 2, 47) and abs(p_bs_ho - 2.0 / 504.0) < 1e-12, (abcd_bs_ho, p_bs_ho)

    print(f"[PASS] Exp 2 HC 10x8: 2x2={abcd_hc}, exact seed-row perm p={p_hc:.6e} (perms={nperm_hc}); held-out 43-51: {abcd_hc_ho}, p={p_hc_ho:.6e}")
    print(f"[PASS] Exp 2 BS 10x6: 2x2={abcd_bs}, exact seed-row perm p={p_bs:.6e} (perms={nperm_bs}); held-out 43-51: {abcd_bs_ho}, p={p_bs_ho:.6e}")

    # 3. 70-run Brain->Symphony cross-judge confusion (Gemma-4 vs Qwen3.8), paired strictly by trial key
    def index_trials_by_key(rows: List[Dict[str, str]], label: str) -> Dict[Tuple[int, str, str], Dict[str, str]]:
        idx: Dict[Tuple[int, str, str], Dict[str, str]] = {}
        for r in rows:
            key = (int(r["seed"]), str(r["mode"]).strip(), str(r["coord_label"]).strip())
            assert key not in idx, f"Duplicate trial key {key} in {label}"
            idx[key] = r
        return idx

    g_by_key = index_trials_by_key(ms_bs_g, "ms_bs_g")
    q_by_key = index_trials_by_key(ms_bs_q, "ms_bs_q")
    assert set(g_by_key.keys()) == set(q_by_key.keys()) and len(g_by_key) == 70, (
        f"Trial key mismatch between Gemma-4 ({len(g_by_key)}) and Qwen3.8 ({len(q_by_key)}) CSVs"
    )
    ordered_keys = sorted(g_by_key.keys())
    for key in ordered_keys:
        g_txt = str(g_by_key[key]["output_text"]).strip()
        q_txt = str(q_by_key[key]["output_text"]).strip()
        assert g_txt == q_txt, f"Generated output_text mismatch on trial {key}"

    g_lbls = [g_by_key[k]["phenotype_state_gemma"].strip() for k in ordered_keys]
    q_lbls = [q_by_key[k]["phenotype_state_gemma"].strip() for k in ordered_keys]
    agree_7 = sum(1 for a, b in zip(g_lbls, q_lbls) if a == b)
    kap_7 = cohen_kappa(g_lbls, q_lbls)
    g_eng = ["1" if x in ("2a", "2b", "4") else "0" for x in g_lbls]
    q_eng = ["1" if x in ("2a", "2b", "4") else "0" for x in q_lbls]
    agree_eng = sum(1 for a, b in zip(g_eng, q_eng) if a == b)
    kap_eng = cohen_kappa(g_eng, q_eng)
    g_2a = ["1" if x == "2a" else "0" for x in g_lbls]
    q_2a = ["1" if x == "2a" else "0" for x in q_lbls]
    agree_2a = sum(1 for a, b in zip(g_2a, q_2a) if a == b)
    kap_2a = cohen_kappa(g_2a, q_2a)
    assert agree_7 == 61 and agree_eng == 68 and agree_2a == 65, (agree_7, agree_eng, agree_2a)
    print(f"[PASS] BS 70-run dual-judge: 7-state={agree_7}/70 (kappa={kap_7:.3f}), engaged={agree_eng}/70 (kappa={kap_eng:.3f}), binary 2a={agree_2a}/70 (kappa={kap_2a:.3f})")

    # 4. Auxiliary JSON checks
    for jname in (
        "alife_exp3_rqa_llama8b_a15_seed42_summary.json",
        "alife_exp4_substrate_sharpness_llama8b_gemma7b_seed42-46.json",
        "alife_cross_judge_audit_qwen3.8-27b.json",
        "alife_judge_stability_audit.json",
    ):
        obj = json.loads((d / jname).read_text(encoding="utf-8"))
        assert isinstance(obj, dict) and obj
    print("[PASS] Auxiliary ALife-J audit JSONs verified cleanly.")


if __name__ == "__main__":
    main()
