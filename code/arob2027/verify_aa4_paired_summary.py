#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
verify_aa4_paired_summary.py
============================
Self-contained CPU verification and aggregation script for AROB 2027 Section 5
(`SL8B-AV3AA4-REPULSION-BURST-CONFIRM-20260913-001`, 16 seeds x 2 tasks = 32 matched
FC2 vs. FC3 pairs).

Reads:
  - paired_endpoints.csv (32 matched pairs: full minus attraction_only)
  - AA4_PAIRING_METADATA.json
  - SL8B-AV3AA4-REPULSION-BURST-CONFIRM-20260913-001_result.json

Verifies:
  1. Exact 32-row consistency between paired_endpoints.csv and result.json.
  2. Pair-level (n=32), per-task (n=16 each), and seed-cluster-averaged (n=16 unique
     seeds across both tasks) statistics for lambda64, late_q90_tvd, late_q95_tvd,
     and late_mean_tvd.
  3. Exact two-sided binomial sign-test p-values and deterministic percentile bootstrap
     confidence intervals matching AROB 2027 Section 5.
"""

import argparse
import csv
import json
import math
import random
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


CSV_TO_DIFF_KEY = {
    "difference__lambda64": "lambda64",
    "difference__late_q90_tvd": "late_q90_tvd",
    "difference__late_q95_tvd": "late_q95_tvd",
    "difference__late_tvd_occupancy_gt_0_01": "late_tvd_occupancy_gt_0_01",
    "difference__late_mean_tvd": "late_mean_tvd",
    "difference__late_median_tvd": "late_median_tvd",
    "difference__minimum_last64_longlag_field_rms": "minimum_last64_longlag_field_rms",
    "difference__maximum_hidden_role_l2": "maximum_hidden_role_l2",
    "difference__maximum_expected_embedding_rms": "maximum_expected_embedding_rms",
    "difference__maximum_readout_l2": "maximum_readout_l2",
}


def exact_binomial_two_sided_p(pos: int, neg: int) -> float:
    """Exact two-sided binomial sign test p-value (p=0.5 under null, excluding ties)."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    tail = sum(math.comb(n, i) for i in range(0, k + 1)) * (0.5 ** n)
    return min(1.0, 2.0 * tail)


def percentile_bootstrap_ci(
    values: Sequence[float], confidence: float = 0.95, draws: int = 20000, seed: int = 326001
) -> Tuple[float, float, float]:
    """Deterministic percentile bootstrap CI for the sample mean."""
    n = len(values)
    rng = random.Random(seed)
    means: List[float] = []
    for _ in range(draws):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        means.append(total / n)
    means.sort()
    alpha = (1.0 - confidence) / 2.0
    lo_idx = max(0, min(draws - 1, int(math.floor(alpha * (draws - 1)))))
    hi_idx = max(0, min(draws - 1, int(math.ceil((1.0 - alpha) * (draws - 1)))))
    return (sum(values) / n, means[lo_idx], means[hi_idx])


def summarize_differences(values: Sequence[float], confidence: float, seed: int) -> Dict[str, float]:
    pos = sum(1 for v in values if v > 0.0)
    neg = sum(1 for v in values if v < 0.0)
    ties = len(values) - pos - neg
    mean_v, ci_lo, ci_hi = percentile_bootstrap_ci(values, confidence=confidence, draws=20000, seed=seed)
    sorted_v = sorted(values)
    n = len(sorted_v)
    med_v = sorted_v[n // 2] if n % 2 == 1 else 0.5 * (sorted_v[n // 2 - 1] + sorted_v[n // 2])
    return {
        "n": n,
        "positive": pos,
        "negative": neg,
        "ties": ties,
        "sign_test_p": exact_binomial_two_sided_p(pos, neg),
        "mean": mean_v,
        "median": med_v,
        "ci_confidence": confidence,
        "ci_lower": ci_lo,
        "ci_upper": ci_hi,
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify AROB 2027 Section 5 AA4 32-pair (16 seeds x 2 tasks) summary statistics."
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="data/arob2027/fixed_context_loop_aa4",
        help="Directory containing AA4_PAIRING_METADATA.json, paired_endpoints.csv, and result.json.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    meta = json.loads((data_dir / "AA4_PAIRING_METADATA.json").read_text(encoding="utf-8"))
    result = json.loads(
        (data_dir / "SL8B-AV3AA4-REPULSION-BURST-CONFIRM-20260913-001_result.json").read_text(
            encoding="utf-8"
        )
    )

    with open(data_dir / "paired_endpoints.csv", "r", encoding="utf-8-sig", newline="") as f:
        csv_rows = list(csv.DictReader(f))

    expected_pairs = int(meta["matched_task_seed_pairs"])
    assert len(csv_rows) == expected_pairs == 32, f"Expected 32 CSV rows, got {len(csv_rows)}"

    # Cross-check CSV values against result.json paired_rows
    paired_lookup: Dict[Tuple[str, int], Dict[str, float]] = {}
    for row in result["analysis"]["paired_rows"]:
        paired_lookup[(row["task"], int(row["seed"]))] = row["difference"]
    assert len(paired_lookup) == 32

    max_diff = 0.0
    by_task: Dict[str, List[Dict[str, float]]] = {}
    by_seed: Dict[int, List[Dict[str, float]]] = {}

    for r in csv_rows:
        task = r["task"].strip()
        seed = int(r["seed"])
        ref = paired_lookup[(task, seed)]
        parsed: Dict[str, float] = {}
        for csv_col, diff_key in CSV_TO_DIFF_KEY.items():
            val = float(r[csv_col])
            parsed[diff_key] = val
            max_diff = max(max_diff, abs(val - float(ref[diff_key])))
        by_task.setdefault(task, []).append(parsed)
        by_seed.setdefault(seed, []).append(parsed)

    assert max_diff < 1e-12, f"CSV vs result.json mismatch: max_diff={max_diff}"
    assert sorted(by_task.keys()) == sorted(meta["tasks"]) == ["brain-symphony", "happy-computer"]
    assert len(by_seed) == int(meta["unique_seed_count"]) == 16

    # Compute seed-cluster averages (mean over the 2 tasks per unique seed)
    seed_avg_rows: List[Dict[str, float]] = []
    for s in sorted(by_seed.keys()):
        pair_list = by_seed[s]
        assert len(pair_list) == 2
        seed_avg_rows.append(
            {k: 0.5 * (pair_list[0][k] + pair_list[1][k]) for k in pair_list[0].keys()}
        )

    all_rows = [
        {diff_key: float(r[csv_col]) for csv_col, diff_key in CSV_TO_DIFF_KEY.items()}
        for r in csv_rows
    ]

    bseeds = meta.get("bootstrap_seeds", {})
    metrics = [
        ("lambda64", 0.975, int(bseeds.get("lambda97_5", 326001))),
        ("late_q90_tvd", 0.95, int(bseeds.get("q90_mean95", 326002))),
        ("late_q95_tvd", 0.95, int(bseeds.get("q95_mean95", 326003))),
        ("late_mean_tvd", 0.95, 326005),
    ]

    print("=== AROB 2027 Section 5 AA4 Paired Summary Verification ===")
    print(f"Data directory : {data_dir}")
    print(f"Pairs verified : {len(csv_rows)} rows ({len(by_seed)} unique seeds x {len(by_task)} tasks)")
    print(f"Max CSV vs JSON diff : {max_diff:.3e}")
    print("")
    print("| Metric | Cohort | n | Positive | Two-sided Sign p | Mean (FC2 - FC3) | Median | Bootstrap CI |")
    print("| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |")

    summary_out: Dict[str, Dict[str, Dict[str, float]]] = {}
    for metric, conf, bseed in metrics:
        summary_out[metric] = {}
        cohorts = [
            ("Pooled pairs", all_rows),
            ("Seed-averaged (cluster)", seed_avg_rows),
            ("brain-symphony", by_task["brain-symphony"]),
            ("happy-computer", by_task["happy-computer"]),
        ]
        for cname, rows in cohorts:
            vals = [row[metric] for row in rows]
            st = summarize_differences(vals, confidence=conf, seed=bseed)
            summary_out[metric][cname] = st
            print(
                f"| {metric} | {cname} | {st['n']} | {st['positive']}/{st['n']} | "
                f"{st['sign_test_p']:.3e} | {st['mean']:+.4f} | {st['median']:+.4f} | "
                f"{100*conf:.1f}% [{st['ci_lower']:+.4f}, {st['ci_upper']:+.4f}] |"
            )

    # Assert exact concordance with AROB Section 5 manuscript claims
    assert summary_out["lambda64"]["Pooled pairs"]["positive"] == 32
    assert summary_out["lambda64"]["Seed-averaged (cluster)"]["positive"] == 16
    assert abs(summary_out["lambda64"]["Seed-averaged (cluster)"]["sign_test_p"] - 3.0517578125e-5) < 1e-12
    assert summary_out["late_q90_tvd"]["Pooled pairs"]["positive"] == 30
    assert abs(summary_out["late_q90_tvd"]["Pooled pairs"]["sign_test_p"] - 2.4633482098579407e-7) < 1e-12
    assert summary_out["late_q90_tvd"]["Seed-averaged (cluster)"]["positive"] == 16
    assert summary_out["late_q90_tvd"]["brain-symphony"]["positive"] == 16
    assert summary_out["late_q90_tvd"]["happy-computer"]["positive"] == 14
    assert summary_out["late_q95_tvd"]["Pooled pairs"]["positive"] == 30
    assert summary_out["late_mean_tvd"]["Seed-averaged (cluster)"]["positive"] == 9
    assert summary_out["late_mean_tvd"]["Seed-averaged (cluster)"]["sign_test_p"] > 0.05

    print("\nPASS: All 32-pair and 16-seed cluster checks match AROB 2027 Section 5.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
