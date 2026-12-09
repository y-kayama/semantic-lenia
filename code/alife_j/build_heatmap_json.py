#!/usr/bin/env python3
"""
Generate Plotly-ready JSON payloads for interactive Semantic Lenia phase diagrams.

Canonical 7-state taxonomy and unified palette aligned with:
- ALife-J manuscript (Section 3.5 & Table 2)
- Shared state-color specification
"""

import argparse
import csv
import html
import json
import os

CANONICAL_TAXONOMY = {
    "1": {"z": 0, "name": "State 1: Baseline Drift", "color": "#B0BEC5"},
    "2a": {"z": 1, "name": "State 2a: Deep Isomorphism", "color": "#39FF14"},
    "2b": {"z": 2, "name": "State 2b: Superficial Isomorphism", "color": "#78AD3B"},
    "3": {"z": 3, "name": "State 3: Creative Leap (Abduction)", "color": "#3F819B"},
    "4": {"z": 4, "name": "State 4: Context Hijack", "color": "#5555AA"},
    "5": {"z": 5, "name": "State 5: Limit-Cycle Degeneracy", "color": "#C2185B"},
    "6": {"z": 6, "name": "State 6: Syntactic Shock", "color": "#FF0000"},
}


def generate_heatmap_json(jsonl_file: str, csv_file: str, output_file: str) -> None:
    full_texts = {}
    with open(jsonl_file, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            record = json.loads(line)
            mu_key = round(float(record["mu"]), 3)
            sigma_key = round(float(record["sigma"]), 3)
            full_texts[(mu_key, sigma_key)] = record.get("output_text", "")

    data_points = []
    with open(csv_file, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            mu = round(float(row["mu"]), 3)
            sigma = round(float(row["sigma"]), 3)
            mean_u = float(row["mean_u"])
            ppl_var = float(row["ppl_var"])
            state_key = str(row["phenotype_state_gemma"]).strip().lower()

            full_text = full_texts.get(
                (mu, sigma),
                row.get("output_text", row.get("text_snippet", "")),
            )

            if state_key not in CANONICAL_TAXONOMY:
                state_key = "1"

            state_info = CANONICAL_TAXONOMY[state_key]

            data_points.append(
                {
                    "mu": mu,
                    "sigma": sigma,
                    "z_val": state_info["z"],
                    "state_name": state_info["name"],
                    "mean_u": round(mean_u, 4),
                    "ppl_var": round(ppl_var, 1),
                    "full_text": full_text,
                }
            )

    mus = sorted({d["mu"] for d in data_points})
    sigmas = sorted({d["sigma"] for d in data_points})

    z_matrix = [[None for _ in mus] for _ in sigmas]
    hover_matrix = [[None for _ in mus] for _ in sigmas]
    custom_matrix = [[None for _ in mus] for _ in sigmas]

    for d in data_points:
        x_idx = mus.index(d["mu"])
        y_idx = sigmas.index(d["sigma"])
        z_matrix[y_idx][x_idx] = d["z_val"]

        tooltip = (
            f"<b style='color:#ffffff;'>{html.escape(d['state_name'])}</b><br>"
            f"μ: {d['mu']:.3f}, σ: {d['sigma']:.3f}<br>"
            f"Mean U: {d['mean_u']:.4f}, Auxiliary V_q: {d['ppl_var']}"
        )
        hover_matrix[y_idx][x_idx] = tooltip

        safe_text = html.escape(d["full_text"], quote=True).replace("\n", "<br>")
        custom_matrix[y_idx][x_idx] = safe_text

    export_data = {
        "x": mus,
        "y": sigmas,
        "z": z_matrix,
        "text": hover_matrix,
        "customdata": custom_matrix,
    }

    out_dir = os.path.dirname(os.path.abspath(output_file))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(export_data, f, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate Plotly JSON data for interactive Semantic Lenia phase diagrams."
    )
    parser.add_argument(
        "--jsonl",
        type=str,
        default="data/alife_j/sweep_computer_llama8b_a15_pro.jsonl",
        help="Path to raw sweep JSONL file.",
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="data/alife_j/sweep_computer_llama8b_a15_pro.csv",
        help="Path to Gemma-4 evaluated CSV file.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="assets/heatmap_data_computer_llama8b_a15_pro.json",
        help="Output JSON file path.",
    )
    args = parser.parse_args()
    generate_heatmap_json(args.jsonl, args.csv, args.output)
    print(f"Generated: {args.output}")


if __name__ == "__main__":
    main()
