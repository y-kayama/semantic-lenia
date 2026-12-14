---
layout: default
title: "Code, Datasets & Reproducibility"
katex: true
---

# Code, Datasets, and Reproducibility

All canonical scripts, raw parameter-sweep logs, evaluated phenotype tables, 800-token senescence/ablation logs, 5-seed 8B-NF4 quantization controls, AA4 32-pair confirmatory tables, and positive-entropy verification certificates (`AV3T`, `AA12`–`AA15`) for **ALife-J** and **AROB 2027** are archived in this repository under fixed release tag **[`v3.0`](https://github.com/y-kayama/semantic-lenia/tree/v3.0)**.

---

## 1. Repository Structure (`code/` and `data/`)

```text
code/
 ├── alife_j/                                 # ALife-J logit-level implementation & figure scripts
 │    ├── semantic_lenia_engine.py            # Canonical SemanticLeniaEngine & 1-token BPE guard
 │    ├── run_parameter_sweep.py              # 41 x 19 (779-point) parameter sweep runner
 │    ├── run_alife_revision_experiments.py   # 5-arm ablation, 10-seed, RQA, sharpness runner
 │    ├── evaluate_taxonomy.py                # Decoupled Gemma-4-31B 7-state evaluator
 │    ├── evaluate_alife_revision.py          # Multi-seed concordance, Fleiss' kappa & Qwen3.8 audit
 │    ├── verify_alife_v2_12_audits.py        # Self-contained CPU verifier for ALife-J v2.12 audits
 │    ├── plot_fig1_mean_u.py                 # ALife-J Fig. 1 2-panel 8B mean U plotter
 │    ├── plot_fig2_phenotype.py              # ALife-J Fig. 2 2-panel 8B 7-state phase plotter
 │    ├── plot_fig3_pca.py                    # ALife-J Fig. 3 trajectory-only SVD PCA plotter
 │    ├── plot_fig4_dynamics.py               # ALife-J Fig. 4 (U_t, G, ACF, 10% recurrence)
 │    ├── plot_fig5_hardware_divergence.py    # ALife-J Fig. 5 cross-GPU exact-text divergence
 │    ├── plot_fig6_70b.py                    # ALife-J Fig. 6 4-panel 70B phase diagram
 │    ├── compute_table3_metrics_70b.py       # ALife-J Table 3 70B full-D spherical metrics
 │    ├── build_heatmap_json.py               # Generates canonical 7-state Plotly JSONs
 │    ├── build_dashboard_json.py             # Generates synchronized PCA + signal JSONs
 │    ├── dashboard.html                      # Standalone synchronized trajectory viewer template
 │    └── heatmap.html                        # Standalone phase diagram viewer template
 └── arob2027/                                # AROB 2027 long-horizon & positive-entropy proof scripts
      ├── semantic_lenia_engine.py            # Base SemanticLeniaEngine copy for standalone runs
      ├── profile_baseline_800tok.py          # 800-token unsteered baseline profiler (Table 1)
      ├── run_repulsion_ablation_800tok.py    # 800-token paired repulsion ablation & Fig. 1-2
      ├── verify_chaos_certificates.py        # Self-contained CPU verifier for Sec. 4 & Sec. 5
      ├── verify_aa4_paired_summary.py        # CPU verifier for AA4 32-pair (16 seeds x 2 tasks)
      ├── verify_public_derivative_manifests.py # CPU verifier for public-release SHA-256 & provenance
      ├── analyze_8b_quantization_control.py  # CPU analyzer for 5-seed 8B-NF4 vs FP16 control
      ├── external_independent_replication_kit_20260913_v1/ # Sanitized AA14/AA15 public derivative kit
      └── autonomous_v3_chaos/                # 28 scripts preserved verbatim for SHA-256 provenance

data/
 ├── alife_j/                                 # Canonical 779-grid raw JSONLs + 14-column CSVs
 │    ├── sweep_computer_llama8b_a15_pro.{jsonl,csv}
 │    ├── sweep_computer_llama8b_a15_3090.{jsonl,csv}
 │    ├── sweep_symphony_llama8b_a15_pro.{jsonl,csv}
 │    ├── sweep_computer_gemma7b_a15_pro.{jsonl,csv}
 │    ├── sweep_computer_llama70b_a30_nf4.{jsonl,csv}
 │    ├── sweep_symphony_llama70b_a30_nf4.{jsonl,csv}
 │    ├── trajectory_computer_llama70b_a30_mu049_sigma003.json
 │    └── revision_audits/                    # ALife-J v2.12 5-arm, 10-seed, RQA, Qwen3.8 audits
 └── arob2027/                                # Canonical AROB 2027 logs & formal certificates
      ├── ablation_800tok_llama8b_a15_seed42.jsonl
      ├── ablation_800tok_llama70b_a30_seed42.jsonl
      ├── baseline_800tok_llama8b_seed42.jsonl
      ├── baseline_800tok_llama8b_seed42_summary.json
      ├── baseline_800tok_llama70b_seed42.jsonl
      ├── baseline_800tok_llama70b_seed42_summary.json
      ├── autonomous_v3_chaos/SL8B-AV3*/     # 13 immutable JSON certificates (AV3N1..AV3W)
      ├── fixed_context_loop_aa2/             # AA2 confirmatory 64-pair result & metadata
      ├── fixed_context_loop_aa4/             # AA4 32-row paired_endpoints.csv & certificates
      └── quant_control_8b_nf4/               # 5-seed 8B FP16/NF4 baselines & NF4 ablation log
```

---

## 2. Canonical 7-State CSV Mapping (`phenotype_state_gemma`)

All evaluated CSV files in `data/alife_j/` store the blind `Gemma-4-31B` label in the column `phenotype_state_gemma`:

| `phenotype_state_gemma` | Canonical Phenotype Name | Palette Hex | Plotly `z` Index |
| :---: | :--- | :---: | :---: |
| `1` | State 1: Baseline Drift | `#B0BEC5` | `0` |
| `2a` | State 2a: Deep Isomorphism | `#39FF14` | `1` |
| `2b` | State 2b: Superficial Isomorphism | `#78AD3B` | `2` |
| `3` | State 3: Creative Leap | `#3F819B` | `3` |
| `4` | State 4: Context Hijack | `#5555AA` | `4` |
| `5` | State 5: Limit-Cycle Degeneracy | `#C2185B` | `5` |
| `6` | State 6: Syntactic Shock | `#FF0000` | `6` |

---

## 3. Usage Guide &amp; Reproducibility Pipelines

### Environment Setup

```bash
git clone https://github.com/y-kayama/semantic-lenia.git
cd semantic-lenia
pip install -r requirements.txt
```

Run all commands below from the repository root (`semantic-lenia/`). Scripts inside `code/alife_j/` and `code/arob2027/` import the local `semantic_lenia_engine.py` located in their respective directory, so running them via `python3 code/<paper>/<script>.py` resolves imports automatically without modifying `PYTHONPATH`.

---

### 3.1 Master Script Reference

Notice that generation scripts use two intentional execution patterns: exploratory matrix/preset scripts expose top-of-file configuration constants (`run_parameter_sweep.py`, `compute_table3_metrics_70b.py`, `build_dashboard_json.py`), whereas evaluation, plotting, and ablation scripts accept CLI flags.

| Script | Execution Style | Compute / Service | Key Inputs / Configurable Parameters | Primary Outputs |
| :--- | :--- | :--- | :--- | :--- |
| `code/alife_j/run_parameter_sweep.py` | Edit top constants | GPU | `MODEL_KEY`, `ALPHA_MAP`, `TARGET_TASKS` (verified 1-token centroids), 41x19 grid (`seed=42`, `T_max=80`) | `sweep_{task}_{model}_a{alpha}.jsonl` |
| `code/alife_j/run_alife_revision_experiments.py` | CLI args (`--dry_run` CPU) | GPU | `--task`, `--exp` (`1..4`, `all`), `--seeds`, `--out_dir` (defaults to `/tmp/alife_revision_dry_run` for `--dry_run`), `--dry_run` | `alife_exp1..4` JSONLs & summaries |
| `code/alife_j/evaluate_taxonomy.py` | CLI args | CPU + LM Studio API | `--jsonl` or `--dir`, `--task`, `--model`, `--max_tokens`, `--out_csv` | `<stem>.csv` or `canonical_evaluation_summary.csv` (14 cols) |
| `code/alife_j/evaluate_alife_revision.py` | CLI args (`--dry_run` CPU) | CPU + LM Studio API | `--in_dir`, `--out_dir` (defaults to `/tmp/alife_eval_dry_run` for `--dry_run`), `--run_judge`, `--cross_judge_model`, `--dry_run` | Evaluated CSVs, concordance & Fleiss' $$\kappa$$ |
| `code/alife_j/verify_alife_v2_12_audits.py` | CLI args | CPU | `--audit_dir` (default `data/alife_j/revision_audits`) | Verifies 5-arm, 10-seed/9-seed & Qwen3.8 audits |
| `code/alife_j/plot_fig1_mean_u.py` | CLI args | CPU | `--jsonl_a`, `--jsonl_b`, `--out_prefix` | `assets/alife_fig1_mean_u.{png,pdf}` |
| `code/alife_j/plot_fig2_phenotype.py` | CLI args | CPU | `--csv_a`, `--csv_b`, `--out_prefix` | `assets/alife_fig2_phenotype_comparison.{png,pdf}` |
| `code/alife_j/plot_fig3_pca.py` | CLI args | GPU (`--dry_run` CPU) | `--model`, `--alpha`, `--max_tokens`, `--seed`, `--out_dir` (defaults to `/tmp/fig3_dry_run` for `--dry_run`), `--dry_run` | `alife_fig3a_pca_global.png`, `alife_fig3b_pca_local.png` |
| `code/alife_j/plot_fig4_dynamics.py` | CLI args | GPU | `--model`, `--task`, `--mu`, `--sigma`, `--alpha`, `--max_tokens`, `--out` | `{out}.png`, `{out}.pdf` |
| `code/alife_j/plot_fig5_hardware_divergence.py` | CLI args | CPU | `--hc_pro`, `--hc_3090`, `--pro_label`, `--out_prefix` (+ sibling `.jsonl`s) | `{out_prefix}.png`, `{out_prefix}.pdf`, divergence summary |
| `code/alife_j/plot_fig6_70b.py` | CLI args | CPU | `--hc_jsonl`, `--hc_csv`, `--bs_jsonl`, `--bs_csv`, `--out_prefix` | 4-panel `{out_prefix}.png`, `{out_prefix}.pdf` |
| `code/alife_j/compute_table3_metrics_70b.py` | Edit top constants | GPU (70B NF4) | `PRESET` (`"state_2a"` or `"outer_deflected"`), `ALPHA=50.0`, `MAX_TOKENS=150` | Stdout Table 3 comparison (`Baseline`, `Linear`, `Lenia`) |
| `code/alife_j/build_heatmap_json.py` | CLI args | CPU | `--jsonl`, `--csv`, `--output` | Interactive Plotly JSON for `heatmap.html` |
| `code/alife_j/build_dashboard_json.py` | Edit top constants | GPU | `MODEL_NAME`, `PROMPT`, `TARGET_CONCEPTS`, `MU`, `SIGMA`, `ALPHA`, `MAX_TOKENS` | `trajectory_output.json` (for `dashboard.html`) + diagnostic PNG |
| `code/arob2027/profile_baseline_800tok.py` | CLI args | GPU | `--model_id`, `--task`, `--max_new_tokens`, `--seed`/`--seeds`, `--use_4bit`, `--output_dir` | `baseline_{T}tok_{model}_seed{seed}.jsonl` + `_summary.json` |
| `code/arob2027/run_repulsion_ablation_800tok.py` | CLI args | GPU (`--plot_only_jsonl` CPU) | `--model`, `--task`, `--alpha`, `--coords mu,sigma`, `--out_dir`, `--plot_only_jsonl` | `ablation_{T}tok_{model}_a{alpha}_seed{seed}.jsonl` + Fig. 1–2 PNGs |
| `code/arob2027/verify_chaos_certificates.py` | No args | CPU | Reads `data/arob2027/autonomous_v3_chaos/` &amp; `fixed_context_loop_aa2/` | Stdout verification of 13 certificates, SHA-256, horseshoe, AA2 Gate B |
| `code/arob2027/verify_aa4_paired_summary.py` | CLI args | CPU | `--data_dir` (default `data/arob2027/fixed_context_loop_aa4`) | Verifies AA4 32-pair &amp; 16-seed cluster stats (`lambda64`, `q90`, `q95`) |
| `code/arob2027/verify_public_derivative_manifests.py` | No args | CPU | Reads `PUBLIC_RELEASE_SHA256_MANIFEST.csv` &amp; `PUBLIC_DERIVATIVE_PROVENANCE.json` | Verifies public-derivative SHA-256s, zero `.pyc`, zero local paths |
| `code/arob2027/analyze_8b_quantization_control.py` | CLI args | CPU | `--data_dir` (default `data/arob2027/quant_control_8b_nf4`), `--out_json` | Reproduces 5-seed 8B FP16 vs. NF4 control &amp; Sec. 6 push ratio |
| `code/arob2027/external_independent_replication_kit_20260913_v1/verifier/run_portable_replication.py` | CLI args | CPU | `--output <dir>`, `--reviewer-id <id>` (zero dependencies, `stdlib` only) | Independent 80-digit `decimal` &amp; `binary64` verification of `AA14`/`AA15` |
| `code/arob2027/autonomous_v3_chaos/test_*.py` | No args | CPU | Unit tests (`test_semantic_lenia_autonomous.py`, `test_av3_confirmatory_metrics.py`) | Passed/total test summary (see `autonomous_v3_chaos/README.md`) |

---

### 3.2 ALife-J Reproduction Pipeline

#### Step 1: 779-Point Macroscopic Parameter Sweeps (`run_parameter_sweep.py`, GPU)

Open `code/alife_j/run_parameter_sweep.py` and set the substrate and task constants at the top of `main()` and `ALPHA_MAP`:

```python
MODELS_DIR = {
    "llama8b": "meta-llama/Meta-Llama-3.1-8B",
    "gemma7b": "google/gemma-7b",
    "llama70b": "meta-llama/Meta-Llama-3.1-70B",
}
ALPHA_MAP = {
    "llama8b": 15.0,
    "gemma7b": 15.0,
    "llama70b": 30.0,
}
TARGET_TASKS = ["happy-computer"]  # or ["brain-symphony"]
MODEL_KEY = "llama8b"              # "llama8b", "gemma7b", or "llama70b"
```

All commands in this pipeline use verified single-token Title-Case centroids (`Brain -> Symphony`: `Symphony, Orchestra, Concert, Harmony, Tempo`, matching ALife-J Table 2 and Figure 1b at $$\alpha = 15.0$$). Then run:

```bash
python3 code/alife_j/run_parameter_sweep.py
```

This sweeps $$\mu \in [0.400, 0.600]$$ (41 values) by $$\sigma \in [0.010, 0.100]$$ (19 values) at `seed = 42`, $$T_{\mathrm{samp}} = 0.8$$, `max_new_tokens = 80`, writing `sweep_{task}_{model}_a{alpha}.jsonl` in the working directory.

#### Step 2: Decoupled 7-State Phenotype Classification (`evaluate_taxonomy.py`, LM Studio API)

Start a local OpenAI-compatible inference server (default endpoint `http://localhost:1234/v1` serving `google/gemma-4-31b` at temperature `0.0`), then classify either a single sweep `.jsonl` file (producing `<stem>.csv`) or recursively all `sweep_*.jsonl` files in a folder (producing `canonical_evaluation_summary.csv`):

```bash
# Single file -> outputs sweep_computer_llama8b_a15_pro.csv (14 columns)
python3 code/alife_j/evaluate_taxonomy.py \
  --jsonl data/alife_j/sweep_computer_llama8b_a15_pro.jsonl \
  --task happy-computer

# Recursive directory batch -> outputs canonical_evaluation_summary.csv
python3 code/alife_j/evaluate_taxonomy.py --dir data/alife_j --task auto
```

#### Step 3: Publication Figures 1–6, Table 3 Metrics, and ALife-J v2.12 Audits

```bash
# Verify packaged canonical ALife-J v2.12 datasets (8B + 70B ablations, dual-task Gemma-4 & Qwen3.8 audits; CPU)
python3 code/alife_j/verify_alife_v2_12_audits.py --audit_dir data/alife_j/revision_audits

# Safe CPU --dry_run smoke test (writes exclusively under /tmp/ without touching data/alife_j/revision_audits)
python3 code/alife_j/run_alife_revision_experiments.py --task happy-computer --exp 12 --seeds 42 --dry_run --out_dir /tmp/alife_revision_dry_run
python3 code/alife_j/evaluate_alife_revision.py --in_dir /tmp/alife_revision_dry_run --out_dir /tmp/alife_revision_dry_run --run_judge --dry_run

# Full end-to-end GPU regeneration + LM Studio dual-judge workflow into an isolated directory:
# 1. Generate 8B + 70B (4-bit NF4, --include_70b) Happy -> Computer and 8B Brain -> Symphony suites:
#    python3 code/alife_j/run_alife_revision_experiments.py --task happy-computer --exp all --include_70b --out_dir results/alife_revision_runs
#    python3 code/alife_j/run_alife_revision_experiments.py --task brain-symphony --exp 12 --out_dir results/alife_revision_runs
# 2. Evaluate all ablations + multi-seed runs with Gemma-4-31B first, then evaluate the 60-item Happy -> Computer
#    cross-judge audit AND full 70-run Brain -> Symphony Qwen3.8 CSV with qwen/qwen3.8-27b in a single pass:
#    python3 code/alife_j/evaluate_alife_revision.py --in_dir results/alife_revision_runs --out_dir results/alife_revision_runs --run_judge --cross_judge_model qwen/qwen3.8-27b
#    Equivalent standalone Qwen3.8 command for the 70-run Brain -> Symphony JSONL via evaluate_taxonomy.py:
#    python3 code/alife_j/evaluate_taxonomy.py --jsonl results/alife_revision_runs/alife_exp2_multiseed_symphony_llama8b_a15_seed42-51.jsonl --task brain-symphony --model qwen/qwen3.8-27b --max_tokens 1024 --out_csv results/alife_revision_runs/alife_exp2_multiseed_symphony_llama8b_a15_seed42-51_evaluated_qwen38.csv
# 3. Run the packaged audit verifier over the regenerated directory:
#    python3 code/alife_j/verify_alife_v2_12_audits.py --audit_dir results/alife_revision_runs

# ALife-J Fig. 1 & Fig. 2 (2-panel 8B mean U and 7-state phase maps across both tasks; CPU)
python3 code/alife_j/plot_fig1_mean_u.py --out_prefix assets/alife_fig1_mean_u
python3 code/alife_j/plot_fig2_phenotype.py --out_prefix assets/alife_fig2_phenotype_comparison

# ALife-J Fig. 3 (PCA): CPU dry run vs. full Llama-3.1-8B FP16 GPU generation
python3 code/alife_j/plot_fig3_pca.py --dry_run --out_dir /tmp/fig3_dry_run
python3 code/alife_j/plot_fig3_pca.py --out_dir assets

# ALife-J Fig. 4 (U_t, G(U_t), ACF, 10% recurrence at mu=0.500, sigma=0.045; GPU)
python3 code/alife_j/plot_fig4_dynamics.py \
  --model meta-llama/Meta-Llama-3.1-8B --task happy-computer \
  --mu 0.500 --sigma 0.045 --alpha 15.0 \
  --out assets/alife_fig4_dynamical_signatures

# ALife-J Fig. 5 (Cross-GPU exact-text divergence; CPU)
# Automatically resolves sibling .jsonl files in data/alife_j/ from the CSV paths
python3 code/alife_j/plot_fig5_hardware_divergence.py \
  --hc_pro data/alife_j/sweep_computer_llama8b_a15_pro.csv \
  --hc_3090 data/alife_j/sweep_computer_llama8b_a15_3090.csv \
  --out_prefix assets/alife_fig5_hardware_divergence

# ALife-J Fig. 6 (4-panel 70B NF4 mean U and 7-state phase diagrams across both tasks; CPU)
python3 code/alife_j/plot_fig6_70b.py \
  --hc_jsonl data/alife_j/sweep_computer_llama70b_a30_nf4.jsonl \
  --hc_csv data/alife_j/sweep_computer_llama70b_a30_nf4.csv \
  --bs_jsonl data/alife_j/sweep_symphony_llama70b_a30_nf4.jsonl \
  --bs_csv data/alife_j/sweep_symphony_llama70b_a30_nf4.csv \
  --out_prefix assets/alife_fig6_70b_phase
```

For **ALife-J Table 3** (`code/alife_j/compute_table3_metrics_70b.py`, 70B 4-bit NF4 GPU), select either `PRESET = "state_2a"` (`(0.460, 0.055)`) or `PRESET = "outer_deflected"` (`(0.410, 0.080)`) near line 29 of the script and run:

```bash
python3 code/alife_j/compute_table3_metrics_70b.py
```

#### Step 4: Interactive Phase-Map JSONs &amp; Local HTML Viewers

To regenerate the Plotly heatmap payload and inspect standalone interactive viewers (`code/alife_j/heatmap.html` and `code/alife_j/dashboard.html`):

```bash
# Regenerate interactive Plotly heatmap JSON (CPU)
python3 code/alife_j/build_heatmap_json.py \
  --jsonl data/alife_j/sweep_computer_llama8b_a15_pro.jsonl \
  --csv data/alife_j/sweep_computer_llama8b_a15_pro.csv \
  --output assets/heatmap_data_computer_llama8b_a15_pro.json

# Optional: generate a single-trajectory JSON (trajectory_output.json)
# and PNG diagnostic (fig_trajectory_diagnostics.png) by editing MU, SIGMA, ALPHA at top
python3 code/alife_j/build_dashboard_json.py
```

Because `heatmap.html` and `dashboard.html` load JSON via browser `fetch()`, opening them directly via `file://` triggers CORS restrictions in modern browsers. Both templates default to the canonical JSON payloads inside `assets/` and accept an optional `?data=` query string (for example, after running `build_dashboard_json.py`, pass `?data=../../trajectory_output.json`). Serve the repository root over HTTP instead:

```bash
python3 -m http.server 8000
# Open http://localhost:8000/code/alife_j/heatmap.html
# or   http://localhost:8000/code/alife_j/dashboard.html
```

*Scope of Archived Raw Logs:* All canonical 779-point sweeps (`data/alife_j/`), ALife-J v2.12 revision audits (`data/alife_j/revision_audits/`), AROB 800-token baseline/ablation logs, 5-seed 8B-NF4 controls, `AA2`/`AA4` fixed-context tables, and interval certificates are included in full. Two supplementary outputs referenced in ALife-J Appendix B (`alife_exp3_rqa_*.npz` raw 7.4 MB matrix—represented here by its full `summary.json`—and raw prototype scratch logs) are omitted or summarized to keep the Git repository lightweight.

---

### 3.3 AROB 2027 Reproduction Pipeline

#### Step 1: CPU Verification of Positive-Entropy Certificates, AA4, 8B-NF4 Control &amp; Independent Replication Kit

```bash
# 1. Verify all 13 SL8B-AV3* certificates, SHA-256 chain, 110-digit + outward binary64
#    1D horseshoe proof (h_top >= ln 2), zero-attracting box, and AA2 Gate B (16/16)
python3 code/arob2027/verify_chaos_certificates.py

# 2. Verify AA4 32-pair (16 seeds x 2 tasks) upper-tail TVD & lambda64 confirmation
python3 code/arob2027/verify_aa4_paired_summary.py

# 3. Verify sanitized public-derivative SHA-256 manifests & provenance (AA4 & AA14/AA15 kit)
python3 code/arob2027/verify_public_derivative_manifests.py

# 4. Reproduce 5-seed 8B-NF4 vs. 8B-FP16 quantization control & Sec. 6 push ratio
python3 code/arob2027/analyze_8b_quantization_control.py

# 5. Run the standalone 80-digit decimal & binary64 independent replication kit (AA14/AA15)
python3 code/arob2027/external_independent_replication_kit_20260913_v1/verifier/run_portable_replication.py \
  --output /tmp/sl_replication_verify --reviewer-id independent_reviewer

# 6. Unit tests for 3,072D autonomous Semantic Lenia and confirmatory metrics
python3 code/arob2027/autonomous_v3_chaos/test_semantic_lenia_autonomous.py
python3 code/arob2027/autonomous_v3_chaos/test_av3_confirmatory_metrics.py
```

For module-by-module documentation of `autonomous_v3_chaos/` see `code/arob2027/autonomous_v3_chaos/README.md`, and for the cleanroom `AA14`/`AA15` replication protocol see `code/arob2027/external_independent_replication_kit_20260913_v1/README_FIRST_JA.md`. For public GitHub release hygiene, `external_independent_replication_kit_20260913_v1/` and `data/arob2027/fixed_context_loop_aa4/` are published as **sanitized public derivatives** with upstream sealed originals preserved read-only offline: (i) the non-portable `__pycache__/*.pyc` entry is excluded from public verification; (ii) Windows local absolute paths inside run-lock and reference JSONs are replaced with relative placeholders (`<HATA_LOCAL_ROOT>/`, `<LOCAL_WORKSPACE>/`), and internal audit/draft filenames inside `aa2_fixed_context_run_lock.json` and `fixed_context_coupled_source.py` are replaced with neutral placeholders (`<INTERNAL_AUDIT_MEMO_20260912.md>`, `<INTERNAL_VALIDATION_PLAN_DRAFT_20260912.md>`), while preserving every full-precision `Decimal` / `binary64` numeric value identically; and (iii) newly generated public manifests (`PUBLIC_RELEASE_SHA256_MANIFEST.csv`, regenerated `PRIMARY_INPUTS_SHA256_MANIFEST.csv`) and `PUBLIC_DERIVATIVE_PROVENANCE.{json,md}` explicitly distinguish upstream original SHA-256 digests from public-derivative SHA-256 digests. All files in `autonomous_v3_chaos/` and `fixed_context_loop_aa2/` remain unmodified byte-for-byte.

#### Step 2: 800-Token Unsteered Baseline Profiling (`profile_baseline_800tok.py`, GPU)

```bash
# Llama-3.1-8B (FP16)
python3 code/arob2027/profile_baseline_800tok.py \
  --model_id meta-llama/Meta-Llama-3.1-8B \
  --task computer --max_new_tokens 800 --seed 42 \
  --output_dir ./results_baseline_800tok

# Llama-3.1-70B (4-bit NF4 auto-enabled for 70b; passes EOS without masking)
python3 code/arob2027/profile_baseline_800tok.py \
  --model_id meta-llama/Meta-Llama-3.1-70B \
  --task computer --max_new_tokens 800 --seed 42 \
  --output_dir ./results_baseline_800tok
```

Each run writes `baseline_{max_new_tokens}tok_{model_tag}_seed{seed}.jsonl` (step-level directional Fisher sensitivity, pullback eigenvalues, terminal attention entropy, and $$V_q$$) and `..._summary.json` (AROB Table 1 $$W_1$$–$$W_4$$ window statistics).

#### Step 3: 800-Token Paired Repulsion Ablation &amp; Offline Figure Re-Plotting (`run_repulsion_ablation_800tok.py`)

```bash
# CPU offline re-plotting directly from logged AROB JSONL (exports AROB Figs. 1 & 2)
python3 code/arob2027/run_repulsion_ablation_800tok.py \
  --plot_only_jsonl data/arob2027/ablation_800tok_llama70b_a30_seed42.jsonl \
  --coords 0.490,0.030 \
  --out_dir ./results_ablation_800tok

# Full GPU paired ablation run (llama8b FP16 or llama70b 4-bit NF4)
python3 code/arob2027/run_repulsion_ablation_800tok.py \
  --model llama70b --task computer --alpha 30.0 \
  --max_tokens 800 --seed 42 --coords 0.490,0.030 \
  --out_dir ./results_ablation_800tok
```

Omit `--coords` to plot or run all logged/default coordinates (`70B`: `(0.490, 0.030)`, `(0.495, 0.025)`, `(0.500, 0.015)`; `8B`: `(0.500, 0.045)`, `(0.520, 0.040)`, `(0.525, 0.050)`). Each coordinate pair outputs `arob_fig1_ablation_trajectory_{scale}_{mu}_{sigma}.png` and `arob_fig2_ablation_recurrence_{scale}_{mu}_{sigma}.png`; full GPU runs also write `ablation_{max_tokens}tok_{model}_a{alpha}_seed{seed}.jsonl`.

---

### 3.4 Dataset &amp; Output Schema Reference

Across historical sweep scripts, column names such as `ppl_mean`, `ppl_max`, `ppl_min`, and `ppl_var` retain original schema keys while representing single-token inverse probability $$q_t = 1 / p_t(w_{L_0+t})$$ and its trajectory variance $$V_q = \mathrm{Var}(q_t)$$, not sequence perplexity.

| Dataset File / Format | Top-Level / Row Schema |
| :--- | :--- |
| **ALife-J Raw Sweep** (`data/alife_j/sweep_*.jsonl`, 779 lines/file) | JSON object per line: `mode`, `mu`, `sigma`, `mean_u`, `std_u`, `ppl_mean`, `ppl_var`, `ppl_max`, `ppl_min`, `output_text` |
| **ALife-J Evaluated CSV** (`data/alife_j/sweep_*.csv`, 14 columns) | `source_file`, `mode`, `alpha`, `mu`, `sigma`, `seed`, `phenotype_state_gemma`, `ppl_max`, `ppl_mean`, `ppl_var`, `ppl_min`, `mean_u`, `std_u`, `output_text` |
| **Interactive Trajectory** (`assets/trajectory_*.json` / `trajectory_output.json`) | `target_centroid` (`{x, y}`), `parameters` (`{mu, sigma, alpha}`), `trajectory` array (`step`, `x`, `y`, `token`, `u`, `ppl`) |
| **Interactive Heatmap** (`assets/heatmap_data_*.json`) | `x` (41 `mu` values), `y` (19 `sigma` values), `z` (19x41 integer codes `0..6`), `text` (19x41 hover tooltips), `customdata` (19x41 escaped texts) |
| **AROB 800-Tok Baseline** (`data/arob2027/baseline_800tok_*.jsonl`, `.json`) | Per-step JSONL (`30` keys incl. `step`, `token_id`, `token_piece`, `is_eos`, `U_t`, `cos_k`, `K_k_sensitivity`, `K_k_hidden_pullback`, `K_max_terminal`, `K_anisotropy_ratio`, `S_attn_terminal_norm`, `S_attn_all_norm`, `p_chosen`, `q_t`, `V_q`, `logit_entropy`, `topk_prob_mass`) + `_summary.json` (`windows_W1_to_W4`, `K_k_collapse_steps_lt_1e5`, `K_k_sensitivity_min`, `r1_U_W1`, `r1_U_all`, `natural_center_mu0_*`) |
| **AROB 800-Tok Ablation** (`data/arob2027/ablation_800tok_*.jsonl`) | Paired records with `parameters` (`model`, `quantization`, `task`, `mu`, `sigma`, `alpha`, `repulsion_scale`, `mode`, `seed`), `output_text`, and `trajectory` step list (`step`, `token`, `u`, `u_sim`, `g_growth`, `ppl`, `ppl_t`, `k_fisher`, `m_fisher`, `kl_div`, `is_repulsive`) |

---

## 4. Hardware, Software, Determinism, and Instrumental Precision Bounds

### Hardware Configurations

- **8B and 7B Sweeps (Meta-Llama-3.1-8B [Llama-3.1-8B], Gemma-7B):** Executed in **FP16** on a single **NVIDIA RTX PRO 4500 (Blackwell)** GPU (with matched 8B cross-hardware replication on an **NVIDIA RTX 3090 (Ampere)** GPU).
- **70B Exploratory Runs (Meta-Llama-3.1-70B [Llama-3.1-70B]):** Loaded with BitsAndBytes **4-bit NF4 quantization** distributed across an **NVIDIA RTX PRO 4500** and an **NVIDIA RTX 3090** GPU (FP16 linear compute; FP16 non-quantized layers for `Happy -> Computer`; native BF16 non-quantized layers with FP32 $$\bm{W}_{\mathrm{out}}$$ row norms and FP32 softmax for `Brain -> Symphony`).
- **Fixed-Context Latent Loop (`AA2` / `AA4`):** Executed in **BF16** on Llama-3.1-8B (`past_key_values=None`, `use_cache=False`).

### Software Environment &amp; Sampling Controls

- **Python:** 3.13.14 &nbsp;|&nbsp; **PyTorch:** 2.10.0+cu130 &nbsp;|&nbsp; **CUDA Compilation Tools:** Release 13.1 (V13.1.115)
- **Randomness &amp; Determinism:** Python, NumPy, and PyTorch PRNGs initialized to `seed = 42` before each trajectory, with **deterministic cuDNN settings** (`torch.backends.cudnn.deterministic = True`, `torch.backends.cudnn.benchmark = False`).
- **Sampling:** Pure temperature-scaled softmax sampling at $$T_{\mathrm{samp}} = 0.8$$ with no top-$$k$$, top-$$p$$, or repetition penalty.

### FP16 Instrumental Precision Bounds (AROB Section 2.3)

- **Same-hardware repeatability:** **40/40** fixed-path runs on identical hardware were bitwise identical (`use_cache=True`).
- **Incremental KV-cache vs. full-prefix recomputation:** Bounded relative hidden-state difference $$\varepsilon_{\mathrm{rel}} \le 0.47\%$$ (corresponding to $$\lvert\delta U_t\rvert \le \varepsilon_{\mathrm{rel}}/2 \approx 0.0024$$; max logit difference $$0.035$$). Only macroscopic shifts well above this $$\pm 0.0024$$ precision floor are interpreted as dynamical effects.

---

## 5. Licensing and BibTeX Citation

- **Authors &amp; ORCID:** Yoshihiko Kayama (`BAIKA Women's University`, ORCID: [`0009-0007-1574-7421`](https://orcid.org/0009-0007-1574-7421), `kayama@baika.ac.jp`) and Kojiro Hata (`Otemae University`, ORCID: [`0009-0001-7097-229X`](https://orcid.org/0009-0001-7097-229X); AROB 2027 co-author)
- **Citation Metadata:** [`CITATION.cff`](./CITATION.cff)
- **Software &amp; Scripts:** [Apache License 2.0](./LICENSE)
- **Trajectory Datasets &amp; Certificates:** [Creative Commons Attribution 4.0 International (CC BY 4.0)](./LICENSE_DATA.md)

```bibtex
@article{kayama2026semantic,
  author  = {Kayama, Yoshihiko},
  title   = {Semantic Lenia: Emergent Homeostatic Dynamics in Large Language Model Semantic Space},
  journal = {arXiv preprint arXiv:2608.11657},
  year    = {2026},
  url     = {https://arxiv.org/abs/2608.11657}
}

@inproceedings{kayama2027temporal,
  author        = {Kayama, Yoshihiko and Hata, Kojiro},
  title         = {Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems},
  booktitle     = {Proceedings of the 32nd International Symposium on Artificial Life and Robotics (AROB 2027)},
  year          = {2027},
  eprint        = {2612.17946},
  archivePrefix = {arXiv},
  doi           = {10.48550/arXiv.2612.17946},
  url           = {https://arxiv.org/abs/2612.17946},
  note          = {arXiv preprint arXiv:2612.17946; pinned reproducibility release tag v3.0 at https://github.com/y-kayama/semantic-lenia/tree/v3.0}
}
```
