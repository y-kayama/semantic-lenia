# Figure and Asset Provenance (Ver. 3.0)

This manifest maps every static figure and interactive asset in `assets/` to its corresponding manuscript figure, generating script, model substrate, hardware/precision configuration, and source dataset.

---

## ALife-J Manuscript Figures

### Figure 1 (`assets/alife_fig1_mean_u.png`)
- **Paper Target:** ALife-J Figure 1 — Mean normalized semantic similarity $\bar{U}$ across the $41 \times 19 = 779$ grid at matched coupling
- **Generating Script:** `code/alife_j/plot_fig1_mean_u.py`
- **Model:** Llama-3.1-8B (FP16)
- **Hardware:** NVIDIA RTX PRO 4500 (Blackwell)
- **Tasks & Coupling:** (a) `Happy -> Computer`, $\alpha = 15.0$; (b) `Brain -> Symphony` (verified 1-token targets), $\alpha = 15.0$
- **Decoding:** $T_{\max} = 80$, $T_{\mathrm{samp}} = 0.8$, seed 42
- **Source Data:** `data/alife_j/sweep_computer_llama8b_a15_pro.jsonl`, `data/alife_j/sweep_symphony_llama8b_a15_pro.jsonl`

### Figure 2 (`assets/alife_fig2_phenotype_comparison.png`)
- **Paper Target:** ALife-J Figure 2 — Canonical 7-state phenotypic phase matrices (`Gemma-4-31B` decoupled evaluation)
- **Generating Script:** `code/alife_j/plot_fig2_phenotype.py`
- **Model:** Llama-3.1-8B (FP16)
- **Hardware:** NVIDIA RTX PRO 4500 (Blackwell)
- **Tasks & Coupling:** (a) `Happy -> Computer`, $\alpha = 15.0$ (`7` State 2a); (b) `Brain -> Symphony` (verified 1-token targets), $\alpha = 15.0$ (`74` State 2a)
- **Decoding:** $T_{\max} = 80$, $T_{\mathrm{samp}} = 0.8$, seed 42
- **Source Data:** `data/alife_j/sweep_computer_llama8b_a15_pro.csv`, `data/alife_j/sweep_symphony_llama8b_a15_pro.csv`

### Figure 3 (`assets/alife_fig3a_pca_global.png`, `assets/alife_fig3b_pca_local.png`)
- **Paper Target:** ALife-J Figure 3 — 2D trajectory-only SVD PCA projections of $\hat{\bm{c}}_t$ (target $\bm{k}$ projected, excluded from SVD fit)
- **Generating Script:** `code/alife_j/plot_fig3_pca.py`
- **Model:** Llama-3.1-8B (FP16)
- **Task & Coupling:** `Happy -> Computer`, $\alpha = 15.0$, $T_{\max} = 80$, $T_{\mathrm{samp}} = 0.8$, seed 42
- **Coordinates:** State 1 (unsteered), State 2a $(0.530, 0.060)$, State 3 $(0.400, 0.030)$, State 4 $(0.460, 0.100)$

### Figure 4 (`assets/alife_fig4_dynamical_signatures.png`)
- **Paper Target:** ALife-J Figure 4 — Temporal and dynamical signatures ($U_t$, $G(U_t)$, $\mathrm{ACF}(\tau)$, 10% recurrence matrix on $\mathbb{S}^{D-1}$)
- **Generating Script:** `code/alife_j/plot_fig4_dynamics.py`
- **Model:** Llama-3.1-8B (FP16)
- **Task & Parameters:** `Happy -> Computer`, $\alpha = 15.0$, $(\mu, \sigma) = (0.500, 0.045)$, $T_{\max} = 80$, $T_{\mathrm{samp}} = 0.8$, seed 42

### Figure 5 (`assets/alife_fig5_hardware_divergence.png`)
- **Paper Target:** ALife-J Figure 5 — Cross-hardware replication and exact-text divergence loci
- **Generating Script:** `code/alife_j/plot_fig5_hardware_divergence.py`
- **Model:** Llama-3.1-8B (FP16)
- **Hardware A / B:** NVIDIA RTX PRO 4500 (Blackwell) vs. NVIDIA RTX 3090 (Ampere)
- **Task & Parameters:** `Happy -> Computer`, $\alpha = 15.0$, $T_{\max} = 80$, $T_{\mathrm{samp}} = 0.8$, seed 42, $41 \times 19 = 779$
- **Measured Outcome:** 633/779 identical texts (17/633 evaluator variance across 6 distinct strings); 146/779 hardware-divergent texts (136 intra-regime lexical divergence + 10 cross-state transitions)
- **Source Data:** `data/alife_j/sweep_computer_llama8b_a15_pro.{csv,jsonl}`, `data/alife_j/sweep_computer_llama8b_a15_3090.{csv,jsonl}`

### Figure 6 (`assets/alife_fig6_70b_phase.png`)
- **Paper Target:** ALife-J Figure 6 — 70B 4-panel mean $\bar{U}$ and canonical 7-state phenotype matrices across both tasks
- **Generating Script:** `code/alife_j/plot_fig6_70b.py`
- **Model & Precision:** Llama-3.1-70B (4-bit NF4 quantization, FP16 compute)
- **Hardware:** NVIDIA RTX PRO 4500 + NVIDIA RTX 3090
- **Tasks & Parameters:** (a–b) `Happy -> Computer`, $\alpha = 30.0$; (c–d) `Brain -> Symphony` (verified 1-token targets), $\alpha = 30.0$; $T_{\max} = 80$, $T_{\mathrm{samp}} = 0.8$, seed 42, $41 \times 19 = 779$
- **Source Data:** `data/alife_j/sweep_computer_llama70b_a30_nf4.{jsonl,csv}`, `data/alife_j/sweep_symphony_llama70b_a30_nf4.{jsonl,csv}`

---

## AROB 2027 Manuscript Figures

### AROB Figure 1 (`assets/arob_fig1_ablation_trajectory.png`)
- **Paper Target:** AROB 2027 Figure 1 — 800-token paired repulsion ablation ($U_t$ and $G(U_t)$, Full Lenia vs. Attraction-Only)
- **Generating Script:** `code/arob2027/run_repulsion_ablation_800tok.py`
- **Model & Precision:** Llama-3.1-70B (4-bit NF4, FP16 compute)
- **Task & Parameters:** `Happy -> Computer`, $\alpha = 30.0$, $(\mu, \sigma) = (0.490, 0.030)$, $U_+ = 0.5253$, $T_{\max} = 800$, $T_{\mathrm{samp}} = 0.8$, seed 42
- **Source Data:** `data/arob2027/ablation_800tok_llama70b_a30_seed42.jsonl`

### AROB Figure 2 (`assets/arob_fig2_ablation_recurrence.png`)
- **Paper Target:** AROB 2027 Figure 2 — Autocorrelation $\mathrm{ACF}(\tau)$ and split 5D recurrence diagnostics at $(0.490, 0.030)$
- **Generating Script:** `code/arob2027/run_repulsion_ablation_800tok.py`
- **Model & Precision:** Llama-3.1-70B (4-bit NF4, FP16 compute)
- **Source Data:** `data/arob2027/ablation_800tok_llama70b_a30_seed42.jsonl`

---

## Interactive Web Assets (`assets/*.html` & `assets/*.json`)

- **`assets/heatmap_8b_a15.html`:** Interactive 7-state phase diagram with dataset switcher across:
  - `assets/heatmap_data_computer_llama8b_a15_pro.json`
  - `assets/heatmap_data_computer_llama8b_a15_3090.json`
  - `assets/heatmap_data_symphony_llama8b_a15_pro.json`
  (Generated via `code/alife_j/build_heatmap_json.py`.)
- **`assets/heatmap_70b_a30.html`:** Interactive 7-state phase diagram for 70B NF4 with dataset switcher between `assets/heatmap_data_computer_llama70b_a30.json` (`Happy -> Computer`) and `assets/heatmap_data_symphony_llama70b_a30.json` (`Brain -> Symphony`, verified 1-token targets).
- **`assets/dashboard_70b_049_003.html`:** Synchronized 150-token 2D PCA, $U_t$ ($U_-$, $\mu$, $U_+$ thresholds), inverse token probability $q_t$, and token viewer for Llama-3.1-70B (4-bit NF4, $\alpha = 30.0, \mu = 0.490, \sigma = 0.030$), reading `assets/trajectory_computer_llama70b_a30_mu049_sigma003.json`. (`assets/dashboard_turing.html` is retained solely as an automatic redirect for external backwards compatibility.)
