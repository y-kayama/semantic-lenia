# Semantic Lenia: Closed-Loop Homeostatic and Long-Horizon Dynamics in LLM Semantic Space (Ver. 3.0)

Official companion repository, datasets, positive-entropy certificates, independent replication kit, and interactive visualizations (**pinned release tag: [`v3.0`](https://github.com/y-kayama/semantic-lenia/tree/v3.0)**) for:

1. **ALife-J (Updated Preprint):** Yoshihiko Kayama ([ORCID: `0009-0007-1574-7421`](https://orcid.org/0009-0007-1574-7421)) (2026), *"Semantic Lenia: Emergent Homeostatic Dynamics in Large Language Model Semantic Space"*, [arXiv:2608.11657](https://arxiv.org/abs/2608.11657) (submitted to *Artificial Life*).
2. **AROB 2027 (Preprint):** Yoshihiko Kayama ([ORCID: `0009-0007-1574-7421`](https://orcid.org/0009-0007-1574-7421)) and Kojiro Hata ([ORCID: `0009-0001-7097-229X`](https://orcid.org/0009-0001-7097-229X)) (2026), *"Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems"*, [arXiv:2612.17946](https://arxiv.org/abs/2612.17946) (DOI: [`10.48550/arXiv.2612.17946`](https://doi.org/10.48550/arXiv.2612.17946); submitted to *AROB 2027*).

👉 **Interactive Companion Portal:** **[https://y-kayama.github.io/semantic-lenia/](https://y-kayama.github.io/semantic-lenia/)**  
👉 **Pinned Release Archive:** **[https://github.com/y-kayama/semantic-lenia/tree/v3.0](https://github.com/y-kayama/semantic-lenia/tree/v3.0)** (Tag `v3.0`)

---

## Overview

**Semantic Lenia** formulates autoregressive large language model (LLM) generation as a hybrid discrete–continuous dynamical system regulated by state-dependent nonlinear feedback in logit space:

$$\bm{c}_t \xrightarrow{\text{LLM}} \bm{z}_t^{\text{base}} \xrightarrow{+\alpha G(U_t)\bm{S}_{\bm{k}}} \tilde{\bm{z}}_t \xrightarrow{\text{Softmax}} \bm{p}_t \xrightarrow{\text{Sample}} w_{L_0+t} \xrightarrow{\text{Concat/Forward}} \bm{c}_{t+1}$$

where $\bm{c}_t \in \mathbb{R}^D$ is the last-token post-LayerNorm (final RMSNorm) hidden state at the final Transformer layer, $\hat{\bm{c}}_t = \bm{c}_t / \|\bm{c}_t\|_2 \in \mathbb{S}^{D-1}$, $U_t = (\hat{\bm{c}}_t^\top \bm{k} + 1)/2 \in [0,1]$ is the normalized semantic similarity to the $L_2$-normalized target concept embedding $\bm{k}$, and $G(U_t) \in [-1, 1]$ governs inactive ($U_t < \mu - \delta_G$, $\delta_G = \sigma\sqrt{2\ln 2}$), attractive ($G > 0$), and repulsive ($G < 0$) feedback across the vocabulary similarity vector $\bm{S}_{\bm{k}}$.

### Key Findings Covered in Ver. 3.0 (`v3.0`)

- **779-Point Phase Maps & Verified Single-Token Centroids:** Blind `Gemma-4-31B` evaluation across six 779-point sweeps reveals a structured **Habitable Ridge** on both `Happy -> Computer` (`7` State 2a in 8B PRO; `9` State 2a in 70B NF4) and `Brain -> Symphony` with verified 1-token targets (`74` State 2a in 8B PRO; `11` State 2a + `43` State 2b in 70B NF4; tokenization and centroid-semantic effects are not isolated independently).
- **Dual-Task 5-Arm Ablations, 10-Seed / Held-Out Concordance & Cross-Family Auditing:** Across both `Happy -> Computer` and `Brain -> Symphony` ($T_{\max}=150$), five-arm ablations show that regulated emergence cannot be reproduced by constant ($G \equiv 1$: `27/30` collapses on `Brain -> Symphony`) or mean-magnitude-matched ($G \equiv \bar{g}_s$: `13/30` collapses vs. `0/30` under Full Semantic Lenia) linear steering. Ten-seed validation holds on both tasks (exact seed-row permutation $p = 2.78 \times 10^{-3}$ and $2.38 \times 10^{-3}$, preserved on held-out seeds 43–51), cross-audited by `Qwen3.8-27B` ($\kappa = 0.880$ for State 2a on `Happy -> Computer`; $87.1\%$ 7-state $\kappa = 0.792$, $97.1\%$ target-engaged $\kappa = 0.884$, and $100\%$ ridge concordance on the 70-run `Brain -> Symphony` suite).
- **Trajectory Geometry & Cross-Hardware Sensitivity:** 2D trajectory-only PCA, Theiler-window RQA against 1,000 surrogates ($p = 0.001$), orthogonal step displacements ($\|\delta_{\perp,t}\|_2 \approx 1.00$–$1.03$), and exact-text cross-GPU comparison (`633/779` identical; `146/779` hardware-induced branching vs. `17/633` evaluator variability).
- **800-Token Autoregressive Senescence, 8B-NF4 Control & Repulsion Ablations:** Under growing KV-cache context, 70B normalized terminal attention entropy declined ($-22.2\%$) and intermittent drops in directional Fisher sensitivity $K_{\bm{k}}(t)$ were observed. Repulsive ceilings delay multi-sentence loops $T_{\mathrm{rep}}^{(120)}$ by $3.0\times$–$5.5\times$ and reduce common-horizon median $M_{\mathrm{Fisher}}(t)$ by $16\times$–$60\times$ ($47\times$–$105\times$ in divergence windows). A 5-seed 8B-NF4 control confirms no large NF4 reduction in $W_1$ fluctuation amplitude ($\sigma_0 = 0.0133$ vs. $0.0138$, paired $p = 0.67$; $W_4$ $S_{\mathrm{attn}}^{(L)} = 0.362\ [n=3]$ vs. $0.306\ [n=4]$).
- **Certified Positive-Entropy Subsystems, AA4 32-Pair Confirmation & Independent Replication Kit:** Interval-arithmetic proofs on a 3,072D 3-role torus field establish a compact global attractor containing a full two-shift Cantor subsystem ($h_{\mathrm{top}} \ge \ln 2$) while removing repulsion enforces fixed-point convergence. In fixed-context 8B BF16 coupling, matched experiments confirm enhanced field perturbation growth and upper-tail total variation distance (TVD) burst separation under repulsion (`AA4`: 32 matched FC2–FC3 pairs across 16 seeds $\times$ 2 tasks; $\lambda_{64}$ `32/32`, late $q_{90}$ `30/32`, $p = 2.46 \times 10^{-7}$; `16/16` seed-averaged, $p = 3.05 \times 10^{-5}$). Separately, the corresponding exact real-valued coupled lift (`AA12`–`AA15`) admits a certified compact forward-invariant subsystem on $\mathcal{X}_{\mathrm{c}} = [0,1]^{3072}\times\mathrm{conv}(\mathcal{E})$ with $h_{\mathrm{top}} \ge \ln 2$, reproduced by independent 80-digit `decimal` and exact `binary64` implementations in the self-contained replication kit.
- **Capacity Scaling Heuristic:** A one-step push heuristic from $W_1$ baseline statistics predicts $\alpha_{\mathrm{est}}^*(70\mathrm{B}) \approx 39.0$ ($2.60\times$ vs. empirical $30.0$), pointing to intermediate-layer residual control.

---

## Repository Structure

- **Root `.md` files:** 8-page Jekyll companion site (`index.md`, `phase-diagram.md`, `dashboard.md`, `substrate-rigidity.md`, `lifespan-and-aging.md`, `phenotype-gallery.md`, `datasets-and-reproducibility.md`, `future-roadmap.md`).
- **`code/alife_j/`:** Logit-level engine (`len(ids) == 1` guard), parameter-sweep and revision runners, `Gemma-4-31B` / `Qwen3.8` concordance evaluators, `verify_alife_v2_12_audits.py`, Figs. 1–6 figure scripts, and interactive JSON/HTML generators.
- **`code/arob2027/`:** 800-token baseline profiler, paired repulsion ablation & plotter, CPU certificate/AA4/public-derivative/8B-NF4 verifiers (`verify_chaos_certificates.py`, `verify_aa4_paired_summary.py`, `verify_public_derivative_manifests.py`, `analyze_8b_quantization_control.py`), sanitized public derivative `external_independent_replication_kit_20260913_v1/` (with `PUBLIC_RELEASE_SHA256_MANIFEST.csv` & provenance records), and verbatim `autonomous_v3_chaos/` proof scripts.
- **`data/alife_j/`:** Six canonical 779-point raw `.jsonl` sweeps, six blind `Gemma-4-31B` evaluated `.csv` files (including 8B and 70B `Brain -> Symphony` verified 1-token sweeps), ALife-J v2.12 revision audits (`revision_audits/`), and the 70B synchronized trajectory `.json`.
- **`data/arob2027/`:** 800-token baseline and ablation logs, 13 immutable `SL8B-AV3*` certificates, `SL8B-AV3AA2` (64-pair) and `SL8B-AV3AA4` (32-pair `paired_endpoints.csv`) fixed-context latent loop confirmation data, and the 5-seed 8B-NF4 quantization control (`fp16/`, `nf4/`, NF4 ablation).
- **`assets/`:** Canonical publication PNGs (`alife_fig*.png`, `arob_fig*.png`), regenerated 7-state Plotly JSON payloads, and interactive HTML dashboards/heatmaps (including multi-dataset switchers for both 8B and 70B).

---

## Quick Verification & Local Preview

### Verify ALife-J v2.12 Audits, AROB 2027 Positive-Entropy Certificates, AA4, 8B-NF4 Control & Independent Kit (CPU)

```bash
pip install -r requirements.txt
python3 code/alife_j/verify_alife_v2_12_audits.py
python3 code/arob2027/verify_chaos_certificates.py
python3 code/arob2027/verify_aa4_paired_summary.py
python3 code/arob2027/verify_public_derivative_manifests.py
python3 code/arob2027/analyze_8b_quantization_control.py
python3 code/arob2027/external_independent_replication_kit_20260913_v1/verifier/run_portable_replication.py \
  --output /tmp/sl_replication_verify --reviewer-id ci
python3 code/arob2027/autonomous_v3_chaos/test_semantic_lenia_autonomous.py
python3 code/arob2027/autonomous_v3_chaos/test_av3_confirmatory_metrics.py
```

### Preview Jekyll Website Locally

```bash
bundle install
bundle exec jekyll serve
# Open http://localhost:4000/semantic-lenia/
```

For the full script-by-script Usage Guide, local HTML viewer instructions (`python3 -m http.server`), and output JSONL/CSV/JSON schemas, see [`datasets-and-reproducibility.md`](./datasets-and-reproducibility.md).

---

## Citation & Licensing

- **Authors & Citation Metadata:** Yoshihiko Kayama (`BAIKA Women's University`, ORCID: [`0009-0007-1574-7421`](https://orcid.org/0009-0007-1574-7421)) and Kojiro Hata (`Otemae University`, ORCID: [`0009-0001-7097-229X`](https://orcid.org/0009-0001-7097-229X); AROB 2027 co-author) — [`CITATION.cff`](./CITATION.cff)
- **Code & Scripts:** Apache License 2.0 ([`LICENSE`](./LICENSE))
- **Datasets & Certificates:** Creative Commons Attribution 4.0 International — CC BY 4.0 ([`LICENSE_DATA.md`](./LICENSE_DATA.md))
