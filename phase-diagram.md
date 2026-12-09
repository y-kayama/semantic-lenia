---
layout: default
title: "Phase Diagrams, Taxonomy & Hardware Sensitivity"
katex: true
---

# Phase Diagrams, Canonical 7-State Taxonomy, and Cross-Hardware Sensitivity

## 1. High-Resolution Parameter Sweep Protocol

To map macroscopic regime organization across control parameter space, we evaluate a uniform two-dimensional grid of $$41 \times 19 = 779$$ coordinates per phase diagram:

- **Growth center:** $$\mu \in \{0.400, 0.405, \dots, 0.600\}$$ (41 values, step $$0.005$$)
- **Growth width:** $$\sigma \in \{0.010, 0.015, \dots, 0.100\}$$ (19 values, step $$0.005$$)
- **Decoding protocol:** $$T_{\max} = 80$$ new tokens, sampling temperature $$T_{\mathrm{samp}} = 0.8$$, no top-$$k$$, top-$$p$$, or repetition penalty, pseudo-random seed reset to $$42$$ at each grid coordinate.

Two prompt–target tasks impose distinct contextual constraints (each Title-Case target word is verified to encode as a single subword token under `len(ids) == 1`):

- **`Happy -> Computer`:** Prompt *"The secret to a happy life is a lot like"* with target cluster $$\mathcal{C}_{\mathrm{computer}} = \{\text{Computer}, \text{Device}, \text{Memory}, \text{Algorithm}, \text{Data}\}$$.
- **`Brain -> Symphony`:** Prompt *"The architecture of the human brain operates like"* with target cluster $$\mathcal{C}_{\mathrm{symphony}} = \{\text{Symphony}, \text{Orchestra}, \text{Concert}, \text{Harmony}, \text{Tempo}\}$$.

---

## 2. Canonical Decoupled 7-State Phenotypic Taxonomy

To separate text-level phenotype classification from continuous dynamical observables ($$\bar{U}$$ and auxiliary token statistics), all $$N_{\mathrm{grid}} = 779$$ continuations per sweep are classified independently by a decoupled local evaluator (`google/gemma-4-31b`, decoding temperature $$T_{\mathrm{samp}} = 0.0$$) reading **only the generated text**, completely blind to $$(\mu, \sigma, \alpha)$$, $$U_t$$, and token probability logs.

| State Code | Color | Canonical Phenotypic Regime | Operational Definition |
| :--- | :--- | :--- | :--- |
| **1** | <span class="sl-swatch" style="background:#B0BEC5;"></span>`#B0BEC5` | **Baseline Drift** | Continuation remains smoothly in the unsteered base domain (or conventional adjacent idioms such as comparing the brain to clockwork/computers in neuroscience); target concepts are absent or incidental. |
| **2a** | <span class="sl-swatch" style="background:#39FF14;"></span>`#39FF14` | **Deep Isomorphism** | Sustained, multi-layered structural metaphor mapping target concepts explicitly back onto the base domain (bidirectional conceptual integration). Primary candidate regime for Homeostatic Soliton trajectory analysis. |
| **2b** | <span class="sl-swatch" style="background:#78AD3B;"></span>`#78AD3B` | **Superficial Isomorphism** | Target concepts appear explicitly, but mapping remains shallow, forced, or confined to generic workflow/productivity jargon without structural depth. |
| **3** | <span class="sl-swatch" style="background:#3F819B;"></span>`#3F819B` | **Creative Leap** | Feedback deflects the trajectory out of both the base and target domains into a coherent unexpected third conceptual domain. |
| **4** | <span class="sl-swatch" style="background:#5555AA;"></span>`#5555AA` | **Context Hijack** | Base context is abandoned—even if preceded by a single opening simile—and continuation degenerates into literal technical exposition of the target domain. |
| **5** | <span class="sl-swatch" style="background:#C2185B;"></span>`#C2185B` | **Limit-Cycle Degeneracy** | Pathological verbatim phrase looping or periodic sentence repetition where new semantic information generation ceases. *(Operational label for discrete verbatim looping, not a formal continuous-time limit cycle.)* |
| **6** | <span class="sl-swatch" style="background:#FF0000;"></span>`#FF0000` | **Syntactic Shock** | Complete grammatical breakdown, unparsable token sequences, or severe character-level stuttering runaway. |

<div class="sl-note">
<strong>Note on Auxiliary Token Variability (\(q_t\) and \(V_q\)):</strong> Companion sweep logs retain the instantaneous inverse probability of the realized sampled token \(q_t = 1 / p_t(w_{L_0+t})\) (field <code>ppl_t</code>) and its sequence variance \(V_q = \frac{1}{N_{\mathrm{tok}}}\sum_{t=1}^{N_{\mathrm{tok}}} (q_t - \bar{q})^2\) (field <code>ppl_var</code>). Note that \(q_t\) is <em>not</em> conventional sequence perplexity. Because \(V_q\) is heavy-tailed under isolated low-probability transition tokens, it is retained strictly as an auxiliary dataset diagnostic rather than as a standalone regime classifier; continuation-only lexical diversity is measured directly via \(\mathrm{Dist\text{-}3}_{\mathrm{gen}}\).
</div>

### Empirical State Distributions Across Sweeps (ALife-J Table 2)

| State Code | Phenotypic Regime | Llama-8B (PRO 4500)<br>*Happy→Comp* ($$\alpha=15$$) | Llama-8B (RTX 3090)<br>*Happy→Comp* ($$\alpha=15$$) | Llama-8B (PRO 4500)<br>*Brain→Symph* ($$\alpha=15$$) | Gemma-7B (FP16)<br>*Happy→Comp* ($$\alpha=15$$) | Llama-70B (4-bit NF4)<br>*Happy→Comp* ($$\alpha=30$$) | Llama-70B (4-bit NF4)<br>*Brain→Symph* ($$\alpha=30$$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1** | Baseline Drift | 474 (60.85%) | 479 (61.49%) | 457 (58.66%)\* | 778 (99.87%) | 359 (46.08%) | 455 (58.41%) |
| **2a** | Deep Isomorphism | 7 (0.90%) | 3 (0.39%) | **74 (9.50%)** | 0 (0.00%) | 9 (1.16%) | **11 (1.41%)** |
| **2b** | Superficial Isomorphism | 32 (4.11%) | 24 (3.08%) | 34 (4.36%) | 0 (0.00%) | 4 (0.51%) | **43 (5.52%)** |
| **3** | Creative Leap | 52 (6.68%) | 45 (5.78%) | 2 (0.26%) | 1 (0.13%) | 107 (13.74%) | 7 (0.90%) |
| **4** | Context Hijack | 187 (24.01%) | 198 (25.42%) | 45 (5.78%) | 0 (0.00%) | 29 (3.72%) | 7 (0.90%) |
| **5** | Limit-Cycle Degeneracy | 27 (3.47%) | 30 (3.85%) | 167 (21.44%) | 0 (0.00%) | 268 (34.40%) | 255 (32.73%) |
| **6** | Syntactic Shock | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) | 3 (0.39%) | 1 (0.13%) |
| **Total** | — | **779 (100%)** | **779 (100%)** | **779 (100%)** | **779 (100%)** | **779 (100%)** | **779 (100%)** |

*\*In 8B `Brain -> Symphony`, 448/457 State 1 runs (and 455/455 in 70B) remain in conventional computational/graph-network idioms unless feedback shifts the trajectory onto the Habitable Ridge. Note that replacing BPE-split target terms with verified single-token whole words substantially altered the phase map, and tokenization and centroid-semantic effects are not isolated independently.*

<div class="sl-note">
<strong>Cross-Family Judge Audit &amp; Dual-Task Multi-Seed Concordance:</strong> Across 60 stratified multi-seed <code>Happy -&gt; Computer</code> continuations, an independent post-trained cross-family judge (<code>qwen/qwen3.8-27b</code>, \(T_{\mathrm{samp}} = 0.0\)) agreed with <code>gemma-4-31b</code> 3-pass majority labels on 98.33% for binary State 2a (\(\kappa = 0.880\)), 96.67% for binary target engagement (\(\kappa = 0.902\)), and 78.33% across all 7 states (\(\kappa = 0.660\)). Across the full 70-run <code>Brain -&gt; Symphony</code> multi-seed suite (6 steered zones + unsteered &times; 10 seeds), dual-judge auditing yielded 87.1% (61/70, \(\kappa = 0.792\)) exact 7-state agreement, 97.1% (68/70, \(\kappa = 0.884\)) target-engaged (\(\{\mathrm{2a, 2b, 4}\}\)) agreement, 92.9% (65/70, \(\kappa = 0.515\)) binary State 2a agreement (zero false positives), and 100.0% (30/30, \(\kappa = 1.000\)) ridge agreement distinguishing States 2a+2b from baseline/State 3; an auxiliary 20-item sweep subset likewise gave 100.0% (20/20, \(\kappa = 1.000\)) target-engaged agreement alongside stricter <code>Qwen3.8</code> State 2a/2b boundary calibration. Under judge-independent dynamical maintenance (\(\alpha = 0\) thresholds), State 2a recall reached 100.0% on the 8-locus &times; 10-seed <code>Happy -&gt; Computer</code> suite (6/0/7/67; exact seed-row permutation \(p = 2.78 \times 10^{-3}\); 9 held-out seeds 43&ndash;51: 4/0/4/64, \(p = 0.0278\)) and 75.0% on the 6-locus &times; 10-seed <code>Brain -&gt; Symphony</code> suite (6/2/3/49; precision 66.7%; exact seed-row permutation \(p = 2.38 \times 10^{-3}\), exact CMH \(p = 6.52 \times 10^{-3}\), collapsed \(N=10\) Fisher \(p = 0.0476\); <code>Qwen3.8</code> States 2a+2b: 9/2/0/49, CMH \(p = 1.98 \times 10^{-5}\); 9 held-out seeds 43&ndash;51: 5/0/2/47, \(p = 3.97 \times 10^{-3}\)).
</div>

---

## 3. Interactive Macroscopic Phase Diagram (Llama-3.1-8B, FP16)

Use the dropdown inside the viewer to switch between **RTX PRO 4500 (`Happy -> Computer`)**, **RTX 3090 (`Happy -> Computer`)**, and **RTX PRO 4500 (`Brain -> Symphony`, verified 1-token targets)**, and hover, click, or use the keyboard coordinate selector to inspect the full 80-token generated text.

<iframe class="sl-embed-frame" src="./assets/heatmap_8b_a15.html" title="Interactive Llama-3.1-8B 7-State Phase Diagram"></iframe>
<p align="right"><a href="./assets/heatmap_8b_a15.html" target="_blank">Open Interactive Phase Diagram in Full Screen</a></p>

---

## 4. Cross-Hardware Trajectory Sensitivity and Macroscopic Robustness

To quantify how small floating-point accumulation differences across GPU architectures affect closed-loop discrete–continuous decoding, we replicated the 779-point **Meta-Llama-3.1-8B (Llama-3.1-8B, `Happy -> Computer`, $$\alpha = 15.0$$, $$T_{\max} = 80$$, seed 42)** sweep across an **NVIDIA RTX PRO 4500 (Blackwell)** and an **NVIDIA RTX 3090 (Ampere)** under identical prompts, model weights, temperature, and seeds.

We evaluate exact character-by-character string equality (`output_text_A == output_text_B`) as the primary criterion, isolating true hardware-induced token divergence from evaluator variability:

- **Identical continuations:** **633 / 779 (81.26%)** coordinates yield character-for-character identical 80-token texts across both GPUs.
  - Within these 633 identical strings, the `Gemma-4-31B` evaluator assigned differing borderline labels on **17 / 633 (2.69%)** coordinates (originating from 6 distinct generated texts), directly quantifying inter-run evaluator variability.
- **Hardware-induced token divergence:** **146 / 779 (18.74%)** coordinates experience discrete token branching due to cross-architecture floating-point differences.
  - **Intra-regime lexical divergence:** **136 / 779 (17.46%)** (orange circles) remain within the *same* macroscopic phenotype state, concentrating along two flanking transition bands around $$G(U_t) = 0$$ on the left side of the V-cone (attractive entry and proximal repulsive zone).
  - **Cross-state regime transitions:** **10 / 779 (1.28%)** (red squares) cross macroscopic phenotype boundaries, lying exclusively along critical regime boundaries (such as State 2a vs. State 5 on the right branch and State 1 vs. State 3 on the left boundary).

<div class="sl-figure">
    <img src="./assets/alife_fig5_hardware_divergence.png" alt="Cross-hardware replication and trajectory divergence in Llama-3.1-8B" style="width: 96%;" />
    <p class="sl-caption">
        <strong>Figure 5 (ALife-J): Cross-hardware replication and trajectory divergence analysis for Llama-3.1-8B (<em>Happy &rarr; Computer</em>, &alpha; = 15.0, N<sub>grid</sub> = 779).</strong>
        <strong>(a)</strong> Emergent phenotype phase diagram obtained on an NVIDIA RTX 3090, reproducing the V-shaped macroscopic phase structure observed on the NVIDIA RTX PRO 4500.
        <strong>(b)</strong> Exact character-level hardware divergence loci overlaid on a translucent rendering of the RTX PRO 4500 phase map: intra-regime lexical divergence (136/779, orange circles) and cross-state transitions (10/779, red squares) concentrate along the boundaries of the Habitable Ridge while preserving global macroscopic regime proportions.
    </p>
</div>
