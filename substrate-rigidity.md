---
layout: default
title: "Model-Substrate Comparison & Capacity Scaling"
katex: true
---

# Model-Substrate Comparison and First-Order Capacity Scaling

A central finding of Semantic Lenia is that the Habitable Ridge is **not** determined solely by the parameters $$(\mu, \sigma, \alpha)$$ of the growth function $$G(U_t)$$. Rather, the existence, location, and phenotypic composition of regulated regimes depend jointly on the interaction among the pretrained model substrate, the prompt–target context, and the feedback parameters:

$$
\mathcal{H} = \mathcal{H}(\text{substrate},\ \text{context},\ \mu,\ \sigma,\ \alpha).
$$

---

## 1. Prompt–Context Dependence in Llama-3.1-8B (FP16)

Comparing `Happy -> Computer` and `Brain -> Symphony` (using verified single-token targets `Symphony, Orchestra, Concert, Harmony, Tempo`) at matched coupling $$\alpha = 15.0$$ on **Meta-Llama-3.1-8B (Llama-3.1-8B)** demonstrates how strongly target-centroid integrity and pretrained contextual basins jointly shape the Habitable Ridge:

- **`Happy -> Computer` at $$\alpha = 15.0$$:** The mean similarity field $$\bar{U}$$ (Figure 1a) forms a clear V-shaped active band reflecting the linear expansion of the active growth interval $$[U_-, U_+] = [\mu - \delta_G, \mu + \delta_G]$$. Along the transition boundaries of this band (Figure 2a), attraction and repulsion balance to yield **State 2b** (32/779, 4.11%), **State 3** (52/779, 6.68%), and a localized **State 2a** cluster (7/779, 0.90%, at $$(0.500, 0.045)$$ and six points within $$\mu \in [0.520, 0.530], \sigma \in [0.040, 0.070]$$), separating **State 1** (60.85%) from **State 4** (24.01%) and **State 5** (3.47%).
- **`Brain -> Symphony` at matched $$\alpha = 15.0$$:** Eliminating BPE subword-split contamination in the target centroid reveals a broad V-shaped ridge in both $$\bar{U}$$ (Figure 1b) and the phenotype map (Figure 2b), yielding **74/779 State 2a (9.50%)** alongside **34/779 State 2b (4.36%)**, **45/779 State 4 (5.78%)**, **167/779 State 5 (21.44%)**, and **457/779 State 1 (58.66%)** (tokenization and centroid-semantic effects are not isolated independently). Notably, 448/457 State 1 outputs stay in conventional brain-as-computer idioms; crossing onto the ridge shifts trajectories out of that computational baseline into sustained neuro-musical isomorphism ($$81.1\%$$ State 2a recall under dynamical maintenance, descriptive Fisher $$p = 9.42 \times 10^{-37}$$; confirmed in 10-seed validation with exact seed-row permutation $$p = 2.38 \times 10^{-3}$$ and 100.0% ridge concordance under `Qwen3.8-27B`).

<div class="sl-figure">
    <img src="./assets/alife_fig1_mean_u.png" alt="Continuous phase diagrams of mean normalized semantic similarity U_bar in Llama-3.1-8B at matched alpha=15" style="width: 96%;" />
    <p class="sl-caption">
        <strong>Figure 1 (ALife-J): Time-averaged normalized semantic similarity U&#772; across the 41 &times; 19 (&mu;, &sigma;) parameter grid for Llama-3.1-8B at matched &alpha; = 15.0.</strong>
        <strong>(a)</strong> <em>Happy &rarr; Computer</em>.
        <strong>(b)</strong> <em>Brain &rarr; Symphony</em> (verified single-token targets), forming a broad active V-shaped high-similarity ridge at matched coupling.
    </p>
</div>

<div class="sl-figure">
    <img src="./assets/alife_fig2_phenotype_comparison.png" alt="Canonical 7-state phenotypic phase matrices comparing Happy->Computer and Brain->Symphony in Llama-3.1-8B" style="width: 96%;" />
    <p class="sl-caption">
        <strong>Figure 2 (ALife-J): Emergent phenotypic phase matrices in Llama-3.1-8B (&alpha; = 15.0, NVIDIA RTX PRO 4500, N<sub>grid</sub> = 779) evaluated blind via the canonical Gemma-4-31B rubric.</strong>
        <strong>(a)</strong> <em>Happy &rarr; Computer</em> develops a V-shaped Habitable Ridge between State 1 (gray) and State 4 (blue), hosting State 2b (olive green), State 3 (teal), and 7 State 2a points (vivid green).
        <strong>(b)</strong> <em>Brain &rarr; Symphony</em> at matched coupling (&alpha; = 15.0) reveals a prominent Habitable Ridge hosting <strong>74/779 State 2a (9.50%)</strong> and 34 State 2b continuations flanking a 167-point State 5 collapse core.
    </p>
</div>

---

## 2. Perturbation Resistance and Tied-Embedding Anisotropy in Gemma-7B (FP16)

Evaluating **Gemma-7B** (FP16, weight-tied input/output embeddings) on `Happy -> Computer` at $$\alpha = 15.0$$ reveals strong resistance to logit-level feedback:

- **778 / 779 (99.87%)** parameter coordinates remain in **State 1 (Baseline Drift)**, with only **1 / 779 (0.13%)** coordinate entering **State 3 (Creative Leap)** and **0** instances of States 2a, 2b, 4, 5, or 6.
- Five-seed unsteered diagnostics ($$n = 5$$, 379 Llama-3.1-8B steps vs. 400 Gemma-7B steps) identify two distinct mechanisms behind this rigidity: (i) **sharper next-token distributions** (top-5 probability mass $$0.900 \pm 0.031$$ vs. $$0.845 \pm 0.026$$, Mann–Whitney $$p = 0.032$$; entropy $$1.245 \pm 0.248$$ vs. $$1.650 \pm 0.199$$ nats at $$T_{\mathrm{samp}} = 0.8$$), and (ii) **anisotropic cone collapse of the weight-tied $$\bm{W}_{\mathrm{out}}$$ matrix** across its ~256k vocabulary (mean target similarity $$\bar{s}_k = 0.928 \pm 0.034$$ vs. Llama-3.1-8B's near-isotropic $$0.022 \pm 0.020$$), compressing target-versus-unrelated contrast (e.g., `Computer` cluster vs. `Banana`) by roughly **27-fold** ($$0.018$$ vs. $$0.493$$; peak-to-background contrast $$10.5\times$$ smaller while baseline $$\mathrm{SD}(U_t)$$ is $$3.3\times$$ larger).

---

## 3. Exploratory Polarization in Quantized Llama-3.1-70B (4-bit NF4, $$\alpha = 30.0$$)

Because of VRAM constraints, **Meta-Llama-3.1-70B (Llama-3.1-70B)** was evaluated using BitsAndBytes 4-bit NF4 quantization (FP16 compute) distributed across an NVIDIA RTX PRO 4500 and an RTX 3090 GPU at $$\alpha = 30.0$$ across both `Happy -> Computer` and `Brain -> Symphony` ($$N_{\mathrm{grid}} = 779$$ each). Because capacity, quantization, and multi-GPU placement change concurrently relative to 8B FP16, this comparison is treated as an **exploratory substrate comparison** rather than a controlled scaling law.

<div class="sl-figure">
    <img src="./assets/alife_fig6_70b_phase.png" alt="4-panel macroscopic phase diagrams for 4-bit NF4 quantized Llama-3.1-70B across Happy->Computer and Brain->Symphony" style="width: 96%;" />
    <p class="sl-caption">
        <strong>Figure 6 (ALife-J): Four-panel macroscopic phase diagrams for 4-bit NF4 quantized Llama-3.1-70B (&alpha; = 30.0, N<sub>grid</sub> = 779).</strong>
        <strong>(a&ndash;b)</strong> <em>Happy &rarr; Computer</em> mean U&#772; and blinded phenotype matrix showing 9 State 2a trajectories (&mu; &isin; [0.470, 0.505], &sigma; &isin; [0.010, 0.035]) bordering 268 State 5 collapses and 107 State 3 deflections.
        <strong>(c&ndash;d)</strong> <em>Brain &rarr; Symphony</em> (verified 1-token targets) mean U&#772; and phenotype matrix showing <strong>11 State 2a</strong> (100% musical, median Dist-3<sub>gen</sub> = 0.985) and <strong>43 State 2b</strong> continuations along a narrow diagonal ridge (&mu; &isin; [0.445, 0.500], &sigma; &isin; [0.035, 0.095]) separating 455 computational State 1 baselines from 255 State 5 collapses.
    </p>
</div>

Comparing the four sweeps highlights both **phenotypic polarization** relative to 8B and **$$4.15\times$$ expansion of structured engagement** in `Brain -> Symphony` (54/779 States 2a+2b vs. 13/779 in `Happy -> Computer`):

| Substrate &amp; Task | State 1 | State 2a | State 2b | State 3 | State 4 | State 5 | State 6 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Llama-8B (FP16, $$\alpha=15$$, *Happy→Comp*)** | 474 (60.85%) | 7 (0.90%) | 32 (4.11%) | 52 (6.68%) | 187 (24.01%) | 27 (3.47%) | 0 (0.00%) |
| **Llama-8B (FP16, $$\alpha=15$$, *Brain→Symph*)** | 457 (58.66%) | **74 (9.50%)** | 34 (4.36%) | 2 (0.26%) | 45 (5.78%) | 167 (21.44%) | 0 (0.00%) |
| **Llama-70B (NF4, $$\alpha=30$$, *Happy→Comp*)** | 359 (46.08%) | 9 (1.16%) | 4 (0.51%) | 107 (13.74%) | 29 (3.72%) | 268 (34.40%) | 3 (0.39%) |
| **Llama-70B (NF4, $$\alpha=30$$, *Brain→Symph*)** | 455 (58.41%) | **11 (1.41%)** | **43 (5.52%)** | 7 (0.90%) | 7 (0.90%) | 255 (32.73%) | 1 (0.13%) |

- **Suppression of State 4 hijacking in 70B:** Compared with 8B (`Happy -> Computer` State 4 = 24.01%), 70B compresses Context Hijack sharply on both tasks (3.72% and 0.90%), concentrating high-similarity cores into State 5 collapse (34.40% and 32.73%).
- **Task-specific ridge geometry:** On `Happy -> Computer`, 70B yields broad State 3 deflections (107/779) alongside 9 State 2a points around $$(0.490, 0.030)$$. On `Brain -> Symphony`, boundary trajectories hug a narrow diagonal band near $$U_+ \in [0.532, 0.557]$$ containing 11 State 2a and 43 State 2b runs framing the thalamus and neural oscillations as an orchestra conductor.

---

## 4. First-Order Capacity Scaling Heuristic for $$\alpha^*$$ (AROB 2027, Section 6)

Why does Llama-3.1-70B require $$\alpha^* = 30.0$$ whereas Llama-3.1-8B operates near $$\alpha^* = 15.0$$? In AROB 2027 (Section 6), we evaluate a **one-step push scaling heuristic** directly from early unsteered $$W_1$$ baseline statistics ($$\alpha = 0$$, steps 1–150, `seed = 42`):

1. **First-order push scaling:** Under the logit update $$\tilde{\bm{z}}_t = \bm{z}_t^{\mathrm{base}} + \alpha G(U_t)\bm{S}_{\bm{k}}$$, exact first-order linear response on the probability simplex $$\Delta^{\lvert\mathcal{V}\rvert - 1}$$ shifts expected vocabulary similarity by $$\alpha G(U_t) T_{\mathrm{samp}} K_{\bm{k}}^{\mathrm{base}}$$. Modeling the one-step hidden-state response proportionally to the unsteered fluctuation scale $$\sigma_0$$ yields:

$$
\Delta U_{\mathrm{push}} \propto \alpha\, G_0\, T_{\mathrm{samp}}\, K_{\bm{k}}^{\mathrm{base}}\, \sigma_0.
$$

2. **Empirical scaling ratio between 8B (FP16) and 70B (4-bit NF4):** Across $$W_1$$, baseline directional Fisher sensitivity $$K_{\bm{k}}^{\mathrm{base}}$$ is nearly invariant ($$0.000251$$ in 8B vs. $$0.000256$$ in 70B; ratio $$0.983$$), whereas 70B exhibits a $$2.65\times$$ tighter confinement amplitude ($$\sigma_0 = 0.0061$$ vs. $$0.0162$$). Matching per-step push ($$\Delta U_{\mathrm{push}} = \mathrm{const}$$ at fixed $$G_0$$ and $$T_{\mathrm{samp}}$$) gives (unrounded $$2.648 \times 0.983$$):

$$
\frac{\alpha_{\mathrm{est}}^*(70\mathrm{B})}{\alpha^*(8\mathrm{B})} = \frac{\sigma_0(8\mathrm{B})\,K_{\bm{k}}^{\mathrm{base}}(8\mathrm{B})}{\sigma_0(70\mathrm{B})\,K_{\bm{k}}^{\mathrm{base}}(70\mathrm{B})} = \mathbf{2.60}.
$$

From $$\alpha^*(8\mathrm{B}) = 15.0$$, this single-assumption one-step heuristic predicts

$$
\alpha_{\mathrm{est}}^*(70\mathrm{B}) \approx \mathbf{39.0} \quad (2.60\text{-fold vs.\ empirical } \mathbf{30.0},\ 2.0\text{-fold};\ +30\%).
$$

This estimate captures the upward direction of required gain under tighter baseline confinement rather than forming an exact scaling law (since it leaves multi-step restoring accumulation and quantization differences separated only partially in Section 3 for future work). Together with late-horizon Fisher sensitivity drops, this rising boundary gain points to intermediate-layer residual control as a direction for future work.
