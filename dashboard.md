---
layout: default
title: "Microscopic Trajectory Dynamics & Synchronized Dashboard"
katex: true
---

# Microscopic Trajectory Dynamics and Synchronized Signal Dashboard

Macroscopic phenotype maps classify generated text sequences blind to internal trajectory observables. To test whether those regimes correspond to structured geometric motion in representation space, we analyze $$L_2$$-normalized final-layer context trajectories $$\hat{\bm{c}}_t \in \mathbb{S}^{D-1}$$ via 2D descriptive projections, full-$$D$$ spherical radial statistics, temporal autocorrelation, pairwise recurrence matrices, and an interactive synchronized dashboard.

---

## 1. Two-Dimensional PCA Projections (Llama-3.1-8B, $$\alpha = 15.0$$, $$T_{\max} = 80$$)

Principal component axes (PC1, PC2) are fitted via singular value decomposition strictly on the stacked normalized trajectory states $$\hat{\bm{c}}_t$$ (excluding $$\bm{k}$$ from the SVD fit), after which both $$\hat{\bm{c}}_t$$ and $$\bm{k}$$ are projected onto this shared two-dimensional subspace ($$\bm{x}_t, \bm{x}^* \in \mathbb{R}^2$$). Because PCA captures only a low-dimensional linear subspace of $$\mathbb{R}^D$$, these projections serve solely as descriptive visualizations rather than metric computation or proof of closed orbits in full space.

<div class="sl-figure">
    <img src="./assets/alife_fig3a_pca_global.png" alt="Global 2D PCA projection across regimes in Llama-3.1-8B" style="width: 98%;" />
    <img src="./assets/alife_fig3b_pca_local.png" alt="Local 2D PCA subspace comparison between State 2a and State 3" style="width: 72%; margin-top: 14px;" />
    <p class="sl-caption">
        <strong>Figure 3 (ALife-J): Two-dimensional PCA projections of L<sub>2</sub>-normalized final-layer context states &ccirc;<sub>t</sub> for Llama-3.1-8B (<em>Happy &rarr; Computer</em>, &alpha; = 15.0, T<sub>max</sub> = 80 tokens, seed 42).</strong>
        Solid black circles mark initial prompt states, shaded curves indicate step progression from light to dark, terminal markers indicate final states (t = 80), and yellow stars (&star;) mark the projected target concept embedding <strong>x</strong>*.
        <strong>Top (a):</strong> Global comparison across (1) Baseline Drift (State 1, unsteered), (2) Deep Isomorphism (State 2a, &mu; = 0.530, &sigma; = 0.060), (3) Creative Leap (State 3, &mu; = 0.400, &sigma; = 0.030), and (4) Context Hijack (State 4, &mu; = 0.460, &sigma; = 0.100).
        <strong>Bottom (b):</strong> Two-trajectory local PCA subspace comparing (1) State 2a against (2) State 3, showing bounded motion near <strong>x</strong>* in State 2a versus off-target deflection in State 3.
    </p>
</div>

---

## 2. Temporal Autocorrelation and Recurrence Signatures (8B, $$(0.500, 0.045)$$)

To distinguish simple periodic cycles from aperiodic recurrent trajectories in a representative Homeostatic Soliton (**State 2a** at $$(\mu, \sigma) = (0.500, 0.045)$$, Meta-Llama-3.1-8B (Llama-3.1-8B) FP16, `Happy -> Computer`, $$\alpha = 15.0$$, $$N_{\mathrm{tok}} = 80$$ tokens, $$T_{\mathrm{samp}} = 0.8$$, seed 42), we compute the autocorrelation function of $$U_t$$ and the 10% binary recurrence matrix:

$$
\operatorname{ACF}(\tau) = \frac{\sum_{t=1}^{N_{\mathrm{tok}}-\tau} (U_t - \bar{U})(U_{t+\tau} - \bar{U})}{\sum_{t=1}^{N_{\mathrm{tok}}} (U_t - \bar{U})^2},
\qquad
R_{i,j} = \Theta\!\left(\varepsilon - \|\hat{\bm{c}}_i - \hat{\bm{c}}_j\|_2\right),
$$

where $$\varepsilon$$ is set to the 10th percentile of all pairwise Euclidean distances $$\|\hat{\bm{c}}_i - \hat{\bm{c}}_j\|_2$$ on $$\mathbb{S}^{D-1}$$.

<div class="sl-figure">
    <img src="./assets/alife_fig4_dynamical_signatures.png" alt="Temporal and dynamical signatures of representative State 2a trajectory in Llama-3.1-8B" style="width: 92%;" />
    <p class="sl-caption">
        <strong>Figure 4 (ALife-J): Temporal and dynamical signatures of a representative Homeostatic Soliton (State 2a) trajectory in Llama-3.1-8B (<em>Happy &rarr; Computer</em>, &alpha; = 15.0, &mu; = 0.500, &sigma; = 0.045, N<sub>tok</sub> = 80 tokens, T<sub>samp</sub> = 0.8).</strong>
        <strong>(a)</strong> Normalized semantic similarity U<sub>t</sub> oscillating predominantly within the active attractive interval [U<sub>&minus;</sub>, U<sub>+</sub>] = [0.4470, 0.5530] (green shading), punctuated by seven brief excursions above U<sub>+</sub> into the repulsive interval (orange shading).
        <strong>(b)</strong> Corresponding state-dependent feedback G(U<sub>t</sub>), exhibiting continuous positive modulation interspersed with seven negative restorative excursions (G(U<sub>t</sub>) &lt; 0).
        <strong>(c)</strong> Autocorrelation function ACF(&tau;) dropping directly inside the 95% confidence band (&plusmn;1.96/&radic;80 &approx; &plusmn;0.219, gray shading) by lag &tau; = 1, ruling out a simple periodic cycle.
        <strong>(d)</strong> Pairwise Euclidean distance and 10% recurrence contours (white), forming broken diagonal segments and intermittent cluster blocks rather than unbroken periodic stripes.
    </p>
</div>

These finite-window signatures—strengthened by **Theiler-windowed RQA** ($$w_{\mathrm{Th}} \in \{2, 3\}$$) and **1,000-surrogate tests**—demonstrate bounded, recurrent, aperiodic motion rather than a fixed point or simple periodic cycle. Every coherent trajectory exceeds time-shuffled surrogates ($$\mathrm{DET}_{w_{\mathrm{Th}}=2} = 0.456$$–$$0.521$$, $$\mathrm{LAM}_{w_{\mathrm{Th}}=2} = 0.448$$–$$0.544$$, $$p = 0.001$$) while cleanly separating from boundary partial looping ($$\mathrm{DET}_{w_{\mathrm{Th}}=2} = 0.825$$) and State 5 collapse ($$0.994$$). Moreover, full-$$D$$ step displacements orthogonal to $$\bm{k}$$ remain large ($$\|\delta_{\perp,t}\|_2 \approx 1.00$$–$$1.03$$, exceeding 99.8% of total step norm on $$\mathbb{S}^{D-1}$$), confirming high-dimensional tangential freedom rather than 1D target-ray confinement. A verified 80-step `Brain -> Symphony` State 2a orbit at $$(0.515, 0.030)$$ similarly sustains 100% active regulation and high lexical diversity (`Dist-3 = 1.000`). By themselves, finite-horizon ACF and recurrence plots do not constitute a proof of deterministic chaos (see [Long-Horizon &amp; Entropy](./lifespan-and-aging.html) for formal positive-entropy certificates).

---

## 3. Full-Dimensional Spherical Metrics vs. Constant Linear Steering (70B, $$\alpha = 50$$, $$T_{\max} = 150$$)

To evaluate geometry directly in full $$D$$-dimensional representation space without PCA projection distortion and over an extended 150-token horizon, we compare **Meta-Llama-3.1-70B (Llama-3.1-70B)** (4-bit NF4, `Happy -> Computer`, $$\alpha = 50$$, $$T_{\max} = 150$$, seed 42) against both the unsteered baseline and **constant linear steering** ($$G(U_t) \equiv 1$$, $$\tilde{\bm{z}}_t^{\mathrm{linear}} = \bm{z}_t^{\mathrm{base}} + \alpha \bm{S}_{\bm{k}}$$).

The spherical radial distance from $$\bm{k}$$, mean radius $$\bar{r}$$, radial variance $$V_r$$, and lexical diversity `Dist-3` (evaluated over the full prompt-plus-continuation text) are defined as:

$$
r_t = \|\hat{\bm{c}}_t - \bm{k}\|_2 = 2\sqrt{1 - U_t},
\qquad
\bar{r} = \frac{1}{N_{\mathrm{tok}}}\sum_{t=1}^{N_{\mathrm{tok}}} r_t,
\qquad
V_r = \frac{1}{N_{\mathrm{tok}}}\sum_{t=1}^{N_{\mathrm{tok}}}(r_t - \bar{r})^2.
$$

### Quantitative Trajectory Metrics (ALife-J Table 3)

| Condition / Regime | Parameters $$(\mu, \sigma)$$ | Persistence ($$T_{\mathrm{persist}}$$) | Mean Radius ($$\bar{r}$$) | Radial Var. ($$V_r$$) | Dist-3 (Prompt + Gen.) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Unsteered baseline** | — | 150 (unsteered) | 1.4033 | 0.00014 | 0.910 |
| **Constant linear steering** | $$G(U_t) \equiv 1$$ | 1 (collapsed) | 1.3477 | 0.00006 | 0.070 |
| **Deep Isomorphism (State 2a)** | $$(0.46, 0.055)$$ | 150 (sustained) | 1.3936 | 0.00036 | 0.978 |
| **Repulsively Deflected (outer boundary)** | $$(0.41, 0.080)$$ | 150 (sustained) | 1.4170 | 0.00009 | 0.889 |
| **Context Hijack (State 4)** | $$(0.46, 0.060)$$ | 150 (sustained) | 1.3818 | 0.00048 | 0.965 |

*Note:* The 8B PCA trajectories in Figure 3 ($$\alpha = 15, T_{\max} = 80$$) and the 70B radial metrics in Table 3 ($$\alpha = 50, T_{\max} = 150$$) represent distinct model substrates and coupling settings and should not be conflated as a single trajectory. Across **five-arm causal and mean-magnitude-matched ablations** on both tasks ($$T_{\max} = 150$$, 10 seeds at 8B $$\alpha = 15$$ [130 runs per task] and 5 seeds at 70B $$\alpha = 50$$): (i) **constant linear steering** ($$G \equiv 1$$) collapses rapidly (6/10 8B `Happy -> Computer` vertex seeds, **27/30 [90.0%]** 8B `Brain -> Symphony` ridge runs with `0/30` State 2a and median $$\mathrm{Dist\text{-}3}_{\mathrm{gen}} = 0.058$$, and 5/5 70B seeds), whereas Full Semantic Lenia yields **0/30 collapses** and `8/30` State 2a (`5/10` at vertex `(0.500, 0.025)`) on `Brain -> Symphony` (seed-level $$N = 10$$ Wilcoxon $$p = 0.0039$$); (ii) **mean-magnitude-matched linear steering** ($$G \equiv \bar{g}_s$$) avoids collapse on unengaged paths yet achieves `0/4` target metaphors on engaged `Happy -> Computer` vertex seeds, fails to enter the 70B target manifold ($$\bar{U} = 0.5021$$ vs. unsteered $$0.5013$$), and still suffers **13/30 (43.3%)** State 5 collapses on `Brain -> Symphony` versus **0/30** under Full Semantic Lenia (seed-level $$p = 0.0156$$; seed-averaged $$\mathrm{Dist\text{-}3}_{\mathrm{gen}} = 0.991$$ vs. $$0.622$$, $$p = 0.0273$$), establishing that the regulated effects cannot be reproduced by constant or mean-magnitude-matched linear steering; and (iii) at moderate 8B coupling ($$\alpha = 15$$), **Gaussian gain attenuation and $$U_-$$ cutoff** govern stability (0–2.08% steps above $$U_+$$ in `Happy -> Computer`, 4.66% in `Brain -> Symphony`), whereas at strong 70B coupling ($$\alpha = 50$$), runs cross $$U_+$$ on **52.6%** of steps and **repulsion activates** to reduce collapse relative to Attraction-only (1/5 vs. 2/5).

---

## 4. Interactive Synchronized PCA &amp; Signal Dashboard (70B Representative State 2a)

The interactive dashboard below animates a representative 150-token **State 2a** trajectory in **Llama-3.1-70B** (4-bit NF4, `Happy -> Computer`, $$\alpha = 30.0$$, $$(\mu, \sigma) = (0.490, 0.030)$$), synchronizing its 2D descriptive PCA projection, normalized semantic similarity $$U_t$$ relative to $$[U_-, \mu, U_+]$$, instantaneous inverse token probability $$q_t = 1/p_t(w_{L_0+t})$$, and emitted tokens.

<iframe class="sl-embed-frame" src="./assets/dashboard_70b_049_003.html" title="Interactive Synchronized PCA and Signal Dashboard (Llama-3.1-70B)"></iframe>
<p align="right"><a href="./assets/dashboard_70b_049_003.html" target="_blank">Open Synchronized Dashboard in Full Screen</a></p>

### Situating the Representative Trajectory in the 70B Phase Diagram

Explore both 779-point **Llama-3.1-70B (4-bit NF4, $$\alpha = 30.0$$)** phase maps below using the selector dropdown (`Happy -> Computer` showing the 9-point State 2a cluster around $$(0.490, 0.030)$$, vs. `Brain -> Symphony` with verified 1-token targets showing 11 State 2a + 43 State 2b continuations along the diagonal Habitable Ridge):

<iframe class="sl-embed-frame" src="./assets/heatmap_70b_a30.html" title="Interactive Llama-3.1-70B 7-State Phase Diagram"></iframe>
<p align="right"><a href="./assets/heatmap_70b_a30.html" target="_blank">Open 70B Phase Diagram in Full Screen</a></p>
