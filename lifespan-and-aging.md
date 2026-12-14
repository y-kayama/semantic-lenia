---
layout: default
title: "Long-Horizon Dynamics: Autoregressive Senescence & Certified Positive-Entropy Subsystems"
katex: true
---

# Long-Horizon Dynamics: Autoregressive Senescence, Repulsive Regulation, and Certified Positive-Entropy Subsystems

*(Integrating all empirical and theoretical results from the **AROB 2027** companion manuscript: [arXiv:2612.17946](https://arxiv.org/abs/2612.17946), DOI: [`10.48550/arXiv.2612.17946`](https://doi.org/10.48550/arXiv.2612.17946).)*

Standard Semantic Lenia sweeps evaluate 80–150 token horizons. Extending generation to $$T_{\max} = 800$$ tokens reveals declining normalized terminal attention entropy and intermittent drops in directional Fisher sensitivity under growing key–value (KV) cache context (descriptively termed **autoregressive senescence**), shows how local repulsion ($$G(U_t) < 0$$) delays repetitive collapse, and demonstrates how decoupling KV-cache expansion enables rigorous computer-assisted positive-entropy proofs.

---

## 1. Effective Control Barrier and Information-Geometric Observables

Along the logit update $$\tilde{\bm{z}}_t = \bm{z}_t^{\mathrm{base}} + \alpha G(U_t)\bm{S}_{\bm{k}}$$, Semantic Lenia injects per-step Kullback–Leibler (KL) control effort $$W_t = D_{\mathrm{KL}}(\bm{p}_t^{\mathrm{base}} \parallel \bm{p}_t) \ge 0$$ shaped by the effective control potential and linear wall stiffness at $$U_+$$:

$$
V_{\mathrm{lenia}}(U) = -\alpha \int_{U_-}^{U} G(u)\,du,
\qquad
K_{\mathrm{wall}} \equiv -\alpha G'(U_+) = \frac{\alpha \sqrt{2\ln 2}}{\sigma}.
$$

To track next-token sensitivity and attention concentration under expanding KV-cache context length $$L_{\mathrm{kv}} = L_0 + t - 1$$, we evaluate the pullback Fisher information along $$\bm{S}_{\bm{k}}$$:

$$
K_{\bm{k}}(t) = \frac{1}{T_{\mathrm{samp}}^2}\,\mathrm{Var}_{\bm{p}_t}(\bm{S}_{\bm{k}}) \ge 0,
\qquad
M_{\mathrm{Fisher}}(t) \equiv \frac{1}{K_{\bm{k}}(t)},
$$

defining **directional Fisher sensitivity** $$K_{\bm{k}}(t)$$ and its reciprocal **statistical inertia** $$M_{\mathrm{Fisher}}(t)$$ (an operational information-geometric quantity on the probability manifold, not physical mass). We concurrently log head-averaged normalized terminal attention entropy $$S_{\mathrm{attn}}^{(L)}(t) / \ln L_{\mathrm{kv}}$$, inverse token probability $$q_t = 1/p_t(w_{L_0+t})$$, and its 33-step sliding variance $$V_q(t)$$.

---

## 2. Stage 1a: Autoregressive Senescence in 800-Token Unsteered Baselines (AROB Table 1)

We profiled 800-token unsteered baselines ($$\alpha = 0$$, `seed = 42`, $$T_{\mathrm{samp}} = 0.8$$, natural EOS stopping without masking) on **Meta-Llama-3.1-8B (Llama-3.1-8B)** (FP16; $$D = 4096, L = 32$$) and **Meta-Llama-3.1-70B (Llama-3.1-70B)** (4-bit NF4 with FP16 compute; $$D = 8192, L = 80$$) for `Happy -> Computer` across four windows: $$W_1$$ (1–150), $$W_2$$ (151–400), $$W_3$$ (401–600), and $$W_4$$ (601–800).

| Model Substrate | Metric | $$W_1 (1\text{–}150)$$ | $$W_2 (151\text{–}400)$$ | $$W_3 (401\text{–}600)$$ | $$W_4 (601\text{–}800)$$ | Lag-1 $$r_1$$ ($$W_1$$ / All) | Long-Horizon Behavior |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Llama-3.1-8B (FP16)** | $$\langle U_t \rangle \pm \mathrm{SD}$$ | $$0.4927 \pm 0.0162$$ | $$0.4918 \pm 0.0146$$ | $$0.4915 \pm 0.0147$$ | $$0.4935 \pm 0.0122$$ | 0.420 / 0.496 | Stationary center $$\mu_0 \approx 0.492$$ |
| | $$S_{\mathrm{attn}}^{(L)} / \ln L_{\mathrm{kv}}$$ | 0.260 | 0.265 | 0.289 | 0.302 | | Stable terminal attention entropy |
| | $$K_{\bm{k}}(t)$$ (mean) | 0.000251 | 0.000223 | 0.000234 | 0.000161 | | Mean sensitivity decay ($$-35.8\%$$) |
| | $$V_q(t)$$ (median) | 6,534.2 | 14,773.2 | 4,381.1 | 3,505.4 | | Sustained non-repetitive exploration |
| **Llama-3.1-70B (4-bit NF4)** | $$\langle U_t \rangle \pm \mathrm{SD}$$ | $$0.5003 \pm \mathbf{0.0061}$$ | $$0.4985 \pm 0.0068$$ | $$0.5009 \pm 0.0087$$ | $$\mathbf{0.5033 \pm 0.0133}^*$$ | 0.191 / 0.253 | $$2.65\times$$ tighter confinement; upward drift |
| | $$S_{\mathrm{attn}}^{(L)} / \ln L_{\mathrm{kv}}$$ | **0.347** | 0.312 | 0.289 | **0.270\*** | | Monotonic entropy decline ($$-22.2\%$$) |
| | $$K_{\bm{k}}(t)$$ (mean) | 0.000256 | 0.000219 | 0.000210 | $$0.000250^*$$ | | Intermittent collapses (112 steps $$< 10^{-5}$$) |
| | $$V_q(t)$$ (median) | 351,475.9 | 4,817.2 | 10,331.7 | $$16{,}730.2^*$$ | | Natural EOS termination at step 671 ($$^*n=71$$) |

- **Confinement and relaxation:** In $$W_1$$, 70B exhibits $$2.65\times$$ smaller baseline amplitude ($$\sigma_0 = 0.0061$$ vs. $$0.0162$$) and faster one-step relaxation ($$1 - r_1 = 0.809$$ vs. $$0.580$$).
- **Observed sensitivity drops under growing KV-cache context:** Across 800 steps, 8B mean $$K_{\bm{k}}$$ declines by **35.8%** with **121/800** steps dropping below $$10^{-5}$$ (min $$1.11 \times 10^{-9}$$). In 70B, normalized terminal attention entropy declines monotonically by **22.2%** ($$0.347 \to 0.270$$) alongside upward similarity drift and **112/671** steps below $$10^{-5}$$ (min $$2.46 \times 10^{-9}$$). We refer to this observed late-horizon loss of dynamical responsiveness (intermittent directional Fisher sensitivity drops coinciding with diverging statistical inertia $$M_{\mathrm{Fisher}}$$ under growing KV-cache context) descriptively as **autoregressive senescence**, without claiming a universal law or isolating KV-cache growth as the sole causal factor.

### Supplementary 5-Seed 8B-NF4 Quantization Control (`seeds = 42..46`)

To assess how 4-bit NF4 quantization affects 800-token unsteered baselines independently of model scale (AROB Section 3), we evaluated matched 5-seed cohorts on **Llama-3.1-8B** in FP16 versus 4-bit NF4 (`data/arob2027/quant_control_8b_nf4/`):

| Cohort (Seeds 42–46) | $$W_1\ \sigma_0$$ (mean) | Paired $$p$$ | $$W_1\ S_{\mathrm{attn}}^{(L)}/\ln L_{\mathrm{kv}}$$ | $$W_4\ S_{\mathrm{attn}}^{(L)}/\ln L_{\mathrm{kv}}$$ | Natural EOS Steps &amp; $$W_4$$ Count |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Llama-3.1-8B (FP16)** | 0.0138 | — | 0.273 | 0.306 | **4/5 reach $$W_4$$** (seed 44 stops via natural EOS at step 59) |
| **Llama-3.1-8B (4-bit NF4)** | 0.0133 | **0.67** | 0.298 | 0.362 | **3/5 reach $$W_4$$** (seed 42 EOS at 483; seed 43 EOS at 61) |

The 5-seed control shows no large NF4 reduction in $$W_1$$ baseline fluctuation amplitude ($$\sigma_0 = 0.0133$$ vs. $$0.0138$$, paired $$p = 0.67$$, not an equivalence test) and higher $$W_4$$ normalized terminal attention entropy among trajectories reaching $$W_4$$ ($$0.362$$, $$n=3$$ vs. $$0.306$$, $$n=4$$), leaving parameter capacity and 4-bit quantization only partially separated.

---

## 3. Stage 1b: 800-Token Paired Repulsion Ablation in Logit Space (AROB Table 2, Figs. 1–2)

To isolate the causal role of the repulsive interval ($$G(U_t) < 0$$ for $$U_t > U_+$$), we compare **Full Lenia** ($$G \in [-1, 1]$$) against **Attraction-Only** ($$G_+ = \max(0, G) \in [0, 1]$$) under matched seeds (`seed = 42`). Operational 4-gram repetition onset $$T_{\mathrm{rep}}^{(w)}$$ ($$w \in \{40, 120\}$$) marks the second occurrence of the first repeated 4-gram in the earliest sliding window ($$t \ge 50$$) where $$\mathrm{rep}_4 = 1 - \lvert\text{unique 4-grams}\rvert / \lvert\text{total 4-grams}\rvert$$ reaches $$0.35$$ ($$T_{\mathrm{rep}}^{(120)}$$, multi-sentence loops) or $$0.50$$ ($$T_{\mathrm{rep}}^{(40)}$$, short phrase locks).

| Scale | Coordinate $$(\mu, \sigma)$$ | Ceiling $$U_+$$ | Div Step | Repulse Steps | Long-Loop $$T_{\mathrm{rep}}^{(120)}$$ (Full / Attr) | Short-Loop $$T_{\mathrm{rep}}^{(40)}$$ (Full / Attr) | Trajectory Behavior &amp; Late-Horizon Outcome |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **8B** (FP16, $$\alpha=15$$) | `(0.500, 0.045)` | 0.5530 | 65 | 251 | **748** / 248 | 795\* / 800 | **Full:** Strategy–algorithm metaphor; 251 repulsive pulses delay loops by **$$3.0\times$$** (EOS at 795); $$47\times$$ lower median $$M_{\mathrm{Fisher}}$$ in divergence window ($$16.8\times$$ overall). **Attr:** Loops on memory–device list from $$t=248$$. |
| **8B** (FP16, $$\alpha=15$$) | `(0.520, 0.040)` | 0.5671 | 93 | 55 | 113 / 148 | **800** / 159 | **Full:** 55 repulsive pulses prevent short-window lock across all 800 steps. **Attr:** Single-word lock (*"memory memory..."*) at $$t=159$$. |
| **8B** (FP16, $$\alpha=15$$) | `(0.525, 0.050)` | 0.5839 | None | 2 | 191 / 191 | 196 / 196 | **Both:** Unreachable ceiling (0.5839) yields only 2 pulses; identical collapse at $$t=191\text{–}196$$. |
| **70B** (NF4, $$\alpha=30$$) | `(0.490, 0.030)` | **0.5253** | 52 | 373 | **404** / 74 | 642 / 800\*\* | **Full:** Transitions at $$t=52$$ (Turing–algorithm analogy, **$$5.5\times$$** gain); lowers median $$M_{\mathrm{Fisher}}$$ by **$$105\times$$** over $$t\in[74,404]$$ ($$5{,}692$$ vs. $$599{,}056$$; $$43\times$$ overall) until late 15-token loop ($$t=642$$). **Attr:** 58-token loop from $$t=74$$. |
| **70B** (NF4, $$\alpha=30$$) | `(0.500, 0.015)` | **0.5177** | 8 | 437 | **619** / 151 | **671\*** / 800\*\* | **Full:** 437 repulsive pulses sustain extended metaphor for 619 steps (**$$4.1\times$$** gain; EOS at 671); $$60\times$$ lower common-horizon median $$M_{\mathrm{Fisher}}$$ ($$80\times$$ across full run lengths). **Attr:** 58-token loop from $$t=151$$. |
| **70B** (NF4, $$\alpha=30$$) | `(0.495, 0.025)` | **0.5244** | 52 | 573 | 229 / 800 | 460 / 800 | **Full:** Excessive repulsion ($$K_{\mathrm{wall}} = 1{,}413$$, median $$G=-0.71$$ for $$t\ge 229$$) induces binary phrase alternation. **Attr:** 311 positive steps ($$\bar{G}_+=0.194$$), coherent essay. |

*\*Natural EOS termination at step 795 (8B) or 671 (70B). \*\*Attraction-Only 58-token loop period exceeds the 40-token window.*

<div class="sl-figure">
    <img src="./assets/arob_fig1_ablation_trajectory.png" alt="800-token paired repulsion ablation trajectory in Llama-3.1-70B" style="width: 96%;" />
    <p class="sl-caption">
        <strong>Figure 1 (AROB 2027): 800-token paired repulsion ablation in Llama-3.1-70B (4-bit NF4, &alpha; = 30.0, &mu; = 0.490, &sigma; = 0.030, U<sub>+</sub> = 0.5253).</strong>
        <strong>(a)</strong> Instantaneous U<sub>t</sub> (faint) and 33-token rolling mean (bold). Arms match through step 51 (Div Step = 52). The Full Lenia (solid green) rolling mean stays below the Attraction-Only plateau (&approx; 0.540) through mid-horizon before rising to 0.5355 (t = 776; 0.5305 at t = 800).
        <strong>(b)</strong> 33-token rolling feedback G(U<sub>t</sub>) and instantaneous repulsive pulses (G &lt; 0, pink bars, 373 steps) versus non-negative truncation in Attraction-Only (dashed orange).
    </p>
</div>

<div class="sl-figure">
    <img src="./assets/arob_fig2_ablation_recurrence.png" alt="Autocorrelation and split recurrence diagnostics for 800-token ablation in Llama-3.1-70B" style="width: 96%;" />
    <p class="sl-caption">
        <strong>Figure 2 (AROB 2027): Autocorrelation and split recurrence diagnostics at (&mu;, &sigma;) = (0.490, 0.030) in Llama-3.1-70B.</strong>
        <strong>(a)</strong> Autocorrelation ACF(&tau;) of U<sub>t</sub>; Attraction-Only peaks sharply at &tau; = 58 (ACF = 0.692).
        <strong>(b)</strong> Split Euclidean distance matrix of the per-arm standardized 5D vector [U<sub>t</sub>, U<sub>t&minus;1</sub>, U<sub>t&minus;2</sub>, G(U<sub>t</sub>), ln q<sub>t</sub>]<sup>&top;</sup> with 10th-percentile recurrence contours (white). Attraction-Only (upper-left) forms periodic stripes from T<sub>rep</sub><sup>(120)</sup> = 74; Full Lenia (lower-right) remains non-periodic until template enumeration (t = 404) and late 15-token locking (t = 642).
    </p>
</div>

Tuned repulsive ceilings delay multi-sentence collapse by **$$3.0\times$$–$$5.5\times$$** and reduce common-horizon median statistical inertia $$M_{\mathrm{Fisher}}$$ by **$$16\times$$–$$60\times$$** (**$$47\times$$–$$105\times$$** within divergence windows), while injecting higher mean KL control effort (e.g., at 70B `(0.490, 0.030)`: $$\bar{W} = 0.196$$ vs. $$0.073$$ nats over steps 1–800; $$0.361$$ vs. $$0.127$$ nats over $$t \in [74, 404]$$). Nevertheless, late-stage inertia growth persists past 400–650 tokens as KV-cache history accumulates, marking an intrinsic limitation of open-loop terminal-boundary control.

---

## 4. Stage 2a: Certified Positive-Entropy Subsystem in Autonomous 3,072D Semantic Lenia (AROB Section 4)

Because growing KV-cache dimensionality prevents formal invariant-set classification in standard open-loop decoding, we isolate the signed attraction–repulsion operator in a closed **3,072-dimensional** mapping on the compact phase cube $$\mathcal{X} = [0, 1]^{3072}$$ (representing three coupled semantic-role channels—*target*, *context*, *risk*—on a $$32 \times 32$$ periodic torus, Lenia's ring-kernel lattice):

$$
T_{\mathrm{v3}}(\bm{A}) = \mathrm{clip}\!\left(\bm{A} + \Delta t\, s(\mathcal{L}\bm{A}),\ 0,\ 1\right),
\qquad
s(U) = 2\exp\!\left(-\frac{(U - \mu)^2}{2\sigma^2}\right) - 1,
$$

where $$\mathcal{L}$$ composes a normalized ring convolution kernel $$K_{\mathrm{ring}}$$ with a row-stochastic semantic coupling matrix $$W$$, evaluated at exact `binary64` decimal parameters $$\mu = 0.17300517615672792$$, $$\sigma = 0.027859182573977948$$, and $$\Delta t = 0.15238478440152015$$ (4-digit truncation does not preserve strict covering).

Using outward-rounded `binary64` and 100-digit decimal interval arithmetic (`SL8B-AV3S`–`AV3W`), with analytical Jacobian-vector products verified against PyTorch `autograd` ($$1.78 \times 10^{-15}$$ max difference), we establish four results:

1. **Compact Global Attractor:** Because clipping maps bounded sets into $$\mathcal{X}$$ in one step and $$T_{\mathrm{v3}}$$ is continuous, $$\mathcal{A} = \bigcap_{n \ge 0} T_{\mathrm{v3}}^n(\mathcal{X})$$ is a non-empty, compact, strictly invariant global attractor ($$T_{\mathrm{v3}}(\mathcal{A}) = \mathcal{A}$$).
2. **Certified 1D Two-Shift Horseshoe ($$h_{\mathrm{top}} \ge \ln 2$$):** On the homogeneous invariant subspace, $$T_{\mathrm{v3}}$$ reduces to $$f(p) = \mathrm{clip}(p + \Delta t\, s(p), 0, 1)$$ for scalar $$p \in [0, 1]$$. Outward-rounded interval certificates on disjoint branches $$I_0 = [0.1401761, 0.1535520]$$ and $$I_1 = [0.1996801, 0.2203154]$$ inside $$I = [0.14, 0.24]$$ verify strict covering ($$f(I_0), f(I_1) \supset I$$), uniform expansion ($$\lvert f'\rvert \ge 1.477 > 1$$), and inactive clipping. Therefore $$\mathcal{A}$$ contains a compact invariant Cantor subsystem $$\Lambda_{\mathrm{ch}} \subset \mathcal{A}$$ topologically conjugate to the one-sided full two-shift $$\Sigma_2^+$$, certifying positive topological entropy:

$$
h_{\mathrm{top}}(T_{\mathrm{v3}}|_{\mathcal{A}}) \ge \ln 2 > 0.
$$

3. **Repulsion Necessity vs. Spatial Localization:** Replacing $$s$$ with $$s_+ = \max(0, s)$$ yields a coordinatewise non-decreasing bounded map whose orbits all converge to fixed points. Conversely, a norm-matched uniform control (sham) preserves the 1D homogeneous map and $$\Lambda_{\mathrm{ch}}$$. Thus, signed repulsion is mathematically necessary in this construction to avoid monotone fixed-point convergence and enable positive-entropy invariant subsystems, whereas spatial localization applies specifically to nonuniform dynamics.
4. **Finite-Horizon Support and Scope Boundaries:** Tangent QR integration (4,096 steps, $$n=16$$ seeds) gives positive largest Lyapunov exponent (LLE) $$\lambda_1$$ in **16/16** seeds (median $$+0.1097$$, 95% CI $$[0.1019, 0.1146]$$ vs. attraction-only $$-0.00019$$, 0/16) with all 32 leading exponents positive (rank-32 median $$+0.0203$$); over 32,768 steps, **48/48** nonuniform runs remain non-periodic (**16/16** positive LLE, median $$+0.0826$$). The explicit zero-attracting box $$[0, 0.11568]^{3072}$$ rules out global transitivity; Sinai–Ruelle–Bowen (SRB) measures, positive-measure basins for $$\Lambda_{\mathrm{ch}}$$, and infinite-time nonuniform chaos remain unproven.

---

## 5. Stage 2b: Fixed-Context Latent Loop (AROB Section 5)

To test coupled LLM–Lenia dynamics without KV-cache expansion or discrete token commitment, we evaluated a **Fixed-Context Latent Loop** on **Llama-3.1-8B (BF16)** across `happy-computer` and `brain-symphony`. At each step $$k \in \{1, \dots, 128\}$$, enforcing `past_key_values=None` and `use_cache=False` fixes sequence length at $$L_0 + 1$$ by feeding the expected input embedding $$\bm{e}_k \in C = \mathrm{conv}(\mathcal{E}) \subset \mathbb{R}^D$$ (the convex hull of vocabulary input embeddings $$\mathcal{E} = \{\bm{E}_v : v \in \mathcal{V}\}$$) into position $$L_0 + 1$$:

$$
\bm{e}_k = \sum_{v \in \mathcal{V}} p_{k-1}(v)\,\bm{E}_v,
$$

where $$\bm{E}_v$$ is the input embedding of token $$v$$ and $$\bm{p}_{k-1} \in \Delta^{\lvert\mathcal{V}\rvert - 1}$$ is the prior-step distribution under readout bias $$\bm{b}(\bm{A}_{k-1})$$ ($$\alpha = 15, T_{\mathrm{samp}} = 0.8$$), with normalized final-layer role projections formed via $$\bm{h}/\max(\|\bm{h}\|_2, 10^{-12})$$. Using **total variation distance (TVD)**, we distinguish one-step motion $$\mathrm{TVD}_{\mathrm{step}}(k) = \frac{1}{2}\|\bm{p}_k - \bm{p}_{k-1}\|_1$$ from twin separation $$\mathrm{TVD}_{\mathrm{twin}}(k) = \frac{1}{2}\|\bm{p}_k - \bm{p}_k'\|_1$$ under initial field perturbation RMS $$d_0 = 10^{-7}$$, and define the 64-step finite-time field growth rate $$\lambda_{64}$$ as the OLS slope of $$\ln(\max(d_k, 10^{-300})/d_0)$$ across $$k = 1, \dots, 64$$ (with numerical floor $$10^{-300}$$).

- **Pre-registered held-out study (`SL8B-AV3AA2`, 64 twin pairs across 8 seeds $$\times$$ 2 tasks, 17,154 forward passes):** Testing **FC0** (frozen-copy oracle, exact 0.0 step motion), **FC1** (unsteered recurrence), **FC2** (full Semantic Lenia), **FC3** (attraction-only), and **FC4** (norm-matched uniform sham) yielded **0/16** fixed-point candidates and sustained steps 65–128 $$\mathrm{TVD}_{\mathrm{step}}$$ motion (medians: FC1 0.815, FC2 0.730, FC3 0.713, FC4 0.701). FC2 met the exploration (16/16) and transmission (16/16) criteria and exceeded FC3 in $$\lambda_{64}$$ (mean $$+0.1421$$, 95% CI $$[0.1265, 0.1573]$$), whereas FC4 twin RMS hit zero on 16/16 pairs ($$10^{-300}$$ log floor; $$\log_{10}(\mathrm{TVD}_{\mathrm{twin}} + 10^{-12})$$ difference $$+4.71$$); late log-mean $$\mathrm{TVD}_{\mathrm{twin}}$$ vs. FC3 remained non-significant ($$+0.172$$, 95% CI $$[-0.600, +1.273]$$).
- **Independent held-out confirmation (`SL8B-AV3AA4`, 32 matched FC2–FC3 pairs = 16 unique seeds $$\times$$ 2 tasks, 128 steps, Bonferroni $$\alpha = 0.025$$; verified via `verify_aa4_paired_summary.py`):** Repulsion selectively amplifies **upper-tail separation bursts** rather than sustained-mean separation:
  - **Field Lyapunov difference $$\lambda_{64}$$:** FC2 exceeded FC3 on **32/32 pairs** (mean $$+0.1467$$) and **16/16 seed averages** (two-sided sign test $$p = 3.05 \times 10^{-5}$$, seed-cluster 97.5% CI $$[0.1323, 0.1628]$$).
  - **Late-window 90th-percentile $$\mathrm{TVD}_{\mathrm{twin}}$$ ($$q_{90}$$):** FC2 exceeded FC3 descriptively on **30/32 pairs** (sign test $$p = 2.46 \times 10^{-7}$$, mean $$+0.0879$$) and across **16/16 primary seed averages** ($$p = 3.05 \times 10^{-5}$$, descriptive 95% CI $$[0.0629, 0.1188]$$): **16/16** in `brain-symphony` (mean $$+0.1436$$, $$p = 3.05 \times 10^{-5}$$) and **14/16** in single-token `happy-computer` (mean $$+0.0322$$, 95% CI $$[0.0123, 0.0541]$$, $$p = 4.18 \times 10^{-3}$$).
  - **Extreme-tail $$q_{95}$$ vs. sustained mean:** Secondary $$q_{95}$$ similarly held on **30/32 pairs** (16/16 seeds, mean $$+0.0678$$), whereas the `late_mean_tvd` 95% CI included zero (**9/16** seeds, $$+0.0452$$, CI $$[-0.0243, +0.1190]$$).
- **Real-valued coupled certificate (`AA12`–`AA15`, portable verifier archived in repo):** On $$\mathcal{X}_{\mathrm{c}} = [0, 1]^{3072} \times C$$ with compact global attractor $$\mathcal{A}^* = \bigcap_{n \ge 0} T^n(\mathcal{X}_{\mathrm{c}})$$, depth-14 adaptive subdivision certifies disjoint boxes $$B_0, B_1$$ across $$\exp([-0.01, 0.01])$$ (inactive clipping; min margins $$4.49 \times 10^{-6}$$ in `brain-symphony` and $$5.14 \times 10^{-6}$$ in `happy-computer`), and Poincaré–Miranda applied to the $$3N$$-dimensional block-triangular residual $$\Phi_n = F(\bm{x}_n, \bm{e}_n) - \bm{x}_{n+1}$$ establishes a compact forward-invariant subsystem $$K \subset \mathcal{A}^*$$ mapping continuously onto $$\Sigma_2^+$$ with $$h_{\mathrm{top}} \ge \ln 2$$. Both 80-digit `decimal` and exact `binary64` cleanroom implementations agree within $$5 \times 10^{-17}$$ (without proving conjugacy, readout projection, or chaos in BF16 arithmetic or natural-language decoding).
