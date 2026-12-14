---
layout: default
title: "Semantic Lenia — Home"
katex: true
---

# Semantic Lenia: Closed-Loop Homeostatic and Long-Horizon Dynamics in LLM Semantic Space

**Ver. 3.0 — Unified Companion Portal for the *Artificial Life* (ALife-J) and *AROB 2027* Manuscripts**

---

## Executive Summary

**Semantic Lenia** investigates whether the learned representational space of a pretrained autoregressive large language model (LLM) can support persistent, feedback-regulated dynamical organization. Rather than applying open-loop or unidirectional logit biases that either leave generation unperturbed or drive it into verbatim token repetition, Semantic Lenia closes a state-dependent feedback loop between continuous hidden representations and discrete next-token selection.

Across two companion studies documented on this portal, we establish both the short-to-medium-horizon organization and the long-horizon limits of this logit-level mechanism:

1. **Macroscopic Self-Organization and Bounded Recurrent Trajectories (ALife-J):** Across 779-point $$(\mu, \sigma)$$ parameter sweeps on Meta-Llama-3.1-8B (Llama-3.1-8B, $$\alpha = 15$$), Gemma-7B ($$\alpha = 15$$), and quantized Meta-Llama-3.1-70B (Llama-3.1-70B, 4-bit NF4, $$\alpha = 30$$), verified single-token target construction reveals a structured **Habitable Ridge** in control space on both `Happy -> Computer` (7/779 State 2a in 8B; 9/779 in 70B) and `Brain -> Symphony` (74/779 State 2a in 8B vs. a 448/457 computational State 1 pattern; 11 State 2a + 43 State 2b in 70B; tokenization and centroid-semantic effects are not isolated independently). Dual-task five-arm causal and mean-magnitude-matched ablations ($$T_{\max} = 150$$), dual-task 10-seed validation (exact seed-row permutation $$p = 2.78 \times 10^{-3}$$ and $$2.38 \times 10^{-3}$$, preserved across the 9 held-out seeds), cross-family judge audits (`Qwen3.8-27B`: $$\kappa = 0.880$$ for State 2a on `Happy -> Computer`; $$\kappa = 0.884$$ target-engaged and $$100\%$$ ridge concordance on the 70-run `Brain -> Symphony` suite), Theiler-window recurrence quantification against 1,000 surrogates, orthogonal step displacements, and cross-hardware exact-text comparisons demonstrate bounded recurrent aperiodic dynamics that cannot be reproduced by constant or mean-magnitude-matched linear steering.
2. **Long-Horizon Senescence, Repulsive Regulation, and Certified Positive-Entropy Subsystems (AROB 2027):** Extending generation to 800 tokens uncovers **autoregressive senescence**: under growing key–value (KV) cache context, normalized terminal attention entropy declined in Llama-3.1-70B and intermittent drops in directional Fisher sensitivity were observed. Tuned repulsive ceilings delay long-window 4-gram repetition by $$3.0\times$$–$$5.5\times$$ and lower common-horizon median statistical inertia by $$16\times$$–$$60\times$$ ($$47\times$$–$$105\times$$ in divergence windows), though late-stage inertia growth persists past 400–650 tokens, and a 5-seed Llama-3.1-8B 4-bit NF4 control shows no large NF4 reduction in early baseline fluctuation amplitude (paired $$p = 0.67$$). Decoupling KV-cache growth in a 3-role autonomous field and in a fixed-context LLM loop (`use_cache=False`, 32 matched pairs across 16 seeds $$\times$$ 2 tasks; late-window 90th-percentile total variation distance (TVD) separation positive on 30/32 pairs and 16/16 seed averages) enables rigorous interval-arithmetic proofs of compact global attractors containing positive-entropy invariant subsystems (topological entropy at least $$\ln 2$$), while a one-step scaling heuristic reproduces the upward shift of required coupling strength in 70B and points to intermediate-layer residual control.

---

## Mathematical Formulation (Logit-Level Closed-Loop Dynamics)

### 1. Hybrid Discrete–Continuous State Cycle

Consider an autoregressive Transformer $$\mathcal{M}$$ with discrete vocabulary $$\mathcal{V}$$ of size $$\lvert\mathcal{V}\rvert$$, hidden dimension $$D$$, and $$L$$ layers. Let $$w_{1:L_0} = (w_1, \dots, w_{L_0})$$ denote the initial prompt sequence of length $$L_0$$. At each generation step $$t \in \{1, 2, \dots, T_{\max}\}$$ (where $$t$$ indexes generated steps following the $$L_0$$-token prompt, not 1-token inputs at $$t=1$$), the model processes the current prefix $$w_{1:L_0+t-1}$$ (KV-cache length $$L_{\mathrm{kv}} = L_0 + t - 1$$) and outputs the continuous **latent context vector** $$\bm{c}_t \in \mathbb{R}^D$$, defined strictly as the **last-token post-LayerNorm (final RMSNorm) hidden state at the final Transformer layer**, immediately before the output projection matrix $$\bm{W}_{\mathrm{out}} \in \mathbb{R}^{\lvert\mathcal{V}\rvert \times D}$$.

Its $$L_2$$-normalized unit direction on the unit hypersphere $$\mathbb{S}^{D-1} = \{\bm{x} \in \mathbb{R}^D : \|\bm{x}\|_2 = 1\}$$ is explicitly distinguished as

$$
\hat{\bm{c}}_t = \frac{\bm{c}_t}{\|\bm{c}_t\|_2} \in \mathbb{S}^{D-1}.
$$

Linearly projecting $$\bm{c}_t$$ through $$\bm{W}_{\mathrm{out}}$$ yields the unsteered **base logit vector** $$\bm{z}_t^{\mathrm{base}} = \bm{W}_{\mathrm{out}}\bm{c}_t \in \mathbb{R}^{\lvert\mathcal{V}\rvert}$$ in **logit space** (distinct from the probability simplex $$\Delta^{\lvert\mathcal{V}\rvert - 1}$$).

The complete one-step closed-loop recurrence proceeds as:

$$
\bm{c}_t \xrightarrow{\text{LLM}} \bm{z}_t^{\mathrm{base}} \xrightarrow{+\alpha G(U_t)\bm{S}_{\bm{k}}} \tilde{\bm{z}}_t \xrightarrow{\text{Softmax}} \bm{p}_t \xrightarrow{\text{Sample}} w_{L_0+t} \xrightarrow{\text{Concat/Forward}} \bm{c}_{t+1}
$$

where $$\tilde{\bm{z}}_t \in \mathbb{R}^{\lvert\mathcal{V}\rvert}$$ denotes the **steered logits**, $$\bm{p}_t = \mathrm{Softmax}(\tilde{\bm{z}}_t / T_{\mathrm{samp}}) \in \Delta^{\lvert\mathcal{V}\rvert - 1}$$ is the next-token **probability state** on the $$(|\mathcal{V}| - 1)$$-dimensional probability simplex at sampling temperature $$T_{\mathrm{samp}} > 0$$, and $$w_{L_0+t} \sim \bm{p}_t$$ is the sampled discrete token appended to form $$w_{1:L_0+t}$$.

### 2. Target Concept Embedding and Normalized Semantic Similarity

Let $$\bm{W}_{\mathrm{out}} = [\bm{W}_1, \dots, \bm{W}_{\lvert\mathcal{V}\rvert}]^\top$$ denote the output projection rows (untied from input embeddings in Llama-3.1-8B and Llama-3.1-70B; tied in Gemma-7B). Each row is individually $$L_2$$-normalized to a unit vector $$\hat{\bm{w}}_i = \bm{W}_i / \|\bm{W}_i\|_2 \in \mathbb{S}^{D-1}$$.

Given a curated target cluster $$\mathcal{C} = \{w^{(1)}, \dots, w^{(m)}\}$$ whose Title-Case space-prefixed strings `" " + w` are verified to tokenize cleanly as single subword tokens (`len(ids) == 1` enforced in `semantic_lenia_engine.py`, preventing BPE subword split contamination), let $$i(w) \in \{1, \dots, \lvert\mathcal{V}\rvert\}$$ be the token ID of `" " + w` (`add_special_tokens=False`), and let $$\bm{v}_w = \hat{\bm{w}}_{i(w)}$$ denote its unit output embedding. The **Target Concept Embedding** $$\bm{k} \in \mathbb{S}^{D-1}$$ is defined by averaging these individually normalized unit vectors and re-normalizing onto $$\mathbb{S}^{D-1}$$:

$$
\bar{\bm{k}} = \frac{1}{\lvert\mathcal{C}\rvert} \sum_{w \in \mathcal{C}} \bm{v}_w,
\qquad
\bm{k} = \frac{\bar{\bm{k}}}{\|\bar{\bm{k}}\|_2}
= \frac{\frac{1}{\lvert\mathcal{C}\rvert}\sum_{w \in \mathcal{C}} \frac{\bm{W}_{i(w)}}{\|\bm{W}_{i(w)}\|_2}}{\left\|\frac{1}{\lvert\mathcal{C}\rvert}\sum_{w \in \mathcal{C}} \frac{\bm{W}_{i(w)}}{\|\bm{W}_{i(w)}\|_2}\right\|_2}.
$$

Individually $$L_2$$-normalizing each target row before averaging prevents row-norm heterogeneity in $$\bm{W}_{\mathrm{out}}$$ from biasing angular weights.

At step $$t$$, the **Normalized Semantic Similarity** $$U_t \in [0, 1]$$ (also referred to operationally as semantic potential similarity, distinct from any conservative physical potential) is computed from the cosine similarity $$\mathrm{sim}(\bm{c}_t, \bm{k}) = \hat{\bm{c}}_t^\top \bm{k}$$:

$$
U_t = \frac{\mathrm{sim}(\bm{c}_t, \bm{k}) + 1}{2} = \frac{\hat{\bm{c}}_t^\top \bm{k} + 1}{2} \in [0, 1].
$$

### 3. Homeostatic Growth Function and Logit Update Equation

Inspired by continuous cellular automata (Lenia), the feedback gain $$G(U_t) \in [-1, 1]$$ is governed by an asymmetric unimodal **Growth Function** centered at $$\mu \in (0, 1)$$ with width $$\sigma > 0$$ and zero-crossing half-width $$\delta_G = \sigma\sqrt{2\ln 2} \approx 1.1774\,\sigma$$ (denoted $$\Delta$$ in the ALife-J v2.12 preprint; renamed $$\delta_G$$ here and in AROB 2027 to avoid colliding with the probability simplex $$\Delta^{\lvert\mathcal{V}\rvert - 1}$$):

$$
G(U_t) =
\begin{cases}
0, & U_t < U_-, \\
2\exp\!\left(-\dfrac{(U_t - \mu)^2}{2\sigma^2}\right) - 1, & U_t \ge U_-,
\end{cases}
\qquad
U_- = \mu - \delta_G, \quad U_+ = \mu + \delta_G.
$$

This piecewise rule partitions $$[0, 1]$$ into three operational intervals:

- **Inactive interval ($$U_t < U_-$$):** $$G(U_t) = 0$$, leaving baseline generation unmodified outside the active range.
- **Attractive interval ($$U_- < U_t < U_+$$):** $$G(U_t) > 0$$ (peaking at $$G(\mu) = 1$$), promoting target-aligned tokens.
- **Repulsive interval ($$U_t > U_+$$):** $$G(U_t) < 0$$ (approaching $$-1$$), suppressing target-aligned tokens above the upper zero-crossing (repulsion ceiling) $$U_+$$.

Projecting $$G(U_t)$$ across vocabulary logits uses the precomputed **Target Similarity Structure Vector**

$$
\bm{S}_{\bm{k}} = \left[\hat{\bm{w}}_1^\top \bm{k}, \dots, \hat{\bm{w}}_{\lvert\mathcal{V}\rvert}^\top \bm{k}\right]^\top \in \mathbb{R}^{\lvert\mathcal{V}\rvert},
$$

and updates logits via the **Logit Update Equation** with coupling strength $$\alpha \ge 0$$:

$$
\tilde{\bm{z}}_t = \bm{z}_t^{\mathrm{base}} + \alpha\, G(U_t)\, \bm{S}_{\bm{k}}.
$$

---

## Operational Definitions and Scope Separation

To maintain strict epistemic clarity between empirical observables and conceptual descriptors:

- **Homeostatic feedback:** Operational description of $$G(U_t)$$ varying continuously in magnitude and reversing sign across $$U_+$$ in response to $$U_t$$, rather than applying a fixed directional bias.
- **Homeostatic Soliton:** Operational trajectory-level descriptor of bounded, non-repeating, dynamically variable semantic engagement over the observed generation window. It denotes a bounded homeostatic orbit or quasi-solitonic trajectory, **not** an analytical integrable PDE soliton and **not** proof of spatially localized objects in $$\mathbb{R}^D$$.
- **State 2a (Deep Isomorphism) vs. Homeostatic Soliton:** **State 2a** is strictly a text-only semantic phenotype assigned by the decoupled `Gemma-4-31B` judge blind to trajectory metrics, whereas **Homeostatic Soliton** characterizes continuous trajectory metrics. State 2a instances serve as primary candidates for trajectory-level dynamical analysis.
- **Habitable Ridge:** The structured region of $$(\mu, \sigma)$$ parameter space where regulated, non-collapsed trajectories emerge through interaction between the feedback rule and the pretrained model substrate.
- **Limit-Cycle Degeneracy (State 5):** An operational label for discrete verbatim phrase looping or sentence repetition, distinct from a strict continuous-time limit cycle.

---

## Portal Sections

| Section | Focus | Linked Paper Content |
| :--- | :--- | :--- |
| **[Phase Diagram](./phase-diagram.html)** | 779-point sweeps, decoupled 7-state `Gemma-4-31B` taxonomy, interactive heatmaps, and cross-GPU exact-text divergence | ALife-J Secs. 3.5, 3.7, 4.1–4.2, 4.5 |
| **[Dynamics & Dashboard](./dashboard.html)** | 2D trajectory-only PCA, 8B ACF & 10% recurrence matrix, 70B full-$$D$$ radial metrics vs. linear steering, synchronized trajectory viewer | ALife-J Secs. 3.6, 4.3–4.4 |
| **[Substrates & Scaling](./substrate-rigidity.html)** | Task dependence (`Happy -> Computer` vs. `Brain -> Symphony`), Gemma-7B perturbation resistance, 70B polarization, $$\alpha^*$$ first-order scaling heuristic | ALife-J Secs. 4.1–4.2, 4.6; AROB Sec. 6 |
| **[Long-Horizon & Entropy](./lifespan-and-aging.html)** | 800-token baseline senescence, paired repulsion ablations, 3,072D autonomous positive-entropy proofs ($$h_{\mathrm{top}} \ge \ln 2$$), fixed-context latent loop | AROB Secs. 3–5 |
| **[7-State Gallery](./phenotype-gallery.html)** | Verified verbatim continuations across all 7 canonical phenotypic states plus the 8B reference trajectory | ALife-J Sec. 3.5, Table 2 |
| **[Code & Data](./datasets-and-reproducibility.html)** | Synced Phase 1 & AROB 2027 scripts, raw datasets, positive-entropy certificates, FP16 precision bounds, and reproduction commands | ALife-J Appendices A–B; AROB Sec. 2.3 |
| **[Future Directions](./future-roadmap.html)** | Intermediate-layer residual control, representational localization hypotheses, and multi-seed/multi-task extensions | ALife-J Sec. 5.7; AROB Sec. 7 |

---

## Associated Manuscripts and Citation

1. **ALife-J Manuscript (Updated Preprint):**  
   Yoshihiko Kayama ([ORCID: `0009-0007-1574-7421`](https://orcid.org/0009-0007-1574-7421)) (2026). *"Semantic Lenia: Emergent Homeostatic Dynamics in Large Language Model Semantic Space."*  
   [arXiv:2608.11657](https://arxiv.org/abs/2608.11657) (updated version; submitted to *Artificial Life*).
2. **AROB 2027 Manuscript (Preprint):**  
   Yoshihiko Kayama ([ORCID: `0009-0007-1574-7421`](https://orcid.org/0009-0007-1574-7421)) and Kojiro Hata ([ORCID: `0009-0001-7097-229X`](https://orcid.org/0009-0001-7097-229X)) (2026). *"Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems."*  
   [arXiv:2612.17946](https://arxiv.org/abs/2612.17946) (DOI: [`10.48550/arXiv.2612.17946`](https://doi.org/10.48550/arXiv.2612.17946); submitted to *AROB 2027*); pinned companion archive at tag [`v3.0`](https://github.com/y-kayama/semantic-lenia/tree/v3.0).

---

## Selected Peer-Reviewed References

1. **Amari, S.-I. (2016).** *Information Geometry and Its Applications.* Springer, Tokyo.
2. **Chan, B. W.-C. (2019).** Lenia: Biology of artificial life. *Complex Systems*, 28(3), 251–286.
3. **Chan, B. W.-C. (2020).** Lenia and expanded universe. *Artificial Life Conference Proceedings*, 32, 221–229.
4. **Dettmers, T., Pagnoni, A., Holtzman, A., & Zettlemoyer, L. (2023).** QLoRA: Efficient finetuning of quantized LLMs. *Advances in Neural Information Processing Systems (NeurIPS)*, 36, 10088–10115.
5. **Do, V. D., Tran, Q. H., Venkatesh, S., & Le, H. (2025).** Dynamic steering with episodic memory for large language models. *Findings of the Association for Computational Linguistics: ACL 2025*, 13731–13749.
6. **Dorin, A., & Stepney, S. (2023).** What have large-language models and generative AI got to do with artificial life? *Artificial Life*, 29(2), 141–145.
7. **Dorin, A., & Stepney, S. (2024).** What is artificial life today, and where should it go? *Artificial Life*, 30(1), 1–15.
8. **Gershenson, C. (2023).** Emergence in artificial life. *Artificial Life*, 29(2), 153–167.
9. **Gershenson, C., Trianni, V., Werfel, J., & Sayama, H. (2020).** Self-organization and artificial life. *Artificial Life*, 26(3), 391–408.
10. **Holtzman, A., Buys, J., Du, L., Forbes, M., & Choi, Y. (2020).** The curious case of neural text degeneration. *International Conference on Learning Representations (ICLR)*.
11. **Krause, B., Gotmare, A. D., McCann, B., Keskar, N. S., Joty, S., Socher, R., & Rajani, N. F. (2021).** GeDi: Generative discriminator guided sequence generation. *Findings of the Association for Computational Linguistics: EMNLP 2021*, 4929–4952.
12. **Li, J., Galley, M., Brockett, C., Gao, J., & Dolan, B. (2016).** A diversity-promoting objective function for neural conversation models. *Proceedings of NAACL-HLT*, 110–119.
13. **Liu, A., Sap, M., Lu, X., Swayamdipta, S., Bhagavatula, C., Smith, N. A., & Choi, Y. (2021).** DExperts: Decoding-time controlled text generation with experts and anti-experts. *Proceedings of ACL-IJCNLP*, 6691–6706.
14. **Marwan, N., Romano, M. C., Thiel, M., & Kurths, J. (2007).** Recurrence plots for the analysis of complex systems. *Physics Reports*, 438(5–6), 237–329.
15. **Nisioti, E., Glanois, C., Najarro, E., Dai, A., Meyerson, E., Pedersen, J. W., Teodorescu, L., Hayes, C. F., Sudhakaran, S., & Risi, S. (2024).** From text to life: On the reciprocal relationship between artificial life and large language models. *Artificial Life Conference Proceedings*, 36, 39.
16. **Plantec, E., Hamon, G., Etcheverry, M., Chan, B. W.-C., Oudeyer, P.-Y., & Moulin-Frier, C. (2025).** Flow-Lenia: Emergent evolutionary dynamics in mass conservative continuous cellular automata. *Artificial Life*, 31(2), 228–248.
17. **Sayama, H., & Nehaniv, C. L. (2024).** Self-reproduction and evolution in cellular automata: 25 years after evoloops. *Artificial Life*, 31(1), 81–95.
18. **Su, J., Chen, J., Li, H., Chen, Y., Qing, L., & Zhang, Z. (2025).** Activation steering decoding: Mitigating hallucination in large vision-language models through bidirectional hidden state intervention. *Proceedings of ACL*, 12964–12974.
19. **Tucker, W. (2011).** *Validated Numerics: A Short Introduction to Rigorous Computations.* Princeton University Press.
20. **Xiao, G., Tian, Y., Chen, B., Han, S., & Lewis, M. (2024).** Efficient streaming language models with attention sinks. *International Conference on Learning Representations (ICLR)*.
21. **Zhao, C., Tan, Y., He, S., Wang, Y., Zhao, J., & Liu, K. (2026).** Neural procedural memory: Empowering LLM agents with implicit activation steering. *Findings of the Association for Computational Linguistics: EMNLP 2026*, 18107–18128.
