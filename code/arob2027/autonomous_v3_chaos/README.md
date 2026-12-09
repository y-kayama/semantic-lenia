# Autonomous Semantic Lenia Positive-Entropy Proofs (`autonomous_v3_chaos/`)

This directory preserves the 28 Python scripts used in **Section 4** of the AROB 2027 manuscript (*"Temporal Dynamics of Semantic Lenia: From Autoregressive Senescence in Large Language Models to Certified Positive-Entropy Invariant Subsystems"*), paired with the 13 immutable JSON certificates stored in `../../../data/arob2027/autonomous_v3_chaos/`.

## Provenance & Cryptographic Integrity

The 28 `.py` scripts and the 13 `result.json` certificate files (`SL8B-AV3N1` through `SL8B-AV3W`) are preserved **verbatim** so that the SHA-256 checksums recorded inside each certificate (including the dependency chain verified in `SL8B-AV3V`) match byte-for-byte.

Note that the batch runner scripts (`run_av3n*`–`run_av3w*`) expect the full collaborator experiment-archive directory layout (`protocol/*.md` preregistration logs and multi-megabyte `runs/SL8B-AV3*/parts/*.npz` intermediate trajectory tensors). To keep this public repository lightweight while enabling immediate CPU verification:

- **Self-contained CPU certificate & interval-theorem verifier:** Run from the `code/arob2027/` parent directory:
  ```bash
  python3 verify_chaos_certificates.py
  ```
  This script checks all 13 `SL8B-AV3*` certificates, verifies the SHA-256 chain in `SL8B-AV3V`, independently re-verifies the 1D homogeneous two-shift horseshoe theorem ($I_0 = [0.1401761, 0.1535520]$, $I_1 = [0.1996801, 0.2203154]$, target $[0.14, 0.24]$, $|f'| \ge 1.477 > 1$) using both 110-digit decimal precision and outward-rounded IEEE-754 `binary64` interval arithmetic, verifies the zero-attracting box $[0, 0.11568]^{3072}$ and attraction-only coordinatewise monotonicity on `AutonomousSemanticLenia`, and checks the fixed-context latent loop certificate `SL8B-AV3AA2`.

- **Standalone unit tests that run directly inside this folder:**
  ```bash
  python3 test_semantic_lenia_autonomous.py
  python3 test_av3_confirmatory_metrics.py
  ```
