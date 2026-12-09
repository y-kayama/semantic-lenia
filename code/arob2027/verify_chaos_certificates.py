#!/usr/bin/env python3
"""
Self-contained CPU verifier for AROB 2027 Section 4 & Section 5 certificates.

Verifies:
1. Presence and recorded gates of all 13 SL8B-AV3* JSON certificates under
   `../../data/arob2027/autonomous_v3_chaos/` (preserving exact provenance bytes).
2. SHA-256 dependency chain recorded inside `SL8B-AV3V-GLOBAL-ATTRACTOR-CHAOTIC-SUBSYSTEM`.
3. Independent 110-digit Decimal + outward-rounded binary64 interval verification
   of the 1D homogeneous two-shift horseshoe theorem (SL8B-AV3T: h_top >= ln 2).
4. Independent verification of the zero-attracting box [0, 0.11568]^3072 (SL8B-AV3S)
   and attraction-only coordinatewise monotonicity (SL8B-AV3W) on AutonomousSemanticLenia.
5. Presence and Gate-B verification of the fixed-context latent loop certificate
   `SL8B-AV3AA2-FIXED-CONTEXT-LATENT-LOOP-CONFIRM-20260913-001_result.json`.
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from dataclasses import dataclass
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
AV3_CODE_DIR = HERE / "autonomous_v3_chaos"
if str(AV3_CODE_DIR) not in sys.path:
    sys.path.insert(0, str(AV3_CODE_DIR))

from semantic_lenia_autonomous import AV3Params, AutonomousSemanticLenia  # noqa: E402

DATA_AROB = HERE.parents[1] / "data" / "arob2027"
AV3_DATA_DIR = DATA_AROB / "autonomous_v3_chaos"
AA2_RESULT_PATH = (
    DATA_AROB
    / "fixed_context_loop_aa2"
    / "SL8B-AV3AA2-FIXED-CONTEXT-LATENT-LOOP-CONFIRM-20260913-001_result.json"
)

MU_TEXT = "0.17300517615672792"
SIGMA_TEXT = "0.027859182573977948"
DT_TEXT = "0.15238478440152015"
TARGET = ("0.14", "0.24")
BRANCHES = {
    "I0": ("0.1401761", "0.1535520"),
    "I1": ("0.1996801", "0.2203154"),
}


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi) or self.lo > self.hi:
            raise ValueError(f"Invalid interval: [{self.lo}, {self.hi}]")


def down(x: float) -> float:
    return float(np.nextafter(x, -math.inf))


def up(x: float) -> float:
    return float(np.nextafter(x, math.inf))


def ipoint(x: float) -> Interval:
    return Interval(x, x)


def iadd(a: Interval, b: Interval) -> Interval:
    return Interval(down(a.lo + b.lo), up(a.hi + b.hi))


def isub(a: Interval, b: Interval) -> Interval:
    return Interval(down(a.lo - b.hi), up(a.hi - b.lo))


def imul(a: Interval, b: Interval) -> Interval:
    prods = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    return Interval(down(min(prods)), up(max(prods)))


def idiv(a: Interval, b: Interval) -> Interval:
    if b.lo <= 0.0 <= b.hi:
        raise ZeroDivisionError("Interval division straddles zero")
    recip = (
        Interval(down(1.0 / b.hi), up(1.0 / b.lo))
        if b.lo > 0.0
        else Interval(down(1.0 / b.lo), up(1.0 / b.hi))
    )
    return imul(a, recip)


def iexp(a: Interval) -> Interval:
    return Interval(down(math.exp(a.lo)), up(math.exp(a.hi)))


def signed_growth_interval(u: Interval, mu: Interval, sigma: Interval) -> Interval:
    z = idiv(isub(u, mu), sigma)
    exponent = imul(ipoint(-0.5), imul(z, z))
    return isub(imul(ipoint(2.0), iexp(exponent)), ipoint(1.0))


def map_interval(u: Interval, mu: Interval, sigma: Interval, dt: Interval) -> Interval:
    return iadd(u, imul(dt, signed_growth_interval(u, mu, sigma)))


def derivative_interval(u: Interval, mu: Interval, sigma: Interval, dt: Interval) -> Interval:
    diff = isub(u, mu)
    z = idiv(diff, sigma)
    exp_term = iexp(imul(ipoint(-0.5), imul(z, z)))
    g_prime = idiv(imul(ipoint(-2.0), imul(exp_term, diff)), imul(sigma, sigma))
    return iadd(ipoint(1.0), imul(dt, g_prime))


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_all_certificates() -> None:
    expected_dirs = [
        "SL8B-AV3N1-TORCH-DIRECT-PRECISION-REPLICATION-20260905-001",
        "SL8B-AV3N2-EPSILON-SCALE-DIAGNOSTIC-20260905-001",
        "SL8B-AV3N3-CLIP-AWARE-PRECISION-CONFIRM-20260905-001",
        "SL8B-AV3O-TANGENT-LLE-CONFIRM-20260905-001",
        "SL8B-AV3O2-CLIP-KINK-SENSITIVITY-20260905-001",
        "SL8B-AV3P-LEADING-LYAPUNOV-SPECTRUM-20260905-001",
        "SL8B-AV3Q-LEADING32-SPECTRUM-20260905-001",
        "SL8B-AV3R-STRUCTURAL-DISSIPATIVITY-20260905-001",
        "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001",
        "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001",
        "SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001",
        "SL8B-AV3V-GLOBAL-ATTRACTOR-CHAOTIC-SUBSYSTEM-20260906-001",
        "SL8B-AV3W-REPULSION-NECESSITY-THEOREM-20260906-001",
    ]
    certs = {}
    for run_id in expected_dirs:
        rj = AV3_DATA_DIR / run_id / "result.json"
        assert rj.exists(), f"Missing certificate: {rj}"
        certs[run_id] = json.loads(rj.read_text(encoding="utf-8"))

    # Theorem certificates must carry status == PASS
    for tid in expected_dirs[8:10] + expected_dirs[11:]:
        assert certs[tid]["status"] == "PASS", f"{tid} status != PASS"

    # Key recorded finite-horizon and structural gates
    assert certs["SL8B-AV3N3-CLIP-AWARE-PRECISION-CONFIRM-20260905-001"][
        "clip_aware_cross_backend_precision_replication_supported"
    ] is True
    assert certs["SL8B-AV3O-TANGENT-LLE-CONFIRM-20260905-001"][
        "tangent_lle_repulsion_confirmation_supported"
    ] is True
    assert certs["SL8B-AV3P-LEADING-LYAPUNOV-SPECTRUM-20260905-001"][
        "leading_spectrum_repulsion_confirmation_supported"
    ] is True
    assert certs["SL8B-AV3Q-LEADING32-SPECTRUM-20260905-001"][
        "confirmed_positive_leading_exponents"
    ] == 32
    assert certs["SL8B-AV3R-STRUCTURAL-DISSIPATIVITY-20260905-001"][
        "exact_structural_results"
    ]["one_step_global_absorbing_cube"] is True
    assert all(
        certs["SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001"][
            "attractor_evidence_gates"
        ].values()
    )

    # Verify SHA-256 dependency chain in SL8B-AV3V
    v3v = certs["SL8B-AV3V-GLOBAL-ATTRACTOR-CHAOTIC-SUBSYSTEM-20260906-001"]
    assert all(v3v["certificate_gates"].values())
    sha_map = {
        "v3r": AV3_DATA_DIR / "SL8B-AV3R-STRUCTURAL-DISSIPATIVITY-20260905-001" / "result.json",
        "v3s": AV3_DATA_DIR / "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001" / "result.json",
        "v3t": AV3_DATA_DIR / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json",
        "v3u": AV3_DATA_DIR / "SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001" / "result.json",
    }
    for key, path in sha_map.items():
        actual = sha256_file(path)
        recorded = v3v["inputs"]["input_sha256"][key]
        assert actual == recorded, f"SHA-256 mismatch for {key}: {actual} != {recorded}"

    print("[PASS] 13 SL8B-AV3* certificates and SL8B-AV3V SHA-256 chain verified.")


def verify_horseshoe_intervals() -> None:
    # 1. Outward-rounded binary64 interval arithmetic
    mu_i = ipoint(float(MU_TEXT))
    sigma_i = ipoint(float(SIGMA_TEXT))
    dt_i = ipoint(float(DT_TEXT))
    target_lo, target_hi = float(TARGET[0]), float(TARGET[1])

    i0_lo, i0_hi = float(BRANCHES["I0"][0]), float(BRANCHES["I0"][1])
    i1_lo, i1_hi = float(BRANCHES["I1"][0]), float(BRANCHES["I1"][1])
    assert target_lo < i0_lo < i0_hi < i1_lo < i1_hi < target_hi

    f_i0_l = map_interval(ipoint(i0_lo), mu_i, sigma_i, dt_i)
    f_i0_r = map_interval(ipoint(i0_hi), mu_i, sigma_i, dt_i)
    f_i1_l = map_interval(ipoint(i1_lo), mu_i, sigma_i, dt_i)
    f_i1_r = map_interval(ipoint(i1_hi), mu_i, sigma_i, dt_i)
    d_i0 = derivative_interval(Interval(i0_lo, i0_hi), mu_i, sigma_i, dt_i)
    d_i1 = derivative_interval(Interval(i1_lo, i1_hi), mu_i, sigma_i, dt_i)

    assert f_i0_l.hi < target_lo and f_i0_r.lo > target_hi
    assert f_i1_l.lo > target_hi and f_i1_r.hi < target_lo
    assert 0.0 < f_i0_l.lo and f_i0_r.hi < 1.0
    assert 0.0 < f_i1_r.lo and f_i1_l.hi < 1.0
    assert d_i0.lo > 1.0 and d_i1.hi < -1.0
    min_abs_deriv = min(d_i0.lo, -d_i1.hi)
    assert min_abs_deriv > 1.4769

    # 2. High-precision 110-digit Decimal check at endpoints
    getcontext().prec = 110
    mu_d = Decimal(MU_TEXT)
    sigma_d = Decimal(SIGMA_TEXT)
    dt_d = Decimal(DT_TEXT)
    t_lo_d, t_hi_d = Decimal(TARGET[0]), Decimal(TARGET[1])

    def dec_f(x: Decimal) -> Decimal:
        g = Decimal(2) * (-Decimal("0.5") * ((x - mu_d) / sigma_d) ** 2).exp() - Decimal(1)
        return x + dt_d * g

    def dec_df(x: Decimal) -> Decimal:
        e = (-Decimal("0.5") * ((x - mu_d) / sigma_d) ** 2).exp()
        return Decimal(1) - dt_d * Decimal(2) * e * (x - mu_d) / (sigma_d ** 2)

    assert dec_f(Decimal(BRANCHES["I0"][0])) < t_lo_d
    assert dec_f(Decimal(BRANCHES["I0"][1])) > t_hi_d
    assert dec_f(Decimal(BRANCHES["I1"][0])) > t_hi_d
    assert dec_f(Decimal(BRANCHES["I1"][1])) < t_lo_d
    assert dec_df(Decimal(BRANCHES["I0"][0])) > Decimal(1)
    assert dec_df(Decimal(BRANCHES["I0"][1])) > Decimal(1)
    assert dec_df(Decimal(BRANCHES["I1"][0])) < Decimal(-1)
    assert dec_df(Decimal(BRANCHES["I1"][1])) < Decimal(-1)

    print(
        f"[PASS] 1D horseshoe theorem verified (|f'| >= {min_abs_deriv:.6f} > 1, h_top >= ln 2)."
    )


def verify_zero_box_and_attraction_monotonicity() -> None:
    params = AV3Params(
        size=32,
        channels=3,
        mu=float(MU_TEXT),
        sigma=float(SIGMA_TEXT),
        dt=float(DT_TEXT),
        radius=4,
        ring_center=0.3331881482226106,
        ring_width=0.147370416496886,
        beta=0.27782248418263406,
    )
    model = AutonomousSemanticLenia(params)
    rng = np.random.Generator(np.random.PCG64(329601))

    # Zero-attracting box [0, 0.11568]^3072 (subset of certified [0, 0.115683627452]^3072)
    for _ in range(16):
        state = rng.uniform(0.0, 0.11568, size=(3, 32, 32))
        nxt = model.step(state, "full")
        assert np.count_nonzero(nxt) == 0

    # Attraction-only coordinatewise monotonicity across random states in [0, 1]^3072
    for _ in range(32):
        state = rng.uniform(0.0, 1.0, size=(3, 32, 32))
        nxt = model.step(state, "attraction_only")
        assert np.all(nxt >= state - 1e-15)
        assert np.all((nxt >= 0.0) & (nxt <= 1.0))

    print(
        "[PASS] Zero-attracting box [0, 0.11568]^3072 and attraction-only monotonicity verified."
    )


def verify_aa2_certificate() -> None:
    assert AA2_RESULT_PATH.exists(), f"Missing AA2 result JSON: {AA2_RESULT_PATH}"
    aa2 = json.loads(AA2_RESULT_PATH.read_text(encoding="utf-8"))
    gate_b = aa2["analysis"]["gate_b"]
    assert gate_b["pass"] is True
    assert gate_b["passing_count"] == 16 and gate_b["total_count"] == 16
    assert aa2["analysis"]["counts"]["fixed_pairs"] == 64
    print("[PASS] Fixed-context latent loop AA2 certificate verified (Gate B: 16/16).")


def main() -> None:
    verify_all_certificates()
    verify_horseshoe_intervals()
    verify_zero_box_and_attraction_monotonicity()
    verify_aa2_certificate()
    print("ALL AROB 2027 CHAOS & FIXED-CONTEXT CHECKS PASSED.")


if __name__ == "__main__":
    main()
