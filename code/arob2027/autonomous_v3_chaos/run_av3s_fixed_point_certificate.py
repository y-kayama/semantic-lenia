from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import mpmath as mp
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3S_COMPUTER_ASSISTED_FIXED_POINT_CERTIFICATE_PREREG_20260906_JA.md"
PARAMETER_SOURCE = ROOT / "runs" / "SL8B-AV3A-FEASIBILITY-EXPLORE096-20260827-001" / "result.json"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")

MU_TEXT = "0.17300517615672792"
SIGMA_TEXT = "0.027859182573977948"
DT_TEXT = "0.15238478440152015"
AUDIT_SAMPLES = 10_000
MP_DPS = 80


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if math.isnan(self.lo) or math.isnan(self.hi) or self.lo > self.hi:
            raise ValueError("invalid interval")


NEG_INF = -math.inf
POS_INF = math.inf


def down(value: float) -> float:
    return float(np.nextafter(value, NEG_INF))


def up(value: float) -> float:
    return float(np.nextafter(value, POS_INF))


def iadd(a: Interval, b: Interval) -> Interval:
    return Interval(down(a.lo + b.lo), up(a.hi + b.hi))


def ineg(a: Interval) -> Interval:
    return Interval(-a.hi, -a.lo)


def isub(a: Interval, b: Interval) -> Interval:
    return iadd(a, ineg(b))


def imul(a: Interval, b: Interval) -> Interval:
    products = (a.lo * b.lo, a.lo * b.hi, a.hi * b.lo, a.hi * b.hi)
    return Interval(down(min(products)), up(max(products)))


def idiv(a: Interval, b: Interval) -> Interval:
    if b.lo <= 0.0 <= b.hi:
        raise ZeroDivisionError("interval contains zero")
    reciprocal = Interval(down(1.0 / b.hi), up(1.0 / b.lo)) if b.lo > 0 else Interval(down(1.0 / b.lo), up(1.0 / b.hi))
    return imul(a, reciprocal)


def iexp(a: Interval) -> Interval:
    return Interval(down(math.exp(a.lo)), up(math.exp(a.hi)))


def ipoint(value: float) -> Interval:
    return Interval(value, value)


def signed_growth_interval(u: Interval, mu: Interval, sigma: Interval) -> Interval:
    z = idiv(isub(u, mu), sigma)
    exponent = imul(ipoint(-0.5), imul(z, z))
    return isub(imul(ipoint(2.0), iexp(exponent)), ipoint(1.0))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def mp_text(value: mp.mpf, digits: int = 70) -> str:
    return mp.nstr(value, digits)


def audit_outward_enclosures(mu: float, sigma: float, delta: float) -> dict:
    rng = np.random.Generator(np.random.PCG64(329_600))
    violations = 0
    maximum_width = 0.0
    for _ in range(AUDIT_SAMPLES):
        left, right = sorted(rng.uniform(0.0, delta, size=2))
        interval = signed_growth_interval(ipoint(float(left)), ipoint(mu), ipoint(sigma))
        reference = 2 * mp.exp(-mp.mpf("0.5") * ((mp.mpf(float(left)) - mp.mpf(float(mu))) / mp.mpf(float(sigma))) ** 2) - 1
        if not (mp.mpf(interval.lo) <= reference <= mp.mpf(interval.hi)):
            violations += 1
        maximum_width = max(maximum_width, interval.hi - interval.lo)

        box = signed_growth_interval(Interval(float(left), float(right)), ipoint(mu), ipoint(sigma))
        for point in (left, (left + right) / 2.0, right):
            reference = 2 * mp.exp(-mp.mpf("0.5") * ((mp.mpf(float(point)) - mp.mpf(float(mu))) / mp.mpf(float(sigma))) ** 2) - 1
            if not (mp.mpf(box.lo) <= reference <= mp.mpf(box.hi)):
                violations += 1
    return {
        "seed": 329_600,
        "samples": AUDIT_SAMPLES,
        "point_and_box_checks": 4 * AUDIT_SAMPLES,
        "violations": violations,
        "maximum_point_interval_width": maximum_width,
    }


def main() -> None:
    started = time.time()
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    write_json(
        OUTPUT / "run_lock.json",
        {
            "run_id": RUN_ID,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "protocol_sha256": sha256(PROTOCOL),
            "source_sha256_at_start": sha256(Path(__file__)),
        },
    )

    mp.mp.dps = MP_DPS
    mu = mp.mpf(MU_TEXT)
    sigma = mp.mpf(SIGMA_TEXT)
    dt = mp.mpf(DT_TEXT)

    def growth(value: mp.mpf) -> mp.mpf:
        return 2 * mp.exp(-mp.mpf("0.5") * ((value - mu) / sigma) ** 2) - 1

    def growth_prime(value: mp.mpf) -> mp.mpf:
        return -2 * mp.exp(-mp.mpf("0.5") * ((value - mu) / sigma) ** 2) * (value - mu) / sigma**2

    zero_crossing_offset = sigma * mp.sqrt(2 * mp.log(2))
    p_minus = mu - zero_crossing_offset
    p_plus = mu + zero_crossing_offset

    # Bisection makes the selected root independent of a nonlinear-solver initial guess.
    left = mp.mpf("0")
    right = p_minus
    for _ in range(512):
        middle = (left + right) / 2
        if middle + dt * growth(middle) <= 0:
            left = middle
        else:
            right = middle
    basin_root = (left + right) / 2
    scale = mp.mpf(10) ** 12
    delta = mp.floor(basin_root * scale) / scale
    basin_margin = -(delta + dt * growth(delta))

    lambda_minus = 1 + dt * growth_prime(p_minus)
    lambda_plus = 1 + dt * growth_prime(p_plus)

    mu_f = float(MU_TEXT)
    sigma_f = float(SIGMA_TEXT)
    dt_f = float(DT_TEXT)
    delta_f = float(delta)
    growth_at_delta_i = signed_growth_interval(ipoint(delta_f), ipoint(mu_f), ipoint(sigma_f))
    binary_preclip_i = iadd(ipoint(delta_f), imul(ipoint(dt_f), growth_at_delta_i))
    enclosure_audit = audit_outward_enclosures(mu_f, sigma_f, delta_f)

    exact_results = {
        "state_dimension": 3 * 32 * 32,
        "zero_is_fixed": bool(growth(mp.mpf("0")) < 0),
        "zero_signed_growth": mp_text(growth(mp.mpf("0"))),
        "p_minus": mp_text(p_minus),
        "p_plus": mp_text(p_plus),
        "growth_at_p_minus_abs": mp_text(abs(growth(p_minus))),
        "growth_at_p_plus_abs": mp_text(abs(growth(p_plus))),
        "nonzero_uniform_fixed_points": bool(0 < p_minus < p_plus < 1 and abs(growth(p_minus)) < mp.mpf("1e-70") and abs(growth(p_plus)) < mp.mpf("1e-70")),
        "lambda_uniform_p_minus": mp_text(lambda_minus),
        "lambda_uniform_p_plus": mp_text(lambda_plus),
        "both_nonzero_fixed_points_uniform_direction_unstable": bool(abs(lambda_minus) > 1 and abs(lambda_plus) > 1),
        "basin_root": mp_text(basin_root),
        "certified_delta": mp_text(delta),
        "delta_less_than_p_minus": bool(delta < p_minus),
        "high_precision_basin_margin": mp_text(basin_margin),
        "box_maps_to_zero_in_one_step": bool(delta > 0 and delta < p_minus and basin_margin > 0),
        "box_volume_log10": mp_text(3072 * mp.log10(delta)),
    }
    binary64_results = {
        "growth_at_delta_interval": [growth_at_delta_i.lo, growth_at_delta_i.hi],
        "worst_preclip_interval": [binary_preclip_i.lo, binary_preclip_i.hi],
        "worst_preclip_upper_strictly_negative": binary_preclip_i.hi < 0.0,
        "outward_enclosure_audit": enclosure_audit,
    }
    pass_flag = bool(
        exact_results["zero_is_fixed"]
        and exact_results["nonzero_uniform_fixed_points"]
        and exact_results["both_nonzero_fixed_points_uniform_direction_unstable"]
        and exact_results["box_maps_to_zero_in_one_step"]
        and binary64_results["worst_preclip_upper_strictly_negative"]
        and enclosure_audit["violations"] == 0
    )
    result = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if pass_flag else "PARTIAL_OR_FAIL",
        "inputs": {
            "protocol_sha256": sha256(PROTOCOL),
            "model_source_sha256": sha256(MODEL_SOURCE),
            "parameter_source_sha256": sha256(PARAMETER_SOURCE),
            "source_sha256": sha256(Path(__file__)),
        },
        "parameters_as_decimal_literals": {"mu": MU_TEXT, "sigma": SIGMA_TEXT, "dt": DT_TEXT},
        "exact_real_map_results": exact_results,
        "binary64_outward_rounding_results": binary64_results,
        "assumptions": [
            "kernel weights are nonnegative and normalized to row sum one",
            "semantic coupling is nonnegative and row-stochastic",
            "uniform fields are preserved by the convolution-coupling operator",
            "full condition uses the signed Gaussian growth without norm-matched replacement",
        ],
        "interpretation": {
            "confirmed": "the idealized selected-parameter map has a nontrivial explicit basin that reaches the zero fixed point in one step, plus two nonzero uniform fixed points unstable in the uniform direction",
            "consequence": "there cannot be one chaotic attractor attracting every state in the full cube",
            "not_proved": [
                "a chaotic invariant set or chaotic attractor exists",
                "horseshoe or symbolic dynamics",
                "SRB measure",
                "infinite-time positive Lyapunov exponent",
                "the original public LLM loop has the same invariant sets",
            ],
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "mpmath": mp.__version__,
            "mp_decimal_digits": MP_DPS,
        },
        "gpu_forward": 0,
        "model_forward": 0,
        "network": 0,
        "paid_cost_jpy": 0,
        "elapsed_seconds": time.time() - started,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(
        OUTPUT / "complete.json",
        {"run_id": RUN_ID, "status": result["status"], "result_sha256": sha256(OUTPUT / "result.json")},
    )
    print(json.dumps({"run_id": RUN_ID, "status": result["status"], "result": str(OUTPUT / "result.json")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
