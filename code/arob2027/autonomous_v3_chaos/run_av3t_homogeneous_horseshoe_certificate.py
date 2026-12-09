from __future__ import annotations

import hashlib
import json
import math
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import mpmath as mp
import numpy as np

from run_av3s_fixed_point_certificate import (
    Interval,
    iadd,
    idiv,
    iexp,
    imul,
    ineg,
    ipoint,
    isub,
    signed_growth_interval,
)


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3T_HOMOGENEOUS_HORSESHOE_CERTIFICATE_PREREG_20260906_JA.md"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
INTERVAL_SOURCE = Path(__file__).with_name("run_av3s_fixed_point_certificate.py")
V3S_RESULT = ROOT / "runs" / "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001" / "result.json"

MU_TEXT = "0.17300517615672792"
SIGMA_TEXT = "0.027859182573977948"
DT_TEXT = "0.15238478440152015"
TARGET = ("0.14", "0.24")
BRANCHES = {
    "I0": ("0.1401761", "0.1535520"),
    "I1": ("0.1996801", "0.2203154"),
}
MP_DPS = 100


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def mp_text(value: mp.mpf, digits: int = 85) -> str:
    return mp.nstr(value, digits)


def map_interval(point_or_box: Interval, mu: Interval, sigma: Interval, dt: Interval) -> Interval:
    return iadd(point_or_box, imul(dt, signed_growth_interval(point_or_box, mu, sigma)))


def derivative_interval(box: Interval, mu: Interval, sigma: Interval, dt: Interval) -> Interval:
    difference = isub(box, mu)
    z = idiv(difference, sigma)
    exponential = iexp(imul(ipoint(-0.5), imul(z, z)))
    growth_prime = idiv(imul(ipoint(-2.0), imul(exponential, difference)), imul(sigma, sigma))
    return iadd(ipoint(1.0), imul(dt, growth_prime))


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
    mu, sigma, dt = mp.mpf(MU_TEXT), mp.mpf(SIGMA_TEXT), mp.mpf(DT_TEXT)
    target_lo, target_hi = map(mp.mpf, TARGET)

    def growth(value: mp.mpf) -> mp.mpf:
        return 2 * mp.exp(-mp.mpf("0.5") * ((value - mu) / sigma) ** 2) - 1

    def scalar_map(value: mp.mpf) -> mp.mpf:
        return value + dt * growth(value)

    def derivative(value: mp.mpf) -> mp.mpf:
        return 1 - dt * 2 * mp.exp(-mp.mpf("0.5") * ((value - mu) / sigma) ** 2) * (value - mu) / sigma**2

    high_precision: dict[str, object] = {}
    for name, (left_text, right_text) in BRANCHES.items():
        left, right = mp.mpf(left_text), mp.mpf(right_text)
        high_precision[name] = {
            "interval": [left_text, right_text],
            "f_left": mp_text(scalar_map(left)),
            "f_right": mp_text(scalar_map(right)),
            "derivative_left": mp_text(derivative(left)),
            "derivative_right": mp_text(derivative(right)),
        }

    mu_i, sigma_i, dt_i = ipoint(float(MU_TEXT)), ipoint(float(SIGMA_TEXT)), ipoint(float(DT_TEXT))
    binary64: dict[str, object] = {}
    for name, (left_text, right_text) in BRANCHES.items():
        left, right = float(left_text), float(right_text)
        binary64[name] = {
            "f_left_outward": list(map_interval(ipoint(left), mu_i, sigma_i, dt_i).__dict__.values()),
            "f_right_outward": list(map_interval(ipoint(right), mu_i, sigma_i, dt_i).__dict__.values()),
            "derivative_whole_branch_outward": list(derivative_interval(Interval(left, right), mu_i, sigma_i, dt_i).__dict__.values()),
        }

    i0 = binary64["I0"]
    i1 = binary64["I1"]
    interval_order = float(TARGET[0]) < float(BRANCHES["I0"][0]) < float(BRANCHES["I0"][1]) < float(BRANCHES["I1"][0]) < float(BRANCHES["I1"][1]) < float(TARGET[1])
    i0_cover = i0["f_left_outward"][1] < float(TARGET[0]) and i0["f_right_outward"][0] > float(TARGET[1])
    i1_cover = i1["f_left_outward"][0] > float(TARGET[1]) and i1["f_right_outward"][1] < float(TARGET[0])
    i0_expand = i0["derivative_whole_branch_outward"][0] > 1.0
    i1_expand = i1["derivative_whole_branch_outward"][1] < -1.0
    clip_inactive = bool(
        0.0 < i0["f_left_outward"][0]
        and i0["f_right_outward"][1] < 1.0
        and 0.0 < i1["f_right_outward"][0]
        and i1["f_left_outward"][1] < 1.0
    )
    conditions = {
        "ordered_disjoint_branches_inside_target": interval_order,
        "I0_covers_target": i0_cover,
        "I1_covers_target": i1_cover,
        "I0_strictly_expanding_increasing": i0_expand,
        "I1_strictly_expanding_decreasing": i1_expand,
        "clip_inactive_on_branch_images": clip_inactive,
    }
    pass_flag = all(conditions.values())
    expansion_lower_bound = min(
        i0["derivative_whole_branch_outward"][0],
        -i1["derivative_whole_branch_outward"][1],
    )

    result = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if pass_flag else "FAIL",
        "inputs": {
            "protocol_sha256": sha256(PROTOCOL),
            "source_sha256": sha256(Path(__file__)),
            "model_source_sha256": sha256(MODEL_SOURCE),
            "interval_source_sha256": sha256(INTERVAL_SOURCE),
            "v3s_result_sha256": sha256(V3S_RESULT),
        },
        "parameters_as_decimal_literals": {"mu": MU_TEXT, "sigma": SIGMA_TEXT, "dt": DT_TEXT},
        "target_interval": list(TARGET),
        "branches": {key: list(value) for key, value in BRANCHES.items()},
        "high_precision_endpoint_values": high_precision,
        "binary64_outward_certificates": binary64,
        "certificate_conditions": conditions,
        "certified_minimum_abs_derivative_lower_bound": expansion_lower_bound,
        "theorem_consequences": {
            "homogeneous_subspace_exactly_invariant": True,
            "nonempty_compact_invariant_cantor_set": pass_flag,
            "conjugate_to_one_sided_full_two_shift": pass_flag,
            "topological_entropy_lower_bound_nats_per_step": math.log(2.0) if pass_flag else None,
            "periodic_points_of_every_positive_period": pass_flag,
            "sensitive_dependence_on_invariant_set": pass_flag,
            "chaotic_invariant_set_embeds_in_3072d_map": pass_flag,
        },
        "scope": {
            "confirmed_if_pass": "chaos exists on an invariant Cantor set of the selected-parameter idealized autonomous Semantic Lenia full map",
            "not_an_attractor_certificate": True,
            "not_proved": [
                "the Cantor set attracts a positive-volume neighborhood",
                "the observed spatially nonuniform chaotic regime is asymptotic",
                "SRB measure",
                "natural-language LLM closed-loop chaos",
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
    print(json.dumps({"run_id": RUN_ID, "status": result["status"], "minimum_expansion": expansion_lower_bound}, ensure_ascii=False))


if __name__ == "__main__":
    main()
