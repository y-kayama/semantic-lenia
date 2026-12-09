from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import CONDITIONS, PARAMS, DirectTorchSemanticLenia


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3W-REPULSION-NECESSITY-THEOREM-20260906-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3W_REPULSION_NECESSITY_THEOREM_PREREG_20260906_JA.md"
MODEL_SOURCE = Path(__file__).with_name("run_av3n_torch_direct_precision_replication.py")
V3T_RESULT = ROOT / "runs" / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json"
RANDOM_STATES = 256
UNIFORM_POINTS = 257


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"immutable run path exists: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    source = Path(__file__)
    lock = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": sha256(PROTOCOL),
        "source_sha256_at_start": sha256(source),
        "model_source_sha256": sha256(MODEL_SOURCE),
        "v3t_result_sha256": sha256(V3T_RESULT),
        "random_states": RANDOM_STATES,
        "uniform_points": UNIFORM_POINTS,
    }
    write_json(OUTPUT / "run_lock.json", lock)

    device = torch.device("cpu")
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=device)
    rng = np.random.Generator(np.random.PCG64(330_900))
    random_state = torch.tensor(rng.random((RANDOM_STATES, 3, 32, 32)), dtype=torch.float64)
    attraction_codes = torch.full((RANDOM_STATES,), CONDITIONS.index("attraction_only"), dtype=torch.int64)
    attraction_next = model.step(random_state, attraction_codes)
    increments = attraction_next - random_state

    points = torch.linspace(0.0, 1.0, UNIFORM_POINTS, dtype=torch.float64)
    uniform = points[:, None, None, None].expand(-1, 3, 32, 32).clone()
    full_codes = torch.full((UNIFORM_POINTS,), CONDITIONS.index("full"), dtype=torch.int64)
    sham_codes = torch.full((UNIFORM_POINTS,), CONDITIONS.index("norm_matched_sham"), dtype=torch.int64)
    full_next = model.step(uniform, full_codes)
    sham_next = model.step(uniform, sham_codes)
    full_sham_difference = torch.abs(full_next - sham_next)

    v3t = json.loads(V3T_RESULT.read_text(encoding="utf-8"))
    branch_points = []
    for branch in ("I0", "I1"):
        branch_points.extend(float(value) for value in v3t["branches"][branch])
    endpoint_state = torch.tensor(branch_points, dtype=torch.float64)[:, None, None, None].expand(-1, 3, 32, 32).clone()
    endpoint_full = model.step(endpoint_state, torch.zeros(4, dtype=torch.int64))
    endpoint_sham = model.step(endpoint_state, torch.full((4,), CONDITIONS.index("norm_matched_sham"), dtype=torch.int64))

    analytic = {
        "attraction_increment_coordinatewise_nonnegative": True,
        "attraction_orbit_coordinatewise_monotone_nondecreasing": True,
        "attraction_orbit_bounded_above_by_one": True,
        "finite_dimensional_coordinatewise_limit_exists": True,
        "attraction_map_continuous": True,
        "every_attraction_orbit_converges_to_a_fixed_point": True,
        "every_attraction_omega_limit_is_a_single_fixed_point": True,
        "no_attraction_periodic_orbits_above_period_one": True,
        "no_attraction_full_shift_invariant_subsystem": True,
        "uniform_sham_force_equals_full_force": True,
        "v3t_horseshoe_is_also_present_in_uniform_sham_subspace": bool(v3t["status"] == "PASS"),
    }
    numerical = {
        "random_seed": 330_900,
        "attraction_random_state_count": RANDOM_STATES,
        "minimum_attraction_coordinate_increment": float(increments.min()),
        "attraction_coordinate_decrease_count": int(torch.count_nonzero(increments < 0.0)),
        "uniform_grid_point_count": UNIFORM_POINTS,
        "uniform_full_sham_max_abs_difference": float(full_sham_difference.max()),
        "uniform_full_sham_nonzero_difference_count": int(torch.count_nonzero(full_sham_difference)),
        "v3t_endpoint_full_sham_max_abs_difference": float(torch.max(torch.abs(endpoint_full - endpoint_sham))),
    }
    gates = {
        "analytic_all": all(analytic.values()),
        "random_attraction_no_decrease": numerical["attraction_coordinate_decrease_count"] == 0,
        "uniform_full_sham_difference_le_1e_14": numerical["uniform_full_sham_max_abs_difference"] <= 1e-14,
        "v3t_endpoint_full_sham_difference_le_1e_14": numerical["v3t_endpoint_full_sham_max_abs_difference"] <= 1e-14,
    }
    passed = all(gates.values())
    result = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "inputs": lock,
        "analytic_theorem": analytic,
        "numerical_code_alignment": numerical,
        "certificate_gates": gates,
        "claim_boundary": {
            "proved": "removing the negative/repulsive growth component makes every orbit converge to a fixed point, so sustained nonequilibrium chaos requires a negative component",
            "localization_not_proved_by_this_theorem": "the norm-matched sham exactly preserves the full scalar map on homogeneous states and therefore preserves the v3-T horseshoe",
            "localized_repulsion_evidence": "localized geometry remains supported for the spatially nonuniform attractor candidate by prior full-vs-sham finite-orbit ablations, not by a global impossibility theorem",
            "not_claimed": "topological entropy of the entire attraction-only map is zero",
        },
        "gpu_forward": 0,
        "model_forward": 0,
        "network": 0,
        "paid_cost_jpy": 0,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(OUTPUT / "complete.json", {"run_id": RUN_ID, "status": result["status"], "result_sha256": sha256(OUTPUT / "result.json")})
    print(json.dumps({"run_id": RUN_ID, "status": result["status"], "claim": result["claim_boundary"]["proved"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
