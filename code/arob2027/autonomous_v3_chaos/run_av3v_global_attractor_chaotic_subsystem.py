from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RUN_ID = "SL8B-AV3V-GLOBAL-ATTRACTOR-CHAOTIC-SUBSYSTEM-20260906-001"
OUTPUT = ROOT / "runs" / RUN_ID
PROTOCOL = ROOT / "protocol" / "AUTONOMOUS_V3V_GLOBAL_ATTRACTOR_WITH_CHAOTIC_SUBSYSTEM_PREREG_20260906_JA.md"
INPUTS = {
    "v3r": ROOT / "runs" / "SL8B-AV3R-STRUCTURAL-DISSIPATIVITY-20260905-001" / "result.json",
    "v3s": ROOT / "runs" / "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001" / "result.json",
    "v3t": ROOT / "runs" / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json",
    "v3u": ROOT / "runs" / "SL8B-AV3U-LONG-HORIZON-BASIN-PERSISTENCE-20260906-001" / "result.json",
}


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
        "input_sha256": {name: sha256(path) for name, path in INPUTS.items()},
    }
    write_json(OUTPUT / "run_lock.json", lock)
    data = {name: json.loads(path.read_text(encoding="utf-8")) for name, path in INPUTS.items()}

    gates = {
        "continuous_map": data["v3r"]["exact_structural_results"]["map_continuous"],
        "one_step_absorbing_compact_cube": data["v3r"]["exact_structural_results"]["one_step_global_absorbing_cube"],
        "cube_forward_invariant": data["v3r"]["exact_structural_results"]["cube_forward_invariant"],
        "zero_fixed_with_explicit_basin": data["v3s"]["exact_real_map_results"]["zero_is_fixed"] and data["v3s"]["exact_real_map_results"]["box_maps_to_zero_in_one_step"],
        "two_nonzero_uniform_fixed_points": data["v3s"]["exact_real_map_results"]["nonzero_uniform_fixed_points"],
        "horseshoe_compact_invariant": data["v3t"]["theorem_consequences"]["nonempty_compact_invariant_cantor_set"],
        "horseshoe_full_two_shift": data["v3t"]["theorem_consequences"]["conjugate_to_one_sided_full_two_shift"],
        "horseshoe_embedded_in_3072d": data["v3t"]["theorem_consequences"]["chaotic_invariant_set_embeds_in_3072d_map"],
    }
    passed = all(gates.values())
    theorem = {
        "phase_space": "X=[0,1]^3072",
        "global_attractor_definition": "A=intersection_{n>=0} T^n(X)",
        "nonempty_compact": passed,
        "strictly_invariant_TA_equals_A": passed,
        "attracts_X_in_one_sided_Hausdorff_semidistance": passed,
        "attracts_every_bounded_subset_of_R3072_after_one_step_absorption": passed,
        "contains_v3t_horseshoe": passed,
        "contains_zero_and_two_nonzero_uniform_fixed_points": passed,
        "topological_entropy_lower_bound_nats_per_step": data["v3t"]["theorem_consequences"]["topological_entropy_lower_bound_nats_per_step"] if passed else None,
        "contains_periodic_points_of_every_positive_period": passed,
        "contains_sensitive_full_shift_subsystem": passed,
    }
    proof = [
        "T(X) subset X and continuity imply K_n=T^n(X) is a nonempty nested compact sequence.",
        "Cantor intersection theorem gives nonempty compact A=intersection K_n.",
        "Continuity plus nested compact preimage subsequences gives T(A)=A.",
        "If K_n did not approach A in one-sided Hausdorff semidistance, compactness would yield a convergent subsequence staying a fixed distance from A; nesting forces its limit into every K_m and hence A, a contradiction.",
        "Since every bounded set enters X after one step, A attracts every bounded set.",
        "For the v3-T invariant horseshoe Lambda, Lambda=T^n(Lambda) subset T^n(X) for every n; hence Lambda subset A.",
        "Entropy is monotone under restriction to invariant subsets, so h_top(T|A)>=h_top(T|Lambda)=ln(2).",
    ]
    result = {
        "run_id": RUN_ID,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS" if passed else "FAIL",
        "inputs": lock,
        "certificate_gates": gates,
        "theorem": theorem,
        "proof_outline": proof,
        "finite_horizon_support_not_used_as_theorem_gate": {
            "v3u_classification": data["v3u"]["classification"],
            "survived": data["v3u"]["survival"]["survived_count"],
            "trajectories": 48,
            "leading_positive_at_32768": data["v3u"]["leading_tangent"]["checkpoints"]["32768"]["positive_count"],
        },
        "claim_boundary": {
            "proved": "a compact global attractor exists and contains a full-two-shift chaotic invariant subsystem",
            "not_proved": [
                "the entire global attractor is transitive or Devaney chaotic",
                "the horseshoe itself is attracting",
                "a spatially nonuniform strange/SRB attractor",
                "ergodicity or mixing on the global attractor",
                "the original public natural-language LLM loop has this attractor",
            ],
        },
        "gpu_forward": 0,
        "model_forward": 0,
        "network": 0,
        "paid_cost_jpy": 0,
    }
    write_json(OUTPUT / "result.json", result)
    write_json(OUTPUT / "complete.json", {"run_id": RUN_ID, "status": result["status"], "result_sha256": sha256(OUTPUT / "result.json")})
    print(json.dumps({"run_id": RUN_ID, "status": result["status"], "proved": result["claim_boundary"]["proved"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
