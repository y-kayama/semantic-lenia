from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "runs" / "SL8B-AV3W-REPULSION-NECESSITY-THEOREM-20260906-001" / "result.json"


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    assert all(result["certificate_gates"].values())
    theorem = result["analytic_theorem"]
    assert theorem["every_attraction_orbit_converges_to_a_fixed_point"]
    assert theorem["no_attraction_periodic_orbits_above_period_one"]
    assert theorem["uniform_sham_force_equals_full_force"]
    assert theorem["v3t_horseshoe_is_also_present_in_uniform_sham_subspace"]
    numerical = result["numerical_code_alignment"]
    assert numerical["attraction_coordinate_decrease_count"] == 0
    assert numerical["uniform_full_sham_max_abs_difference"] <= 1e-14
    assert numerical["v3t_endpoint_full_sham_max_abs_difference"] <= 1e-14
    assert "norm-matched sham" in result["claim_boundary"]["localization_not_proved_by_this_theorem"]
    print("v3-W repulsion necessity theorem tests: PASS")


if __name__ == "__main__":
    main()
