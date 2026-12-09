from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import CONDITIONS, PARAMS, DirectTorchSemanticLenia


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "runs" / "SL8B-AV3S-FIXED-POINT-CERTIFICATE-20260906-001" / "result.json"


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    exact = result["exact_real_map_results"]
    assert result["status"] == "PASS"
    assert result["binary64_outward_rounding_results"]["outward_enclosure_audit"]["violations"] == 0
    assert result["binary64_outward_rounding_results"]["worst_preclip_interval"][1] < 0.0
    assert exact["box_maps_to_zero_in_one_step"]
    assert exact["both_nonzero_fixed_points_uniform_direction_unstable"]

    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=torch.device("cpu"))
    full = torch.tensor([CONDITIONS.index("full")], dtype=torch.int64)
    zero = torch.zeros((1, PARAMS.channels, PARAMS.size, PARAMS.size), dtype=torch.float64)
    assert torch.equal(model.step(zero, full), zero)

    # This is a floating-point implementation cross-check, not part of the real-map proof.
    for key in ("p_minus", "p_plus"):
        p = float(exact[key])
        state = torch.full_like(zero, p)
        residual = torch.max(torch.abs(model.step(state, full) - state)).item()
        assert residual < 1e-14, (key, residual)

    delta = float(exact["certified_delta"])
    rng = np.random.Generator(np.random.PCG64(329_601))
    for _ in range(32):
        state = torch.tensor(rng.uniform(0.0, delta, size=zero.shape), dtype=torch.float64)
        assert torch.count_nonzero(model.step(state, full)).item() == 0

    print("v3-S fixed-point certificate tests: PASS")


if __name__ == "__main__":
    main()
