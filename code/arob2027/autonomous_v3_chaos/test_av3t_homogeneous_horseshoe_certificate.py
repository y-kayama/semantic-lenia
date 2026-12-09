from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import PARAMS, DirectTorchSemanticLenia


ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "runs" / "SL8B-AV3T-HOMOGENEOUS-HORSESHOE-20260906-001" / "result.json"


def scalar_map(values: np.ndarray) -> np.ndarray:
    growth = 2.0 * np.exp(-0.5 * ((values - PARAMS.mu) / PARAMS.sigma) ** 2) - 1.0
    return np.clip(values + PARAMS.dt * growth, 0.0, 1.0)


def scalar_derivative(values: np.ndarray) -> np.ndarray:
    exponential = np.exp(-0.5 * ((values - PARAMS.mu) / PARAMS.sigma) ** 2)
    growth_prime = -2.0 * exponential * (values - PARAMS.mu) / PARAMS.sigma**2
    return 1.0 + PARAMS.dt * growth_prime


def main() -> None:
    result = json.loads(RESULT.read_text(encoding="utf-8"))
    assert result["status"] == "PASS"
    assert all(result["certificate_conditions"].values())
    assert result["certified_minimum_abs_derivative_lower_bound"] > 1.0
    assert result["theorem_consequences"]["conjugate_to_one_sided_full_two_shift"]

    target_lo, target_hi = map(float, result["target_interval"])
    i0_lo, i0_hi = map(float, result["branches"]["I0"])
    i1_lo, i1_hi = map(float, result["branches"]["I1"])
    assert target_lo < i0_lo < i0_hi < i1_lo < i1_hi < target_hi
    assert scalar_map(np.array([i0_lo]))[0] < target_lo
    assert scalar_map(np.array([i0_hi]))[0] > target_hi
    assert scalar_map(np.array([i1_lo]))[0] > target_hi
    assert scalar_map(np.array([i1_hi]))[0] < target_lo

    grid0 = np.linspace(i0_lo, i0_hi, 100_001)
    grid1 = np.linspace(i1_lo, i1_hi, 100_001)
    assert np.min(scalar_derivative(grid0)) > 1.0
    assert np.max(scalar_derivative(grid1)) < -1.0

    # Independent implementation bridge: homogeneous 3072-D states follow the scalar map.
    model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=torch.device("cpu"))
    codes = torch.zeros(4, dtype=torch.int64)
    points = np.array([i0_lo, i0_hi, i1_lo, i1_hi])
    states = torch.tensor(points[:, None, None, None], dtype=torch.float64).expand(-1, PARAMS.channels, PARAMS.size, PARAMS.size).clone()
    mapped = model.step(states, codes)[:, 0, 0, 0].numpy()
    assert np.max(np.abs(mapped - scalar_map(points))) < 2e-15
    assert torch.max(torch.abs(model.step(states, codes) - torch.tensor(mapped[:, None, None, None]).expand_as(states))).item() < 2e-15

    print("v3-T homogeneous horseshoe certificate tests: PASS")


if __name__ == "__main__":
    main()
