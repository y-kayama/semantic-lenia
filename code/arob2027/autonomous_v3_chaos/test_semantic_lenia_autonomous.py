from __future__ import annotations

import json

import numpy as np

from semantic_lenia_autonomous import (
    AV3Params,
    AutonomousSemanticLenia,
    initial_state,
    ring_kernel,
    semantic_coupling,
)


def main() -> None:
    params = AV3Params(size=16, radius=3)
    kernel = ring_kernel(params)
    assert kernel.shape == (16, 16)
    assert np.all(kernel >= 0.0)
    assert abs(float(kernel.sum()) - 1.0) < 1e-14

    coupling = semantic_coupling(params.beta)
    assert np.all(coupling >= 0.0)
    assert np.allclose(coupling.sum(axis=1), 1.0)

    model = AutonomousSemanticLenia(params)
    state = initial_state(params, 308001)
    assert state.shape == (3, 16, 16)
    assert np.all((state >= 0.0) & (state <= 1.0))
    assert np.array_equal(state, initial_state(params, 308001))

    potential = model.potential(state)
    assert np.all(potential >= -1e-12)
    assert np.all(potential <= 1.0 + 1e-12)

    positive, negative = model.growth_components(state)
    assert np.all(positive >= 0.0)
    assert np.all(negative <= 0.0)
    assert np.allclose(model.force(state, "full"), positive + negative)
    assert np.allclose(model.force(state, "attraction_only"), positive)

    sham = model.force(state, "norm_matched_sham") - positive
    for channel in range(3):
        original_rms = float(np.sqrt(np.mean(negative[channel] ** 2)))
        sham_rms = float(np.sqrt(np.mean(sham[channel] ** 2)))
        assert abs(original_rms - sham_rms) < 1e-14

    for condition in ("full", "attraction_only", "norm_matched_sham"):
        next_state = model.step(state, condition)
        assert np.all(np.isfinite(next_state))
        assert np.all((next_state >= 0.0) & (next_state <= 1.0))
        assert np.array_equal(next_state, model.step(state, condition))

    print(json.dumps({"tests": 14, "passed": 14, "status": "PASS"}, sort_keys=True))


if __name__ == "__main__":
    main()

