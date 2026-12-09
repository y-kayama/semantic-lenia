import unittest

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import PARAMS, DirectTorchSemanticLenia
from run_av3o_tangent_lle_confirmation import (
    CONDITIONS,
    analytic_step_and_jvp,
    run_oracle,
    tangent_directions,
)


class TangentLLEConfirmationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=self.device)

    def test_analytic_state_matches_model_step(self) -> None:
        rng = np.random.Generator(np.random.PCG64(11))
        state = torch.tensor(0.05 + 0.40 * rng.random((3, 3, 32, 32)), dtype=torch.float64)
        tangent = torch.tensor(rng.normal(size=state.shape), dtype=torch.float64)
        codes = torch.arange(3, dtype=torch.int64)
        analytic_state, _, _ = analytic_step_and_jvp(self.model, state, tangent, codes)
        expected = self.model.step(state, codes)
        self.assertLessEqual(float(torch.max(torch.abs(analytic_state - expected))), 1e-14)

    def test_analytic_jvp_matches_autograd_all_conditions(self) -> None:
        rng = np.random.Generator(np.random.PCG64(12))
        state = torch.tensor(0.05 + 0.40 * rng.random((1, 3, 32, 32)), dtype=torch.float64)
        tangent = torch.tensor(rng.normal(size=state.shape), dtype=torch.float64)
        for code, _condition in enumerate(CONDITIONS):
            codes = torch.tensor([code], dtype=torch.int64)
            _, analytic, _ = analytic_step_and_jvp(self.model, state, tangent, codes)
            _, automatic = torch.autograd.functional.jvp(
                lambda value: self.model.step(value, codes), state, tangent, strict=True
            )
            self.assertLessEqual(float(torch.max(torch.abs(analytic - automatic))), 1e-10)

    def test_direction_rms_is_one(self) -> None:
        directions = tangent_directions([1, 2, 3], self.device)
        rms = torch.sqrt(torch.mean(directions * directions, dim=(1, 2, 3)))
        self.assertTrue(torch.allclose(rms, torch.ones_like(rms), rtol=1e-12, atol=1e-12))

    def test_cpu_oracle_passes(self) -> None:
        result = run_oracle(self.device)
        self.assertTrue(result["passed"], result)
        self.assertEqual(len(result["comparisons"]), 12)


if __name__ == "__main__":
    unittest.main()
