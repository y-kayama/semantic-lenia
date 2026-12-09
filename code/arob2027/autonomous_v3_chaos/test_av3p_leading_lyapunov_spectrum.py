import unittest

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import PARAMS, DirectTorchSemanticLenia
from run_av3o_tangent_lle_confirmation import analytic_step_and_jvp
from run_av3p_leading_lyapunov_spectrum import (
    initial_orthonormal_bases,
    multi_step_and_jvp,
    qr_renormalize,
)


class LeadingSpectrumTests(unittest.TestCase):
    def setUp(self) -> None:
        self.device = torch.device("cpu")
        self.model = DirectTorchSemanticLenia(PARAMS, dtype=torch.float64, device=self.device)

    def test_initial_bases_are_orthonormal(self) -> None:
        basis = initial_orthonormal_bases([1, 2], 4, self.device).reshape(2, 4, -1)
        gram = basis @ basis.transpose(1, 2)
        identity = torch.eye(4, dtype=torch.float64)[None]
        self.assertLessEqual(float(torch.max(torch.abs(gram - identity))), 1e-12)

    def test_vectorized_jvp_matches_single_vector_loop(self) -> None:
        rng = np.random.Generator(np.random.PCG64(19))
        state = torch.tensor(0.05 + 0.40 * rng.random((3, 3, 32, 32)), dtype=torch.float64)
        raw = torch.tensor(rng.normal(size=(3, 4, 3, 32, 32)), dtype=torch.float64)
        basis, _, _ = qr_renormalize(raw)
        codes = torch.arange(3, dtype=torch.int64)
        state_multi, jvp_multi, _ = multi_step_and_jvp(self.model, state, basis, codes)
        loop = []
        for index in range(4):
            state_single, jvp_single, _ = analytic_step_and_jvp(self.model, state, basis[:, index], codes)
            self.assertLessEqual(float(torch.max(torch.abs(state_multi - state_single))), 1e-14)
            loop.append(jvp_single)
        self.assertLessEqual(float(torch.max(torch.abs(jvp_multi - torch.stack(loop, dim=1)))), 1e-12)

    def test_qr_reconstructs_and_orthonormalizes(self) -> None:
        rng = np.random.Generator(np.random.PCG64(20))
        raw = torch.tensor(rng.normal(size=(2, 5, 3, 32, 32)), dtype=torch.float64)
        normalized, logs, diagnostics = qr_renormalize(raw)
        matrix = normalized.reshape(2, 5, -1)
        gram = matrix @ matrix.transpose(1, 2)
        identity = torch.eye(5, dtype=torch.float64)[None]
        self.assertTrue(torch.all(torch.isfinite(logs)))
        self.assertLessEqual(float(torch.max(torch.abs(gram - identity))), 1e-12)
        self.assertLessEqual(float(diagnostics["relative_reconstruction_rms_error"].max()), 1e-12)


if __name__ == "__main__":
    unittest.main()
