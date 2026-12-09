from __future__ import annotations

import unittest

import numpy as np
import torch

from run_av3n_torch_direct_precision_replication import (
    CONDITIONS,
    PARAMS,
    DirectTorchSemanticLenia,
    block_features_batch,
)
from semantic_lenia_autonomous import AV3Params, AutonomousSemanticLenia


class DirectImplementationTests(unittest.TestCase):
    def test_fp64_direct_step_matches_numpy_fft(self) -> None:
        device = torch.device("cpu")
        direct = DirectTorchSemanticLenia(PARAMS, torch.float64, device)
        oracle = AutonomousSemanticLenia(AV3Params(**PARAMS.to_dict()))
        state = np.random.Generator(np.random.PCG64(7001)).random((3, 32, 32))
        state_torch = torch.tensor(state[None, ...], dtype=torch.float64)
        for code, condition in enumerate(CONDITIONS):
            actual = direct.step(state_torch, torch.tensor([code], dtype=torch.int64))[0].numpy()
            expected = oracle.step(state, condition)
            self.assertLessEqual(float(np.max(np.abs(actual - expected))), 1e-12)

    def test_kernel_normalization(self) -> None:
        for dtype, tolerance in ((torch.float64, 1e-12), (torch.float32, 2e-6)):
            direct = DirectTorchSemanticLenia(PARAMS, dtype, torch.device("cpu"))
            self.assertLessEqual(abs(direct.kernel_sum() - 1.0), tolerance)

    def test_condition_outputs_are_bounded(self) -> None:
        model = DirectTorchSemanticLenia(PARAMS, torch.float64, torch.device("cpu"))
        state = torch.rand((3, 3, 32, 32), dtype=torch.float64)
        result = model.step(state, torch.tensor([0, 1, 2], dtype=torch.int64))
        self.assertTrue(bool(torch.all(torch.isfinite(result))))
        self.assertGreaterEqual(float(result.min()), 0.0)
        self.assertLessEqual(float(result.max()), 1.0)

    def test_block_features_shape(self) -> None:
        state = torch.zeros((5, 3, 32, 32), dtype=torch.float64)
        self.assertEqual(tuple(block_features_batch(state).shape), (5, 192))


if __name__ == "__main__":
    unittest.main()
