from __future__ import annotations

import unittest

import torch

from run_av3n3_clip_aware_precision_confirmation import EPSILON, clip_aware_partner


class ClipAwarePerturbationTests(unittest.TestCase):
    def test_exact_rms_with_boundary_clipping(self) -> None:
        for dtype in (torch.float64, torch.float32):
            primary = torch.zeros((3, 3, 32, 32), dtype=dtype)
            primary[0] = 1.0
            primary[1] = 0.5
            direction = torch.randn_like(primary)
            partner, realized, active = clip_aware_partner(primary, direction, EPSILON)
            ratio = realized / EPSILON
            self.assertTrue(bool(torch.all(active)))
            self.assertTrue(bool(torch.all(ratio >= 0.995)))
            self.assertTrue(bool(torch.all(ratio <= 1.005)))
            self.assertGreaterEqual(float(partner.min()), 0.0)
            self.assertLessEqual(float(partner.max()), 1.0)

    def test_zero_direction_is_inactive(self) -> None:
        primary = torch.full((2, 3, 32, 32), 0.5, dtype=torch.float64)
        direction = torch.zeros_like(primary)
        partner, realized, active = clip_aware_partner(primary, direction, EPSILON)
        self.assertTrue(bool(torch.all(partner == primary)))
        self.assertTrue(bool(torch.all(realized == 0)))
        self.assertFalse(bool(torch.any(active)))


if __name__ == "__main__":
    unittest.main()
