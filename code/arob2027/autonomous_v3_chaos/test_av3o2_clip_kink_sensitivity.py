import unittest

import torch


class ClipDirectionalConventionTests(unittest.TestCase):
    def test_directional_rule_at_lower_boundary(self) -> None:
        values = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
        actual = torch.clamp_min(values, 0.0)
        expected = torch.tensor([0.0, 0.0, 3.0], dtype=torch.float64)
        self.assertTrue(torch.equal(actual, expected))

    def test_directional_rule_at_upper_boundary(self) -> None:
        values = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
        actual = torch.clamp_max(values, 0.0)
        expected = torch.tensor([-2.0, 0.0, 0.0], dtype=torch.float64)
        self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
