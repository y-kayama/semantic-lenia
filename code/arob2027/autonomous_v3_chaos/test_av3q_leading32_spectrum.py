import unittest
import torch
from run_av3q_leading32_spectrum import oracle

class Leading32Tests(unittest.TestCase):
    def test_cpu_oracle(self):
        result=oracle(torch.device("cpu"))
        self.assertTrue(result["passed"],result)
        self.assertLessEqual(result["orthogonality_error"],1e-11)

if __name__=="__main__": unittest.main()
