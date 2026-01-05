import torch
from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.optests import opcheck
import unittest
import extension_cpp
from torch import Tensor
from typing import Tuple
import torch.nn.functional as F
import torch.nn as nn


def reference_muladd(a, b, c):
    return a * b + c


class TestMyMulAdd(TestCase):
    def sample_inputs(self, device, *, requires_grad=False):
        def make_tensor(*size):
            return torch.randn(size, device=device, requires_grad=requires_grad)

        def make_nondiff_tensor(*size):
            return torch.randn(size, device=device, requires_grad=False)

        return [
            [make_tensor(3), make_tensor(3), 1], # 1차원 텐서 (크기 3)
            [make_tensor(20), make_tensor(20), 3.14], # 1차원 텐서 (크기 20)
            [make_tensor(20), make_nondiff_tensor(20), -123], # 미분 필요 없는 텐서 섞기
            [make_nondiff_tensor(2, 3), make_tensor(2, 3), -0.3], # 2차원 텐서 (2 X 3 행렬)
        ]

    # 정확도 비교
    def _test_correctness(self, device):
        samples = self.sample_inputs(device)
        for args in samples:
            result = extension_cpp.ops.mymuladd(*args) # extension_cpp mymuladd 결과
            expected = reference_muladd(*args) # python 결과
            torch.testing.assert_close(result, expected) # torch 로 둘이 '거의' 같은지 비교

    def test_correctness_cpu(self):
        self._test_correctness("cpu")

    # def _opcheck(self, device):
    #     # Use opcheck to check for incorrect usage of operator registration APIs
    #     samples = self.sample_inputs(device, requires_grad=True)
    #     samples.extend(self.sample_inputs(device, requires_grad=False))
    #     for args in samples:
    #         opcheck(torch.ops.extension_cpp.myadd_out.default, args)

    # def test_opcheck_cpu(self):
    #     self._opcheck("cpu")

if __name__ == "__main__":
    # test_ 로 시작하는 함수들 실행
    unittest.main()
