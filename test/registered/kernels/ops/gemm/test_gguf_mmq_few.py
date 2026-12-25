"""Check GGUF decode, Q8_1 offsets and partial MMA tiles against independent FP32 math."""

import unittest

import gguf
import torch
from gguf import GGMLQuantizationType as Q

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.gguf_mmq_few import gguf_mmq_few
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.gguf import packed_weight

register_cuda_ci(est_time=100, stage="base-b-kernel-unit", runner_config="1-gpu-large")


@unittest.skipUnless(
    torch.cuda.is_available() and current_arch().is_sm(9, 0), "SM90 required"
)
class TestGGUFMMQFew(unittest.TestCase):
    @torch.inference_mode()
    def test_projection(self):
        generator = torch.Generator().manual_seed(31533)
        for q in (Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.Q8_0, Q.IQ3_S, Q.IQ4_NL, Q.IQ4_XS):
            # Include a partial final tile and a K split unevenly across warps.
            for n, k, sizes in (
                (132, 2560, (2, 8, 9, 16, 17, 24)),
                (4128, 2048, (13,)),
            ):
                raw = packed_weight(q, n, k, seed=42)
                weight = torch.from_numpy(raw).cuda()
                x = torch.randn(24, k, dtype=torch.bfloat16, generator=generator)
                x[0].zero_()
                x[1, :32].zero_()
                reference = x.float() @ torch.from_numpy(gguf.dequantize(raw, q)).T
                for m in sizes:
                    with self.subTest(q=q.name, n=n, k=k, m=m):
                        y = gguf_mmq_few(x[:m].cuda(), weight, q)
                        self.assertEqual(y.dtype, x.dtype)
                        self.assertEqual(y.shape, (m, n))
                        self.assertEqual(y[0].count_nonzero().item(), 0)
                        delta = (y[1:].float().cpu() - reference[1:m]).norm(dim=1)
                        self.assertLess(
                            (delta / reference[1:m].norm(dim=1)).max().item(), 0.02
                        )


if __name__ == "__main__":
    unittest.main()
