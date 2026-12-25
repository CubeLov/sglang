"""Small-batch GGUF projections using INT8 tensor cores."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from gguf import GGML_QUANT_SIZES
from gguf import GGMLQuantizationType as Q

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    from tvm_ffi.module import Module

FORMATS = (Q.Q8_0, Q.Q3_K, Q.Q4_K, Q.Q5_K, Q.Q6_K, Q.IQ3_S, Q.IQ4_NL, Q.IQ4_XS)


def can_use_gguf_mmq_few(
    x: torch.Tensor, weight: torch.Tensor, quant_type: int
) -> bool:
    """Keep the original dispatcher for untested devices and small output widths."""
    if not (
        x.ndim == weight.ndim == 2
        and 2 <= x.shape[0] <= 24
        and x.dtype == torch.bfloat16
        and quant_type in FORMATS
        # MMVQ wins for two-row IQ3_S projections at small output widths.
        and (quant_type != Q.IQ3_S or x.shape[0] >= 3)
        and 1024 <= weight.shape[0] <= 2**31 - 33
        and 2048 <= x.shape[1] <= 65535 * 512
        and x.shape[1] % 512 == 0
        and weight.dtype == torch.uint8
        and x.is_cuda
        and x.device == weight.device
        and x.is_contiguous()
        and weight.is_contiguous()
        and not torch.compiler.is_compiling()
        and current_arch().is_sm(9, 0)
        and x.get_device() == torch.cuda.current_device()
    ):
        return False
    # cp.async rounds each end of a stage to a 16-byte boundary.
    block, size = GGML_QUANT_SIZES[quant_type]
    return (
        weight.shape[1] == x.shape[1] // block * size
        and weight.numel() % 16 == 0
        and weight.data_ptr() % 16 == 0
    )


@cache_once
def _jit_gguf_mmq_few_module(quant_type: int) -> Module:
    if quant_type not in FORMATS:
        raise ValueError(f"Unsupported MMQ-Few quantization type: {quant_type}")
    # Build all row counts together so new graph sizes reuse the same module.
    variants = [(1, 1), (2, 1), (3, 1)]
    if quant_type not in (Q.Q6_K, Q.Q8_0):
        variants.append((2, 2))
    return load_jit(
        "gguf_mmq_few",
        str(quant_type),
        cuda_files=["gemm/gguf_mmq_few.cuh"],
        cuda_wrappers=[
            (f"project_{g}_{t}", f"gguf_mmq_few<{quant_type}, {g}, {t}>")
            for g, t in variants
        ],
        extra_cuda_cflags=["--use_fast_math"],
    )


@debug_kernel_api
def gguf_mmq_few(
    x: torch.Tensor, weight: torch.Tensor, quant_type: int
) -> torch.Tensor:
    """Multiply 2–24 contiguous BF16 rows by packed uint8 GGUF weights on SM90."""
    if not current_arch().is_sm(9, 0):
        raise RuntimeError("GGUF MMQ-Few requires SM90")
    m, k = x.shape
    n = weight.shape[0]
    groups = (m + 7) // 8
    if not 2 <= m <= 24:
        raise ValueError(f"Expected 2 to 24 rows, got {m}")
    module = _jit_gguf_mmq_few_module(int(quant_type))
    # Two 32-row CTAs per SM only fit for the smaller formats.
    tall = (
        groups == 2
        and quant_type not in (Q.Q6_K, Q.Q8_0)
        and n >= 32 * current_arch().num_sms
    )
    project = getattr(module, f"project_{groups}_{2 if tall else 1}")
    out = x.new_empty((m, n))
    # Per group of eight rows, each 256 values use 2048 code bytes and 256 scale bytes.
    scratch = x.new_empty((k // 256 * groups * 576,), dtype=torch.int32)
    project(x, weight, out, scratch)
    return out
