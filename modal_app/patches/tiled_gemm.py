"""Custom-tile FP8 GEMMs for small token counts (COSMOS_FP8_TILES=1).

Loads kernels/fp8_gemm.cu builds from /opt/cosmos_kernels. The kernel returns
the unscaled BF16 product; the per-token and per-column scales are applied here,
which adds one BF16 rounding on top of the FP8 quantization error.
"""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache

import torch

MAX_TOKENS = 512  # above this vLLM's 128-row tiles win


def enabled() -> bool:
    return os.environ.get("COSMOS_FP8_TILES") == "1"


@lru_cache(maxsize=None)
def _kernel(tile_n: int):
    fn = ctypes.CDLL(f"/opt/cosmos_kernels/fp8_64x{tile_n}.so").fp8_gemm
    fn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
    return fn


@torch.library.custom_op("cosmos::fp8_gemm", mutates_args=())
def fp8_gemm(a: torch.Tensor, weight: torch.Tensor, tile_n: int) -> torch.Tensor:
    """a [M, K] x weight [N, K] (both packed row-major FP8) -> [M, N] BF16, unscaled."""
    if not (a.is_contiguous() and weight.is_contiguous()):
        raise ValueError("cosmos::fp8_gemm needs packed inputs")
    out = torch.empty((a.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=a.device)
    stream = torch.cuda.current_stream(a.device).cuda_stream
    rc = _kernel(tile_n)(
        out.data_ptr(), a.data_ptr(), weight.data_ptr(), a.shape[0], weight.shape[0], a.shape[1], 1.0, stream
    )
    if rc:
        raise RuntimeError(f"fp8_gemm failed with status {rc}")
    return out


@fp8_gemm.register_fake
def _(a, weight, tile_n):
    return a.new_empty((a.shape[0], weight.shape[0]), dtype=torch.bfloat16)
