"""NVFP4 projections for the big pass (COSMOS_FP4=up,down,attn).

One-pass commits (merged_commit.py) run 3 frames of tokens through the model at
once. At that size vLLM's 4-bit kernels are up to twice as fast as the FP8 ones
(modal_app/gemm_bench.py). The last denoising step is a 1-frame pass (at most
920 tokens) and stays in FP8: the picture depends on it most.

Over a 40 s drive "down" stays as clean as FP8; "up" draws streaks on close
facades and "attn" drifts blue.

Both operands are W4A4 with a scale per 16 values. The weights are requantized
from the FP8 copy already on the GPU; activations are scaled per forward.
"""

from __future__ import annotations

import os

import torch
from torch import nn

PARTS = frozenset(x for x in os.environ.get("COSMOS_FP4", "").split(",") if x)
MIN_TOKENS = 1000  # a 3-frame pass has at least 1170
_MAX_E4M3, _MAX_E2M1 = 448.0, 6.0


def _global_scale(x: torch.Tensor) -> torch.Tensor:
    return (_MAX_E4M3 * _MAX_E2M1 / x.abs().amax().float().clamp_min(1e-6)).reshape(1)


@torch.library.custom_op("cosmos::fp4_linear", mutates_args=())
def fp4_linear(x: torch.Tensor, weight: torch.Tensor, weight_sf: torch.Tensor, weight_global: torch.Tensor) -> torch.Tensor:
    """x [M, K] BF16 times a packed NVFP4 weight [N, K / 2] -> [M, N] BF16."""
    from vllm import _custom_ops as ops

    x_global = _global_scale(x)
    x4, x_sf = ops.scaled_fp4_quant(x.contiguous(), x_global)
    return ops.cutlass_scaled_fp4_mm(x4, weight, x_sf, weight_sf, 1.0 / (x_global * weight_global), torch.bfloat16)


@fp4_linear.register_fake
def _(x, weight, weight_sf, weight_global):
    return x.new_empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16)


class Fp4Weight(nn.Module):
    """NVFP4 copy of FP8 weights [N, K] with a per-row scale [N, 1]."""

    def __init__(self, fp8_weight: torch.Tensor, scale: torch.Tensor):
        super().__init__()
        from vllm import _custom_ops as ops

        dense = (fp8_weight.float() * scale.float()).to(torch.bfloat16).contiguous()
        glob = _global_scale(dense)
        packed, sf = ops.scaled_fp4_quant(dense, glob)
        self.register_buffer("weight", packed, persistent=False)
        self.register_buffer("weight_sf", sf, persistent=False)
        self.register_buffer("weight_global", glob, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fp4_linear(x, self.weight, self.weight_sf, self.weight_global)


class Fp4Above(nn.Module):
    """A projection that runs in NVFP4 from MIN_TOKENS up and as `layer` below."""

    def __init__(self, layer, source):
        super().__init__()
        self.layer = layer
        self.fp4 = Fp4Weight(source.weight.data.t(), source.weight_scale.data.reshape(1, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.reshape(-1, x.shape[-1])
        if x2.shape[0] < MIN_TOKENS:
            return self.layer(x)
        return self.fp4(x2).view(*x.shape[:-1], -1)
