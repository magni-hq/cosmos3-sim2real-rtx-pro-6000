"""Fuse FP8 projections that share an input (COSMOS_FUSE_GEMM=1).

Each DiT layer runs to_q, to_k, to_v on one tensor and gate_proj, up_proj on
another. At 390-400 tokens each of those GEMMs leaves most SMs idle, so K and V
cost as much as a 4x wider one. Concatenating the weights along the output runs
one GEMM instead. The quantization is unchanged: the activation scale is per
token and depends only on the shared input, and each projection keeps its own
weight scale as a per-column scale.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch import nn

from . import fp4_gemm, tiled_gemm


class FusedFp8Linear(nn.Module):
    def __init__(self, layers, tile_n: int, fp4: bool = False):
        super().__init__()
        self.tile_n = tile_n if tiled_gemm.enabled() else 0
        self.widths = [layer.weight.shape[1] for layer in layers]  # weights are column-major [K, N]
        self.quant_fp8 = layers[0].quant_method.fp8_linear.quant_fp8
        weight = torch.cat([layer.weight.data.t().contiguous() for layer in layers], dim=0)
        scale = torch.cat(
            [layer.weight_scale.data.reshape(1).expand(n) for layer, n in zip(layers, self.widths)]
        ).reshape(-1, 1).contiguous()
        self.register_buffer("weight", weight.t(), persistent=False)
        self.register_buffer("weight_scale", scale, persistent=False)
        self.fp4 = fp4_gemm.Fp4Weight(weight, scale) if fp4 else None
        start = 0
        for layer, n in zip(layers, self.widths):  # share storage, so nothing is held twice
            layer.weight.data = weight[start : start + n].t()
            start += n

    def forward(self, x: torch.Tensor):
        from vllm import _custom_ops as ops

        x2 = x.view(-1, x.shape[-1])
        if self.fp4 is not None and x2.shape[0] >= fp4_gemm.MIN_TOKENS:
            return self.fp4(x2).view(*x.shape[:-1], -1).split(self.widths, dim=-1)
        x_q, x_s = self.quant_fp8(x2, None, None)
        if self.tile_n and x_q.shape[0] <= tiled_gemm.MAX_TOKENS:
            raw = tiled_gemm.fp8_gemm(x_q, self.weight.t(), self.tile_n)
            out = (raw.float() * x_s * self.weight_scale.t()).to(x.dtype)
            return out.view(*x.shape[:-1], -1).split(self.widths, dim=-1)
        out = ops.cutlass_scaled_mm(x_q, self.weight, scale_a=x_s, scale_b=self.weight_scale, out_dtype=x.dtype)
        return out.view(*x.shape[:-1], -1).split(self.widths, dim=-1)


class SplitFp8Linear(nn.Module):
    """A single FP8 projection that uses the K-split kernel above MAX_TOKENS."""

    def __init__(self, layer, splits: int = 4):
        super().__init__()
        self.layer, self.splits = layer, splits
        self.quant_fp8 = layer.quant_method.fp8_linear.quant_fp8

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x2 = x.view(-1, x.shape[-1])
        if x2.shape[0] <= tiled_gemm.MAX_TOKENS:
            return self.layer(x)
        x_q, x_s = self.quant_fp8(x2, None, None)
        parts = tiled_gemm.fp8_gemm_ksplit(x_q, self.layer.weight.t(), self.splits)
        return (parts.float().sum(0) * x_s * self.layer.weight_scale).to(x.dtype).view(*x.shape[:-1], -1)


class FusedGatedMLP(nn.Module):
    def __init__(self, mlp):
        super().__init__()
        self.gate_up = FusedFp8Linear([mlp.gate_proj, mlp.up_proj], tile_n=192, fp4="up" in fp4_gemm.PARTS)
        split = os.environ.get("COSMOS_SPLIT_DOWN") == "1"
        self.down_proj = SplitFp8Linear(mlp.down_proj) if split else mlp.down_proj
        if "down" in fp4_gemm.PARTS:
            self.down_proj = fp4_gemm.Fp4Above(self.down_proj, mlp.down_proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.gate_up(x)
        return self.down_proj(F.silu(gate) * up)


def enabled() -> bool:
    return os.environ.get("COSMOS_FUSE_GEMM") == "1"


@torch.no_grad()
def prepare(transformer) -> None:
    """Fuse every generator layer once, after online quantization has run."""
    if not enabled() or getattr(transformer, "_gemm_fused", False):
        return
    for layer in transformer.gen_layers:
        attn = layer.cross_attention
        parts = [attn.to_q, attn.to_k, attn.to_v, layer.mlp.gate_proj, layer.mlp.up_proj]
        if any(p.weight.dtype != torch.float8_e4m3fn or p.weight_scale.numel() != 1 for p in parts):
            raise ValueError("COSMOS_FUSE_GEMM needs per-tensor FP8 weights")
        attn.fused_qkv = FusedFp8Linear(parts[:3], tile_n=256, fp4="attn" in fp4_gemm.PARTS)
        if "attn" in fp4_gemm.PARTS:
            attn.to_out = fp4_gemm.Fp4Above(attn.to_out, attn.to_out)
        layer.mlp = FusedGatedMLP(layer.mlp)
    transformer._gemm_fused = True
