"""Grouped-query attention on PyTorch's flash kernel (COSMOS_FLASH_GQA=1).

At 390-400 query tokens the flash kernel beats the cuDNN one by 15-19%
(modal_app/attn_bench.py), but it needs equal Q and K/V head counts. Copying the
K/V heads would cancel the gain, so each K/V group becomes a batch entry and is
broadcast (stride 0) over its query heads.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

ENABLED = os.environ.get("COSMOS_FLASH_GQA") == "1"
# COSMOS_FA2_SPLITS=N: vLLM's FlashAttention 2 with each query block's keys split
# over N work units (PyTorch's kernel behaves like 3). Native GQA, no expand.
SPLITS = int(os.environ.get("COSMOS_FA2_SPLITS", "0"))


@torch.library.custom_op("cosmos::fa2_split", mutates_args=())
def fa2_split(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, splits: int) -> torch.Tensor:
    import vllm.vllm_flash_attn  # noqa: F401  registers _vllm_fa2_C

    return torch.ops._vllm_fa2_C.fwd_kvcache(
        q, k, v, None, None, None, None, None, None, None, None, None, None,
        q.shape[-1] ** -0.5, False, -1, -1, 0.0, False, splits)[0]


@fa2_split.register_fake
def _(q, k, v, splits):
    return torch.empty_like(q)


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q [1, M, H, D], k/v [1, N, G, D] with G dividing H -> [1, M, H, D]."""
    if SPLITS:
        return fa2_split(q, k, v, SPLITS)
    _, m, heads, dim = q.shape
    _, n, groups, _ = k.shape
    per = heads // groups
    q = q.reshape(m, groups, per, dim).permute(1, 2, 0, 3)
    k, v = (t[0].transpose(0, 1).unsqueeze(1).expand(groups, per, n, dim) for t in (k, v))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v)
    return out.permute(2, 0, 1, 3).reshape(1, m, heads, dim)
