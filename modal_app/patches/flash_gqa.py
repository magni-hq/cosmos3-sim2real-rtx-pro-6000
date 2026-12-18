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


def attend(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """q [1, M, H, D], k/v [1, N, G, D] with G dividing H -> [1, M, H, D]."""
    _, m, heads, dim = q.shape
    _, n, groups, _ = k.shape
    per = heads // groups
    q = q.reshape(m, groups, per, dim).permute(1, 2, 0, 3)
    k, v = (t[0].transpose(0, 1).unsqueeze(1).expand(groups, per, n, dim) for t in (k, v))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        out = F.scaled_dot_product_attention(q, k, v)
    return out.permute(2, 0, 1, 3).reshape(1, m, heads, dim)
