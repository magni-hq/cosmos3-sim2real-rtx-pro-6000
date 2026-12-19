"""Shorter denoising schedules for the distilled sampler (COSMOS_T_LIST=a,b,c).

The checkpoint samples at 1, 15/16, 5/6, 5/8: every step predicts the clean
latent and re-noises it to the next level, so a subset is still a valid chain,
just not the one it was distilled for. The first COSMOS_T_FULL_FRAMES latent
frames keep the full schedule; the pinned frames every later one sees are among
them.
"""

from __future__ import annotations

import os

import torch

_SHORT = tuple(float(x) for x in os.environ.get("COSMOS_T_LIST", "").split(",") if x)
_FULL_FRAMES = int(os.environ.get("COSMOS_T_FULL_FRAMES", "4"))


def sigmas(full, chunk_start: int) -> list[float]:
    return list(_SHORT) if _SHORT and chunk_start >= _FULL_FRAMES else list(full)


def start(pipe, noise: torch.Tensor, chunk_start: int) -> torch.Tensor:
    """The sampler's starting point: noise, or with a first level below 1 the
    previous clean latent re-noised to that level."""
    sigma = sigmas(pipe.manifest.t_list, chunk_start)[0]
    if sigma >= 1.0:
        return noise
    return ((1.0 - sigma) * pipe._last_clean.float() + sigma * noise.float()).to(noise.dtype)
