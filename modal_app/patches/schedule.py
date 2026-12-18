"""Shorter denoising schedules for the distilled sampler (COSMOS_T_LIST=a,b,c).

The checkpoint samples at 1, 15/16, 5/6, 5/8: every step predicts the clean
latent and re-noises it to the next level, so a subset is still a valid chain,
just not the one it was distilled for. The first COSMOS_T_FULL_FRAMES latent
frames keep the full schedule; the pinned frames every later one sees are among
them.
"""

from __future__ import annotations

import os

_SHORT = tuple(float(x) for x in os.environ.get("COSMOS_T_LIST", "").split(",") if x)
_FULL_FRAMES = int(os.environ.get("COSMOS_T_FULL_FRAMES", "4"))


def sigmas(full, chunk_start: int) -> list[float]:
    return list(_SHORT) if _SHORT and chunk_start >= _FULL_FRAMES else list(full)
