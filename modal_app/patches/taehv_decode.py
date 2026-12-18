"""Optional TAEHV (TAEW2.2) streaming decoder for the Cosmos3 Sim pipelines.

Enabled when COSMOS_TAEHV_CKPT points at a taew2_2*.safetensors file. The
diffusion latents go in as-is (TAEHV works in the model's latent space, no
latents_mean/std), and StreamingTAEHV's startup trim reproduces the Wan causal
VAE frame count: 1 frame for the first latent, 4 for each later one.

TAEHV: https://github.com/madebyollin/taehv (MIT).
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _load(device_str: str):
    ckpt = os.environ.get("COSMOS_TAEHV_CKPT")
    if not ckpt:
        return None
    from .taehv import TAEHV  # vendored next to this file

    model = TAEHV(checkpoint_path=ckpt).to(device=torch.device(device_str), dtype=torch.float16).eval()
    model.requires_grad_(False)
    return model


def enabled() -> bool:
    return bool(os.environ.get("COSMOS_TAEHV_CKPT"))


@torch.no_grad()
def decode(state, latents: torch.Tensor) -> torch.Tensor:
    """Decode [1, C, T, H, W] model-space latents -> [1, 3, T', H', W'] in [-1, 1]."""
    from .taehv import StreamingTAEHV

    model = _load(str(latents.device))
    cache = state.vae_decoder_feat_cache
    if not state.vae_decoder_initialized or not cache or not isinstance(cache[0], StreamingTAEHV):
        stream = StreamingTAEHV(model)
    else:
        stream = cache[0]
    x = latents.to(dtype=next(model.parameters()).dtype).permute(0, 2, 1, 3, 4).contiguous()  # NTCHW
    frames = []
    frame = stream.decode(x)
    while frame is not None:
        frames.append(frame)
        frame = stream.decode()
    state.record_incremental_decode(input_frames=int(latents.shape[2]), feature_cache=[stream])
    video = torch.cat(frames, dim=1).permute(0, 2, 1, 3, 4)  # N C T H W in [0, 1]
    return (video * 2 - 1).to(dtype=latents.dtype)
