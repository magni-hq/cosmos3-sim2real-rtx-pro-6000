"""Optional TAEHV (TAEW2.2) encoder for the control video (COSMOS_TAEHV_ENC_CKPT).

Frames are end-padded to a multiple of 4, which is the alignment TAEHV was
trained on and the one that matches Wan2.2 (see modal_app/encoder_check.py).
Latent t therefore covers pixel frames 4t..4t+3, where the causal Wan VAE covers
4t-3..4t: a live pipeline using it needs 3 extra frames of lookahead.
"""

from __future__ import annotations

import os
from functools import lru_cache

import torch


def enabled() -> bool:
    return bool(os.environ.get("COSMOS_TAEHV_ENC_CKPT"))


@lru_cache(maxsize=1)
def _load(device_str: str):
    from .taehv import TAEHV

    model = TAEHV(checkpoint_path=os.environ["COSMOS_TAEHV_ENC_CKPT"])
    return model.to(device=torch.device(device_str), dtype=torch.float16).eval().requires_grad_(False)


@torch.no_grad()
def encode(video: torch.Tensor, *, device, dtype) -> torch.Tensor:
    """[1, 3, T, H, W] in [-1, 1] -> normalized latents [1, 48, (T-1)//4+1, H/16, W/16]."""
    model = _load(str(device))
    x = video.to(device=device, dtype=torch.float16).add(1).div(2).permute(0, 2, 1, 3, 4)
    return model.encode_video(x, show_progress_bar=False).permute(0, 2, 1, 3, 4).to(dtype)


class ChunkEncoder:
    """Streaming encode, 4 frames -> 1 latent per call. Equals `encode` on the whole
    clip, but runs the frames as one batch and carries each MemBlock's last input."""

    def __init__(self, device):
        self.model = _load(str(device))
        self.memory: dict = {}

    @torch.no_grad()
    def __call__(self, frames: torch.Tensor) -> torch.Tensor:
        """[4, 3, H, W] in [0, 1] -> [1, 48, H/16, W/16]."""
        from .taehv import MemBlock

        x = self.model.preprocess_input_frames(frames[None])[0]
        for i, layer in enumerate(self.model.encoder):
            if isinstance(layer, MemBlock):
                last = self.memory.get(i)
                past = torch.cat((torch.zeros_like(x[:1]) if last is None else last, x[:-1]))
                self.memory[i] = x[-1:].clone()
                x = layer(x, past)
            else:
                x = layer(x)  # TPool folds consecutive frames itself
        return x
