"""Compare the TAEHV (TAEW2.2) encoder with the Wan2.2 VAE on a real control clip.

    modal run modal_app/encoder_check.py

Reports latent error for each temporal alignment, plus encode time per latent.
"""

import json
import time
from pathlib import Path

import modal

HERE = Path(__file__).parent
SHA = "9055eee0391548d1787938d040a161cbe396bf98"
BASE = f"https://raw.githubusercontent.com/madebyollin/taehv/{SHA}/safetensors"
image = (
    modal.Image.from_registry("vllm/vllm-omni:cosmos3")
    .entrypoint([])
    .env({"HF_HOME": "/hf"})
    .run_commands(
        "mkdir -p /taehv",
        f"curl -fsSL -o /taehv/taew2_2.safetensors {BASE}/taew2_2.safetensors",
        f"curl -fsSL -o /taehv/taew2_2_super.safetensors {BASE}/taew2_2_super.safetensors",
    )
    .add_local_file(str(HERE / "patches" / "taehv.py"), "/taehv/taehv.py")
)
app = modal.App("cosmos3-encoder-check")
VOL = modal.Volume.from_name("cosmos3-hf-cache")


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/hf": VOL}, timeout=1200)
def check() -> dict:
    import sys

    sys.path.insert(0, "/taehv")
    import av
    import torch
    import torch.nn.functional as F
    from diffusers import AutoencoderKLWan
    from taehv import TAEHV

    snap = next(Path("/hf/hub").glob("models--nvidia--Cosmos3-Nano-Sim-Transfer/snapshots/*"))
    mp4s = sorted(str(p.relative_to(snap)) for p in snap.rglob("*.mp4"))
    print(mp4s)
    vae = AutoencoderKLWan.from_pretrained(snap / "vae", torch_dtype=torch.bfloat16).cuda().eval()
    mean = torch.tensor(vae.config.latents_mean, device="cuda").view(1, -1, 1, 1, 1)
    std = torch.tensor(vae.config.latents_std, device="cuda").view(1, -1, 1, 1, 1)
    out = {}
    for clip in [m for m in mp4s if "example2" in m]:
        with av.open(str(snap / clip)) as c:
            raw = [f.to_ndarray(format="rgb24") for _, f in zip(range(61), c.decode(video=0))]
        x = torch.stack([torch.from_numpy(f) for f in raw]).cuda().permute(0, 3, 1, 2).float() / 255  # TCHW
        x = F.interpolate(x, size=(480, 832), mode="bilinear", antialias=True)
        n = (x.shape[0] - 1) // 4 * 4 + 1
        x = x[:n]
        with torch.no_grad():
            z = vae.encode((x * 2 - 1).permute(1, 0, 2, 3)[None].bfloat16()).latent_dist.mode().float()
        ref = (z - mean) / std
        res = {}
        for ck in ("taew2_2", "taew2_2_super"):
            m = TAEHV(checkpoint_path=f"/taehv/{ck}.safetensors").cuda().half().eval()
            y = x.half()[None]
            views = {"pad_end": torch.cat([y, y[:, -1:].expand(-1, 3, -1, -1, -1)], 1),
                     "pad_front": torch.cat([y[:, :1].expand(-1, 3, -1, -1, -1), y], 1)}
            for name, v in views.items():
                with torch.no_grad():
                    m.encode_video(v, show_progress_bar=False)
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    q = m.encode_video(v, show_progress_bar=False)
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t
                q = q.permute(0, 2, 1, 3, 4).float()
                res[f"{ck}:{name}"] = dict(
                    rel_mse=((q - ref).pow(2).mean() / ref.pow(2).mean()).item(),
                    cos=F.cosine_similarity(q.flatten(), ref.flatten(), dim=0).item(),
                    first_rel_mse=((q - ref)[:, :, 0].pow(2).mean() / ref[:, :, 0].pow(2).mean()).item(),
                    ms_per_latent=1000 * dt / q.shape[2],
                )
        out[clip] = res
    return out


@app.local_entrypoint()
def main():
    print(json.dumps(check.remote(), indent=1))
