"""Speed and look of a small upscaler on generated 960x544 frames.

    modal run modal_app/upscale_bench.py --video results/sweep/<run>/<variant>_run0.mp4

realesr-general-x4v3 (Real-ESRGAN, BSD-3-Clause): 32 convolutions at input
size, then a pixel shuffle. Its 4x output is reduced to 2x (1920x1088).
Writes a side-by-side of crops next to plain Lanczos.
"""

from pathlib import Path

import modal

URL = "https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-general-x4v3.pth"
image = (
    modal.Image.from_registry("vllm/vllm-omni:cosmos3").entrypoint([])
    .run_commands(f"mkdir -p /sr && curl -fsSL -o /sr/general.pth {URL} && ls -la /sr")
)
app = modal.App("cosmos3-upscale-bench")
VOL = modal.Volume.from_name("cosmos3-hf-cache")


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/hf": VOL}, timeout=1200, cpu=8, memory=32768)
def bench(video: str, frames: str) -> bytes:
    import io
    import time

    import av
    import numpy as np
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torch import nn

    state = torch.load("/sr/general.pth", map_location="cpu", weights_only=True)
    state = state.get("params", state)
    body = []
    ids = sorted({int(k.split(".")[1]) for k in state})
    for i in ids:
        w = state[f"body.{i}.weight"]
        body.append(nn.Conv2d(w.shape[1], w.shape[0], 3, 1, 1) if w.ndim == 4 else nn.PReLU(w.numel()))
    net = nn.Sequential(*body)
    net.load_state_dict({k.removeprefix("body."): v for k, v in state.items()})
    net = net.cuda().half().eval().to(memory_format=torch.channels_last)
    print("layers", len(body), "params", sum(p.numel() for p in net.parameters()))

    @torch.inference_mode()
    def up(x):  # [N, 3, H, W] in 0..1 -> 2x
        y = F.pixel_shuffle(net(x), 4) + F.interpolate(x, scale_factor=4, mode="nearest")
        return F.avg_pool2d(y, 2).clamp(0, 1)

    want = [int(f) for f in frames.split(",")]
    picked = []
    with av.open(f"/hf/{video}") as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in want:
                picked.append(f.to_ndarray(format="rgb24"))
            if i >= max(want):
                break
    x = torch.from_numpy(np.stack(picked[:4])).cuda().permute(0, 3, 1, 2).half().div(255).to(memory_format=torch.channels_last)
    for name, fn in (("eager", up), ("compiled", torch.compile(up))):
        for _ in range(8):
            fn(x)
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(30):
            fn(x)
        torch.cuda.synchronize()
        print(f"{name}: {1000 * (time.perf_counter() - t) / 30:.1f} ms per chunk of {len(x)} frames, {tuple(x.shape)}", flush=True)
    out = (up(x).float() * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    rows = []
    for img, sharp in zip(picked, out):
        h, w = img.shape[:2]
        plain = np.asarray(Image.fromarray(img).resize((2 * w, 2 * h), Image.LANCZOS))
        y, z = h // 2, w
        rows.append(np.hstack([a[y : y + 440, z : z + 780] for a in (plain, sharp)]))
    buf = io.BytesIO()
    Image.fromarray(np.vstack(rows)).save(buf, "JPEG", quality=93)
    return buf.getvalue()


@app.local_entrypoint()
def main(video: str, frames: str = "300,700,1100,1500", out: str = "upscale.jpg"):
    Path(out).write_bytes(bench.remote(video, frames))
    print("wrote", out)
