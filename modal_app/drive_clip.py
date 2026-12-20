"""Render the scripted drive through web/city.js into control clips on the volume.

    modal run modal_app/drive_clip.py [--frames 241] [--size 1280x720 --name drive720 --kinds segmentation --fps 40]

Writes controls/drive/drive_{depth,segmentation,sim}.mp4 and prompt.txt, which
cosmos_bench.py accepts as `--case drive:depth:832x480`. CPU only.

`--clips clips.json` renders several at once: a list of {name, prompt, look or
palette, plan, detail, cars}, where plan is a steered drive, [[second, throttle, steer], ...].
"""

from pathlib import Path

import modal

WEB = Path(__file__).parent.parent / "web"
image = (
    modal.Image.from_registry("mcr.microsoft.com/playwright/python:v1.49.0-noble")
    .pip_install("playwright==1.49.0", "av", "numpy", "pillow")
    .add_local_dir(str(WEB), "/web")
)
app = modal.App("cosmos3-drive-clip")
VOL = modal.Volume.from_name("cosmos3-hf-cache")
PROMPT = (
    "Smooth forward tracking shot through a modern city on a clear late afternoon, filmed above the road at eye level. The "
    "camera glides along a wide asphalt street with white lane markings. Tall brick, concrete and "
    "glass buildings with rows of windows and ground-floor shops line both sides. Green leafy trees and street lamps stand "
    "along the sidewalks, parked cars line the kerb, and oncoming cars pass on the left. Warm low sunlight casts long "
    "shadows across the road and reflects off windows and car paint. The camera reaches an intersection and turns right onto "
    "another street. Photorealistic, sharp detail, natural colours, realistic materials, stable camera."
)


@app.function(image=image, volumes={"/hf": VOL}, cpu=8, memory=8192, timeout=7200)
def render(frames: int, prompt: str, size: str, name: str, kinds: str, fps: int, detail: str, extra: dict | None = None) -> bytes:
    import base64
    import functools
    import http.server
    import io
    import threading
    import urllib.parse

    import av
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8123), functools.partial(Quiet, directory="/web"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    w, h = map(int, size.split("x"))
    out = Path("/hf/controls") / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text(prompt)
    stills = []
    with sync_playwright() as p:
        browser = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": w + 80, "height": h + 120})
        page.on("console", lambda m: print("page:", m.text))
        page.on("pageerror", lambda e: print("page error:", e))
        page.goto("http://127.0.0.1:8123/capture.html?size=" + size + f"&fps={fps}&detail={detail}&" + urllib.parse.urlencode(extra or {}))
        page.wait_for_function("window.ready === true", timeout=60000)
        for kind, label in (("depth", "depth"), ("seg", "segmentation"), ("sim", "sim")):
            if label not in kinds.split(","):
                continue
            with av.open(str(out / f"{name}_{label}.mp4"), "w") as c:
                st = c.add_stream("libx264", rate=30)
                st.width, st.height, st.pix_fmt, st.options = w, h, "yuv420p", {"crf": "10"}
                for i in range(frames):
                    png = base64.b64decode(page.evaluate("([i, k]) => window.frame(i, k)", [i * 30 / fps, kind]))
                    img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
                    if i in (0, 100, 150, 200):
                        stills.append(img[::2, ::2])
                    for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                        c.mux(pkt)
                for pkt in st.encode():
                    c.mux(pkt)
            print(label, "done", flush=True)
        browser.close()
    VOL.commit()
    rows = [np.hstack(stills[k : k + 4]) for k in range(0, len(stills), 4)]
    buf = io.BytesIO()
    Image.fromarray(np.vstack(rows)).save(buf, "PNG")
    return buf.getvalue()


@app.local_entrypoint()
def main(frames: int = 241, size: str = "832x480", name: str = "drive", kinds: str = "depth,segmentation,sim", fps: int = 30, detail: str = "1,1", sheet: str = "drive_sheet.png", clips: str = ""):
    if clips:
        import json

        jobs = []
        for c in json.loads(Path(clips).read_text(encoding="utf-8")):
            extra = {k: v if isinstance(v, str) else json.dumps(v) for k, v in c.items() if k in ("look", "palette", "plan", "cars")}
            jobs.append((frames, c.get("prompt", PROMPT), size, c["name"], kinds, fps, c.get("detail", detail), extra))
        for job, _ in zip(jobs, render.starmap(jobs)):
            print("wrote", job[3])
        return
    Path(sheet).write_bytes(render.remote(frames, PROMPT, size, name, kinds, fps, detail))
    print("wrote", sheet)
