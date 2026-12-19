"""Time and record live sessions of the demo's setup at 40 frames a second (results/release/live.json).

    modal run modal_app/live_sessions.py::controls                                        # CPU: the scripted drive at 40 Hz
    modal run modal_app/live_sessions.py::record --jobs results/release/jobs.json         # one RTX PRO 6000

One server, many live sessions. Control frames go in at a real 40 Hz over a local
socket and every returned frame is timed (same path as cosmos_bench.py::live);
the model's frames and the control frames are saved separately, nearly lossless.
"""
import functools
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

from cosmos_bench import HF, MODELS, VOL, _resolve_variant, _snapshot, _transfer_requests, _wait_ready, _write_deploy, patched_image

VARIANT = "fp8c_vae+taes+tenc+mc+fuse+tile+flash+split+t2a+w10+s4"  # demo.py's setup
RATE = 40
OUT = Path(HF) / "results" / "live_sessions"
WEB = Path(__file__).parent.parent / "web"
STREET = ("The camera is mounted behind the windshield and moves smoothly forward along a wide asphalt street with white lane markings. "
          "Tall brick, concrete and glass buildings with rows of windows and ground-floor shops line both sides. Green leafy trees and street lamps "
          "stand along the sidewalks, parked cars line the kerb, and oncoming cars pass on the left. ")
END = "Photorealistic, sharp detail, natural colours, realistic materials, stable camera."
LOOKS = {  # word for word from web/demo.js
    "afternoon": "Dashcam video from a car driving through a modern city on a clear late afternoon. " + STREET + "Warm low sunlight casts long shadows across the road and reflects off windows and car paint. " + END,
    "rain": "Dashcam video from a car driving through a modern city in heavy rain under dark grey clouds. " + STREET + "The wet asphalt mirrors headlights and shop signs, puddles line the kerb, and the light is flat and cool. " + END,
    "night": "Dashcam video from a car driving through a modern city at night. " + STREET + "Street lamps, lit windows, neon shop signs and headlights glow against a black sky and reflect off the dark road. " + END,
    "snow": "Dashcam video from a car driving through a modern city in winter. " + STREET + "Snow covers the sidewalks, parked cars and tree branches, the road is slushy with tyre tracks, and the sky is overcast and white. " + END,
}

app = modal.App("cosmos3-live-sessions")
web_image = (
    modal.Image.from_registry("mcr.microsoft.com/playwright/python:v1.49.0-noble")
    .pip_install("playwright==1.49.0", "av", "numpy", "pillow", "requests")
    .add_local_python_source("cosmos_bench")
    .add_local_dir(str(WEB), "/web")
)


@app.function(image=web_image, volumes={HF: VOL}, cpu=8, memory=8192, timeout=3000)
def render_kind(kind: str, frames: int) -> str:
    import base64
    import http.server
    import io

    import av
    import numpy as np
    from PIL import Image
    from playwright.sync_api import sync_playwright

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 8123), functools.partial(Quiet, directory="/web"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    d = OUT / "controls"
    d.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch(args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-unsafe-swiftshader", "--ignore-gpu-blocklist"])
        page = b.new_page(viewport={"width": 900, "height": 600})
        page.goto("http://127.0.0.1:8123/capture.html")
        page.wait_for_function("window.ready === true", timeout=60000)
        with av.open(str(d / f"drive_{kind}.mp4"), "w") as c:
            st = c.add_stream("libx264", rate=RATE)
            st.width, st.height, st.pix_fmt, st.options = 832, 480, "yuv420p", {"crf": "8"}
            for i in range(frames):  # capture.html steps 1/30 s per index
                png = base64.b64decode(page.evaluate("([i, k]) => window.frame(i, k)", [i * 30 / RATE, kind]))
                img = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
                for pkt in st.encode(av.VideoFrame.from_ndarray(img, format="rgb24")):
                    c.mux(pkt)
            for pkt in st.encode():
                c.mux(pkt)
        b.close()
    VOL.commit()
    return f"{kind}: {frames} frames"


@app.local_entrypoint()
def controls(frames: int = 641):
    for r in render_kind.starmap([("seg", frames), ("sim", frames)]):
        print(r)


@app.function(image=patched_image.add_local_python_source("cosmos_bench"), gpu="RTX-PRO-6000", volumes={HF: VOL},
              secrets=[modal.Secret.from_name("huggingface")], timeout=3600, cpu=16, memory=131072)
def sessions(jobs: list[dict]) -> list[dict]:
    """jobs: {name, case | control, kind, size, prompt?, seconds, seed?}"""
    import socket
    import statistics

    import av
    import numpy as np
    import requests

    VOL.reload()
    cfg = MODELS["transfer"]
    snap = _snapshot(cfg["repo"])
    stage, mc, extra_over, env = _resolve_variant(VARIANT)
    _write_deploy(Path("/tmp/deploy.yaml"), stage, mc)
    gpu = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip()
    proc = subprocess.Popen(
        ["vllm", "serve", cfg["repo"], "--omni", "--model-class-name", cfg["cls"],
         "--deploy-config", "/tmp/deploy.yaml", "--no-guardrails", "--port", "8000"],
        env=dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT="7200", COSMOS_LIVE_PORT="9100", **env))
    _wait_ready(proc, 8000)
    warmed, results = set(), []

    def run(job: dict) -> dict:
        w, h = map(int, job["size"].split("x"))
        if "control" in job:
            path, prompt = str(OUT / "controls" / job["control"]), job["prompt"]
        else:
            r = _transfer_requests(snap, [(job["case"], job["kind"], job["size"])])[0]
            path, prompt = r["control"], job.get("prompt") or r["prompt"]
        key = {"segmentation": "seg"}.get(job["kind"], job["kind"])

        def post(frames: int, tag: str):
            e = dict({"resolution": "480", key: {"control_path": path}}, **extra_over, session_id=tag, reset=True, close_session=True)
            form = {"model": cfg["repo"], "prompt": prompt, "size": job["size"], "num_frames": str(frames), "fps": "30",
                    "seed": str(job.get("seed", 2025)), "extra_params": json.dumps(e)}
            r = requests.post("http://127.0.0.1:8000/v1/videos/sync", data=form, timeout=7200)
            if not r.ok:
                print("request failed:", r.text[:600], flush=True)
            return r

        if (job["size"], key) not in warmed:
            for i in range(2):
                post(121, f"warm{job['name']}{i}").raise_for_status()
            warmed.add((job["size"], key))
        with av.open(path) as c:
            clip = [f.reformat(width=w, height=h, format="rgb24").to_ndarray() for f in c.decode(video=0)]
        loop = clip + clip[-2:0:-1]
        total = job["seconds"] * RATE // 4 * 4 + 1
        control = [loop[i % len(loop)] for i in range(total + 3)]
        srv = socket.create_server(("127.0.0.1", 9100))
        srv.settimeout(60)
        poster = threading.Thread(target=post, args=(total, job["name"]), daemon=True)
        poster.start()
        conn, _ = srv.accept()
        srv.close()
        conn.settimeout(60)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sent = [0.0] * len(control)

        def feed():
            t0 = time.perf_counter()
            for i, frame in enumerate(control):
                wait = t0 + i / RATE - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                sent[i] = time.perf_counter()
                try:
                    conn.sendall(memoryview(np.ascontiguousarray(frame)).cast("B"))
                except OSError:
                    return

        threading.Thread(target=feed, daemon=True).start()
        got, frames, n = [], [], h * w * 3
        for _ in range(total):
            buf = bytearray(n)
            view = memoryview(buf)
            while view:
                k = conn.recv_into(view)
                if k == 0:
                    raise RuntimeError("stream closed")
                view = view[k:]
            got.append(time.perf_counter())
            frames.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
        poster.join(120)
        conn.close()
        lat = [1000 * (b - a) for a, b in zip(sent, got)]
        half = lat[len(lat) // 2:]
        d = OUT / job["name"]
        d.mkdir(parents=True, exist_ok=True)
        for name, seq in (("out", frames), ("control", control[:total])):
            with av.open(str(d / f"{name}.mp4"), "w") as c:
                st = c.add_stream("libx264", rate=RATE)
                st.width, st.height, st.pix_fmt, st.options = w, h, "yuv420p", {"crf": "10", "preset": "medium"}
                for f in seq:
                    for pkt in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                        c.mux(pkt)
                for pkt in st.encode():
                    c.mux(pkt)
        res = {"name": job["name"], "variant": VARIANT, "gpu": gpu, "size": job["size"], "kind": job["kind"], "rate_in_hz": RATE, "frames": total,
               "prompt": prompt, "output_fps": round((total - 5) / (got[-1] - got[4]), 2),
               "latency_ms": {"median": round(statistics.median(half), 1), "p95": round(sorted(half)[int(.95 * len(half))], 1), "max": round(max(half), 1)},
               "arrival_s": [round(t - sent[0], 4) for t in got]}
        (d / "result.json").write_text(json.dumps(res))
        VOL.commit()
        print({k: v for k, v in res.items() if k not in ("arrival_s", "prompt")}, flush=True)
        return res

    try:
        for job in jobs:
            try:
                results.append(run(job))
            except Exception as exc:  # noqa: BLE001
                print(job["name"], "FAILED", repr(exc), flush=True)
                results.append({"name": job["name"], "error": repr(exc)})
                time.sleep(5)
    finally:
        proc.terminate()
    return results


@app.local_entrypoint()
def record(jobs: str):
    done = sessions.remote(json.loads(Path(jobs).read_text(encoding="utf-8")))
    print(json.dumps([{k: r.get(k) for k in ("name", "output_fps", "latency_ms", "error")} for r in done], indent=1))
