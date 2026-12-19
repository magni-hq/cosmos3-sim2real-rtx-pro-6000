"""Live browser demo: drive a simple city or warehouse, see it photoreal at 40 fps.

    cd modal_app && modal run demo.py

Prints a private link once the model is warm. The page, its scripts and the
socket go over a Modal tunnel straight to the container: the normal web gateway
relays each WebSocket message separately and cannot carry 80 a second. The link
holds a random key, and the container stops after IDLE_MINUTES without a visitor.
One visitor at a time.
"""

import asyncio
import json
import os
import secrets
import socket
import subprocess
import threading
import time
from pathlib import Path

import modal

from cosmos_bench import HF, MODELS, VOL, _bucket, _resolve_variant, _snapshot, _transfer_requests, _wait_ready, _write_deploy, patched_image

VARIANT = os.environ.get("COSMOS_DEMO_VARIANT", "fp8c_vae+taes+tenc+mc+fuse+tile+flash+split+one+f4d+t2a+w8+s4+pc1")
# The case must exist as a control clip for the warmup (drive_clip.py --size --name).
CASE, SIZE = os.environ.get("COSMOS_DEMO_CASE", "drive544:960x544").split(":")
DEPTH_CASE = "ware"  # the same, rendered with --scene warehouse --kinds depth
W, H = map(int, SIZE.split("x"))
MAX_SECONDS = 180
FPS = int(os.environ.get("COSMOS_DEMO_FPS", "40"))
LIVE_PORT = 9100
IDLE_MINUTES = 10
# Near the viewer: unpinned, a container once landed in Seoul and added 200 ms.
REGION = os.environ.get("COSMOS_DEMO_REGION", "us-east")

image = (
    patched_image.pip_install("fastapi", "websockets")
    .add_local_python_source("cosmos_bench")
    .add_local_dir(str(Path(__file__).parent.parent / "web"), "/web")
)
app = modal.App("cosmos3-live-demo")


class Demo:
    def start(self):
        self.cfg = MODELS["transfer"]
        snap = _snapshot(self.cfg["repo"])
        # Live sessions replace the clip, but the request must name one of the right kind.
        kinds = {"seg": (CASE, "segmentation", SIZE), "depth": (DEPTH_CASE, "depth", SIZE)}
        self.reqs = {key: _transfer_requests(snap, [case])[0] for key, case in kinds.items()}
        stage, mc, self.extra, env = _resolve_variant(VARIANT)
        _write_deploy(Path("/tmp/deploy.yaml"), stage, mc)
        self.proc = subprocess.Popen(
            ["vllm", "serve", self.cfg["repo"], "--omni", "--model-class-name", self.cfg["cls"],
             "--deploy-config", "/tmp/deploy.yaml", "--no-guardrails", "--port", "8000"],
            env=dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT="7200", COSMOS_LIVE_PORT=str(LIVE_PORT), **env),
        )
        _wait_ready(self.proc, 8000)
        for i in range(2):  # compile before anyone connects
            key = ("seg", "depth")[i]
            r = self.generate(self.reqs[key]["prompt"], key, 121, f"warm{i}")
            if not r.ok:
                raise RuntimeError(r.text[:500])
        self.busy = asyncio.Lock()
        self.last_seen = time.time()

    def stop(self):
        self.proc.terminate()

    def generate(self, prompt: str, control: str, frames: int, session: str):
        import requests

        extra = dict({"resolution": _bucket(SIZE), control: {"control_path": self.reqs[control]["control"]}}, **self.extra,
                     session_id=session, reset=True, close_session=True)
        form = {"model": self.cfg["repo"], "prompt": prompt, "size": SIZE, "num_frames": str(frames),
                "fps": "30", "seed": "2025", "extra_params": json.dumps(extra)}
        return requests.post("http://127.0.0.1:8000/v1/videos/sync", data=form, timeout=7200)

    def web(self, key: str):
        from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
        from fastapi.responses import FileResponse, HTMLResponse

        api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

        def allowed(params) -> bool:
            return secrets.compare_digest(params.get("k", "").encode(), key.encode())

        @api.get("/")
        def index(request: Request):
            if not allowed(request.query_params):
                raise HTTPException(403)
            page = Path("/web/index.html").read_text(encoding="utf-8")
            live = json.dumps({"W": W, "H": H, "FPS": FPS})
            return HTMLResponse(page.replace("<!--live-->", f"<script>window.LIVE = {live}</script>"))

        @api.get("/{name}.js")
        def script(name: str):
            if name not in ("demo", "city", "warehouse"):
                raise HTTPException(404)
            return FileResponse(f"/web/{name}.js", media_type="text/javascript", headers={"Cache-Control": "no-cache"})

        @api.websocket("/ws")
        async def ws(sock: WebSocket):
            if not allowed(sock.query_params):
                await sock.close(1008)
                return
            await sock.accept()
            try:
                hello = json.loads(await sock.receive_text())
                prompt, control = str(hello["prompt"])[:1500], hello.get("control")
                if control not in self.reqs:
                    await sock.close(1008)
                    return
                if self.busy.locked():
                    await sock.send_json({"type": "wait", "text": "Finishing the previous session…"})
                async with self.busy:
                    await self.relay(sock, prompt, control)
                    self.last_seen = time.time()
            except WebSocketDisconnect:
                pass

        return api

    async def relay(self, ws, prompt: str, control: str):
        """Frames in and out of the model for one visitor. Ends when they leave."""
        from fractions import Fraction

        import av
        import numpy as np
        from fastapi import WebSocketDisconnect

        loop = asyncio.get_running_loop()
        await ws.send_json({"type": "wait", "text": "Starting the scene…"})
        srv = socket.create_server(("127.0.0.1", LIVE_PORT))
        srv.setblocking(False)
        total = MAX_SECONDS * FPS // 4 * 4 + 1
        request = threading.Thread(target=self._quiet_generate, args=(prompt, control, total), daemon=True)
        request.start()
        try:
            conn, _ = await asyncio.wait_for(loop.sock_accept(srv), 60)
        except asyncio.TimeoutError:
            await ws.send_json({"type": "error", "text": "The model did not start. Try again."})
            return
        finally:
            srv.close()
        conn.setblocking(False)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        dec = av.CodecContext.create("h264", "r")
        dec.thread_count = 1  # frame threading would hold frames back
        dec.options = {"flags": "low_delay"}

        def decode(data: bytes) -> list:
            return [f.to_ndarray(format="rgb24") for f in dec.decode(av.Packet(data))]

        received = []  # arrival time of each control frame

        async def upstream():
            while True:
                data = await ws.receive_bytes()
                arrived = time.perf_counter()
                for frame in await asyncio.to_thread(decode, data):
                    received.append(arrived)
                    if frame.shape != (H, W, 3):
                        raise ValueError(f"expected {W}x{H} frames, got {frame.shape}")
                    await loop.sock_sendall(conn, memoryview(np.ascontiguousarray(frame)).cast("B"))

        enc = av.CodecContext.create("libx264", "w")
        enc.width, enc.height, enc.pix_fmt, enc.time_base = W, H, "yuv420p", Fraction(1, FPS)
        enc.framerate = Fraction(FPS, 1)
        enc.bit_rate, enc.gop_size, enc.max_b_frames = 8_000_000, 60, 0
        enc.options = {"preset": "veryfast", "tune": "zerolatency", "profile": "baseline", "level": "3.1",
                       "maxrate": "8M", "bufsize": "1M"}
        count = 0

        def encode(rgb) -> bytes:
            """One H.264 access unit per frame, after a key-frame flag byte and the
            milliseconds this frame spent on the server (2 bytes)."""
            nonlocal count
            frame = av.VideoFrame.from_ndarray(rgb, format="rgb24")
            index = frame.pts = count
            count += 1
            packets = enc.encode(frame)
            if len(packets) != 1:
                raise RuntimeError(f"expected one packet per frame, got {len(packets)}")
            spent = min(65535, round(1000 * (time.perf_counter() - received[index])))
            return bytes([packets[0].is_keyframe]) + spent.to_bytes(2, "big") + bytes(packets[0])

        async def downstream():
            while True:
                buf = np.empty((H, W, 3), np.uint8)
                view = memoryview(buf).cast("B")
                while view:
                    n = await loop.sock_recv_into(conn, view)
                    if n == 0:
                        return
                    view = view[n:]
                await ws.send_bytes(await asyncio.to_thread(encode, buf))

        tasks = [asyncio.create_task(upstream()), asyncio.create_task(downstream())]
        try:
            await ws.send_json({"type": "ready"})
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for t in done:
                exc = t.exception()
                if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionError, RuntimeError)):
                    raise exc
        finally:
            for t in tasks:
                t.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            conn.close()  # the model sees end of input and drops the session
            started = time.time()
            await asyncio.to_thread(request.join, 60)
            print(f"session closed, model free after {time.time() - started:.1f}s", flush=True)

    def _quiet_generate(self, prompt: str, control: str, frames: int):
        r = self.generate(prompt, control, frames, f"live-{time.time():.0f}")
        print("live request ended:", r.status_code, r.text[:200] if not r.ok else "", flush=True)


@app.function(
    image=image, gpu="RTX-PRO-6000", volumes={HF: VOL}, secrets=[modal.Secret.from_name("huggingface")],
    timeout=4 * 3600, max_containers=1, cpu=16, memory=131072,
    region=REGION,
    env={"COSMOS_DEMO_VARIANT": VARIANT, "COSMOS_DEMO_CASE": f"{CASE}:{SIZE}", "COSMOS_DEMO_FPS": str(FPS)},
)
def serve(key: str):
    import uvicorn

    demo = Demo()
    demo.start()
    server = uvicorn.Server(uvicorn.Config(demo.web(key), host="0.0.0.0", port=8080, log_level="warning", ws_max_size=2**20))

    async def run():
        async def stop_when_idle():
            while demo.busy.locked() or time.time() - demo.last_seen < 60 * IDLE_MINUTES:
                await asyncio.sleep(10)
            print("no visitors, stopping", flush=True)
            server.should_exit = True

        idle = asyncio.create_task(stop_when_idle())
        await server.serve()
        idle.cancel()

    try:
        with modal.forward(8080) as tunnel:
            print(f"DEMO {tunnel.url}/?k={key}", flush=True)
            asyncio.run(run())
    finally:
        demo.stop()


@app.local_entrypoint()
def main(key: str = ""):
    serve.remote(key or secrets.token_urlsafe(18))
