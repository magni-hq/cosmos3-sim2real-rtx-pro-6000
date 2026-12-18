"""Reproduce NVIDIA's Cosmos 3 Nano Sim baselines on a Modal RTX PRO 6000.

    modal run modal_app/cosmos_bench.py::download          # weights -> volume (CPU)
    modal run modal_app/cosmos_bench.py::bench --mode transfer
    modal run modal_app/cosmos_bench.py::bench --mode bimanual

Uses NVIDIA's official vllm/vllm-omni:cosmos3 image and the serve commands from
the Hugging Face model cards, then times requests built from the sample inputs
shipped in each model repo. Results (JSON + videos) land in the volume under
results/<mode>/<timestamp>/.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

import modal

APP = "cosmos3-sim2real-bench"
HF = "/hf"
VOL = modal.Volume.from_name("cosmos3-hf-cache", create_if_missing=True)

MODELS = {
    "transfer": dict(
        repo="nvidia/Cosmos3-Nano-Sim-Transfer",
        cls="Cosmos3NanoSimTransferPipeline",
        deploy="/app/vllm-omni/vllm_omni/deploy/cosmos3_nano_sim_transfer.yaml",
        timeout="7200",
    ),
    "bimanual": dict(
        repo="nvidia/Cosmos3-Nano-Sim-Bimanual",
        cls="Cosmos3NanoSimBimanualPipeline",
        deploy="/app/vllm-omni/vllm_omni/deploy/cosmos3_nano_sim_bimanual_windowed.yaml",
        timeout="1800",
    ),
}

image = (
    modal.Image.from_registry("vllm/vllm-omni:cosmos3")
    .entrypoint([])
    .pip_install("requests", "huggingface_hub[hf_transfer]")
    .env({"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)
light = modal.Image.debian_slim(python_version="3.12").pip_install("huggingface_hub[hf_transfer]").env(
    {"HF_HOME": HF, "HF_HUB_ENABLE_HF_TRANSFER": "1"}
)

app = modal.App(APP)
secrets = [modal.Secret.from_name("huggingface")]


@app.function(image=light, volumes={HF: VOL}, secrets=secrets, timeout=3 * 3600, cpu=8, memory=16384)
def download(which: str = "transfer,bimanual") -> dict:
    from huggingface_hub import snapshot_download

    out = {}
    for mode in which.split(","):
        repo = MODELS[mode]["repo"]
        path = snapshot_download(repo, token=os.environ.get("HF_TOKEN"))
        size = sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())
        out[mode] = {"path": path, "gb": round(size / 1e9, 1)}
        print(mode, out[mode], flush=True)
        VOL.commit()
    return out


def _snapshot(repo: str) -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, local_files_only=True))


def _gpu_sampler(stop: threading.Event, samples: list) -> None:
    while not stop.is_set():
        try:
            line = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,power.draw", "--format=csv,noheader,nounits"],
                text=True,
            ).strip()
            mem, util, power = (float(x) for x in line.split(","))
            samples.append((time.time(), mem, util, power))
        except Exception:
            pass
        stop.wait(0.5)


def _wait_ready(proc: subprocess.Popen, port: int, limit_s: int = 3600) -> float:
    import requests

    t0 = time.time()
    while time.time() - t0 < limit_s:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            if requests.get(f"http://127.0.0.1:{port}/v1/models", timeout=5).ok:
                return time.time() - t0
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("server not ready")


def _find_prompt(d: Path) -> str:
    for p in sorted(d.glob("*.json")) + sorted(d.glob("*.txt")):
        try:
            txt = p.read_text()
            data = json.loads(txt) if p.suffix == ".json" else txt
        except Exception:
            continue
        if isinstance(data, dict):
            for k in ("prompt", "upsampled_prompt", "caption", "text"):
                if isinstance(data.get(k), str):
                    return _clip(data[k])
        elif isinstance(data, str) and len(data) > 20:
            return _clip(data.strip())
    return "A photorealistic scene, natural lighting, highly detailed."


def _clip(prompt: str, max_words: int = 300) -> str:
    """The pipeline rejects prompts over 512 tokens; ~300 words stays under it."""
    words = prompt.split()
    return prompt if len(words) <= max_words else " ".join(words[:max_words])


# (example dir, control kind, request size). The size must match the control's
# resolution bucket: example1 is 640x640, example2 is 832x480.
TRANSFER_CASES = [
    ("example2", "depth", "832x480"),
    ("example2", "segmentation", "832x480"),
    ("example1", "depth", "640x640"),
]


def _transfer_requests(snap: Path, cases: list[tuple[str, str, str]]) -> list[dict]:
    """Build Sim-Transfer requests from the sample controls in the model repo."""
    base = snap / "assets" / "sample_data"
    print("sample mp4s:", sorted(str(p.relative_to(snap)) for p in base.rglob("*.mp4")), flush=True)
    reqs = []
    for ex, kind, size in cases:
        ctl = base / ex / f"{ex}_{kind}.mp4"
        if ctl.exists():
            reqs.append({"name": f"{ex}_{kind}_{size}", "kind": kind, "control": str(ctl),
                         "size": size, "prompt": _find_prompt(base / ex)})
        else:
            print("missing control:", ctl, flush=True)
    return reqs


@app.function(
    image=image,
    gpu="RTX-PRO-6000",
    volumes={HF: VOL},
    secrets=secrets,
    timeout=4 * 3600,
    cpu=16,
    memory=131072,
)
def bench(mode: str = "transfer", frames: int = 121, size: str = "832x480", runs: int = 3) -> dict:
    import requests

    cfg = MODELS[mode]
    snap = _snapshot(cfg["repo"])
    port = 8000
    env = dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT=cfg["timeout"])
    gpu_name = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], text=True).strip()
    print("GPU:", gpu_name, flush=True)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(HF) / "results" / mode / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    log = open(outdir / "server.log", "w")
    proc = subprocess.Popen(
        ["vllm", "serve", cfg["repo"], "--omni", "--model-class-name", cfg["cls"],
         "--deploy-config", cfg["deploy"], "--no-guardrails", "--port", str(port)],
        env=env, stdout=log, stderr=subprocess.STDOUT,
    )
    samples: list = []
    stop = threading.Event()
    threading.Thread(target=_gpu_sampler, args=(stop, samples), daemon=True).start()
    result: dict = {"mode": mode, "gpu": gpu_name, "frames": frames, "size": size, "runs": []}
    try:
        result["server_ready_s"] = round(_wait_ready(proc, port), 1)
        print("server ready in", result["server_ready_s"], "s", flush=True)
        url = f"http://127.0.0.1:{port}/v1/videos/sync"

        if mode == "transfer":
            reqs = _transfer_requests(snap, TRANSFER_CASES)
            if not reqs:
                raise RuntimeError("no sample control videos found in repo assets")
            jobs = []
            for r in reqs:
                key = {"segmentation": "seg"}.get(r["kind"], r["kind"])  # server's control-hint names
                extra = {"resolution": "480", key: {"control_path": r["control"]}}
                form = {"model": cfg["repo"], "prompt": r["prompt"], "size": r["size"],
                        "num_frames": str(frames), "fps": "30", "seed": "2025",
                        "extra_params": extra}
                jobs.append((r["name"], form, None))
        else:
            jobs = _bimanual_jobs(snap, cfg["repo"], frames)

        for kind, form, files in jobs:
            for i in range(runs):
                # Every request is its own full rollout: open a fresh session and close it.
                extra = dict(form["extra_params"], session_id=f"{kind}-{i}", reset=True, close_session=True)
                data = dict(form, extra_params=json.dumps(extra))
                t0 = time.time()
                resp = requests.post(url, data=data, files=files() if files else None, timeout=7200)
                dt = time.time() - t0
                ok = resp.ok
                rec = {"kind": kind, "run": i, "seconds": round(dt, 2), "ok": ok, "status": resp.status_code}
                if ok:
                    path = outdir / f"{kind}_run{i}.mp4"
                    path.write_bytes(resp.content)
                    rec["frames"] = int(form["num_frames"])
                    rec["fps"] = round(rec["frames"] / dt, 2)
                    rec["bytes"] = len(resp.content)
                else:
                    rec["error"] = resp.text[:800]
                print(rec, flush=True)
                result["runs"].append(rec)
                if not ok:
                    break
    finally:
        stop.set()
        proc.terminate()
        try:
            proc.wait(60)
        except Exception:
            proc.kill()
        log.close()
        if samples:
            result["peak_mem_mib"] = max(s[1] for s in samples)
            result["max_power_w"] = max(s[3] for s in samples)
        (outdir / "result.json").write_text(json.dumps(result, indent=2))
        result["outdir"] = str(outdir)
        VOL.commit()
    print(json.dumps(result, indent=2), flush=True)
    return result


def _bimanual_jobs(snap: Path, repo: str, frames: int):
    """Sim-Bimanual: initial image + action rows from the repo's sample assets."""
    assets = snap / "assets"
    imgs = sorted(p for p in assets.rglob("*") if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"))
    acts = sorted(assets.rglob("*action*.json"))
    print("sample images:", [str(p.relative_to(snap)) for p in imgs][:20], flush=True)
    print("sample actions:", [str(p.relative_to(snap)) for p in acts][:20], flush=True)
    if not imgs or not acts:
        raise RuntimeError("no sample image/action found in repo assets")
    # Pair the action file with its own initial frame: <stem>_normalized_mixed_action.json <-> <stem>_initial.png
    act_file = acts[0]
    stem = act_file.name.split("_normalized")[0]
    img = next((p for p in imgs if p.name == f"{stem}_initial.png"), None)
    if img is None:
        raise RuntimeError(f"no initial image for {act_file.name}")
    data = json.loads(act_file.read_text())
    rows = data.get("action", data) if isinstance(data, dict) else data
    rows = rows[: frames - 1]
    n = len(rows) + 1
    extra = {"action_mode": "forward_dynamics", "action": rows, "resolution": "480"}
    if isinstance(data, dict):
        for k in ("action_space", "domain_name", "domain_id"):
            if k in data:
                extra[k] = data[k]
        if data.get("domain_names"):
            # One domain per action row ("agibotworld" robot rows vs "camera_pose" rows).
            extra["domain_names"] = data["domain_names"][: len(rows)]
    prompt = (data.get("prompt") if isinstance(data, dict) else None) or \
        "A dual-arm robot manipulates objects on a table, egocentric view."
    form = {"model": repo, "prompt": prompt,
            "num_frames": str(n), "fps": "30", "seed": "2026", "extra_params": extra}
    print("bimanual:", img.name, act_file.name, "frames", n, "action dims", len(rows[0]) if rows else 0, flush=True)
    return [("bimanual", form, lambda: {"input_reference": (img.name, img.read_bytes())})]


@app.local_entrypoint()
def main(mode: str = "transfer"):
    print(bench.remote(mode=mode))
