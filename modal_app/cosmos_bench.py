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
# Experiment image: same stack plus small source patches (see modal_app/patches/).
SIM_PKG = "/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/cosmos3_nano_sim_bimanual"
patched_image = image.add_local_dir(
    str(Path(__file__).parent / "patches"), "/patches", copy=True
).run_commands(f"python /patches/apply.py {SIM_PKG}")
# SageAttention 2 built for sm_120 (needs a GPU at build time to compile kernels).
# Not attached to any function yet: building it clones and compiles third-party code.
sage_image = patched_image.run_commands(
    "pip install ninja packaging",
    "git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention",
    "cd /opt/SageAttention && TORCH_CUDA_ARCH_LIST=12.0 EXT_PARALLEL=4 NVCC_APPEND_FLAGS=--threads=8 MAX_JOBS=16 "
    "pip install --no-build-isolation -v . 2>&1 | tail -20",
    "python -c 'import sageattention, torch; print(sageattention.__file__)'",
    gpu="RTX-PRO-6000",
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


# ---------------------------------------------------------------------------
# Variant sweep: several server configs in one GPU container, same request,
# timing + PSNR against the first (reference) variant.
# ---------------------------------------------------------------------------

TRANSFER_BASE_STAGE = {
    "stage_id": 0,
    "devices": "0",
    "max_num_seqs": 1,
    "enforce_eager": True,
    "model_class_name": "Cosmos3NanoSimTransferPipeline",
    "model_config": {"action_gen": False, "default_fps": 15.0, "overlap_vae_decode": True},
}

# name -> (stage overrides, model_config overrides, request extra overrides)
_EAGER_OFF = {"enforce_eager": False}
_FP8 = {"quantization": "fp8"}
_VAE_CL = {"vae_fast_path": "channels_last", "vae_encode_fast_path": "channels_last"}
_GRAPHS = {"use_cuda_graphs": True}


def _v(*stage_parts: dict, mc: dict | None = None, extra: dict | None = None) -> tuple[dict, dict, dict]:
    stage: dict = {}
    for part in stage_parts:
        stage.update(part)
    return stage, dict(mc or {}), dict(extra or {})


# name -> (stage overrides, model_config overrides, request extra overrides)
VARIANTS: dict[str, tuple[dict, dict, dict]] = {
    "base": _v(),
    "compile": _v(_EAGER_OFF),
    "graphs": _v(_EAGER_OFF, mc=_GRAPHS),
    "fp8": _v(_FP8),
    "fp8_graphs": _v(_EAGER_OFF, _FP8, mc=_GRAPHS),
    "fp8_compile": _v(_EAGER_OFF, _FP8),
    "graphs_win16": _v(_EAGER_OFF, mc=_GRAPHS, extra={"kv_cache_inference_size": 16, "attention_sink_size": 1}),
    "vae_cl": _v(_VAE_CL),
    "fp8c_vae": _v(_EAGER_OFF, _FP8, _VAE_CL),
    "fp8c_vae_fi": _v(_EAGER_OFF, _FP8, _VAE_CL, {"diffusion_attention_backend": "FLASHINFER_ATTN"}),
    "fp8c_vae_sage": _v(_EAGER_OFF, _FP8, _VAE_CL, {"diffusion_attention_backend": "SAGE_ATTN"}),
    "fp8g_vae_sage": _v(_EAGER_OFF, _FP8, _VAE_CL, {"diffusion_attention_backend": "SAGE_ATTN"}, mc=_GRAPHS),
}


def _write_deploy(path: Path, stage_over: dict, mc_over: dict) -> None:
    import yaml

    stage = json.loads(json.dumps(TRANSFER_BASE_STAGE))
    stage.update(stage_over)
    stage["model_config"].update(mc_over)
    doc = {
        "pipeline": "cosmos3_nano_sim_transfer",
        "async_chunk": False,
        "distributed_executor_backend": "mp",
        "dtype": "bfloat16",
        "default_resolution": [720, 1280],
        "max_pixels": 921600,
        "stages": [stage],
    }
    path.write_text(yaml.safe_dump(doc, sort_keys=False))


def _read_video(path: Path):
    import av
    import numpy as np

    with av.open(str(path)) as c:
        return np.stack([f.to_ndarray(format="rgb24") for f in c.decode(video=0)]).astype(np.float32)


def _psnr(a: Path, b: Path) -> float | None:
    try:
        import numpy as np

        x, y = _read_video(a), _read_video(b)
        n = min(len(x), len(y))
        mse = float(np.mean((x[:n] - y[:n]) ** 2))
        return round(10 * np.log10(255.0**2 / max(mse, 1e-10)), 2)
    except Exception as exc:  # noqa: BLE001
        print("psnr failed:", exc, flush=True)
        return None


@app.function(
    image=patched_image,
    gpu="RTX-PRO-6000",
    volumes={HF: VOL},
    secrets=secrets,
    timeout=6 * 3600,
    cpu=16,
    memory=131072,
)
def sweep(variants: str = "base,graphs,fp8,fp8_graphs", frames: int = 121, runs: int = 3, case: str = "example2:depth:832x480") -> dict:
    import requests

    cfg = MODELS["transfer"]
    snap = _snapshot(cfg["repo"])
    ex, kind, size = case.split(":")
    req = _transfer_requests(snap, [(ex, kind, size)])[0]
    key = {"segmentation": "seg"}.get(kind, kind)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(HF) / "results" / "sweep" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    port = 8000
    summary: dict = {"case": case, "frames": frames, "variants": {}}
    ref_video: Path | None = None

    for name in variants.split(","):
        stage_over, mc_over, extra_over = VARIANTS[name]
        deploy = outdir / f"{name}.yaml"
        _write_deploy(deploy, stage_over, mc_over)
        log = open(outdir / f"{name}.server.log", "w")
        env = dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT=cfg["timeout"])
        proc = subprocess.Popen(
            ["vllm", "serve", cfg["repo"], "--omni", "--model-class-name", cfg["cls"],
             "--deploy-config", str(deploy), "--no-guardrails", "--port", str(port)],
            env=env, stdout=log, stderr=subprocess.STDOUT,
        )
        samples: list = []
        stop = threading.Event()
        threading.Thread(target=_gpu_sampler, args=(stop, samples), daemon=True).start()
        rec: dict = {"runs": []}
        try:
            rec["ready_s"] = round(_wait_ready(proc, port), 1)
            extra = {"resolution": "480", key: {"control_path": req["control"]}, **extra_over}
            for i in range(runs):
                e = dict(extra, session_id=f"{name}-{i}", reset=True, close_session=True)
                form = {"model": cfg["repo"], "prompt": req["prompt"], "size": size,
                        "num_frames": str(frames), "fps": "30", "seed": "2025", "extra_params": json.dumps(e)}
                t0 = time.time()
                r = requests.post(f"http://127.0.0.1:{port}/v1/videos/sync", data=form, timeout=7200)
                dt = time.time() - t0
                run = {"s": round(dt, 2), "ok": r.ok}
                if r.ok:
                    vid = outdir / f"{name}_run{i}.mp4"
                    vid.write_bytes(r.content)
                    run["fps"] = round(frames / dt, 2)
                else:
                    run["error"] = r.text[:600]
                rec["runs"].append(run)
                print(name, run, flush=True)
                if not r.ok:
                    break
        except Exception as exc:  # noqa: BLE001
            rec["error"] = repr(exc)[:600]
            print(name, "FAILED", rec["error"], flush=True)
        finally:
            stop.set()
            proc.terminate()
            try:
                proc.wait(90)
            except Exception:
                proc.kill()
            log.close()
            time.sleep(5)
        good = [r for r in rec["runs"] if r.get("ok")]
        if len(good) > 1:
            rec["steady_fps"] = round(max(r["fps"] for r in good[1:]), 2)
        if samples:
            rec["peak_mem_mib"] = max(s[1] for s in samples)
        last = outdir / f"{name}_run{len(good) - 1}.mp4"
        if good and ref_video is None:
            ref_video = last
        elif good and ref_video is not None:
            rec["psnr_vs_ref"] = _psnr(ref_video, last)
        if rec.get("error") or not good:
            tail = (outdir / f"{name}.server.log").read_text()[-3000:]
            rec["log_tail"] = tail
            print(tail, flush=True)
        summary["variants"][name] = rec
        (outdir / "summary.json").write_text(json.dumps(summary, indent=2))
        VOL.commit()
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "log_tail"} for k, v in summary["variants"].items()}, indent=2), flush=True)
    summary["outdir"] = str(outdir)
    return summary


def _kernel_bucket(name: str) -> str:
    n = name.lower()
    if any(s in n for s in ("flash", "fmha", "attention", "attn", "sdpa", "softmax")):
        return "attention"
    if any(s in n for s in ("gemm", "cutlass", "sm90", "sm100", "sm120", "matmul", "cublas", "xmma", "scaled_mm", "nvjet")):
        return "gemm"
    if "conv" in n:
        return "conv (vae)"
    if any(s in n for s in ("norm", "rms")):
        return "norm"
    if any(s in n for s in ("rotary", "rope")):
        return "rope"
    if any(s in n for s in ("copy", "cat", "memcpy", "memset", "index", "gather", "scatter")):
        return "copy/index"
    if "triton" in n:
        return "triton fused"
    return "elementwise/other"


@app.function(
    image=patched_image,
    gpu="RTX-PRO-6000",
    volumes={HF: VOL},
    secrets=secrets,
    timeout=3 * 3600,
    cpu=16,
    memory=131072,
)
def profile(variant: str = "base", frames: int = 61, case: str = "example2:depth:832x480") -> dict:
    """Torch-profile one steady-state Sim-Transfer request and bucket GPU kernel time."""
    import gzip
    from collections import Counter

    import requests

    cfg = MODELS["transfer"]
    snap = _snapshot(cfg["repo"])
    ex, kind, size = case.split(":")
    req = _transfer_requests(snap, [(ex, kind, size)])[0]
    key = {"segmentation": "seg"}.get(kind, kind)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(HF) / "results" / "profile" / f"{variant}-{stamp}"
    trace_dir = outdir / "trace"
    trace_dir.mkdir(parents=True, exist_ok=True)
    stage_over, mc_over, extra_over = VARIANTS[variant]
    stage_over = dict(stage_over, profiler_config={"profiler": "torch", "torch_profiler_dir": str(trace_dir)})
    deploy = outdir / "deploy.yaml"
    _write_deploy(deploy, stage_over, mc_over)
    port = 8000
    log = open(outdir / "server.log", "w")
    proc = subprocess.Popen(
        ["vllm", "serve", cfg["repo"], "--omni", "--model-class-name", cfg["cls"],
         "--deploy-config", str(deploy), "--no-guardrails", "--port", str(port)],
        env=dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT=cfg["timeout"]), stdout=log, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    result: dict = {"variant": variant, "frames": frames}
    try:
        result["ready_s"] = _wait_ready(proc, port)

        def run(tag: str) -> float:
            e = dict({"resolution": "480", key: {"control_path": req["control"]}}, **extra_over,
                     session_id=tag, reset=True, close_session=True)
            form = {"model": cfg["repo"], "prompt": req["prompt"], "size": size, "num_frames": str(frames),
                    "fps": "30", "seed": "2025", "extra_params": json.dumps(e)}
            t0 = time.time()
            r = requests.post(f"{base}/v1/videos/sync", data=form, timeout=7200)
            r.raise_for_status()
            return time.time() - t0

        result["warmup_s"] = run("warm")
        result["unprofiled_s"] = run("plain")
        print(requests.post(f"{base}/start_profile", timeout=600).text, flush=True)
        result["profiled_s"] = run("prof")
        print(requests.post(f"{base}/stop_profile", timeout=1800).text, flush=True)
        time.sleep(20)
    finally:
        proc.terminate()
        try:
            proc.wait(120)
        except Exception:
            proc.kill()
        log.close()

    traces = sorted(p for p in trace_dir.rglob("*") if p.is_file() and (p.suffix in (".json", ".gz")))
    result["traces"] = [str(p) for p in traces]
    by_name: Counter = Counter()
    count: Counter = Counter()
    for p in traces:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt") as f:
            data = json.load(f)
        for ev in data.get("traceEvents", []):
            if ev.get("cat") == "kernel" and "dur" in ev:
                by_name[ev["name"]] += ev["dur"]
                count[ev["name"]] += 1
    total = sum(by_name.values()) or 1
    buckets: Counter = Counter()
    for name, us in by_name.items():
        buckets[_kernel_bucket(name)] += us
    result["gpu_kernel_ms"] = round(total / 1000, 1)
    result["buckets_pct"] = {k: round(100 * v / total, 1) for k, v in buckets.most_common()}
    result["top_kernels"] = [
        {"name": n[:140], "ms": round(us / 1000, 1), "pct": round(100 * us / total, 1), "calls": count[n]}
        for n, us in by_name.most_common(30)
    ]
    (outdir / "profile.json").write_text(json.dumps(result, indent=2))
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
