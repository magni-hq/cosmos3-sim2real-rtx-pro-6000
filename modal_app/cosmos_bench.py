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
# TAEHV tiny Wan2.2 decoder weights (MIT, github.com/madebyollin/taehv), pinned commit.
TAEHV_SHA = "9055eee0391548d1787938d040a161cbe396bf98"
TAEHV_URL = f"https://raw.githubusercontent.com/madebyollin/taehv/{TAEHV_SHA}/safetensors"
image = image.run_commands(
    "mkdir -p /taehv",
    f"curl -fsSL -o /taehv/taew2_2_super.safetensors {TAEHV_URL}/taew2_2_super.safetensors",
    f"curl -fsSL -o /taehv/taew2_2.safetensors {TAEHV_URL}/taew2_2.safetensors",
    "ls -la /taehv",
)
# Experiment images add small source patches on top (see modal_app/patches/).
SIM_PKG = "/usr/local/lib/python3.12/dist-packages/vllm_omni/diffusion/models/cosmos3_nano_sim_bimanual"


def _with_patches(base: modal.Image) -> modal.Image:
    return base.add_local_dir(str(Path(__file__).parent / "patches"), "/patches", copy=True).run_commands(
        f"python /patches/apply.py {SIM_PKG}"
    )


# FP8 GEMMs with 64-row tiles (kernels/fp8_gemm.cu), see modal_app/tile_bench.py.
CUTLASS_SHA = "e85fea63e8f7c25dbfef3077ba440dab3a033f3a"  # BSD-3-Clause, pinned
NVCC = (
    "nvcc -std=c++17 -O3 --expt-relaxed-constexpr --expt-extended-lambda -arch=sm_120a -shared -Xcompiler=-fPIC "
    "-I/opt/cutlass/include -I/opt/cutlass/tools/util/include -DCUTLASS_ENABLE_TENSOR_CORE_MMA=1"
)
tile_base = (
    image.run_commands("git clone https://github.com/NVIDIA/cutlass.git /opt/cutlass", f"git -C /opt/cutlass checkout {CUTLASS_SHA}")
    .add_local_file(str(Path(__file__).parent / "kernels" / "fp8_gemm.cu"), "/opt/cosmos_kernels/fp8_gemm.cu", copy=True)
    .run_commands(
        *(f"{NVCC} -DTILE_M=64 -DTILE_N={n} /opt/cosmos_kernels/fp8_gemm.cu -o /opt/cosmos_kernels/fp8_64x{n}.so" for n in (192, 256)),
        f"{NVCC} -DTILE_M=128 -DTILE_N=128 /opt/cosmos_kernels/fp8_gemm.cu -o /opt/cosmos_kernels/fp8_128x128.so",
    )
)
patched_image = _with_patches(tile_base)
# SageAttention 2 (Apache-2.0, github.com/thu-ml/SageAttention) built for sm_120.
# Needs a GPU at build time; on failure, print the compiler errors.
# The image's CUDA toolkit lacks some headers torch includes (cusparse.h); point
# the compiler at the pip-installed NVIDIA include dirs.
SAGE_INCLUDES = (
    "find / -name cusparse.h -not -path '/proc/*' 2>/dev/null | head -1 | grep -q . "
    "|| pip install 'nvidia-cusparse-cu13' 'nvidia-cublas-cu13' 'nvidia-cusolver-cu13'; "
    "find / -name cusparse.h -not -path '/proc/*' 2>/dev/null | head -3; "
    "find /usr/local/lib/python3.12/dist-packages/nvidia -maxdepth 3 -type d -name include > /opt/nv_includes.txt; "
    "cat /opt/nv_includes.txt"
)
SAGE_BUILD = (
    "export CPATH=$(paste -sd: /opt/nv_includes.txt):${CPATH:-} && "
    "cd /opt/SageAttention && TORCH_CUDA_ARCH_LIST=12.0 EXT_PARALLEL=4 NVCC_APPEND_FLAGS=--threads=8 MAX_JOBS=16 "
    "pip install --no-build-isolation -v . > /tmp/sage_build.log 2>&1 "
    "|| (grep -n -i -E 'error|fatal' /tmp/sage_build.log | head -80; tail -40 /tmp/sage_build.log; exit 1)"
)
sage_image = _with_patches(
    image.run_commands(
        "pip install ninja packaging",
        "git clone --depth 1 https://github.com/thu-ml/SageAttention.git /opt/SageAttention",
        SAGE_INCLUDES,
        SAGE_BUILD,
        "python -c 'import sageattention; print(sageattention.__file__)'",
        gpu="RTX-PRO-6000",
    )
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


def _clip(prompt: str, max_words: int = 230) -> str:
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


def _bucket(size: str) -> str:
    """The model's resolution bucket for a request size."""
    w, h = map(int, size.split("x"))
    return {960 * 544: "544", 1024 * 576: "576", 1152 * 640: "640"}.get(w * h, "720" if w * h > 700_000 else "480")


def _transfer_requests(snap: Path, cases: list[tuple[str, str, str]]) -> list[dict]:
    """Build Sim-Transfer requests from the sample controls in the model repo."""
    base = snap / "assets" / "sample_data"
    print("sample mp4s:", sorted(str(p.relative_to(snap)) for p in base.rglob("*.mp4")), flush=True)
    reqs = []
    for ex, kind, size in cases:
        src = base / ex
        if not src.exists():  # our own clips, e.g. drive (modal_app/drive_clip.py)
            src = Path(HF) / "controls" / ex
        ctl = src / f"{ex}_{kind}.mp4"
        if ctl.exists():
            reqs.append({"name": f"{ex}_{kind}_{size}", "kind": kind, "control": str(ctl),
                         "size": size, "prompt": _find_prompt(src)})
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
                extra = {"resolution": _bucket(size), key: {"control_path": r["control"]}}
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
    "fp8g_vae": _v(_EAGER_OFF, _FP8, _VAE_CL, mc=_GRAPHS),
    "fp8c_vae_sdpa": _v(_EAGER_OFF, _FP8, _VAE_CL, {"diffusion_attention_backend": "TORCH_SDPA"}),
    "fp8c_vae_win16": _v(_EAGER_OFF, _FP8, _VAE_CL, extra={"kv_cache_inference_size": 16, "attention_sink_size": 1}),
    "fp8g_vae_sage": _v(_EAGER_OFF, _FP8, _VAE_CL, {"diffusion_attention_backend": "SAGE_ATTN"}, mc=_GRAPHS),
}


TAEHV_CKPTS = {"tae": "/taehv/taew2_2.safetensors", "taes": "/taehv/taew2_2_super.safetensors"}


# Denoising levels kept after the first 4 latent frames (the full list is 1, .9375, .8333, .625).
SCHEDULES = {"t3a": "1,0.9375,0.625", "t3b": "1,0.8333333333,0.625", "t3c": "1,0.9375,0.8333333333",
             "t2a": "1,0.625", "t2b": "1,0.8333333333",
             "t1": "1", "t1a": "0.9375", "t1b": "0.8333333333", "t1c": "0.625"}  # below 1: from the last frame


FP4_PARTS = {"f4u": "up", "f4d": "down", "f4m": "up,down", "f4": "up,down,attn"}


def _resolve_variant(name: str) -> tuple[dict, dict, dict, dict]:
    """'<variant>[+tae|+taes][+tenc][+mc][+fuse[+tile]][+flash][+split][+t3a|...][+wN[+sN]][+cK]' -> (stage overrides, model_config overrides, request extra, env)."""
    base, *mods = name.split("+")
    stage_over, mc_over, extra_over = VARIANTS[base]
    env: dict = {}
    for m in mods:
        if m == "mc":
            env["COSMOS_MERGE_COMMITS"] = "1"
        elif m[:2] == "pc" and m[2:].isdigit():  # needs +mc: keep the controls of only the first N pinned frames
            env["COSMOS_PIN_CONTROLS"] = m[2:]
        elif m[:2] == "pg" and m[2:].isdigit():  # needs +mc: pinned frames look at most N latent frames old
            env["COSMOS_PIN_GAP"] = m[2:]
        elif m[:2] == "sp" and m[2:].isdigit():  # after +split: work units per attention block
            env["COSMOS_FA2_SPLITS"] = m[2:]
        elif m in FP4_PARTS:  # needs +fuse+one: NVFP4 in the big pass
            env["COSMOS_FP4"] = FP4_PARTS[m]
        elif m == "check":  # needs +one: compare the one-pass velocity with separate passes
            env["COSMOS_FUSE_CHECK"] = "/tmp/fuse_check.txt"
        elif m == "one":  # needs +mc: commit and first step in one pass
            env["COSMOS_FUSE_FIRST"] = "1"
        elif m == "fuse":
            env["COSMOS_FUSE_GEMM"] = "1"
        elif m == "tile":  # needs +fuse
            env["COSMOS_FP8_TILES"] = "1"
        elif m == "flash":
            env["COSMOS_FLASH_GQA"] = "1"
        elif m in SCHEDULES:
            env["COSMOS_T_LIST"] = SCHEDULES[m]
        elif m == "split":  # needs +fuse+flash
            env["COSMOS_SPLIT_DOWN"] = "1"
            env["COSMOS_FA2_SPLITS"] = "5"
        elif m == "tenc":
            env["COSMOS_TAEHV_ENC_CKPT"] = TAEHV_CKPTS["tae"]
        elif m[0] == "s" and m[1:].isdigit():  # pinned first frames; after +wN, which sets 1
            extra_over = dict(extra_over, attention_sink_size=int(m[1:]))
        elif m[0] == "c" and m[1:].isdigit():  # keep only the last K past control frames
            env["COSMOS_CONTROL_KEEP"] = m[1:]
        elif m[0] == "w" and m[1:].isdigit():  # bounded history: N latent frames, 1 sink
            extra_over = dict(extra_over, kv_cache_inference_size=int(m[1:]), attention_sink_size=1)
        else:
            env["COSMOS_TAEHV_CKPT"] = TAEHV_CKPTS[m]
    return stage_over, mc_over, extra_over, env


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


_GPU_FN = dict(gpu="RTX-PRO-6000", volumes={HF: VOL}, secrets=secrets, timeout=6 * 3600, cpu=16, memory=131072)


@app.function(image=patched_image, **_GPU_FN)
def sweep(variants: str = "base,fp8c_vae", frames: int = 121, runs: int = 3, case: str = "example2:depth:832x480") -> dict:
    return _sweep_impl(variants, frames, runs, case)


SAGE = os.environ.get("COSMOS_SAGE") == "1" or not modal.is_local()
if SAGE:  # registering it makes `modal run` build the SageAttention image

    @app.function(image=sage_image, **_GPU_FN)
    def sweep_sage(variants: str = "base,fp8c_vae_sage", frames: int = 121, runs: int = 3, case: str = "example2:depth:832x480") -> dict:
        return _sweep_impl(variants, frames, runs, case)

    @app.function(image=sage_image, **_GPU_FN)
    def profile_sage(variant: str = "fp8c_vae_sage", frames: int = 61, case: str = "example2:depth:832x480") -> dict:
        return _profile_impl(variant, frames, case)


def _sweep_impl(variants: str, frames: int, runs: int, case: str) -> dict:
    import requests

    cfg = MODELS["transfer"]
    snap = _snapshot(cfg["repo"])
    ex, kind, size = case.split(":")
    # "a,b,c:segmentation:960x544" runs one clip per run on the same loaded model.
    reqs = [_transfer_requests(snap, [(one, kind, size)])[0] for one in ex.split(",")]
    runs = max(runs, len(reqs)) if len(reqs) > 1 else runs
    key = {"segmentation": "seg"}.get(kind, kind)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    outdir = Path(HF) / "results" / "sweep" / stamp
    outdir.mkdir(parents=True, exist_ok=True)
    print("outdir", outdir, flush=True)
    port = 8000
    summary: dict = {"case": case, "frames": frames, "variants": {}}
    ref_video: Path | None = None

    for name in variants.split(","):
        stage_over, mc_over, extra_over, var_env = _resolve_variant(name)
        deploy = outdir / f"{name}.yaml"
        _write_deploy(deploy, stage_over, mc_over)
        log = open(outdir / f"{name}.server.log", "w")
        chunk_log = outdir / f"{name}.chunks.jsonl"
        env = dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT=cfg["timeout"], COSMOS_CHUNK_LOG=str(chunk_log), **var_env)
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
            for i in range(runs):
                req = reqs[min(i, len(reqs) - 1)]
                extra = {"resolution": _bucket(size), key: {"control_path": req["control"]}, **extra_over}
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
        check = Path("/tmp/fuse_check.txt")
        if check.exists():
            rec["fuse_check"] = check.read_text().splitlines()
            check.unlink()
        good = [r for r in rec["runs"] if r.get("ok")]
        if len(good) > 1:
            rec["steady_fps"] = round(max(r["fps"] for r in good[1:]), 2)
        if chunk_log.exists():
            import statistics

            last_run = json.loads(chunk_log.read_text().splitlines()[-1])
            rec["chunk_ms"] = last_run
            rec["chunk_ms_steady"] = statistics.median(last_run[len(last_run) // 2:])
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


@app.function(image=patched_image, **_GPU_FN)
def live(variant: str = "fp8c_vae+taes+tenc+mc+fuse+tile+flash+w10", seconds: int = 20, case: str = "example1:depth:640x640", rate: int = 30) -> dict:
    """Feed a control clip at a real `rate` fps and time every generated frame.

    Latency of frame i = time it came back - time control frame i was sent. The
    clip plays forwards and backwards until `seconds` is filled."""
    import socket
    import statistics

    import av
    import numpy as np
    import requests

    cfg = MODELS["transfer"]
    snap = _snapshot(cfg["repo"])
    ex, kind, size = case.split(":")
    req = _transfer_requests(snap, [(ex, kind, size)])[0]
    key = {"segmentation": "seg"}.get(kind, kind)
    w, h = map(int, size.split("x"))
    outdir = Path(HF) / "results" / "live" / time.strftime("%Y%m%d-%H%M%S")
    outdir.mkdir(parents=True, exist_ok=True)
    with av.open(req["control"]) as c:
        clip = [f.reformat(width=w, height=h, format="rgb24").to_ndarray() for f in c.decode(video=0)]
    loop = clip + clip[-2:0:-1]
    total = seconds * rate // 4 * 4 + 1
    control = [loop[i % len(loop)] for i in range(total + 3)]

    stage_over, mc_over, extra_over, var_env = _resolve_variant(variant)
    deploy = outdir / "deploy.yaml"
    _write_deploy(deploy, stage_over, mc_over)
    chunk_log = outdir / "chunks.jsonl"
    log = open(outdir / "server.log", "w")
    proc = subprocess.Popen(
        ["vllm", "serve", cfg["repo"], "--omni", "--model-class-name", cfg["cls"],
         "--deploy-config", str(deploy), "--no-guardrails", "--port", "8000"],
        env=dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT=cfg["timeout"], COSMOS_LIVE_PORT="9100",
                 COSMOS_CHUNK_LOG=str(chunk_log), **var_env),
        stdout=log, stderr=subprocess.STDOUT,
    )
    result: dict = {"variant": variant, "case": case, "rate": rate, "frames": total}

    def post(frames: int, tag: str):
        e = dict({"resolution": _bucket(size), key: {"control_path": req["control"]}}, **extra_over,
                 session_id=tag, reset=True, close_session=True)
        form = {"model": cfg["repo"], "prompt": req["prompt"], "size": size, "num_frames": str(frames),
                "fps": "30", "seed": "2025", "extra_params": json.dumps(e)}
        r = requests.post("http://127.0.0.1:8000/v1/videos/sync", data=form, timeout=7200)
        if not r.ok:
            print("request failed:", r.text[:800], flush=True)
        return r

    try:
        _wait_ready(proc, 8000)
        for i in range(2):  # offline warmup: nobody listens on the live port yet
            post(121, f"warm{i}").raise_for_status()
        srv = socket.create_server(("127.0.0.1", 9100))
        srv.settimeout(60)
        poster = threading.Thread(target=post, args=(total, "live"), daemon=True)
        poster.start()
        conn, _ = srv.accept()
        conn.settimeout(60)
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sent = [0.0] * len(control)

        def feed():
            t0 = time.perf_counter()
            for i, frame in enumerate(control):
                wait = t0 + i / rate - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
                sent[i] = time.perf_counter()
                conn.sendall(memoryview(frame).cast("B"))

        threading.Thread(target=feed, daemon=True).start()
        got, frames = [], []
        n = h * w * 3
        for _ in range(total):
            buf = bytearray(n)
            view = memoryview(buf)
            while view:
                k = conn.recv_into(view)
                if k == 0:
                    raise RuntimeError("model closed the live stream")
                view = view[k:]
            got.append(time.perf_counter())
            frames.append(np.frombuffer(buf, np.uint8).reshape(h, w, 3))
        poster.join(120)
        lat = [1000 * (b - a) for a, b in zip(sent, got)]
        half = lat[len(lat) // 2:]
        arrivals = got[5::4]  # last frame of each chunk
        gaps = [1000 * (b - a) for a, b in zip(arrivals, arrivals[1:])]
        result.update(
            output_fps=round((total - 5) / (got[-1] - got[4]), 2),
            latency_ms=dict(median=round(statistics.median(half), 1), p95=round(sorted(half)[int(0.95 * len(half))], 1),
                            max=round(max(half), 1)),
            latency_by_second_ms=[round(statistics.median(lat[i:i + rate]), 1) for i in range(0, total - 1, rate)],
            chunk_gap_ms=dict(median=round(statistics.median(gaps), 1), p95=round(sorted(gaps)[int(0.95 * len(gaps))], 1),
                              max=round(max(gaps), 1)),
        )
        with av.open(str(outdir / "live_split.mp4"), "w") as c:
            st = c.add_stream("libx264", rate=rate)
            st.width, st.height, st.pix_fmt = 2 * w, h, "yuv420p"
            st.options = {"crf": "18"}
            for a, b in zip(control, frames):
                for pkt in st.encode(av.VideoFrame.from_ndarray(np.hstack([a, b]), format="rgb24")):
                    c.mux(pkt)
            for pkt in st.encode():
                c.mux(pkt)
    except Exception as exc:  # noqa: BLE001
        result["error"] = repr(exc)
    finally:
        proc.terminate()
        try:
            proc.wait(90)
        except Exception:
            proc.kill()
        log.close()
    if "error" in result:
        errs = [x for x in (outdir / "server.log").read_text().splitlines() if "rror" in x or "File " in x]
        print("\n".join(errs[-40:]), flush=True)
    result["outdir"] = str(outdir)
    (outdir / "result.json").write_text(json.dumps(result, indent=2))
    VOL.commit()
    print(json.dumps(result), flush=True)
    return result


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
    return _profile_impl(variant, frames, case)


def _profile_impl(variant: str, frames: int, case: str) -> dict:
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
    stage_over, mc_over, extra_over, var_env = _resolve_variant(variant)
    stage_over = dict(stage_over, profiler_config={"profiler": "torch", "torch_profiler_dir": str(trace_dir)})
    deploy = outdir / "deploy.yaml"
    _write_deploy(deploy, stage_over, mc_over)
    port = 8000
    log = open(outdir / "server.log", "w")
    proc = subprocess.Popen(
        ["vllm", "serve", cfg["repo"], "--omni", "--model-class-name", cfg["cls"],
         "--deploy-config", str(deploy), "--no-guardrails", "--port", str(port)],
        env=dict(os.environ, VLLM_OMNI_VIDEO_SYNC_TIMEOUT=cfg["timeout"], **var_env), stdout=log, stderr=subprocess.STDOUT,
    )
    base = f"http://127.0.0.1:{port}"
    result: dict = {"variant": variant, "frames": frames}
    try:
        result["ready_s"] = _wait_ready(proc, port)

        def run(tag: str) -> float:
            e = dict({"resolution": _bucket(size), key: {"control_path": req["control"]}}, **extra_over,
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


@app.function(image=light, volumes={HF: VOL}, timeout=1800, cpu=4, memory=32768)
def gaps(profile_dir: str, min_gap_ms: float = 2.0) -> dict:
    """Find GPU-idle gaps in a saved torch trace and the CPU ops running during them."""
    import gzip
    from collections import Counter

    traces = sorted(p for p in Path(profile_dir).rglob("*") if p.is_file() and p.suffix in (".json", ".gz"))
    out: dict = {}
    for p in traces:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt") as f:
            ev = json.load(f).get("traceEvents", [])
        kern = sorted((e["ts"], e["ts"] + e["dur"]) for e in ev if e.get("cat") == "kernel" and "dur" in e)
        cpu = [e for e in ev if e.get("cat") in ("cpu_op", "user_annotation", "python_function") and "dur" in e]
        if not kern:
            continue
        # merge kernel intervals, collect gaps
        merged = [list(kern[0])]
        for s, e in kern[1:]:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        span = merged[-1][1] - merged[0][0]
        busy = sum(e - s for s, e in merged)
        gap_list = [(merged[i][1], merged[i + 1][0]) for i in range(len(merged) - 1)
                    if merged[i + 1][0] - merged[i][1] >= min_gap_ms * 1000]
        blame: Counter = Counter()
        for gs, ge in gap_list:
            # longest-overlapping top-level-ish CPU op names during the gap
            for e in cpu:
                s, d = e["ts"], e["ts"] + e["dur"]
                ov = min(d, ge) - max(s, gs)
                if ov > 0.5 * (ge - gs) and e["dur"] < 5 * (ge - gs) + 50_000:
                    blame[e["name"][:100]] += ov
        out[p.name] = {
            "span_ms": round(span / 1000, 1),
            "gpu_busy_ms": round(busy / 1000, 1),
            "gaps_over_min": len(gap_list),
            "gap_ms_total": round(sum(ge - gs for gs, ge in gap_list) / 1000, 1),
            "largest_gaps_ms": sorted((round((ge - gs) / 1000, 1) for gs, ge in gap_list), reverse=True)[:15],
            "blame_ms": {k: round(v / 1000, 1) for k, v in blame.most_common(25)},
        }
    print(json.dumps(out, indent=2), flush=True)
    return out


@app.function(image=light, volumes={HF: VOL}, timeout=1800, cpu=4, memory=32768)
def chunk_times(profile_dir: str, fn_substr: str = "): _run_chunk") -> dict:
    """GPU span per pipeline chunk: kernels whose launches happened inside each
    `_run_chunk` Python call (matched via launch->kernel correlation ids).
    Also reports GPU time of kernels launched inside other key Python functions."""
    import gzip
    import statistics

    traces = sorted(p for p in Path(profile_dir).rglob("*") if p.is_file() and p.suffix in (".json", ".gz"))
    out: dict = {}
    for p in traces:
        opener = gzip.open if p.suffix == ".gz" else open
        with opener(p, "rt") as f:
            ev = json.load(f).get("traceEvents", [])
        kernels = {}
        for e in ev:
            if e.get("cat") == "kernel" and "dur" in e:
                cid = e.get("args", {}).get("correlation")
                if cid is not None:
                    kernels[cid] = (e["ts"], e["ts"] + e["dur"], e.get("args", {}).get("stream"))
        launches = sorted(
            (e["ts"], e.get("args", {}).get("correlation"))
            for e in ev if e.get("cat") == "cuda_runtime" and "Launch" in e.get("name", "")
        )
        launch_ts = [t for t, _ in launches]

        import bisect

        def gpu_span(s: float, e: float):
            lo, hi = bisect.bisect_left(launch_ts, s), bisect.bisect_right(launch_ts, e)
            ks = [kernels[c] for _, c in launches[lo:hi] if c in kernels]
            if not ks:
                return None
            busy = sum(k[1] - k[0] for k in ks)
            return min(k[0] for k in ks), max(k[1] for k in ks), busy

        def calls(substr: str):
            return sorted((e["ts"], e["ts"] + e["dur"]) for e in ev
                          if e.get("cat") == "python_function" and substr in e.get("name", "") and "dur" in e)

        chunks = []
        for s, e in calls(fn_substr):
            r = gpu_span(s, e)
            if r:
                chunks.append({"gpu_span_ms": round((r[1] - r[0]) / 1000, 2), "gpu_busy_ms": round(r[2] / 1000, 2)})
        spans = [c["gpu_span_ms"] for c in chunks]
        res = {"num_chunks": len(chunks), "chunks": chunks}
        if spans:
            # Start of consecutive chunks -> steady-state interval on the GPU
            starts = []
            for s, e in calls(fn_substr):
                r = gpu_span(s, e)
                if r:
                    starts.append(r[0])
            intervals = [round((b - a) / 1000, 2) for a, b in zip(starts, starts[1:])]
            res["chunk_interval_ms"] = intervals
            tail = intervals[len(intervals) // 2:] or intervals
            res["steady_interval_ms_median"] = statistics.median(tail) if tail else None
        for name in ("_encode_video_tensor", "_prepare_conditioning", "_ensure_text_kv", "decode_wan_causal_chunk", "_decode_live_latents", "finish"):
            tot = 0.0
            for s, e in calls(name):
                r = gpu_span(s, e)
                if r:
                    tot += r[2]
            res[f"gpu_busy_ms[{name}]"] = round(tot / 1000, 1)
        out[p.name] = res
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "chunks"} for k, v in out.items()}, indent=2), flush=True)
    return out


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
