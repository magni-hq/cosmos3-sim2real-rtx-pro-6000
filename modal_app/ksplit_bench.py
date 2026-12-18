"""Time the K-split FP8 GEMM (kernels/fp8_gemm.cu) for the projections that cannot be fused.

    modal run modal_app/ksplit_bench.py

Times include summing the slices. Errors are against the BF16 product, next to
vLLM's own kernel, so any extra rounding shows up.
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent
CUTLASS_SHA = "e85fea63e8f7c25dbfef3077ba440dab3a033f3a"
image = (
    modal.Image.from_registry("vllm/vllm-omni:cosmos3")
    .entrypoint([])
    .run_commands("git clone https://github.com/NVIDIA/cutlass.git /opt/cutlass", f"git -C /opt/cutlass checkout {CUTLASS_SHA}")
    .add_local_file(str(HERE / "kernels" / "fp8_gemm.cu"), "/k/fp8_gemm.cu")
)
app = modal.App("cosmos3-ksplit-bench")
TILES = [(128, 128), (64, 128), (64, 192), (64, 256)]
SHAPES = {"down": (12288, 4096), "out": (4096, 4096)}


@app.function(image=image, gpu="RTX-PRO-6000", timeout=1500, cpu=16, memory=32768)
def bench():
    import ctypes
    import subprocess
    import time

    import torch
    from vllm import _custom_ops as ops

    def build(t):
        so = f"/tmp/g_{t[0]}_{t[1]}.so"
        return so, subprocess.Popen(
            ["nvcc", "-std=c++17", "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-arch=sm_120a", "-shared",
             "-Xcompiler=-fPIC", "-I/opt/cutlass/include", "-I/opt/cutlass/tools/util/include", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
             f"-DTILE_M={t[0]}", f"-DTILE_N={t[1]}", "/k/fp8_gemm.cu", "-o", so],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    libs = {}
    for t, (so, p) in {t: build(t) for t in TILES}.items():
        log = p.communicate()[0]
        if p.returncode:
            print(t, "BUILD FAILED", "\n".join([x for x in log.splitlines() if "error" in x][:3])[:600], flush=True)
            continue
        libs[t] = ctypes.CDLL(so).fp8_gemm_ksplit
        libs[t].argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 4 + [ctypes.c_float, ctypes.c_void_p]
    if not libs:
        raise SystemExit("no tile built")

    def timed(f, n=200):
        for _ in range(20):
            f()
        best = float("inf")
        for _ in range(3):
            torch.cuda.synchronize()
            s = time.perf_counter()
            for _ in range(n):
                f()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - s) / n)
        return round(best * 1e6, 1)

    stream, one = torch.cuda.current_stream().cuda_stream, torch.ones(1, device="cuda")
    for name, (k, n) in SHAPES.items():
        w = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        for m in (390, 400, 780, 800):
            a = (torch.randn(m, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
            exact = a.float() @ w.float().t()
            err = lambda x: ((x.float() - exact).norm() / exact.norm()).item()
            base = lambda: ops.cutlass_scaled_mm(a, w.t(), one, one, torch.bfloat16)
            row = {"vllm": (timed(base), f"{err(base()):.1e}")}
            for t, f in libs.items():
                for splits in (2, 3, 4, 6, 8):
                    if k % splits or (k // splits) % 16:
                        continue
                    parts = torch.empty(splits, m, n, device="cuda", dtype=torch.bfloat16)

                    def call():
                        rc = f(parts.data_ptr(), a.data_ptr(), w.data_ptr(), m, n, k, splits, 1.0, stream)
                        if rc:
                            raise RuntimeError(rc)
                        return parts.sum(0, dtype=torch.float32).to(torch.bfloat16)

                    try:
                        e = err(call())
                        row[f"{t[0]}x{t[1]}/{splits}"] = (timed(call), f"{e:.1e}") if e < 1e-2 else f"WRONG {e:.1e}"
                    except RuntimeError as exc:
                        row[f"{t[0]}x{t[1]}/{splits}"] = f"rc {exc}"
            best = sorted((v[0], key, v[1]) for key, v in row.items() if isinstance(v, tuple))[:4]
            bad = {key: v for key, v in row.items() if not isinstance(v, tuple)}
            print(f"{name} M{m} vllm {row['vllm']} best {best} bad {dict(list(bad.items())[:3])}", flush=True)


@app.local_entrypoint()
def main():
    bench.remote()
