"""Tile-shape sweep for the FP8 GEMM at Cosmos3 DiT shapes, against vLLM's kernel.

    modal run modal_app/tile_bench.py
"""

from pathlib import Path

import modal

HERE = Path(__file__).parent
image = (
    modal.Image.from_registry("vllm/vllm-omni:cosmos3")
    .entrypoint([])
    .run_commands("git clone --depth 1 https://github.com/NVIDIA/cutlass.git /opt/cutlass && git -C /opt/cutlass log -1 --format=%H")
    .add_local_file(str(HERE / "kernels" / "fp8_gemm.cu"), "/k/fp8_gemm.cu")
)
app = modal.App("cosmos3-tile-bench")
TILES = [(64, 128, 1, 1), (64, 64, 1, 1), (64, 256, 1, 1), (64, 192, 1, 1), (64, 32, 1, 1), (128, 64, 1, 1)]
SHAPES = {"qo": (4096, 4096), "kv": (4096, 1024), "kv_fused": (4096, 2048), "up": (4096, 12288), "up_fused": (4096, 24576), "down": (12288, 4096),
          "qkv_fused": (4096, 6144)}


@app.function(image=image, gpu="RTX-PRO-6000", timeout=1500, cpu=16, memory=32768)
def bench() -> dict:
    import ctypes
    import subprocess
    import time

    import torch
    from vllm import _custom_ops as ops

    def build(t):
        so = "/tmp/g_{}_{}_{}_{}.so".format(*t)
        cmd = ["nvcc", "-std=c++17", "-O3", "--expt-relaxed-constexpr", "--expt-extended-lambda", "-arch=sm_120a", "-shared",
               "-Xcompiler=-fPIC", "-I/opt/cutlass/include", "-I/opt/cutlass/tools/util/include", "-DCUTLASS_ENABLE_TENSOR_CORE_MMA=1",
               f"-DTILE_M={t[0]}", f"-DTILE_N={t[1]}", f"-DCLUSTER_M={t[2]}", f"-DCLUSTER_N={t[3]}", "/k/fp8_gemm.cu", "-o", so]
        return so, subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    jobs = {t: build(t) for t in TILES}
    libs = {}
    for t, (so, p) in jobs.items():
        log = p.communicate()[0]
        if p.returncode:
            errs = [x for x in log.splitlines() if "error" in x]
            print(t, "BUILD FAILED", "\n".join((errs or log.splitlines())[:3])[:500], flush=True)
            continue
        f = ctypes.CDLL(so).fp8_gemm
        f.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 3 + [ctypes.c_float, ctypes.c_void_p]
        libs[t] = f

    if len(libs) < 2:
        print(subprocess.run("grep -rn 'struct Kernel.*Pingpong' /opt/cutlass/include/cutlass/gemm/dispatch_policy.hpp", shell=True, capture_output=True, text=True).stdout)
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

    stream = torch.cuda.current_stream().cuda_stream
    one = torch.ones(1, device="cuda")
    out: dict = {}
    for name, (k, n) in SHAPES.items():
        w = (torch.randn(n, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
        for m in (390, 400, 780, 800):
            a = (torch.randn(m, k, device="cuda") * 0.5).to(torch.float8_e4m3fn)
            ref = ops.cutlass_scaled_mm(a, w.t(), one, one, torch.bfloat16)
            row = {"vllm": timed(lambda: ops.cutlass_scaled_mm(a, w.t(), one, one, torch.bfloat16))}
            d = torch.empty(m, n, device="cuda", dtype=torch.bfloat16)
            for t, f in libs.items():
                def call():
                    return f(d.data_ptr(), a.data_ptr(), w.data_ptr(), m, n, k, 1.0, stream)
                d.zero_()
                rc = call()
                torch.cuda.synchronize()
                key = "x".join(map(str, t))
                if rc:
                    row[key] = f"rc{rc}"
                    continue
                err = ((d.float() - ref.float()).norm() / ref.float().norm()).item()
                row[key] = timed(call) if err < 1e-3 else f"WRONG err={err:.3g}"
            out[f"{name} K{k} N{n} M{m}"] = row
            print(f"{name} K{k} N{n} M{m}", row, flush=True)
    return out


@app.local_entrypoint()
def main():
    bench.remote()
