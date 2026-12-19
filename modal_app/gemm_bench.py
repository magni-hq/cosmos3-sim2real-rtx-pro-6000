"""FP8 vs NVFP4 GEMM time at the Cosmos3 DiT layer shapes.

    modal run modal_app/gemm_bench.py

M is the token count of one forward: 390 (832x480), 400 (640x640), and twice
that for the merged commit. Uses vLLM's prebuilt sm_120 CUTLASS kernels.
"""

import json

import modal

image = modal.Image.from_registry("vllm/vllm-omni:cosmos3").entrypoint([])
app = modal.App("cosmos3-gemm-bench")
SHAPES = {"q/o 4096->4096": (4096, 4096), "k/v 4096->1024": (4096, 1024),
          "mlp up 4096->12288": (4096, 12288), "mlp down 12288->4096": (12288, 4096)}
MS = [128, 192, 256, 320, 384, 390, 400, 448, 512, 640, 768, 780, 800, 1024, 1530, 1840, 2760]


@app.function(image=image, gpu="RTX-PRO-6000", timeout=900)
def bench() -> dict:
    import time

    import torch
    from vllm import _custom_ops as ops

    def timed(f, n=200):
        for _ in range(20):
            f()
        best = float("inf")
        for _ in range(3):
            torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(n):
                f()
            torch.cuda.synchronize()
            best = min(best, (time.perf_counter() - t) / n)
        return round(best * 1e6, 1)

    out: dict = {}
    for name, (k, n) in SHAPES.items():
        w8 = torch.rand(n, k, device="cuda").to(torch.float8_e4m3fn).t()  # column-major, as vLLM stores it
        w4 = torch.randint(0, 256, (n, k // 2), device="cuda", dtype=torch.uint8)
        w4s = torch.ones(n, k // 16, device="cuda").to(torch.float8_e4m3fn)
        one = torch.ones(1, device="cuda")
        rows = {}
        for m in MS:
            a8 = torch.rand(m, k, device="cuda").to(torch.float8_e4m3fn)
            a4 = torch.randint(0, 256, (m, k // 2), device="cuda", dtype=torch.uint8)
            a4s = torch.ones(-(-m // 128) * 128, k // 16, device="cuda").to(torch.float8_e4m3fn)
            row = {
                "fp8_us": timed(lambda: ops.cutlass_scaled_mm(a8, w8, one, one, torch.bfloat16)),
                "fp4_us": timed(lambda: ops.cutlass_scaled_fp4_mm(a4, w4, a4s, w4s, one, torch.bfloat16)),
            }
            rows[m] = row
        out[name] = rows
    return out


@app.local_entrypoint()
def main():
    for name, rows in bench.remote().items():
        print(name)
        for m, r in rows.items():
            print("  M", m, json.dumps(r))
