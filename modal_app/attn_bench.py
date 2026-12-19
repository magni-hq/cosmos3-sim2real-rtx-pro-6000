"""Attention time vs query and key length at the Cosmos3 DiT shape (32 heads, GQA 8).

    modal run modal_app/attn_bench.py

The flash kernel hands out (64-query block x head) units to 188 SMs, so time
should step when ceil(M / 64) * 32 crosses a multiple of 188.
"""

import modal

image = modal.Image.from_registry("vllm/vllm-omni:cosmos3").entrypoint([])
app = modal.App("cosmos3-attn-bench")


@app.function(image=image, gpu="RTX-PRO-6000", timeout=900)
def bench():
    import math
    import time

    import torch
    import torch.nn.functional as F

    def timed(f, n=60):
        for _ in range(10):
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

    backends = {"flash": torch.nn.attention.SDPBackend.FLASH_ATTENTION, "cudnn": torch.nn.attention.SDPBackend.CUDNN_ATTENTION}
    # key length = text + 2W spans of 400 tokens
    for w in (8, 12):
        k_len = 450 + 2 * w * 400
        for name, be in backends.items():
            row = {}
            for m in (64, 128, 192, 256, 320, 352, 384, 390, 400, 448, 512, 704, 768):
                q = torch.randn(1, 32, m, 128, device="cuda", dtype=torch.bfloat16)
                k = torch.randn(1, 32, k_len, 128, device="cuda", dtype=torch.bfloat16)
                v = torch.randn_like(k)
                with torch.nn.attention.sdpa_kernel(be):
                    row[m] = timed(lambda: F.scaled_dot_product_attention(q, k, v))
            units = {m: round(math.ceil(m / 64) * 32 / 188, 2) for m in row}
            print(f"w{w} K={k_len} {name}", row, flush=True)
    print("waves", units)

    # GQA input as the model has it: q [1, M, 32, 128], k/v [1, K, 8, 128].
    flash, cudnn = backends["flash"], backends["cudnn"]

    def cudnn_gqa(q, k, v):  # expand K/V heads with a copy
        q, k, v = (t.transpose(1, 2) for t in (q, k.repeat_interleave(4, 2), v.repeat_interleave(4, 2)))
        with torch.nn.attention.sdpa_kernel(cudnn):
            return F.scaled_dot_product_attention(q, k, v).transpose(1, 2)

    def cudnn_fused(q, k, v):
        with torch.nn.attention.sdpa_kernel(cudnn):
            return F.scaled_dot_product_attention(*(t.transpose(1, 2) for t in (q, k, v)), enable_gqa=True).transpose(1, 2)

    def flash_grouped(q, k, v):  # KV groups as batch, each broadcast over 4 query heads
        m, n = q.shape[1], k.shape[1]
        q = q.view(m, 8, 4, 128).permute(1, 2, 0, 3)
        k, v = (t[0].transpose(0, 1).unsqueeze(1).expand(8, 4, n, 128) for t in (k, v))
        with torch.nn.attention.sdpa_kernel(flash):
            return F.scaled_dot_product_attention(q, k, v).permute(2, 0, 1, 3).reshape(1, m, 32, 128)

    import vllm.vllm_flash_attn  # noqa: F401  registers _vllm_fa2_C

    def fa2(splits):
        """vLLM's FlashAttention 2 KV-cache path, native GQA, keys split over `splits` units."""
        def run(q, k, v):
            return torch.ops._vllm_fa2_C.fwd_kvcache(
                q, k, v, None, None, None, None, None, None, None, None, None, None,
                128**-0.5, False, -1, -1, 0.0, False, splits)[0]
        run.__name__ = f"fa2kv_s{splits}"
        return run

    def fa2_grouped(splits):
        """Same kernel on flash_grouped's layout: K/V groups as batch, stride-0 heads."""
        def run(q, k, v):
            m, n = q.shape[1], k.shape[1]
            q = q.view(m, 8, 4, 128).transpose(0, 1)
            k, v = (t[0].transpose(0, 1).unsqueeze(2).expand(8, n, 4, 128) for t in (k, v))
            return torch.ops._vllm_fa2_C.fwd_kvcache(
                q, k, v, None, None, None, None, None, None, None, None, None, None,
                128**-0.5, False, -1, -1, 0.0, False, splits)[0].transpose(0, 1).reshape(1, m, 32, 128)
        run.__name__ = f"fa2grp_s{splits}"
        return run

    for w in (6, 8, 10):  # 6 is about w8 with thinned pinned frames
        for m in (390, 510, 920):
            n = 450 + 2 * w * m
            buf = torch.randn(2, 1, n + 800, 8, 128, device="cuda", dtype=torch.bfloat16)  # K/V live in a larger buffer
            q, k, v = torch.randn(1, m, 32, 128, device="cuda", dtype=torch.bfloat16), buf[0][:, :n], buf[1][:, :n]
            kk, vv = (t.float().repeat_interleave(4, 2).transpose(1, 2) for t in (k, v))
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                ref = F.scaled_dot_product_attention(q.float().transpose(1, 2), kk, vv).transpose(1, 2)
            row = {}
            for f in (cudnn_fused, flash_grouped, *(fa2(x) for x in (1, 2, 3, 4, 5, 6))):
                try:
                    err = ((f(q, k, v).float() - ref).norm() / ref.norm()).item()
                    row[f.__name__] = (timed(lambda: f(q, k, v)), f"err {err:.1e}")
                except Exception as e:  # noqa: BLE001
                    row[f.__name__] = repr(e)[:120]
            print(f"GQA w{w} M={m}", row, flush=True)


@app.local_entrypoint()
def main():
    bench.remote()
