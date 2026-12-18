"""Numerical check of the fused FP8 GEMMs against separate ones, on real DiT weights.

    modal run modal_app/fuse_check.py

Compares both to the BF16 product, so the fusion error can be read against the
FP8 quantization error it sits on top of.
"""

import modal

image = modal.Image.from_registry("vllm/vllm-omni:cosmos3").entrypoint([])
app = modal.App("cosmos3-fuse-check")
VOL = modal.Volume.from_name("cosmos3-hf-cache")


@app.function(image=image, gpu="RTX-PRO-6000", volumes={"/hf": VOL}, timeout=900)
def check():
    import json
    from pathlib import Path

    import torch
    from safetensors import safe_open
    from vllm import _custom_ops as ops

    snap = next(Path("/hf/hub").glob("models--nvidia--Cosmos3-Nano-Sim-Transfer/snapshots/*"))
    where = {}
    for idx in snap.rglob("*.safetensors.index.json"):
        for k, f in json.loads(idx.read_text())["weight_map"].items():
            where[k] = idx.parent / f
    if not where:
        for f in snap.rglob("*.safetensors"):
            with safe_open(f, "pt") as s:
                where.update({k: f for k in s.keys()})

    def load(k):
        with safe_open(where[k], "pt") as s:
            return s.get_tensor(k).cuda().to(torch.bfloat16)

    up = sorted(k for k in where if "gen" in k and k.endswith("up_proj.weight"))
    print(len(up), "gen up_proj tensors, e.g.", up[:2])

    def quant(x):  # same per-token scheme as vLLM's QuantFP8
        s = x.float().abs().amax(-1, keepdim=True) / 448.0
        return (x.float() / s).clamp(-448, 448).to(torch.float8_e4m3fn), s

    rel = lambda a, b: ((a.float() - b.float()).norm() / b.float().norm()).item()
    for key in (up[0], up[len(up) // 2]):
        stem = key.removesuffix("up_proj.weight")
        attn = stem.replace("mlp_moe_gen.", "").replace("mlp.", "")
        qkv = [next((k for k in where if k.startswith(attn) and any(k.endswith(e) for e in ends)), None)
               for ends in (("add_q_proj.weight", "q_proj_moe_gen.weight", "to_q.weight"),
                            ("add_k_proj.weight", "k_proj_moe_gen.weight", "to_k.weight"),
                            ("add_v_proj.weight", "v_proj_moe_gen.weight", "to_v.weight"))]
        for tag, keys in (("gate+up", [stem + "gate_proj.weight", key]), ("q+k+v", qkv)):
            if None in keys:
                print(tag, "keys not found near", attn, [k for k in where if k.startswith(attn)][:20])
                continue
            ws = [load(k) for k in keys]
            qs, ss = [], []
            for w in ws:
                s = (w.float().abs().max() / 448.0).reshape(1)
                q, _ = ops.scaled_fp8_quant(w, scale=s)
                qs.append(q)
                ss.append(s)
            torch.manual_seed(0)
            for m in (400, 800):
                x = (torch.randn(m, 4096, device="cuda") * torch.rand(1, 4096, device="cuda").exp()).to(torch.bfloat16)
                xq, xs = quant(x)
                sep = [ops.cutlass_scaled_mm(xq, q.t(), xs, s, torch.bfloat16) for q, s in zip(qs, ss)]
                fw = torch.cat(qs, 0).t()
                fs = torch.cat([s.expand(q.shape[0]) for q, s in zip(qs, ss)]).reshape(-1, 1).contiguous()
                fused = ops.cutlass_scaled_mm(xq, fw, xs, fs, torch.bfloat16).split([q.shape[0] for q in qs], -1)
                for k, w, a, b in zip(keys, ws, sep, fused):
                    ref = x.float() @ w.float().t()
                    print(f"{tag} M{m} {k.split('.')[-2]}: fused vs separate {rel(b, a):.2e}, "
                          f"equal {(a == b).float().mean().item():.4f}; vs BF16: separate {rel(a, ref):.4e}, fused {rel(b, ref):.4e}")


@app.local_entrypoint()
def main():
    check.remote()
