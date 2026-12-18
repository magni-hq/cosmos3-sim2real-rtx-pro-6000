# Live sim-to-real on one RTX PRO 6000 (NVIDIA Cosmos 3 Nano Sim)

**Demo:** split screen. Left, a crude simulator (grey boxes, depth or
segmentation). Right, the same scene as photoreal video, in real time, while
someone drives through it. Change the prompt and it becomes night, rain or fog.

**Engineering goal:** run NVIDIA's Cosmos 3 Nano Sim-Transfer at **30 fps,
480p** on a single RTX PRO 6000 Blackwell Server Edition (96 GB, sm_120).
NVIDIA's own number on this GPU is **8.3 fps**, so we need about 3.6x.

## Models

| Model | What it does | NVIDIA 480p fps, 1 GPU (vLLM-Omni, BF16) |
| --- | --- | --- |
| [`nvidia/Cosmos3-Nano-Sim-Transfer`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer) | depth / segmentation / edge / blur video + text -> photoreal RGB, causal, 4 steps, 30 fps output | RTX PRO 6000 **8.3**, H100 14.6, GB200 24.5 |
| [`nvidia/Cosmos3-Nano-Sim-Bimanual`](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Bimanual) | image + robot actions (+ camera) -> video, rolling KV cache, joystick-drivable | RTX PRO 6000 **20.6**, H100 32.6, GB200 54.1 |

Both are 15-16B params (Mixture-of-Transformers), BF16, built on
[`nvidia/Cosmos3-Nano`](https://huggingface.co/nvidia/Cosmos3-Nano).
License: **OpenMDW-1.1**, which allows commercial use. Only BF16 is officially
tested; NVIDIA publishes a static FP8 checkpoint of the base Nano model.

Code: <https://github.com/NVIDIA/cosmos>,
<https://github.com/NVIDIA/cosmos-framework>.

## Measured baselines (Modal RTX PRO 6000 Blackwell Server Edition, driver 620.70)

Official `vllm/vllm-omni:cosmos3` image, BF16, guardrails off, 121 frames,
steady state (warmup run excluded). `modal_app/cosmos_bench.py`, raw numbers in
`results/*/result.json`.

| Model | Input | Steady fps | NVIDIA | Peak VRAM | Power |
| --- | --- | --- | --- | --- | --- |
| Sim-Transfer | example2 depth, 832x480 | **8.33-8.56** | 8.3 | 43.7 GB | 553 W |
| Sim-Bimanual | agibot_mixed_007, 480p | **22.1-24.5** | 20.6 | 58.3 GB | 545 W |

Both match NVIDIA. Sim-Transfer needs ~3.6x for 30 fps live; Bimanual ~1.3x.
The card hits its ~550-600 W limit, so this is compute-bound, not idle time.
Preview: `results/sim2real_baseline_split.mp4`, `results/bimanual_baseline.mp4`.

## Where the time goes (torch profiler, BF16 baseline, 61 frames)

Each latent frame (4 output frames) runs 6 DiT forwards: control commit,
4 denoise steps, clean commit. GPU kernel time split:

| Bucket | Share |
| --- | --- |
| DiT GEMMs (cuBLAS/CUTLASS sm80-style BF16 kernels) | ~41% |
| Wan VAE convs + NCHW/NHWC transposes (control encode + decode) | ~29% |
| Attention (cuDNN flash, sm80 path) | 14% |
| norms / elementwise / copies | ~16% |

Plus ~23% of wall time with the GPU idle between kernels.

## Optimization log (example2 depth, 832x480, 121 frames, steady fps)

| Variant | fps | PSNR vs BF16 |
| --- | --- | --- |
| BF16 eager (NVIDIA config) | 8.4-8.5 | ref |
| + torch.compile | 9.2 | 35.5 dB |
| + CUDA graphs | 9.1 | 35.5 dB |
| history window 16 frames | 9.4 | 34.2 dB |
| online FP8 (W8A8 dynamic) | 9.5 | 31.4 dB |
| online FP8 + compile | 10.3 | 31.2 dB |
| VAE channels_last | 9.0 | 34.8 dB |
| online FP8 + compile + VAE channels_last | **10.65** | 31.2 dB |
| FlashInfer attention | fails: cute-dsl kernels only target sm_100/103 | - |

These end-to-end numbers include CPU mp4 decode of the control video (~0.57 s
per request) and mp4 encode of the output, which a live pipeline never pays.

## Steady-state per-frame cost (what matters for live)

From the torch trace (kernels matched to each `_run_chunk` via launch
correlation ids), best config, 832x480. One chunk = 1 latent frame = 4 output
frames; 30 fps needs <= 133 ms per chunk.

| Item | GPU ms per chunk |
| --- | --- |
| **Chunk interval, steady** | **~248 (=16.1 fps)**, grows 234->266 as history grows |
| Wan VAE decode (side stream, contends with DiT) | ~69 |
| Wan VAE encode of control frames | ~17.5 |
| DiT, 6 forwards (~15 ms GEMM + ~8 ms attention each) | ~160-180 |

Real gap to 30 fps: ~1.85x, not 3.6x.

Online FP8 needs a one-line patch (`modal_app/patches/apply.py`): the Sim
loader insists every parameter, including load-time `weight_scale`, comes
from the checkpoint.

## Plan

1. **Reproduce the baselines.** Serve both models with the official
   `vllm/vllm-omni:cosmos3` image on the RTX PRO 6000, run the bundled sample
   inputs, and confirm 8.3 / 20.6 fps (`scripts/client/bench.py`).
2. **Profile.** Where the time goes per chunk: DiT forward, attention over the
   KV cache, VAE encode of the control video, VAE decode, host overhead.
3. **Speed up, measuring quality at each step:**
   - FP8, then NVFP4, for the DiT on Blackwell
   - CUDA graphs for the fixed-shape 4-step loop
   - fused attention over the rolling cache (sinks + window)
   - overlapping VAE encode/decode with the DiT on separate streams
   - smaller cache windows, lighter VAE decode
4. **Live demo.** A simulator (CARLA, Isaac Sim or a simple three.js scene)
   streams depth/segmentation frames into the server, and a web page shows sim
   and photoreal side by side, with a prompt box for weather and time of day.
   Per-frame streaming control isn't in the public API yet (it takes a
   server-side control video plus `session_id`), so this needs a streaming
   path in the server.

## Layout

```
modal_app/cosmos_bench.py    same benchmark on a Modal RTX PRO 6000 (download, bench)
```

## Status

- [x] Baselines reproduced on Modal RTX PRO 6000 (Transfer 8.5 fps, Bimanual 24 fps)
- [ ] Profile per chunk
- [ ] FP8 / NVFP4 / CUDA graphs: fps and quality
- [ ] 30 fps live split-screen demo
