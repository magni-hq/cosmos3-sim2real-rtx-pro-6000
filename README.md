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
```

## Status

- [ ] Baselines reproduced (Transfer 8.3 fps, Bimanual 20.6 fps)
- [ ] Profile per chunk
- [ ] FP8 / NVFP4 / CUDA graphs: fps and quality
- [ ] 30 fps live split-screen demo
