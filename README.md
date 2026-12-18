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

## Current best: fast codecs, merged commits, bounded history

Unprofiled per-chunk time from CUDA events (`modal_app/patches/chunk_timer.py`),
121-frame clips, median of the second half. One chunk = 4 output frames, so
30 fps needs <= 133.3 ms. Encoding the control frames is not included and adds
~1.1 ms per chunk.

"Fast" = online FP8 + compile + TAEHV control encoder + TAEHV-Super decoder +
merged clean/control commit. wN keeps N latent frames of history (1 is a sink).

| Config | depth 832x480 | segmentation 832x480 | robot arm, depth 640x640 |
| --- | --- | --- | --- |
| NVIDIA config, full history | 396-400 ms, still rising | 396-399 ms | 401 ms |
| Fast, full history | 224 ms, still rising | - | - |
| Fast, w12 | 165 ms (24.2 fps) | - | - |
| Fast, w8 | 144 ms (27.9 fps) | - | - |
| Fast, w6 | 132 ms (30.4 fps) | 133-134 ms | 133 ms |
| Fast, w5 | - | 124 ms (32.1 fps) | 128 ms (31.4 fps) |
| Fast, w4 | - | 119 ms (33.7 fps) | 122 ms (32.9 fps) |

**Short history costs quality on the robot scene.** w6 and below show debris
around the gripper, stray cables, and at w4 the picked-up toy back on the table.
The history is the cause, not the other speedups: NVIDIA's BF16 config cut to w6
mangles the gripper too, while Fast with full history is clean. w8 has slight
smearing in fast motion, w12 is nearly clean.

### Fused projections and flash attention: w10 at 30 fps

At 390-400 tokens, vLLM's FP8 kernels leave most of the 188 SMs idle
(`modal_app/gemm_bench.py`): 4096->1024 costs 32 us, the same as 4096->2048.
Fusing the projections that share an input (Q/K/V, and gate/up in the MLP) runs
the same math in fewer, wider GEMMs (`modal_app/patches/fused_linear.py`).

| Robot arm, 640x640 | Fast | + fused | + 64-row tiles | + flash attention |
| --- | --- | --- | --- | --- |
| w8 | 144.7 ms | 132.0-133.3 ms | 129.3 ms | 121.6 ms (32.9 fps) |
| w10 | - | 143.4 ms | 140.7 ms | **131.3 ms (30.5 fps)** |
| w12 | 168.4 ms | 154.9 ms | 152.2 ms | 139.4 ms (28.7 fps) |

Flash attention: at 400 query tokens PyTorch's flash kernel takes 187-265 us
(w8-w12) against 225-327 us for the default cuDNN one, at the same error versus
exact math (`modal_app/attn_bench.py`). Broadcasting each K/V group over its
query heads with stride 0 avoids copying K/V (`modal_app/patches/flash_gqa.py`).

The w10 setup (all columns) on the person clips at 832x480: 132.0 ms on depth,
131.8 ms on segmentation (30.3 fps). The w8 setup without flash attention on the person clips at 832x480: 131.0 ms (30.5
fps) on depth, 127.9 ms (31.3 fps) on segmentation. Remaining quality gap:
in fast motion the gripper (robot clip) smears clearly at w8, wobbles a little at
w10, and is close to the BF16 baseline at w12.

The tiles column replaces the two fused GEMMs with our own CUTLASS builds
(`modal_app/kernels/fp8_gemm.cu`, tiles 64x256 and 64x192) below 512 tokens.

The fused GEMMs are bit-exact on real weights (`modal_app/fuse_check.py`), and
without torch.compile the fused and separate videos are identical. With
torch.compile, different rounding changes details the control does not pin down
(here, the table colour).

Tried and dropped: keeping only the latest 1-2 control frames in history (w8 at
130 ms, but the toy reappears), and NVFP4, whose vLLM kernels are no faster than
FP8 at this token count (34 vs 32 us for 4096->4096).

- Each extra latent frame of history costs ~5-6 ms per chunk.
- SageAttention 2 measured 216 vs 224 ms (full history): not worth the build.
- CUDA graphs with w8: 145 ms, no gain over compile.
- TAEHV encoder: 1.07 vs ~17.5 ms per latent, cosine 0.995 to the Wan latents
  on depth (`modal_app/encoder_check.py`). It sees 3 frames ahead, which adds
  ~100 ms of input latency when live.

## Live streaming

`modal_app/cosmos_bench.py::live` feeds a control clip at a real 30 fps over a
local socket and times every generated frame (`modal_app/patches/live_bridge.py`).
Robot arm, depth, 640x640, 601 frames (20 s), driver on the same machine:

| History | Output fps | Chunk gap (median / p95) | Latency, control in -> frame out |
| --- | --- | --- | --- |
| w8, 1 pinned, no split kernels | 29.96 | 133.3 / 135.9 ms | 267 ms median, flat over 20 s |
| **w9, 4 pinned** | **29.95** | 133.3 / 137.9 ms | **276 ms median, 334 ms p95, flat over 20 s** |
| w10, 1 pinned | 29.94 | 133.3 / 136.3 ms | 277 ms median, flat over 20 s |
| w10, 4 pinned | 29.63 | 134.7 / 137.9 ms | grows from 271 to 502 ms: just misses |

w10 costs the same with 1 or 4 pinned frames; the two runs were on different
machines, so w10 sits right on the limit and w9 is the safe choice.

About 200 ms of the latency is inherent: a chunk covers 4 frames and the TAEHV
encoder looks 3 frames ahead. Network, video encoding and display are not
included. Live costs ~5-7 ms per chunk more than the offline runs above.

Pinning 4 first frames also keeps appearance when something leaves view: with
one pinned frame the yellow and black gripper returns pink after 19 s, with four
it returns yellow.

### Split kernels, and how much is left

`+split` uses FlashAttention 2 with each query block's keys split over 5 work
units, and a K-split GEMM for the MLP down-projection of the merged commit
(`modal_app/ksplit_bench.py`). Driving clip, 832x480: w8 123.0 -> 118.0 ms (33.9
fps), w10 125.0 ms (32.0 fps).

In the profile, kernels now fill nearly the whole chunk: 67% GEMM, 27%
attention. Estimated from the best sustained FP8 rate measured on this card
(~310 TMAC/s, in the widest fused GEMM), the floor for this model and sampler is
roughly 100 ms per chunk, so w8 is at about 85% of it.

## Driving demo in the browser

`modal_app/demo.py` serves `web/`: a procedural city you drive with the keyboard
on the left, the generated view on the right, with a choice of looks. The page
renders the city as segmentation, sends it as H.264 at 30 Hz, and gets H.264
back over a direct tunnel.

Measured from a laptop over the internet, w8 with 4 pinned frames, 832x480:
**30 fps (28-32 in every second of a 15 s window), ~325 ms from control frame to
the returned frame.** One visitor at a time, sessions up to 3 minutes.

### Pinned frames stop the drift

Moving through a scene is much harder than the fixed-camera clips. With w8 and
one pinned frame, the picture turns blue and scratchy within 8 s; NVIDIA's BF16
config cut to w8 does the same, while Fast with full history stays clean. Pinning
more of the first frames fixes it at the same speed (`modal_app/drift.py`, 241
frames, first -> last second; blue = mean B minus mean of R and G):

| Config | Blue excess | Detail (gradient energy) |
| --- | --- | --- |
| NVIDIA, full history | 10 -> 21 | 9.5 -> 9.2 |
| Fast, w8, 1 pinned | 9 -> 72 | 8.7 -> 17.1 |
| Fast, w8, 2 pinned | 9 -> 36 | 8.7 -> 9.5 |
| Fast, w8, 4 pinned | 9 -> 30 | 8.7 -> 9.6 |
| Fast, w8, 4 pinned, natural segmentation colours | 9 -> 19 | 9.7 -> 10.8 |
| NVIDIA, natural segmentation colours | 10 -> 9 | 9.9 -> 9.8 |

The model borrows the segmentation colours: magenta sidewalks come out pink, so
`web/city.js` uses plausible real ones. Segmentation also beats depth here; with
depth, trees turn into sculptures on the walls.

Checked by eye in the browser with w9 and 4 pinned frames: Snow stays clean for 36
s of driving; Rain gives an overcast sky but a mostly dry road. Not tested: longer
drives, and other scenes than this city.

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
modal_app/cosmos_bench.py    Modal RTX PRO 6000: baselines, variant sweeps, profiling
modal_app/encoder_check.py   TAEHV encoder vs Wan VAE on the sample controls
modal_app/gemm_bench.py      FP8 vs NVFP4 GEMM time at DiT shapes
modal_app/tile_bench.py      custom-tile FP8 kernels (kernels/fp8_gemm.cu) vs vLLM's
modal_app/attn_bench.py      flash vs cuDNN attention at DiT shapes
modal_app/fuse_check.py      fused vs separate GEMM numerics on real weights
modal_app/demo.py            live driving demo (cd modal_app && modal run demo.py)
modal_app/drive_clip.py      render the scripted drive to control clips
modal_app/drift.py           colour and detail drift of a generated clip
modal_app/ksplit_bench.py    K-split FP8 GEMMs
web/                         the demo page and its procedural city (three.js)
modal_app/patches/           source patches applied to vllm-omni at image build
```

## Status

- [x] Baselines reproduced on Modal RTX PRO 6000 (Transfer 8.5 fps, Bimanual 24 fps)
- [x] Profile per chunk
- [x] FP8 / CUDA graphs / SageAttention: fps and quality
- [x] <= 133 ms per chunk (short history, person clips)
- [x] <= 133 ms per chunk with 10 frames of history on the robot scene
- [ ] 12 frames of history in 133 ms
- [x] Live 30 fps streaming at 267 ms latency (w8, recorded control clip)
- [x] Keep object appearance when it leaves and re-enters view (4 pinned frames, robot clip)
- [x] 30 fps live split-screen demo driven by a simulator in the browser
