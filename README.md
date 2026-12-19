# sim2real

A simulator goes in, real-looking video comes out, live at **40 frames a second** on one GPU.

![One simulated drive turning into a desert, a night, an autumn and a winter street](docs/streets.webp)

*One simulated drive, four prompts. The simulator controls the layout and motion, and the model,
[NVIDIA Cosmos 3 Nano Sim-Transfer](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer), generates how it looks.
We run NVIDIA's weights without retraining.*

![The same robot grab in a kitchen, a workshop, a greenhouse, on a beach and on Mars](docs/robot.webp)

## Results

One RTX PRO 6000 Blackwell Server Edition, the same 8-second drive at 832x480, run back to back on one machine:

| | NVIDIA's default setup | sim2real | |
| --- | ---: | ---: | ---: |
| GPU time to generate the clip | 26.0 s | **5.0 s** | **5.2x faster** |
| Speed late in the clip | 7.8 fps | **48 fps** | **6.2x faster** |
| Whole job, reading and writing video included | 7.9 fps | **32 fps** | **4.1x faster** |
| Peak GPU memory | 48.2 GB | **33.3 GB** | **31% less** |

NVIDIA's model card also describes optional faster settings. With the fastest of them on (compilation, a faster codec
layout and the shorter memory from its example), NVIDIA's setup makes the same clip in 21.2 s, and sim2real is 4.3x faster.

Live, with frames streaming in and out at 40 a second:

| | Speed | Delay |
| --- | ---: | ---: |
| 17 driving and robot sessions, timed on the server | **40 fps** | 194 ms |
| The demo in a laptop browser, over the internet, until the frame arrives back | **40 fps** | 252 ms |

Delays are medians. The numbers are in [`results/release`](results/release), with
the speedup step by step in [`steps.json`](results/release/steps.json). How it works is in
[the article](https://www.magnihq.com/blog/introducing-sim2real).

## The trade

sim2real runs 2 denoising steps where NVIDIA runs 4, remembers 40 frames where NVIDIA keeps 204, and uses FP8 weights and
smaller video codecs. Judged by eye, it looks close on driving and robot clips, and buildings smear more going into a turn. Rain is the weakest look, since the
road stays mostly dry.

## Drive it

![Driving the demo with the keyboard, first at night and then in snow](docs/drive.webp)

Needs a [Modal](https://modal.com) account and a Hugging Face token stored as the Modal secret `huggingface`.

```
cd modal_app && modal run demo.py
```

It prints a private link. Drive with W A S D or the arrow keys, and pick afternoon, rain, night or snow.

## License

Our code is under [Apache-2.0](LICENSE). The bundled TAEHV code is MIT
([license](modal_app/patches/TAEHV_LICENSE)), and the model weights are under OpenMDW-1.1, which allows commercial use.
Not affiliated with NVIDIA.
