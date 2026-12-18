# Live sim-to-real on one GPU

Drive through a plain 3D city and see it as photoreal video, generated live at
**40 fps** on a single RTX PRO 6000. Pick afternoon, rain, night or snow.

![Simulator on the left, generated video on the right, by day and by night](docs/demo.jpg)

*Left: the simulator. Right: what the model generates from it.*

The simulator controls the layout and motion; the model,
[NVIDIA Cosmos 3 Nano Sim-Transfer](https://huggingface.co/nvidia/Cosmos3-Nano-Sim-Transfer),
generates how it looks. We run NVIDIA's weights without retraining.

## Results

One RTX PRO 6000 Blackwell Server Edition, 832x480, same driving clip:

| | NVIDIA's setup | Ours | Speedup |
| --- | --- | --- | --- |
| Generation speed, late in the clip | 7.8 fps | **52 fps** | **6.7x** |
| Whole clip, including reading and writing video | 7.7 fps | **33 fps** | **4.3x** |

Live, with frames streaming in and out:

| | Speed | Delay |
| --- | --- | --- |
| Driving demo in a browser, over the internet | **40 fps** | about 245 ms |
| Robot arm, 640x640, on the server | **40 fps** | 196 ms |

Speed stays flat over a 45 s drive and a 20 s robot run.

**Quality:** our version uses 2 denoising steps instead of 4 and remembers about
a second of video plus the opening frames. On the driving and robot clips it
looks as good as 4 steps by eye. Other scenes haven't been compared, and rain is
the weakest look: the road comes out mostly dry.

## Run the demo

Needs a [Modal](https://modal.com) account and a Hugging Face token stored as the
Modal secret `huggingface`.

```
cd modal_app && modal run demo.py
```

It prints a private link. Drive with W A S D or the arrow keys.

## License

The model weights are under OpenMDW-1.1, which allows commercial use.
