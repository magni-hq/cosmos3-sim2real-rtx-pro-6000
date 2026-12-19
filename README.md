# Live sim-to-real on one GPU

Drive through a plain 3D city or warehouse and see it as photoreal video, generated live at
**40 fps**, 960x544, on a single RTX PRO 6000. In the city, pick
afternoon, rain, night or snow.

![The simulator next to the same moment generated as afternoon, night, rain and snow](docs/demo.jpg)

*Top left: the simulator. The rest: the same moment, generated live as afternoon,
night, rain and snow.*

![The warehouse on a day shift, at sunset, and frozen as a cold store](docs/warehouse.jpg)

*The warehouse scene, generated live: day shift, sunset and cold store.*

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
| Driving, 960x544, on the server | **40 fps** for 40 s without a stall | 206 ms |
| City and warehouse demos in a browser, over the internet | **40 fps** | about 250 ms; 1% of frames or fewer over 400 ms |
| Robot arm, 640x640, on the server | **40 fps** | 196 ms |

**Quality:** our version uses 2 denoising steps instead of 4 and remembers less than
a second of video plus the opening frames. Over a 40 s drive it looks as good as 4
steps by eye, and colours stay stable. Close buildings sometimes show faint streaks,
with 4 steps too. In the warehouse the model
sometimes invents markings on the bare floor. Judged by eye on a few clips.

## Run the demo

Needs a [Modal](https://modal.com) account and a Hugging Face token stored as the
Modal secret `huggingface`.

```
cd modal_app && modal run demo.py
```

It prints a private link. Drive with W A S D or the arrow keys.

## License

The model weights are under OpenMDW-1.1, which allows commercial use.
