"""Per-chunk GPU timing without the profiler (COSMOS_CHUNK_LOG=<jsonl path>).

Records a CUDA event at the start of every `_run_chunk`; start-to-start
intervals cover denoise, commits and decode. Nothing is synchronized until the
last chunk of the clip, so the measured pipeline is undisturbed.
"""

from __future__ import annotations

import json
import os

import torch

_events: list = []


def mark(*, chunk_start: int, chunk_end: int, target_frame: int) -> None:
    path = os.environ.get("COSMOS_CHUNK_LOG")
    if not path:
        return
    if chunk_start == 0:
        _events.clear()
    event = torch.cuda.Event(enable_timing=True)
    event.record()
    _events.append(event)
    if chunk_end >= target_frame and len(_events) > 1:
        _events[-1].synchronize()
        intervals = [round(a.elapsed_time(b), 2) for a, b in zip(_events, _events[1:])]
        with open(path, "a") as f:
            f.write(json.dumps(intervals) + "\n")
        _events.clear()
