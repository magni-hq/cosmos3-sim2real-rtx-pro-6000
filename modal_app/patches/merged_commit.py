"""Merged clean/control commit for Cosmos3-Nano-Sim-Transfer (COSMOS_MERGE_COMMITS=1).

Upstream runs, per latent frame t:
    commit(C_t) -> 4 x denoise(G_t) -> commit(G_t)
and the next frame starts with commit(C_{t+1}). The clean commit of G_t and the
control commit of C_{t+1} are adjacent and both write K/V, so they run here as
one 2-frame, frame-causal forward [G_t, C_{t+1}]:

* G_t attends to text + history (incl. C_t) + itself     (same as upstream)
* C_{t+1} attends to text + history + G_t + itself        (same as upstream)

With a sliding window the trim runs before the 2-frame forward, so G_t's commit
sees one pair less than upstream; every denoise sees the same 2W frames.

That drops one of six DiT forwards per latent frame and doubles the GEMM M
dimension of the remaining commit forward (390 -> 780 tokens at 832x480).
"""

from __future__ import annotations

import os

import torch


def enabled() -> bool:
    return os.environ.get("COSMOS_MERGE_COMMITS") == "1"


def trim_keep_tail(history, *, tokens_per_frame: int, window_frames: int, sink_frames: int, dense_cache=None) -> None:
    """Like upstream `_trim_transfer_history`, but the history ends with an
    unpaired C_t, so keep sinks + (W - S - 2) complete pairs + that C_t. The
    merged forward then adds G_t and C_{t+1}, giving upstream's 2(W - 1) + 1
    committed frames and staying inside the reserved dense buffer."""
    if window_frames < sink_frames + 2:
        raise ValueError("Merged commits need window_frames >= sink_frames + 2")
    sink_tokens = 2 * sink_frames * tokens_per_frame
    recent_tokens = 2 * (window_frames - sink_frames - 2) * tokens_per_frame + tokens_per_frame
    for layer_idx, (key, value) in enumerate(history):
        if key.shape[1] <= sink_tokens + recent_tokens:
            continue

        def select(tensor: torch.Tensor) -> torch.Tensor:
            prefix = tensor[:, :sink_tokens]
            return torch.cat((prefix, tensor[:, -recent_tokens:]), dim=1)

        if dense_cache is None:
            history[layer_idx] = (select(key), select(value))
        else:
            end = dense_cache.text_length + sink_tokens + recent_tokens
            for buffer, source in zip(dense_cache.kv[layer_idx], (key, value)):
                buffer[:, end - recent_tokens : end].copy_(source[:, -recent_tokens:].clone())
            history[layer_idx] = tuple(buffer[:, dense_cache.text_length : end] for buffer in dense_cache.kv[layer_idx])
    if dense_cache is not None:
        dense_cache.history_length = history[0][0].shape[1]


def run_chunk(
    pipe,
    state,
    *,
    geometry,
    chunk_start: int,
    chunk_end: int,
    target_frame: int,
    terminal_request: bool,
    seed: int,
    text_kv,
    real_text_kv_len: int,
    fps: float,
    conditioning,
    tick_durations,
    measure_tick_latency: bool,
) -> torch.Tensor:
    from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual.utils import iter_clean_commit_frames

    pending_store = pipe.__dict__.setdefault("_merged_pending", {})
    key = getattr(state, "session_id", "default")
    if chunk_start == 0:
        pending_store.pop(key, None)
    pending = pending_store.pop(key, None)
    window = conditioning.request.window_frames
    sinks = conditioning.request.sink_frames
    control_chunk = conditioning.control_latents[:, :, chunk_start:chunk_end].to(pipe.dtype)
    zero_t = torch.zeros(1, device=pipe.device, dtype=torch.float32)
    common = dict(geometry=geometry, text_kv=text_kv, real_text_kv_len=real_text_kv_len, fps=fps, conditioning_kwargs={})

    history = state.dense_kv_by_branch.get(pipe._MAIN_BRANCH)
    if pending is not None and pending[1] == chunk_start - 1:
        latent, frame_idx = pending
        if history is not None:
            trim_keep_tail(
                history,
                tokens_per_frame=geometry.vision_tokens_per_frame,
                window_frames=window,
                sink_frames=sinks,
                dense_cache=state.dense_attention,
            )
        with pipe._timed_tick_stage(tick_durations, "merged_commit_s", enabled=measure_tick_latency):
            pipe._transformer_forward(
                state,
                torch.cat((latent.to(pipe.dtype), control_chunk), dim=2),
                zero_t,
                frame_start=frame_idx,
                condition_vision=True,
                commit_current=True,
                frame_causal=True,
                **common,
            )
    else:
        if pending is not None:  # not adjacent: fall back to two separate commits
            pipe._commit_clean_frame(state, pending[0], frame_idx=pending[1], **common)
        # Upstream order: trim complete pairs, then commit C_t.
        upstream = __import__(type(pipe).__module__, fromlist=["_trim_transfer_history"])
        if history is not None:
            upstream._trim_transfer_history(
                history,
                tokens_per_frame=geometry.vision_tokens_per_frame,
                window_frames=window,
                sink_frames=sinks,
                dense_cache=state.dense_attention,
            )
        with pipe._timed_tick_stage(tick_durations, "control_cache_commit_s", enabled=measure_tick_latency):
            pipe._transformer_forward(
                state, control_chunk, zero_t, frame_start=chunk_start,
                condition_vision=True, commit_current=True, **common,
            )

    clean_chunk = pipe._denoise_chunk(
        state,
        geometry=geometry,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        seed=seed,
        text_kv=text_kv,
        real_text_kv_len=real_text_kv_len,
        fps=fps,
        conditioning_kwargs={},
        tick_durations=tick_durations,
        measure_tick_latency=measure_tick_latency,
    )
    commits = list(iter_clean_commit_frames(chunk_start, chunk_end, target_frame=target_frame, terminal_request=terminal_request))
    if commits:
        local_idx, frame_idx = commits[-1]
        for li, fi in commits[:-1]:
            pipe._commit_clean_frame(state, clean_chunk[:, :, li : li + 1], frame_idx=fi, **common)
        last = clean_chunk[:, :, local_idx : local_idx + 1]
        if chunk_end < target_frame:
            # Defer: merged with the next chunk's control commit.
            pending_store[key] = (last, frame_idx)
        else:
            pipe._commit_clean_frame(state, last, frame_idx=frame_idx, **common)
    return clean_chunk
