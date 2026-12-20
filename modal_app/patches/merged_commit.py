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

COSMOS_FUSE_FIRST=1 also folds in the first denoising step. Its input is noise
(or a re-noised last frame, see schedule.py), so it is known before the commit,
and every layer can read the K/V the commit writes in that same layer:
    [G_t, C_{t+1}, N_{t+1}], frame-causal, K/V of N discarded
gives each span exactly the context it has in separate forwards.
"""

from __future__ import annotations

import os

import torch


def enabled() -> bool:
    return os.environ.get("COSMOS_MERGE_COMMITS") == "1"


def fuse_first() -> bool:
    return os.environ.get("COSMOS_FUSE_FIRST") == "1"


def commit_and_first_step(pipe, state, latent, control, *, frame_idx: int, seed: int, common: dict) -> None:
    """Commit [G_t, C_{t+1}] and run the first denoising step of t+1 in one pass.

    Leaves the velocity in pipe._first_velocity, which _denoise_chunk uses for
    its first step instead of running the transformer."""
    from . import schedule

    cache = state.dense_attention
    if cache is None:
        raise RuntimeError("COSMOS_FUSE_FIRST needs the dense K/V cache")
    chunk = frame_idx + 1
    generator = torch.Generator(device=pipe.device).manual_seed(seed + chunk)  # as in _denoise_chunk
    noise = torch.randn(control.shape, generator=generator, device=pipe.device, dtype=pipe.dtype)
    noise = schedule.start(pipe, noise, chunk)
    pipe.scheduler.set_timesteps(sigmas=schedule.sigmas(pipe.manifest.t_list, chunk), device=pipe.device)
    pipe.transformer._noisy_tail_t = pipe.scheduler.timesteps[:1]
    try:
        output = pipe._transformer_forward(
            state, torch.cat((latent, control, noise.to(pipe.dtype)), dim=2), torch.zeros(1, device=pipe.device),
            frame_start=frame_idx, condition_vision=True, commit_current=False, frame_causal=True, **common,
        )
    finally:
        pipe.transformer._noisy_tail_t = None
    tokens = common["geometry"].vision_tokens_per_frame
    state.dense_kv_by_branch[pipe._MAIN_BRANCH] = cache.commit(2 * tokens)
    pipe._first_velocity = output.video[:, :, -1:].float()
    if os.environ.get("COSMOS_FUSE_CHECK") and chunk in (5, 20):
        _check(pipe, state, latent, control, noise, frame_idx=frame_idx, common=common)


def _check(pipe, state, latent, control, noise, *, frame_idx: int, common: dict) -> None:
    """Print how far the one-pass velocity is from separate passes, next to the
    distance a wrong frame position causes."""
    cache, tokens = state.dense_attention, common["geometry"].vision_tokens_per_frame
    plain = dict(frame_start=frame_idx + 1, condition_vision=False, commit_current=False, **common)
    t = pipe.scheduler.timesteps[:1]
    fused = pipe._first_velocity
    cache.history_length -= 2 * tokens
    pipe._transformer_forward(
        state, torch.cat((latent, control), dim=2), torch.zeros(1, device=pipe.device), frame_start=frame_idx,
        condition_vision=True, commit_current=True, frame_causal=True, **common,
    )
    apart = pipe._transformer_forward(state, noise.to(pipe.dtype), t, **plain).video.float()
    again = pipe._transformer_forward(state, noise.to(pipe.dtype), t, **plain).video.float()
    wrong = pipe._transformer_forward(state, noise.to(pipe.dtype), t, **dict(plain, frame_start=frame_idx + 2)).video.float()
    rel = lambda x: round(((x - apart).norm() / apart.norm()).item(), 5)
    line = f"FUSE_CHECK chunk {frame_idx + 1}: fused {rel(fused)} repeat {rel(again)} wrong-position {rel(wrong)}"
    print(line, flush=True)
    with open(os.environ["COSMOS_FUSE_CHECK"], "a") as f:
        f.write(line + "\n")


def control_keep() -> int | None:
    """COSMOS_CONTROL_KEEP=K: keep only the last K past control frames (plus sinks).

    Every past frame holds two spans, its control C_f and its generated latent
    G_f. Dropping old C_f makes a past frame half as expensive to remember."""
    value = os.environ.get("COSMOS_CONTROL_KEEP")
    if not value:
        return None
    if int(value) < 1:
        raise ValueError("COSMOS_CONTROL_KEEP must be >= 1: G_t's commit needs C_t")
    return int(value)


def plan_keep(layout, *, frame: int, window: int, sinks: int, controls: int | None) -> list[int]:
    """Indices of the history spans to keep before the merged forward [G_t, C_{t+1}].

    `layout` lists the (kind, frame) of each span and ends with C_t, t = frame.
    Keeps the sinks and the last W - S - 2 past frames; with controls=None the
    next denoise sees upstream's 2W spans, otherwise W + S + 1 + K."""
    if window < sinks + 2:
        raise ValueError("Merged commits need window_frames >= sink_frames + 2")
    oldest = frame - (window - sinks - 2)
    # COSMOS_PIN_CONTROLS=N keeps the control spans of only the first N pinned frames.
    # With 0 the sky and street fill with invented objects after ~18 s.
    pinned_controls = int(os.environ.get("COSMOS_PIN_CONTROLS", sinks))
    return [
        i
        for i, (kind, f) in enumerate(layout)
        if (f < sinks and not (kind == "C" and pinned_controls <= f < min(oldest, frame - 1)))
        or (f >= oldest and (kind == "G" or controls is None or f > frame - controls))
    ]


def select_spans(history, keep: list[int], count: int, *, tokens_per_frame: int, dense_cache=None) -> None:
    """Compact every layer's K/V to the kept spans. RoPE positions stay absolute."""
    tpf = tokens_per_frame
    if history[0][0].shape[1] != count * tpf:
        raise ValueError(f"History has {history[0][0].shape[1]} tokens, layout expects {count * tpf}")
    if len(keep) == count:
        return
    first = next(i for i, k in enumerate(keep) if i != k)  # spans before this do not move
    runs: list[list[int]] = []
    for k in keep[first:]:
        if runs and runs[-1][1] == k:
            runs[-1][1] = k + 1
        else:
            runs.append([k, k + 1])
    for layer_idx, pair in enumerate(history):
        moved = [torch.cat([t[:, a * tpf : b * tpf] for a, b in runs], dim=1) for t in pair]
        if dense_cache is None:
            history[layer_idx] = tuple(torch.cat((t[:, : first * tpf], m), dim=1) for t, m in zip(pair, moved))
        else:
            base = dense_cache.text_length
            end = base + len(keep) * tpf
            for buffer, m in zip(dense_cache.kv[layer_idx], moved):
                buffer[:, base + first * tpf : end].copy_(m)
            history[layer_idx] = tuple(buffer[:, base:end] for buffer in dense_cache.kv[layer_idx])
    if dense_cache is not None:
        dense_cache.history_length = len(keep) * tpf


def hold_pins(pipe, state, layout, *, frame: int, window: int, sinks: int, tokens_per_frame: int, fps: float) -> None:
    """COSMOS_PIN_GAP=N: the pinned frames never look more than about N latent frames old.

    Their rotary positions are absolute, so their age grows for as long as the
    stream runs. At about 130 latent frames the model starts copying the opening
    shot into the picture (a faint tower in the sky). Turning the stored keys by
    the excess keeps the age constant. Always starts from a copy of the original
    keys, so rounding does not add up."""
    gap = int(os.environ.get("COSMOS_PIN_GAP", 0))
    excess = frame + 1 - (sinks - 1) - gap
    if not gap or excess <= 0 or excess % 4 != 1:  # every fourth frame is enough: the age stays within N..N+3
        return
    if gap < window:
        raise ValueError("COSMOS_PIN_GAP must be at least the window length")
    cache, transformer = state.dense_attention, pipe.transformer
    if cache is None:
        raise RuntimeError("COSMOS_PIN_GAP needs the dense K/V cache")
    count = next((i for i, (_, f) in enumerate(layout) if f >= sinks), len(layout))
    span = slice(cache.text_length, cache.text_length + count * tokens_per_frame)
    if pipe.__dict__.get("_pinned_keys") is None:
        pipe._pinned_keys = [keys[:, span].clone() for keys, _ in cache.kv]
    if pipe._pinned_keys[0].shape[1] != span.stop - span.start:
        raise RuntimeError("The set of pinned spans changed")
    ids = torch.zeros(3, 1, 1, device=pipe.device)
    ids[0] = excess * (transformer.base_fps / fps if transformer.enable_fps_modulation else 1)
    cos, sin = transformer.language_model.rotary_emb(torch.zeros(1, device=pipe.device), position_ids=ids)
    for (keys, _), original in zip(cache.kv, pipe._pinned_keys):
        k = original.float()
        a, b = k.chunk(2, dim=-1)
        keys[:, span].copy_(k * cos[:, :, None] + torch.cat((-b, a), dim=-1) * sin[:, :, None])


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
        pipe._first_velocity = pipe._pinned_keys = None
    layouts = pipe.__dict__.setdefault("_merged_layout", {})
    if chunk_start == 0:
        layouts.clear()  # dense execution admits one session at a time
        layouts[key] = []
    layout = layouts[key]
    pending = pending_store.pop(key, None)
    window = conditioning.request.window_frames
    sinks = conditioning.request.sink_frames
    control_chunk = conditioning.control_latents[:, :, chunk_start:chunk_end].to(pipe.dtype)
    zero_t = torch.zeros(1, device=pipe.device, dtype=torch.float32)
    common = dict(geometry=geometry, text_kv=text_kv, real_text_kv_len=real_text_kv_len, fps=fps, conditioning_kwargs={})

    history = state.dense_kv_by_branch.get(pipe._MAIN_BRANCH)
    if pending is not None and pending[1] == chunk_start - 1:
        latent, frame_idx = pending
        keep = plan_keep(layout, frame=frame_idx, window=window, sinks=sinks, controls=control_keep())
        select_spans(
            history, keep, len(layout), tokens_per_frame=geometry.vision_tokens_per_frame, dense_cache=state.dense_attention
        )
        layout[:] = [layout[i] for i in keep]
        hold_pins(
            pipe, state, layout, frame=frame_idx, window=window, sinks=sinks,
            tokens_per_frame=geometry.vision_tokens_per_frame, fps=fps,
        )
        with pipe._timed_tick_stage(tick_durations, "merged_commit_s", enabled=measure_tick_latency):
            if fuse_first():
                commit_and_first_step(
                    pipe, state, latent.to(pipe.dtype), control_chunk, frame_idx=frame_idx, seed=seed, common=common
                )
            else:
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
        layout += [("G", frame_idx), ("C", chunk_start)]
    elif chunk_start:
        # Only the last chunk commits eagerly, so a later chunk always has a pending frame.
        raise RuntimeError(f"Merged commits lost the pending latent before frame {chunk_start}")
    else:
        with pipe._timed_tick_stage(tick_durations, "control_cache_commit_s", enabled=measure_tick_latency):
            pipe._transformer_forward(
                state, control_chunk, zero_t, frame_start=chunk_start,
                condition_vision=True, commit_current=True, **common,
            )
        layout.append(("C", chunk_start))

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
    pipe._last_clean = clean_chunk[:, :, -1:]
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
