"""Source patches applied to vllm-omni's Cosmos3 Sim package at image build time.

Each patch is an exact (old, new) replacement and fails the build if the
upstream text moved, so a silent no-op is impossible.

    python apply.py <path to vllm_omni/diffusion/models/cosmos3_nano_sim_bimanual>
"""

import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent

PATCHES = [
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        # Online FP8/NVFP4 quantization creates *_scale parameters at load time;
        # they are computed from the BF16 weights, never read from the checkpoint.
        "        required = {name for name, _ in self.named_parameters()}\n",
        "        required = {\n"
        "            name\n"
        "            for name, _ in self.named_parameters()\n"
        "            if not name.endswith((\"weight_scale\", \"input_scale\", \"weight_scale_2\"))\n"
        "        }\n",
    ),
    (
        "pipeline_cosmos3_nano_sim_bimanual.py",
        # Optional TAEHV streaming decoder (COSMOS_TAEHV_CKPT); Wan VAE otherwise.
        '        """Decode a new causal block with session-owned Wan features."""\n\n'
        "        result = decode_wan_causal_chunk(\n",
        '        """Decode a new causal block with session-owned Wan features."""\n\n'
        "        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import taehv_decode\n\n"
        "        if taehv_decode.enabled():\n"
        "            return taehv_decode.decode(state, latents)\n"
        "        result = decode_wan_causal_chunk(\n",
    ),
]

PATCHES.append(
    (
        "pipeline_cosmos3_nano_sim_transfer.py",
        # Optional merged clean/control commit (COSMOS_MERGE_COMMITS=1), dense path only.
        "        del request_start_frame\n"
        "        if self.manifest.chunk_size == 1:\n",
        "        del request_start_frame\n"
        "        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import chunk_timer, fused_linear, merged_commit\n\n"
        "        fused_linear.prepare(self.transformer)\n"
        "        chunk_timer.mark(chunk_start=chunk_start, chunk_end=chunk_end, target_frame=target_frame)\n"
        "        if merged_commit.enabled() and self.manifest.chunk_size == 1 and self._ar_diffusion_kv_state is None:\n"
        "            return merged_commit.run_chunk(\n"
        "                self, state, geometry=geometry, chunk_start=chunk_start, chunk_end=chunk_end,\n"
        "                target_frame=target_frame, terminal_request=terminal_request, seed=seed,\n"
        "                text_kv=text_kv, real_text_kv_len=real_text_kv_len, fps=fps, conditioning=conditioning,\n"
        "                tick_durations=tick_durations, measure_tick_latency=measure_tick_latency,\n"
        "            )\n"
        "        if self.manifest.chunk_size == 1:\n",
    )
)

PATCHES.append(
    (
        "pipeline_cosmos3_nano_sim_transfer.py",
        # Optional TAEHV control encoder (COSMOS_TAEHV_ENC_CKPT); Wan VAE otherwise.
        "        control_latents = self._encode_video_tensor(control_video)\n",
        "        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import taehv_encode\n\n"
        "        if taehv_encode.enabled():\n"
        "            control_latents = taehv_encode.encode(control_video, device=self.device, dtype=self.sampling_dtype)\n"
        "        else:\n"
        "            control_latents = self._encode_video_tensor(control_video)\n",
    )
)

_QKV = """\
        q = self.to_q(hidden_states).view(batch, seq_len, self.num_heads_local, self.head_dim)
        k = self.to_k(hidden_states).view(batch, seq_len, self.num_kv_heads_local, self.head_dim)
        v = self.to_v(hidden_states).view(batch, seq_len, self.num_kv_heads_local, self.head_dim)
"""
PATCHES.append(
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        # Optional fused Q/K/V GEMM (COSMOS_FUSE_GEMM=1).
        _QKV,
        """\
        if getattr(self, "fused_qkv", None) is not None:
            q, k, v = self.fused_qkv(hidden_states)
            q = q.reshape(batch, seq_len, self.num_heads_local, self.head_dim)
            k = k.reshape(batch, seq_len, self.num_kv_heads_local, self.head_dim)
            v = v.reshape(batch, seq_len, self.num_kv_heads_local, self.head_dim)
        else:
"""
        + _QKV.replace("        ", "            "),
    )
)

PATCHES += [
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        # Optional flash attention for the dense K/V path (COSMOS_FLASH_GQA=1).
        "            joint_k, joint_v = dense_joint_kv\n",
        "            joint_k, joint_v = dense_joint_kv\n"
        "            from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import flash_gqa\n\n"
        "            attend = flash_gqa.attend if flash_gqa.ENABLED else self.attn\n",
    ),
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        "                output = self.attn(q, joint_k[:, :end], joint_v[:, :end])\n",
        "                output = attend(q, joint_k[:, :end], joint_v[:, :end])\n",
    ),
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        "                    self.attn(\n                        q[:, frame * tokens_per_frame",
        "                    attend(\n                        q[:, frame * tokens_per_frame",
    ),
]

PATCHES += [
    (
        "pipeline_cosmos3_nano_sim_transfer.py",
        # Optional live control input (COSMOS_LIVE_PORT).
        '        source_video = additional.get("preprocessed_transfer_video") if isinstance(additional, Mapping) else None\n',
        "        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import live_bridge\n\n"
        "        live = live_bridge.open_session(geometry, self.device, self.sampling_dtype)\n"
        "        if live is not None:\n"
        "            return _TransferConditioning(request=request, control_latents=live)\n"
        '        source_video = additional.get("preprocessed_transfer_video") if isinstance(additional, Mapping) else None\n',
    ),
    (
        "decode_overlap.py",
        "            video = self.decode(latents).clamp(-1, 1)\n",
        "            video = self.decode(latents).clamp(-1, 1)\n"
        "            from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import live_bridge\n\n"
        "            if live_bridge.publish(video):\n"
        "                # Already sent: keep only the shape, not every frame of a long session.\n"
        "                self.outputs.append(torch.zeros(1, dtype=video.dtype).expand(video.shape))\n"
        "                return\n",
    ),
]

PATCHES += [
    (
        "pipeline_cosmos3_nano_sim_bimanual.py",
        # Optional shorter denoising schedule (COSMOS_T_LIST).
        "        chunk_frames = chunk_end - chunk_start\n        noise_generator",
        "        chunk_frames = chunk_end - chunk_start\n        self._sample_chunk_start = chunk_start\n        noise_generator",
    ),
    (
        "pipeline_cosmos3_nano_sim_bimanual.py",
        "        try:\n            self.scheduler.set_timesteps(\n                sigmas=list(self.manifest.t_list),\n",
        "        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import schedule\n\n"
        "        try:\n            self.scheduler.set_timesteps(\n"
        "                sigmas=schedule.sigmas(self.manifest.t_list, getattr(self, \"_sample_chunk_start\", 0)),\n",
    ),
]

PATCHES += [
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        # Optional [G_t, C_{t+1}, N_{t+1}] pass (COSMOS_FUSE_FIRST=1): only the last
        # span is noisy, and it shares its frame position with the control.
        "            vision_tokens = vision_tokens + time_embed.to(vision_tokens.dtype).view(1, 1, 1, -1)\n",
        "            vision_tokens = vision_tokens + time_embed.to(vision_tokens.dtype).view(1, 1, 1, -1)\n"
        "        tail_t = getattr(self, \"_noisy_tail_t\", None)\n"
        "        if tail_t is not None:\n"
        "            with torch.autocast(current_omni_platform.device_type, enabled=False):\n"
        "                time_embed = self.time_embedder((tail_t.reshape(1) * self.timestep_scale).float())\n"
        "            noisy = vision_tokens[:, -1:] + time_embed.to(vision_tokens.dtype).view(1, 1, 1, -1)\n"
        "            vision_tokens = torch.cat((vision_tokens[:, :-1], noisy), dim=1)\n",
    ),
    (
        "transformer_cosmos3_nano_sim_bimanual.py",
        "        spans = [(frame_start + i, 1) for i in range(num_frames)] if frame_causal else [(frame_start, num_frames)]\n",
        "        spans = [(frame_start + i, 1) for i in range(num_frames)] if frame_causal else [(frame_start, num_frames)]\n"
        "        if getattr(self, \"_noisy_tail_t\", None) is not None:\n"
        "            spans[-1] = spans[-2]\n",
    ),
    (
        "pipeline_cosmos3_nano_sim_bimanual.py",
        "        def velocity_fn(x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:\n",
        "        from vllm_omni.diffusion.models.cosmos3_nano_sim_bimanual import schedule\n\n"
        "        initial_noise = schedule.start(self, initial_noise, chunk_start)\n\n"
        "        def velocity_fn(x: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:\n"
        "            first = getattr(self, \"_first_velocity\", None)\n"
        "            if first is not None:\n"
        "                self._first_velocity = None\n"
        "                return first\n",
    ),
]

PATCHES.append(
    (
        "../cosmos3/resolution.py",
        # In-between sizes near 16:9: 510, 576 and 720 tokens per frame (832x480 has 390, 1280x720 has 920).
        "VIDEO_RES_SIZE_INFO: dict[str, dict[str, tuple[int, int]]] = {\n",
        "VIDEO_RES_SIZE_INFO: dict[str, dict[str, tuple[int, int]]] = {\n"
        "    \"544\": {\"16,9\": (960, 544)},\n"
        "    \"576\": {\"16,9\": (1024, 576)},\n"
        "    \"640\": {\"16,9\": (1152, 640)},\n",
    )
)

# Files copied into the package directory.
VENDORED = ["taehv_decode.py", "taehv.py", "merged_commit.py", "taehv_encode.py", "chunk_timer.py", "fused_linear.py", "tiled_gemm.py", "flash_gqa.py", "live_bridge.py", "schedule.py", "fp4_gemm.py"]


def main(root: str) -> None:
    for fname, old, new in PATCHES:
        path = Path(root) / fname
        src = path.read_text()
        if src.count(old) != 1:
            raise SystemExit(f"patch target not found exactly once in {path}")
        path.write_text(src.replace(old, new))
        print("patched", path)
    for fname in VENDORED:
        shutil.copy(HERE / fname, Path(root) / fname)
        print("vendored", fname)


if __name__ == "__main__":
    main(sys.argv[1])
