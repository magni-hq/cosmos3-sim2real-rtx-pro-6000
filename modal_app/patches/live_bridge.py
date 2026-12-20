"""Live control in, live RGB out for Sim-Transfer (COSMOS_LIVE_PORT=<port>).

At the start of a request the pipeline connects to 127.0.0.1:<port>. If a driver
is listening, control frames are read from that socket as they arrive and every
decoded chunk is written back as soon as it leaves the GPU; otherwise the
request runs offline as usual. Both directions carry packed uint8 RGB frames of
the request's size, with no header.

The TAEHV encoder maps control frames 4t..4t+3 to latent t, while the decoder
returns frames 4t-3..4t for it, so a clip of N = 4k+1 frames needs N + 3 inputs.
"""

from __future__ import annotations

import os
import queue
import socket
import threading

import torch

_session = None


class LiveSession:
    """Stands in for the control latent tensor: slicing [:, :, a:b] waits for input."""

    def __init__(self, sock, height: int, width: int, device, dtype):
        from . import taehv_encode

        self.sock, self.height, self.width = sock, height, width
        self.device, self.dtype = torch.device(device), dtype
        self.encoder = taehv_encode.ChunkEncoder(device)
        self.next_latent = 0
        self.outbox: queue.Queue = queue.Queue()
        self.sender = threading.Thread(target=self._send, daemon=True)
        self.sender.start()

    def _read_frames(self, count: int) -> torch.Tensor:
        # Pinned, so the upload does not make the CPU wait for the GPU.
        buf = torch.empty((count, self.height, self.width, 3), dtype=torch.uint8, pin_memory=True)
        view = memoryview(buf.numpy()).cast("B")
        while view:
            n = self.sock.recv_into(view)
            if n == 0:
                self.sock.close()
                raise ValueError("Live control stream closed before the clip ended")
            view = view[n:]
        return buf

    @torch.no_grad()
    def __getitem__(self, index) -> torch.Tensor:
        start, stop = index[2].start, index[2].stop
        if start != self.next_latent:
            raise ValueError(f"Live control is sequential: expected latent {self.next_latent}, got {start}")
        latents = []
        for _ in range(stop - start):
            frames = self._read_frames(4).to(self.device, non_blocking=True)
            latents.append(self.encoder(frames.permute(0, 3, 1, 2).to(torch.float16).div_(255)))
        self.next_latent = stop
        return torch.stack(latents, dim=2).to(self.dtype)

    def publish(self, video: torch.Tensor) -> None:
        """Queue [1, 3, T, H, W] in [-1, 1]; runs on the decode stream."""
        rgb = video[0].permute(1, 2, 3, 0).float().add(1).mul(127.5).round().to(torch.uint8).contiguous()
        host = torch.empty(rgb.shape, dtype=torch.uint8, pin_memory=True)
        host.copy_(rgb, non_blocking=True)
        done = torch.cuda.Event()
        done.record()
        self.outbox.put((host, done))

    def _send(self) -> None:
        while (item := self.outbox.get()) is not None:
            host, done = item
            done.synchronize()
            try:
                self.sock.sendall(memoryview(host.numpy()).cast("B"))
            except OSError:
                return  # the driver left; generation still finishes


def open_session(geometry, device, dtype):
    """Connect to a waiting driver, or return None to run offline."""
    global _session
    if _session is not None:
        _session.outbox.put(None)
        _session = None
    port = os.environ.get("COSMOS_LIVE_PORT")
    if not port:
        return None
    try:
        sock = socket.create_connection(("127.0.0.1", int(port)), timeout=2)
    except OSError:
        return None
    sock.settimeout(300)  # the demo sends nothing while the car stands still
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    _session = LiveSession(sock, geometry.height, geometry.width, device, dtype)
    return _session


def publish(video: torch.Tensor) -> bool:
    """Send a decoded chunk to the driver; False when this request runs offline."""
    if _session is None:
        return False
    _session.publish(video)
    return True
