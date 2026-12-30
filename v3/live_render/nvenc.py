"""Zero-delay H.264 NVENC encoder (BF=0, zerolatency=1, delay=0) with GPU NV12 handoff.

Mirrors the low-delay NVENC contract in v2/native/media/gpu_encoder.cpp:
- max_b_frames=0, zerolatency=1, rc-lookahead=0, delay=0, tune=ull, preset=p1, surfaces=3
- Enforces strict 1-in -> 1-out access unit delivery (zero 2-frame FFmpeg pipe buffering)
- Timestamps true completed Annex-B AVC NALU emission separately from host copy / enqueue
- CPU-safe at import time (defers PyAV / PyTorch imports until encoder creation).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import time
from typing import Any

import numpy as np

from v3.portrait.contracts import OUTPUT_HEIGHT, OUTPUT_WIDTH, VIDEO_FPS

from .contracts import EncodeError


@dataclass(frozen=True)
class EncodedAccessUnit:
    """One completed Annex-B H.264 access unit emitted immediately by zero-delay NVENC."""

    pts: int
    nalu_bytes: bytes
    encoded_bytes: int
    is_idr: bool
    copy_ns: int
    encode_ns: int
    total_ns: int
    encode_done_monotonic_ns: int
    in_flight_frames: int

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload.pop("nalu_bytes", None)
        return payload


def _rgb_u8_to_nv12_bt709_cpu(rgb_u8: np.ndarray) -> np.ndarray:
    """Deterministic CPU BT.709 limited-range (MPEG) RGB24 -> NV12 (H*3//2, W) uint8."""
    if rgb_u8.ndim != 3 or rgb_u8.shape[2] != 3:
        raise EncodeError(f"Expected RGB shape (H, W, 3), got {rgb_u8.shape}")
    h, w, _ = rgb_u8.shape
    if (h % 2) != 0 or (w % 2) != 0:
        raise EncodeError(f"NV12 requires even dimensions, got {w}x{h}")
    rf = rgb_u8.astype(np.float32)
    r, g, b = rf[..., 0], rf[..., 1], rf[..., 2]
    y = np.clip(
        np.rint(
            16.0
            + (0.2126 * (219.0 / 255.0)) * r
            + (0.7152 * (219.0 / 255.0)) * g
            + (0.0722 * (219.0 / 255.0)) * b
        ),
        16.0,
        235.0,
    ).astype(np.uint8)
    half = rf.reshape(h // 2, 2, w // 2, 2, 3).mean(axis=(1, 3))
    rh, gh, bh = half[..., 0], half[..., 1], half[..., 2]
    cb = np.clip(
        np.rint(
            128.0
            + (-0.114572 * (224.0 / 255.0)) * rh
            + (-0.385428 * (224.0 / 255.0)) * gh
            + (0.5 * (224.0 / 255.0)) * bh
        ),
        16.0,
        240.0,
    ).astype(np.uint8)
    cr = np.clip(
        np.rint(
            128.0
            + (0.5 * (224.0 / 255.0)) * rh
            + (-0.454153 * (224.0 / 255.0)) * gh
            + (-0.045847 * (224.0 / 255.0)) * bh
        ),
        16.0,
        240.0,
    ).astype(np.uint8)
    nv12 = np.empty((h + h // 2, w), dtype=np.uint8)
    nv12[:h, :] = y
    uv = nv12[h:, :].reshape(h // 2, w // 2, 2)
    uv[..., 0] = cb
    uv[..., 1] = cr
    return nv12


class ZeroDelayNvencEncoder:
    """In-process zero-delay H.264 NVENC encoder (1-in -> 1-out, zero hidden frame buffering)."""

    encoding: str = "h264"

    def __init__(
        self,
        *,
        width: int = OUTPUT_WIDTH,
        height: int = OUTPUT_HEIGHT,
        fps: int = VIDEO_FPS,
        bitrate: int = 5_000_000,
        preset: str = "p1",
        tune: str = "ull",
        surfaces: int = 3,
        allow_cpu_fallback: bool = False,
        force_cpu_encoder: bool = False,
        verify_zero_delay: bool = True,
    ) -> None:
        if width < 16 or height < 16 or (width % 2) != 0 or (height % 2) != 0:
            raise ValueError(f"Invalid even NVENC dimensions: {width}x{height}")
        if fps < 1 or fps > 120:
            raise ValueError(f"Invalid fps: {fps}")
        if surfaces < 3:
            raise ValueError(f"NVENC surface ring must be >= 3, got {surfaces}")

        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.bitrate = int(bitrate)
        self.preset = str(preset)
        self.tune = str(tune)
        self.surfaces = int(surfaces)
        self.allow_cpu_fallback = bool(allow_cpu_fallback)
        self.force_cpu_encoder = bool(force_cpu_encoder)
        self.verify_zero_delay = bool(verify_zero_delay)
        self.quality: int = 0
        self.backend_name: str = "h264_nvenc_zerolatency"

        self._ctx: Any = None
        self._av: Any = None
        self._pinned_nv12: Any = None
        self._copy_stream: Any = None
        self._copy_done_event: Any = None
        self._frames_submitted: int = 0
        self._packets_emitted: int = 0
        self._total_bytes: int = 0
        self._closed: bool = False
        self._auto_pts: int = 0

    @property
    def is_open(self) -> bool:
        return self._ctx is not None and not self._closed

    @property
    def total_encoded_bytes(self) -> int:
        return self._total_bytes

    def open(self) -> None:
        """Open the in-process zero-delay NVENC codec context (idempotent)."""
        if self._ctx is not None:
            return
        if self._closed:
            raise EncodeError("ZeroDelayNvencEncoder is closed and cannot be reopened.")

        from fractions import Fraction
        import av

        self._av = av
        codec_name = "h264_nvenc"
        options: dict[str, str] = {
            "preset": self.preset,
            "tune": self.tune,
            "rc": "cbr",
            "zerolatency": "1",
            "rc-lookahead": "0",
            "delay": "0",
            "surfaces": str(self.surfaces),
            "forced-idr": "1",
            "aud": "1",
        }
        try:
            if self.force_cpu_encoder:
                raise RuntimeError("force_cpu_encoder=True requested")
            ctx = av.CodecContext.create(codec_name, "w")
            ctx.width = self.width
            ctx.height = self.height
            ctx.pix_fmt = "nv12"
            ctx.time_base = Fraction(1, self.fps)
            ctx.framerate = Fraction(self.fps, 1)
            ctx.bit_rate = self.bitrate
            ctx.gop_size = self.fps
            ctx.max_b_frames = 0
            ctx.color_range = 1  # MPEG limited range
            ctx.colorspace = 1  # BT.709
            ctx.color_primaries = 1  # BT.709
            ctx.color_trc = 1  # BT.709
            ctx.options = options
            ctx.open()
            self._ctx = ctx
            self.backend_name = "h264_nvenc_zerolatency"
        except Exception as nvenc_exc:
            if not self.allow_cpu_fallback:
                raise EncodeError(
                    f"Failed to open zero-delay h264_nvenc ({self.width}x{self.height}@{self.fps}): {nvenc_exc}"
                ) from nvenc_exc
            ctx = av.CodecContext.create("libx264", "w")
            ctx.width = self.width
            ctx.height = self.height
            ctx.pix_fmt = "yuv420p"
            ctx.time_base = Fraction(1, self.fps)
            ctx.framerate = Fraction(self.fps, 1)
            ctx.bit_rate = self.bitrate
            ctx.gop_size = self.fps
            ctx.max_b_frames = 0
            ctx.options = {
                "preset": "ultrafast",
                "tune": "zerolatency",
                "bf": "0",
            }
            ctx.open()
            self._ctx = ctx
            self.backend_name = "libx264_zerolatency_cpu_fallback"

    def _ensure_pinned_staging(self, device: Any) -> Any:
        import torch

        if self._pinned_nv12 is None:
            self._pinned_nv12 = torch.empty(
                (self.height + self.height // 2, self.width),
                dtype=torch.uint8,
                pin_memory=True,
            )
            self._copy_stream = torch.cuda.Stream(device=device)
            self._copy_done_event = torch.cuda.Event(enable_timing=False)
        return self._pinned_nv12

    def encode_nv12_host(
        self,
        nv12_u8: np.ndarray,
        *,
        pts: int,
        force_idr: bool = False,
        copy_ns: int = 0,
    ) -> EncodedAccessUnit:
        """Encode one host NV12 (H*3//2, W) uint8 frame immediately with zero buffering delay."""
        if not self.is_open:
            self.open()
        assert self._ctx is not None and self._av is not None

        expected_shape = (self.height + self.height // 2, self.width)
        if nv12_u8.shape != expected_shape or nv12_u8.dtype != np.uint8:
            raise EncodeError(
                f"Expected NV12 uint8 shape {expected_shape}, got {nv12_u8.shape} {nv12_u8.dtype}"
            )

        t_enc0 = time.perf_counter_ns()
        frame = self._av.VideoFrame.from_ndarray(nv12_u8, format="nv12")
        if self._ctx.pix_fmt != "nv12":
            frame = frame.reformat(format=self._ctx.pix_fmt)
        frame.pts = int(pts)
        if force_idr:
            frame.pict_type = self._av.video.frame.PictureType.I

        packets = self._ctx.encode(frame)
        enc_ns = max(0, time.perf_counter_ns() - t_enc0)
        done_mono_ns = time.monotonic_ns()

        self._frames_submitted += 1
        self._packets_emitted += len(packets)
        in_flight = max(0, self._frames_submitted - self._packets_emitted)

        if self.verify_zero_delay and len(packets) != 1:
            raise EncodeError(
                f"Zero-delay NVENC violated: expected 1 immediate packet for pts={pts}, "
                f"got {len(packets)} (in_flight={in_flight})."
            )
        if packets and self.verify_zero_delay and packets[0].pts != int(pts):
            raise EncodeError(
                f"Zero-delay NVENC reordering detected: submitted pts={pts}, got packet pts={packets[0].pts}."
            )

        payload = b"".join(bytes(pkt) for pkt in packets)
        is_idr = any(bool(pkt.is_keyframe) for pkt in packets)
        self._total_bytes += len(payload)

        return EncodedAccessUnit(
            pts=int(pts),
            nalu_bytes=payload,
            encoded_bytes=len(payload),
            is_idr=is_idr,
            copy_ns=int(copy_ns),
            encode_ns=enc_ns,
            total_ns=int(copy_ns) + enc_ns,
            encode_done_monotonic_ns=done_mono_ns,
            in_flight_frames=in_flight,
        )

    def encode_nv12_gpu(
        self,
        nv12_gpu: Any,
        *,
        pts: int,
        ready_event: Any | None = None,
        force_idr: bool = False,
        surface_ring: Any | None = None,
        surface_idx: int | None = None,
    ) -> EncodedAccessUnit:
        """Handoff one GPU NV12 tensor (H*3//2, W) uint8 to zero-delay NVENC with explicit CUDA events."""
        if not self.is_open:
            self.open()
        import torch

        t_copy0 = time.perf_counter_ns()
        pinned = self._ensure_pinned_staging(nv12_gpu.device)
        with torch.cuda.stream(self._copy_stream):
            if ready_event is not None:
                self._copy_stream.wait_event(ready_event)
            pinned.copy_(nv12_gpu, non_blocking=True)
            self._copy_done_event.record(self._copy_stream)

        if surface_ring is not None and surface_idx is not None:
            surface_ring.mark_consumer_event(surface_idx, self._copy_done_event)

        # Wait strictly for this compact 1.38 MB NV12 transfer (does NOT stall full CUDA context).
        self._copy_done_event.synchronize()
        copy_ns = max(0, time.perf_counter_ns() - t_copy0)

        return self.encode_nv12_host(
            pinned.numpy(),
            pts=pts,
            force_idr=force_idr,
            copy_ns=copy_ns,
        )

    def encode(self, rgb_frame: np.ndarray) -> bytes:
        """FrameEncoder protocol compatibility: encode one RGB uint8 frame to Annex-B H.264 bytes."""
        nv12 = _rgb_u8_to_nv12_bt709_cpu(rgb_frame)
        pts = self._auto_pts
        self._auto_pts += 1
        unit = self.encode_nv12_host(nv12, pts=pts, force_idr=(pts % self.fps == 0))
        return unit.nalu_bytes

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._ctx is not None:
            try:
                self._ctx.encode(None)
            except Exception:
                pass
            try:
                self._ctx.close()
            except Exception:
                pass
            self._ctx = None
        self._pinned_nv12 = None
        self._copy_stream = None
        self._copy_done_event = None


__all__ = [
    "EncodedAccessUnit",
    "ZeroDelayNvencEncoder",
]
