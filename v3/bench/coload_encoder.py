"""Streaming H.264 encoder wrapper that timestamps completed output frames separately from pipe enqueue.

Uses the exact H.264 encoder configurations from ``v3.bench.ceiling`` (``h264_nvenc`` on GPU
with ``libx264`` CPU fallback) without altering visual quality settings, and streams packets
through FLV framing with ``-flush_packets 1`` so each completed AVC NALU access unit is
timestamped immediately on arrival at stdout—without waiting for a subsequent frame boundary.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import shutil
import subprocess
import threading
import time
from typing import Any, BinaryIO, Iterator, Sequence

from v3.portrait.contracts import OUTPUT_HEIGHT, OUTPUT_WIDTH, VIDEO_FPS

FLV_HEADER_BYTES = 13  # 9-byte FLV header + 4-byte PreviousTagSize0
FLV_TAG_VIDEO = 9
AVC_PACKET_SEQUENCE_HEADER = 0
AVC_PACKET_NALU = 1
AVC_PACKET_END_OF_SEQUENCE = 2
FLV_FRAME_TYPE_KEYFRAME = 1


@dataclass(frozen=True)
class FlvVideoTag:
    """One parsed FLV video tag emitted by FFmpeg."""

    tag_type: int
    data_size: int
    pts_ms: int
    frame_type: int
    codec_id: int
    avc_packet_type: int
    composition_time_offset_ms: int
    is_keyframe: bool
    received_monotonic_ns: int


@dataclass(frozen=True)
class EncodedFrameReceipt:
    """Completed encoded H.264 access unit observed at FFmpeg encoder stdout."""

    frame_id: int
    pts_ms: int
    encoded_bytes: int
    is_idr: bool
    encode_done_ns: int
    composition_time_offset_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PipeEnqueueReceipt:
    """Timestamp record for raw RGB24 frame enqueue into FFmpeg stdin."""

    frame_id: int
    pipe_write_start_ns: int
    pipe_enqueued_ns: int
    pipe_write_ns: int
    in_flight_at_enqueue: int


def read_exact(stream: BinaryIO, num_bytes: int) -> bytes | None:
    """Read exactly ``num_bytes`` from a binary stream, handling short reads safely."""
    if num_bytes < 0:
        raise ValueError(f"num_bytes must be non-negative, got {num_bytes}")
    if num_bytes == 0:
        return b""
    buf = bytearray()
    while len(buf) < num_bytes:
        chunk = stream.read(num_bytes - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def parse_flv_video_tags(
    stream: BinaryIO,
    *,
    clock_ns: Any = time.monotonic_ns,
) -> Iterator[FlvVideoTag]:
    """Incrementally parse FLV tags from ``stream`` and yield every video tag as it completes."""
    header = read_exact(stream, FLV_HEADER_BYTES)
    if header is None or len(header) < FLV_HEADER_BYTES or header[:3] != b"FLV":
        return

    while True:
        tag_hdr = read_exact(stream, 11)
        if tag_hdr is None:
            return
        tag_type = tag_hdr[0]
        data_size = (tag_hdr[1] << 16) | (tag_hdr[2] << 8) | tag_hdr[3]
        ts_lower = (tag_hdr[4] << 16) | (tag_hdr[5] << 8) | tag_hdr[6]
        ts_ext = tag_hdr[7]
        pts_ms = (ts_ext << 24) | ts_lower

        payload = read_exact(stream, data_size)
        if payload is None:
            return
        prev_tag_size = read_exact(stream, 4)
        if prev_tag_size is None:
            return

        done_ns = int(clock_ns())
        if tag_type != FLV_TAG_VIDEO or len(payload) < 5:
            continue

        frame_type = (payload[0] >> 4) & 0x0F
        codec_id = payload[0] & 0x0F
        avc_packet_type = payload[1]
        # Signed 24-bit big-endian composition time offset (CTS)
        cto_raw = (payload[2] << 16) | (payload[3] << 8) | payload[4]
        if cto_raw & 0x800000:
            cto_raw -= 0x1000000

        yield FlvVideoTag(
            tag_type=tag_type,
            data_size=data_size,
            pts_ms=pts_ms,
            frame_type=frame_type,
            codec_id=codec_id,
            avc_packet_type=avc_packet_type,
            composition_time_offset_ms=cto_raw,
            is_keyframe=(frame_type == FLV_FRAME_TYPE_KEYFRAME),
            received_monotonic_ns=done_ns,
        )


def pick_h264_encoder_args(
    *,
    prefer_nvenc: bool = True,
    fps: int = VIDEO_FPS,
) -> tuple[str, list[str]]:
    """Select the exact H.264 encoder configuration used by ``v3.bench.ceiling``."""
    if prefer_nvenc and shutil.which("ffmpeg"):
        try:
            enc_list = subprocess.check_output(
                ["ffmpeg", "-hide_banner", "-encoders"],
                text=True,
                timeout=5,
            )
            if "h264_nvenc" in enc_list:
                probe = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=256x256:d=0.05:r=30",
                        "-c:v",
                        "h264_nvenc",
                        "-bf",
                        "0",
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    timeout=8,
                    check=False,
                )
                if probe.returncode == 0:
                    return (
                        "h264_nvenc",
                        [
                            "-c:v",
                            "h264_nvenc",
                            "-preset",
                            "p4",
                            "-tune",
                            "ll",
                            "-bf",
                            "0",
                            "-g",
                            str(fps),
                            "-rc",
                            "vbr",
                            "-b:v",
                            "5000k",
                            "-maxrate",
                            "6500k",
                            "-bufsize",
                            "2500k",
                        ],
                    )
        except Exception:
            pass

    return (
        "libx264",
        [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-tune",
            "zerolatency",
            "-bf",
            "0",
            "-g",
            str(fps),
            "-crf",
            "19",
        ],
    )


def build_streaming_ffmpeg_command(
    *,
    width: int = OUTPUT_WIDTH,
    height: int = OUTPUT_HEIGHT,
    fps: int = VIDEO_FPS,
    encoder_args: Sequence[str],
) -> list[str]:
    """Build the FFmpeg command streaming raw RGB24 stdin -> flushed FLV H.264 stdout."""
    return [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        *encoder_args,
        "-pix_fmt",
        "yuv420p",
        "-color_primaries",
        "bt709",
        "-color_trc",
        "bt709",
        "-colorspace",
        "bt709",
        "-flush_packets",
        "1",
        "-f",
        "flv",
        "pipe:1",
    ]


class StreamingH264Encoder:
    """Async-stdout FFmpeg H.264 encoder measuring pipe enqueue and encode completion separately."""

    def __init__(
        self,
        *,
        width: int = OUTPUT_WIDTH,
        height: int = OUTPUT_HEIGHT,
        fps: int = VIDEO_FPS,
        prefer_nvenc: bool = True,
        warmup_frames: int = 0,
    ) -> None:
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("ffmpeg executable not found on PATH")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.expected_frame_bytes = self.width * self.height * 3
        self.warmup_frames = max(0, int(warmup_frames))
        self.encoder_name, self.encoder_args = pick_h264_encoder_args(
            prefer_nvenc=prefer_nvenc,
            fps=self.fps,
        )
        self.command = build_streaming_ffmpeg_command(
            width=self.width,
            height=self.height,
            fps=self.fps,
            encoder_args=self.encoder_args,
        )

        self._proc: subprocess.Popen[bytes] | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._completed_event = threading.Condition(self._lock)
        self._received_all: list[EncodedFrameReceipt] = []
        self._sequence_headers: int = 0
        self._enqueued_total: int = 0
        self._stderr_chunks: list[bytes] = []
        self._reader_error: BaseException | None = None
        self._closed: bool = False

    @property
    def pid(self) -> int | None:
        return None if self._proc is None else int(self._proc.pid)

    @property
    def completed_total_count(self) -> int:
        with self._lock:
            return len(self._received_all)

    @property
    def sequence_header_count(self) -> int:
        with self._lock:
            return self._sequence_headers

    def start(self) -> None:
        if self._proc is not None:
            raise RuntimeError("StreamingH264Encoder already started")
        self._proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._reader_thread = threading.Thread(
            target=self._read_stdout_loop,
            name="coload-flv-reader",
            daemon=True,
        )
        self._stderr_thread = threading.Thread(
            target=self._read_stderr_loop,
            name="coload-ffmpeg-stderr",
            daemon=True,
        )
        self._reader_thread.start()
        self._stderr_thread.start()

    def _read_stderr_loop(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        try:
            while True:
                chunk = self._proc.stderr.read(4096)
                if not chunk:
                    break
                self._stderr_chunks.append(chunk)
        except Exception:
            pass

    def _read_stdout_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        try:
            for tag in parse_flv_video_tags(self._proc.stdout):
                with self._lock:
                    if tag.avc_packet_type == AVC_PACKET_SEQUENCE_HEADER:
                        self._sequence_headers += 1
                    elif tag.avc_packet_type == AVC_PACKET_NALU:
                        raw_idx = len(self._received_all)
                        self._received_all.append(
                            EncodedFrameReceipt(
                                frame_id=raw_idx - self.warmup_frames,
                                pts_ms=tag.pts_ms,
                                encoded_bytes=tag.data_size,
                                is_idr=tag.is_keyframe,
                                encode_done_ns=tag.received_monotonic_ns,
                                composition_time_offset_ms=tag.composition_time_offset_ms,
                            )
                        )
                        self._completed_event.notify_all()
        except BaseException as exc:  # pragma: no cover - defensive error propagation
            with self._lock:
                self._reader_error = exc
                self._completed_event.notify_all()

    def enqueue_frame(self, rgb24_bytes: bytes, *, frame_id: int) -> PipeEnqueueReceipt:
        """Write one raw RGB24 frame into FFmpeg stdin and record enqueue completion separately."""
        if self._proc is None or self._proc.stdin is None or self._closed:
            raise RuntimeError("StreamingH264Encoder is not running")
        if len(rgb24_bytes) != self.expected_frame_bytes:
            raise ValueError(
                f"Expected {self.expected_frame_bytes} RGB24 bytes, got {len(rgb24_bytes)}"
            )

        t0 = time.monotonic_ns()
        self._proc.stdin.write(rgb24_bytes)
        self._proc.stdin.flush()
        t1 = time.monotonic_ns()

        with self._lock:
            self._enqueued_total += 1
            in_flight = max(0, self._enqueued_total - len(self._received_all))

        return PipeEnqueueReceipt(
            frame_id=frame_id,
            pipe_write_start_ns=t0,
            pipe_enqueued_ns=t1,
            pipe_write_ns=t1 - t0,
            in_flight_at_enqueue=in_flight,
        )

    def wait_for_completed(self, target_total_frames: int, timeout_s: float = 10.0) -> bool:
        """Wait until at least ``target_total_frames`` (including warmup) have exited stdout."""
        deadline = time.monotonic() + timeout_s
        with self._completed_event:
            while len(self._received_all) < target_total_frames:
                if self._reader_error is not None:
                    raise RuntimeError(f"FFmpeg stdout reader failed: {self._reader_error}")
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._completed_event.wait(timeout=remaining)
            return True

    def finish(self, timeout_s: float = 30.0) -> list[EncodedFrameReceipt]:
        """Close stdin, drain all remaining encoded frames from stdout, and return non-warmup receipts."""
        if self._proc is None:
            return []
        if not self._closed:
            self._closed = True
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except OSError:
                    pass
        if self._reader_thread is not None:
            self._reader_thread.join(timeout=timeout_s)
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5.0)
        rc = self._proc.wait(timeout=timeout_s)
        stderr_text = b"".join(self._stderr_chunks).decode("utf-8", errors="replace").strip()
        if self._reader_error is not None:
            raise RuntimeError(f"FFmpeg FLV stdout parser failed: {self._reader_error}")
        if rc != 0:
            raise RuntimeError(
                f"ffmpeg ({self.encoder_name}) exited with code {rc}: {stderr_text or '<no stderr>'}"
            )
        with self._lock:
            return [r for r in self._received_all if r.frame_id >= 0]


def make_synthetic_flv_stream(
    tags: Sequence[tuple[int, int, bytes]],
) -> io.BytesIO:
    """Build a valid FLV byte stream from ``(tag_type, pts_ms, payload)`` tuples for CPU tests."""
    buf = bytearray()
    # FLV header: signature 'FLV', version 1, flags 0x01 (video), header length 9, prev size 0
    buf.extend(b"FLV\x01\x01\x00\x00\x00\x09\x00\x00\x00\x00")
    for tag_type, pts_ms, payload in tags:
        size = len(payload)
        ts_lower = pts_ms & 0xFFFFFF
        ts_ext = (pts_ms >> 24) & 0xFF
        buf.append(tag_type & 0xFF)
        buf.extend([(size >> 16) & 0xFF, (size >> 8) & 0xFF, size & 0xFF])
        buf.extend([(ts_lower >> 16) & 0xFF, (ts_lower >> 8) & 0xFF, ts_lower & 0xFF, ts_ext])
        buf.extend(b"\x00\x00\x00")  # StreamID = 0
        buf.extend(payload)
        prev_len = 11 + size
        buf.extend(prev_len.to_bytes(4, "big"))
    return io.BytesIO(bytes(buf))
