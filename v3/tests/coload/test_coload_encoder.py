"""Offline CPU tests for FLV encoder output framing and StreamingH264Encoder."""

from __future__ import annotations

import io
import shutil

import numpy as np
import pytest

from v3.bench.coload_encoder import (
    AVC_PACKET_NALU,
    AVC_PACKET_SEQUENCE_HEADER,
    FLV_TAG_VIDEO,
    StreamingH264Encoder,
    make_synthetic_flv_stream,
    parse_flv_video_tags,
    read_exact,
)


class _ChunkedReader(io.RawIOBase):
    """Wraps bytes and returns at most ``max_chunk`` bytes per read to verify short-read handling."""

    def __init__(self, data: bytes, max_chunk: int = 3) -> None:
        self._data = data
        self._pos = 0
        self._max_chunk = max_chunk

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._pos >= len(self._data):
            return b""
        n = self._max_chunk if size < 0 else min(size, self._max_chunk)
        out = self._data[self._pos : self._pos + n]
        self._pos += len(out)
        return out


def test_read_exact_handles_short_reads_and_eof() -> None:
    stream = _ChunkedReader(b"0123456789", max_chunk=3)
    assert read_exact(stream, 7) == b"0123456"  # type: ignore[arg-type]
    assert read_exact(stream, 3) == b"789"  # type: ignore[arg-type]
    assert read_exact(stream, 1) is None  # type: ignore[arg-type]


def test_parse_flv_video_tags_distinguishes_sps_idr_inter_and_extended_pts() -> None:
    # Build FLV stream with: script tag (ignored), AVC sequence header, IDR frame, inter frame with 32-bit PTS
    seq_hdr = bytes([0x17, AVC_PACKET_SEQUENCE_HEADER, 0x00, 0x00, 0x00, 0xAA, 0xBB])
    idr_nal = bytes([0x17, AVC_PACKET_NALU, 0x00, 0x00, 0x00, 0x01, 0x02, 0x03, 0x04])
    inter_nal = bytes([0x27, AVC_PACKET_NALU, 0x00, 0x00, 0x05, 0x09, 0x08])
    extended_pts = (1 << 24) + 1234

    raw = make_synthetic_flv_stream(
        [
            (18, 0, b"onMetaData"),
            (FLV_TAG_VIDEO, 0, seq_hdr),
            (FLV_TAG_VIDEO, 33, idr_nal),
            (FLV_TAG_VIDEO, extended_pts, inter_nal),
        ]
    ).getvalue()

    ticks = iter([1000, 2000, 3000, 4000])
    tags = list(parse_flv_video_tags(_ChunkedReader(raw, max_chunk=5), clock_ns=lambda: next(ticks)))  # type: ignore[arg-type]
    assert len(tags) == 3
    assert tags[0].avc_packet_type == AVC_PACKET_SEQUENCE_HEADER
    assert tags[0].is_keyframe is True

    assert tags[1].avc_packet_type == AVC_PACKET_NALU
    assert tags[1].is_keyframe is True
    assert tags[1].pts_ms == 33
    assert tags[1].data_size == len(idr_nal)

    assert tags[2].avc_packet_type == AVC_PACKET_NALU
    assert tags[2].is_keyframe is False
    assert tags[2].pts_ms == extended_pts
    assert tags[2].composition_time_offset_ms == 5


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not available")
def test_streaming_h264_encoder_libx264_separates_pipe_enqueue_from_encode_output() -> None:
    enc = StreamingH264Encoder(
        width=256,
        height=144,
        fps=30,
        prefer_nvenc=False,
        warmup_frames=2,
    )
    assert enc.encoder_name == "libx264"
    enc.start()
    frame = np.zeros((144, 256, 3), dtype=np.uint8)

    # Enqueue 2 warmup frames (negative frame_id) + 6 measured frames
    for w in range(2):
        frame[:, :, 1] = (w + 1) * 40
        enc.enqueue_frame(frame.tobytes(), frame_id=w - 2)

    pipe_receipts = []
    for fid in range(6):
        frame[:, :, 0] = (fid * 35) % 255
        pipe_receipts.append(enc.enqueue_frame(frame.tobytes(), frame_id=fid))

    enc_receipts = enc.finish(timeout_s=15.0)
    assert enc.sequence_header_count >= 1
    assert len(enc_receipts) == 6
    assert [r.frame_id for r in enc_receipts] == list(range(6))

    # Every completed frame must exit at or after pipe enqueue with positive encoded payload bytes
    for p_rec, e_rec in zip(pipe_receipts, enc_receipts):
        assert e_rec.encode_done_ns >= p_rec.pipe_write_start_ns
        assert e_rec.encoded_bytes > 0
    assert all(b.encode_done_ns >= a.encode_done_ns for a, b in zip(enc_receipts, enc_receipts[1:]))
