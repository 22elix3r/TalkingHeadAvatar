"""Pytest bridge running Node.js unit tests and Python<->JS binary wire parity checks."""

from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import struct
import subprocess

import pytest

from v3.live_browser.protocol import SAMPLES_PER_TICK, TickPacket, encode_tick_frame

TESTS_DIR = Path(__file__).resolve().parent
JS_TEST_FILE = TESTS_DIR / "test_js_playout.mjs"
PLAYOUT_CORE_JS = TESTS_DIR.parent.parent / "live_browser" / "static" / "playout_core.js"


@pytest.mark.skipif(shutil.which("node") is None, reason="node binary not installed")
def test_js_playout_and_worklet_unit_suite() -> None:
    proc = subprocess.run(
        ["node", "--test", str(JS_TEST_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node --test failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node binary not installed")
def test_python_to_js_binary_wire_parity() -> None:
    """Verify JS decodeTickPacket decodes an exact frame encoded by Python encode_tick_frame."""
    pcm = struct.pack("<h", -12345) * SAMPLES_PER_TICK
    jpeg = b"\xff\xd8\xff\xe0wire-parity-check\xff\xd9"
    pkt = TickPacket(
        epoch=11,
        pts=5_000_000_000,
        pcm=pcm,
        jpeg=jpeg,
        listening=False,
        valid_samples=1234,
        server_seq=987654321,
    )
    wire_b64 = base64.b64encode(encode_tick_frame(pkt)).decode("ascii")

    script = (
        f"import {{ decodeTickPacket }} from {json.dumps(PLAYOUT_CORE_JS.as_uri())};\n"
        f"const raw = Buffer.from({json.dumps(wire_b64)}, 'base64');\n"
        "const pkt = decodeTickPacket(raw);\n"
        "const pcm = new Int16Array(pkt.pcmBuffer);\n"
        "console.log(JSON.stringify({\n"
        "  epoch: pkt.epoch,\n"
        "  pts: pkt.pts,\n"
        "  validSamples: pkt.validSamples,\n"
        "  listening: pkt.listening,\n"
        "  serverSeq: pkt.serverSeq,\n"
        "  firstSample: pcm[0],\n"
        "  lastSample: pcm[pcm.length - 1],\n"
        "  jpegHex: Buffer.from(pkt.jpegBytes).toString('hex'),\n"
        "}));\n"
    )
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", script],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"node parity script failed: {proc.stderr}"
    decoded = json.loads(proc.stdout)
    assert decoded["epoch"] == 11
    assert decoded["pts"] == 5_000_000_000
    assert decoded["validSamples"] == 1234
    assert decoded["listening"] is False
    assert decoded["serverSeq"] == 987654321
    assert decoded["firstSample"] == -12345
    assert decoded["lastSample"] == -12345
    assert decoded["jpegHex"] == jpeg.hex()
