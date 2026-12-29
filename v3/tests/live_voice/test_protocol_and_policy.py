"""CPU tests for v3.live_voice IPC protocol, asset/voice policy, and CPU-safe imports."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import struct
import subprocess
import sys

import pytest

from v3 import REPO_ROOT
from v3.live_voice import (
    DEFAULT_DOTS_MODEL_DIR,
    DEFAULT_DOTS_SRC_DIR,
    DEFAULT_R2_PYTHON,
    PCM_CHANNELS,
    PCM_SAMPLE_RATE,
    PCM_SAMPLE_WIDTH_BYTES,
    ProtocolError,
    TECHNICAL_SYNTHETIC_PROMPT_AUDIO,
    TECHNICAL_SYNTHETIC_PROMPT_PROVENANCE,
    TECHNICAL_SYNTHETIC_PROMPT_SHA256,
    TECHNICAL_SYNTHETIC_PROMPT_TEXT,
    Voice,
    VoiceAssetPolicyError,
    VoicePromptConfig,
    VoiceStartupError,
    technical_synthetic_prompt_config,
    verify_voice_prompt_policy,
)
from v3.live_voice.protocol import (
    CMD_START_UTTERANCE,
    EVT_PCM,
    HEADER_STRUCT,
    MAX_CONTROL_PAYLOAD_BYTES,
    MAX_PCM_PAYLOAD_BYTES,
    PCM_FLAG_FROM_FINISH,
    PCM_FLAG_USEFUL_SPEECH,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    PcmChunkFrame,
    decode_pcm_payload,
    encode_json_frame,
    encode_pcm_frame,
    read_frame,
    write_json_frame,
    write_pcm_frame,
)


def test_imports_stay_cpu_safe_without_torch_or_scipy() -> None:
    """Importing v3.live_voice in a fresh interpreter must not import torch, scipy, or numpy."""
    code = (
        "import sys; import v3.live_voice; "
        "loaded = [m for m in ('torch', 'scipy', 'numpy', 'dots_tts') if m in sys.modules]; "
        "assert not loaded, f'Unexpected heavy imports: {loaded}'; "
        "v = v3.live_voice.Voice(); "
        "assert v.stats['backend'] == 'dots'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_pinned_constants_align_with_coload_and_speech_dots() -> None:
    from v3.bench.coload import (
        DEFAULT_PROMPT_AUDIO_PATH,
        DEFAULT_PROMPT_PROVENANCE,
        DEFAULT_PROMPT_TEXT,
    )
    from v3.speech.dots import DOTS_DEFAULT_LOCAL_MODEL, DOTS_DEFAULT_LOCAL_SOURCE
    from v3.speech.probe import COLD_WARM_TEXT

    assert DEFAULT_DOTS_MODEL_DIR == DOTS_DEFAULT_LOCAL_MODEL
    assert DEFAULT_DOTS_SRC_DIR == DOTS_DEFAULT_LOCAL_SOURCE
    assert TECHNICAL_SYNTHETIC_PROMPT_AUDIO == DEFAULT_PROMPT_AUDIO_PATH
    assert TECHNICAL_SYNTHETIC_PROMPT_TEXT == DEFAULT_PROMPT_TEXT == COLD_WARM_TEXT
    assert TECHNICAL_SYNTHETIC_PROMPT_PROVENANCE == DEFAULT_PROMPT_PROVENANCE
    assert DEFAULT_R2_PYTHON == Path("v3/.local/r2/.venv/bin/python")
    assert PCM_SAMPLE_RATE == 48_000
    assert PCM_CHANNELS == 1
    assert PCM_SAMPLE_WIDTH_BYTES == 2


def test_default_prompt_uses_technical_synthetic_prompt_not_user_voice() -> None:
    cfg = technical_synthetic_prompt_config(REPO_ROOT)
    assert cfg.authorized is True
    assert cfg.provenance == "synthetic_technical_probe_not_approved_character_voice"
    assert cfg.expected_sha256 == TECHNICAL_SYNTHETIC_PROMPT_SHA256
    assert cfg.audio_path.name == "dots_uncond_synthetic_ref.wav"
    assert "reference_take" not in str(cfg.audio_path)
    assert "voice12" not in str(cfg.audio_path)


def test_voice_prompt_policy_rejects_unauthorized_and_mismatched_assets(tmp_path: Path) -> None:
    wav = tmp_path / "custom.wav"
    raw = b"RIFF0000WAVEfmt " + (b"\x00" * 64)
    wav.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()

    # Unauthorized file on disk must be rejected (never infer consent from file existence).
    unauth = VoicePromptConfig(
        audio_path=wav,
        transcript="Exact authorized transcript.",
        provenance="user_supplied_voice",
        expected_sha256=digest,
        authorized=False,
    )
    with pytest.raises(VoiceAssetPolicyError, match="unauthorized"):
        verify_voice_prompt_policy(unauth, repo_root=tmp_path)

    # Authorized but empty transcript must fail.
    no_text = VoicePromptConfig.authorized_custom(
        audio_path=wav,
        transcript="   ",
        provenance="approved_character_voice",
        expected_sha256=digest,
    )
    with pytest.raises(VoiceAssetPolicyError, match="transcript"):
        verify_voice_prompt_policy(no_text, repo_root=tmp_path)

    # Authorized but wrong SHA-256 must fail.
    bad_hash = VoicePromptConfig.authorized_custom(
        audio_path=wav,
        transcript="Exact authorized transcript.",
        provenance="approved_character_voice",
        expected_sha256="0" * 64,
    )
    with pytest.raises(VoiceAssetPolicyError, match="SHA-256 mismatch"):
        verify_voice_prompt_policy(bad_hash, repo_root=tmp_path)

    # Authorized, valid transcript, matching SHA-256 succeeds.
    good = VoicePromptConfig.authorized_custom(
        audio_path=wav,
        transcript="Exact authorized transcript.",
        provenance="approved_character_voice",
        expected_sha256=digest,
    )
    verified = verify_voice_prompt_policy(good, repo_root=tmp_path)
    assert verified.sha256 == digest
    assert verified.audio_path == wav.resolve()


def test_real_mode_fails_explicitly_on_missing_interpreter_or_assets(tmp_path: Path) -> None:
    # 1. Missing R2 interpreter
    voice_missing_py = Voice(
        repo_root=tmp_path,
        python_executable=tmp_path / "missing_venv/bin/python",
    )
    with pytest.raises(VoiceStartupError, match="R2 Python interpreter not found"):
        voice_missing_py.start()
    voice_missing_py.close()

    # 2. Missing technical synthetic prompt
    voice_missing_prompt = Voice(
        repo_root=tmp_path,
        python_executable=sys.executable,
    )
    with pytest.raises(VoiceAssetPolicyError, match="not found"):
        voice_missing_prompt.start()
    voice_missing_prompt.close()

    # 3. Valid custom prompt, but missing pinned dots model dir
    wav = tmp_path / "prompt.wav"
    wav.write_bytes(b"fake-wav-bytes")
    digest = hashlib.sha256(wav.read_bytes()).hexdigest()
    voice_missing_model = Voice(
        repo_root=tmp_path,
        python_executable=sys.executable,
        voice_prompt=VoicePromptConfig.authorized_custom(
            audio_path=wav,
            transcript="Exact line.",
            provenance="synthetic_test_prompt",
            expected_sha256=digest,
        ),
        dots_model_dir=tmp_path / "no_model",
    )
    with pytest.raises(VoiceStartupError, match="Pinned dots model directory not found"):
        voice_missing_model.start()
    voice_missing_model.close()


def test_real_dots_worker_rejects_unverified_artifacts_fail_closed_on_cpu(
    tmp_path: Path,
) -> None:
    """Real backend='dots' worker rejects corrupt/unverified artifacts before any model load."""
    from v3.live_voice.config import REQUIRED_DOTS_MODEL_FILES

    wav = tmp_path / "prompt.wav"
    wav.write_bytes(b"RIFF0000WAVEfmt " + (b"\x00" * 64))
    wav_sha = hashlib.sha256(wav.read_bytes()).hexdigest()

    fake_model = tmp_path / "fake_model"
    fake_model.mkdir()
    for fname in REQUIRED_DOTS_MODEL_FILES:
        (fake_model / fname).write_bytes(b"{}")

    fake_src = tmp_path / "fake_src"
    (fake_src / "dots_tts").mkdir(parents=True)
    (fake_src / "dots_tts" / "__init__.py").write_text(
        "raise AssertionError('unverified dots_tts must never import')\n",
        encoding="utf-8",
    )

    voice = Voice(
        backend="dots",
        repo_root=REPO_ROOT,
        python_executable=sys.executable,
        dots_model_dir=fake_model,
        dots_src_dir=fake_src,
        voice_prompt=VoicePromptConfig.authorized_custom(
            audio_path=wav,
            transcript="Exact line.",
            provenance="synthetic_test_prompt",
            expected_sha256=wav_sha,
        ),
        startup_timeout_s=10.0,
    )
    with pytest.raises(VoiceStartupError, match="UnsafeArtifactError|verification failed"):
        voice.start()
    assert not voice.is_started
    assert voice.worker_pid is None
    voice.close()


def test_protocol_json_and_pcm_roundtrip_and_bounds() -> None:
    r_fd, w_fd = os.pipe()
    try:
        write_json_frame(w_fd, CMD_START_UTTERANCE, {"epoch": 3, "text": "Hello"})
        pcm = struct.pack("<4h", -1000, 0, 1000, 2000)
        write_pcm_frame(
            w_fd,
            epoch=3,
            first_sample=0,
            end_sample=4,
            pcm=pcm,
            flags=PCM_FLAG_FROM_FINISH | PCM_FLAG_USEFUL_SPEECH,
        )
        os.close(w_fd)
        w_fd = -1

        msg1 = read_frame(r_fd)
        assert msg1 == (CMD_START_UTTERANCE, {"epoch": 3, "text": "Hello"})

        msg2 = read_frame(r_fd)
        assert msg2 is not None
        mtype, frame = msg2
        assert mtype == EVT_PCM
        assert isinstance(frame, PcmChunkFrame)
        assert frame.epoch == 3
        assert frame.first_sample == 0
        assert frame.end_sample == 4
        assert frame.num_samples == 4
        assert frame.from_finish is True
        assert frame.is_useful_speech is True
        assert frame.pcm == pcm

        # Clean EOF returns None
        assert read_frame(r_fd) is None
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)


def test_protocol_rejects_oversized_malformed_and_bad_pcm_frames() -> None:
    with pytest.raises(ProtocolError, match="too large"):
        encode_json_frame(CMD_START_UTTERANCE, {"blob": "x" * (MAX_CONTROL_PAYLOAD_BYTES + 10)})

    with pytest.raises(ProtocolError, match="too large"):
        encode_pcm_frame(
            epoch=1,
            first_sample=0,
            end_sample=(MAX_PCM_PAYLOAD_BYTES // 2) + 1,
            pcm=b"\x00" * (MAX_PCM_PAYLOAD_BYTES + 2),
        )

    with pytest.raises(ProtocolError, match="length mismatch|does not match"):
        encode_pcm_frame(epoch=1, first_sample=0, end_sample=4, pcm=b"\x00" * 6)

    # Odd PCM byte length directly to decoder
    bad_payload = struct.pack("<QQQII", 1, 0, 2, 0, 0) + b"\x00\x01\x02"
    with pytest.raises(ProtocolError, match="Odd PCM byte length"):
        decode_pcm_payload(bad_payload)

    # Bad magic on wire
    r_fd, w_fd = os.pipe()
    try:
        os.write(w_fd, HEADER_STRUCT.pack(b"XXXX", PROTOCOL_VERSION, CMD_START_UTTERANCE, 0, 2) + b"{}")
        os.close(w_fd)
        w_fd = -1
        with pytest.raises(ProtocolError, match="Invalid IPC magic"):
            read_frame(r_fd)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)

    # Oversized length declared in header rejected before reading payload
    r_fd, w_fd = os.pipe()
    try:
        os.write(
            w_fd,
            HEADER_STRUCT.pack(
                PROTOCOL_MAGIC, PROTOCOL_VERSION, CMD_START_UTTERANCE, 0, MAX_CONTROL_PAYLOAD_BYTES + 1
            ),
        )
        os.close(w_fd)
        w_fd = -1
        with pytest.raises(ProtocolError, match="Oversized control payload"):
            read_frame(r_fd)
    finally:
        if w_fd >= 0:
            os.close(w_fd)
        os.close(r_fd)
