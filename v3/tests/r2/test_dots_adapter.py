"""Offline CPU tests for dots STTS adapter: quotas, withheld continuation, short replies, cancel, safety."""

from __future__ import annotations

import json
import pickle
import struct
import zipfile
from pathlib import Path

import numpy as np
import pytest

from v3.speech.contracts import PRESENTATION_SAMPLE_RATE, AudioSpan, TimelineClock
from v3.speech.dots import (
    DOTS_EXPECTED_CONFIG,
    DOTS_SHA256SUMS,
    DotsFixtureBackend,
    DotsIncrementalUtterance,
    UnsafeArtifactError,
    _enforce_weights_only_torch_load,
    cumulative_tokens_for_patches,
    expected_decoded_patches_for_tokens,
    inspect_latent_stats_pickle_safe,
    interleave_text_quota,
    load_latent_stats_safe,
    verify_dots_artifact_dir,
)
from v3.speech.probe import (
    WITHHOLD_PROBE_TEXT,
    run_cancel_and_clean_next_trial,
    run_withheld_continuation_trial,
)


def test_dots_quota_schedule_matches_pinned_config() -> None:
    quotas = [
        interleave_text_quota(
            i,
            interleave_mode="buffered_ratio",
            initial_lookahead=3,
            ta_per_tta=1,
            warmup_ta=0,
        )
        for i in range(8)
    ]
    assert quotas == [3, 1, 2, 1, 2, 1, 2, 1]
    assert cumulative_tokens_for_patches(6) == [3, 4, 6, 7, 9, 10]
    assert expected_decoded_patches_for_tokens(2) == 0
    assert expected_decoded_patches_for_tokens(3) == 1
    assert expected_decoded_patches_for_tokens(4) == 2
    assert expected_decoded_patches_for_tokens(6) == 3
    assert expected_decoded_patches_for_tokens(10) == 6


def test_sha256_manifest_entries_are_valid_hex_digests() -> None:
    assert len(DOTS_SHA256SUMS) == 15
    for filename, digest in DOTS_SHA256SUMS.items():
        assert len(digest) == 64, f"Bad SHA-256 length for {filename}: {digest!r}"
        int(digest, 16)


@pytest.mark.parametrize("threshold", [3, 4, 6, 10])
def test_actual_withheld_continuation_unconditional_and_pair(threshold: int) -> None:
    # 1. Default tts_interleave (initial_silence_audio_tokens = 1)
    backend = DotsFixtureBackend(sample_rate=48_000, vocoder_lookahead_frames=2)
    clock = TimelineClock()
    res, _ = run_withheld_continuation_trial(
        backend,
        clock,
        run_id="test_withhold",
        session_id="s1",
        turn_id=f"k{threshold}",
        text=WITHHOLD_PROBE_TEXT,
        threshold_tokens=threshold,
        hold_ms=25.0,
    )
    assert res.actual_hold_ms >= 18.0
    assert res.decoded_patches_before_resume == expected_decoded_patches_for_tokens(threshold)
    assert res.pcm_emitted_before_resume is True
    # At K=3 in tts_interleave, patch 0 is initial silence (3840 samples emitted),
    # while by K=4, 6, 10 useful speech MUST already be emitted before resume!
    if threshold == 3:
        assert res.pcm_samples_before_resume_48k == 3840
        assert res.useful_speech_emitted_before_resume is False
    else:
        assert res.useful_speech_emitted_before_resume is True
        assert res.useful_speech_samples_before_resume_48k > 0
    assert res.utterance_summary["finish_text_calls"] == 1
    assert res.utterance_summary["tail_samples_48k"] > 0

    # 2. Paired prompt_audio + prompt_text (tts_interleave_pair, initial_silence = 0)
    res_pair, _ = run_withheld_continuation_trial(
        backend,
        clock,
        run_id="test_withhold_pair",
        session_id="s1",
        turn_id=f"pair_k{threshold}",
        text=WITHHOLD_PROBE_TEXT,
        threshold_tokens=threshold,
        hold_ms=20.0,
        prompt_audio_path="dummy_ref.wav",
        prompt_text="Reference transcript.",
    )
    assert res_pair.utterance_summary["template_name"] == "tts_interleave_pair"
    assert res_pair.utterance_summary["initial_silence_audio_tokens"] == 0
    assert res_pair.useful_speech_emitted_before_resume is True
    assert res_pair.useful_speech_samples_before_resume_48k > 0


def test_empty_vocoder_return_and_all_push_returns_consumed() -> None:
    # With vocoder_lookahead_frames=4, patch 0 (4 frames) produces 0 stable frames -> None return!
    backend = DotsFixtureBackend(sample_rate=48_000, vocoder_lookahead_frames=4)
    clock = TimelineClock()
    utt = DotsIncrementalUtterance(
        backend,
        clock,
        run_id="r_empty",
        session_id="s1",
        turn_id="t1",
        initial_silence_audio_tokens=0,
    )
    tokens = backend.tokenizer.encode(
        "Testing empty vocoder return on the first decoded patch and full tail drain.",
        add_special_tokens=False,
    )
    spans_at_3: list[AudioSpan] = []
    for idx, tid in enumerate(tokens[:4], start=1):
        out = utt.push_text_token(tid)
        if idx == 3:
            spans_at_3 = out
    assert spans_at_3 == []
    assert utt.summary().empty_vocoder_returns == 1
    assert utt.total_valid_samples_48k == 7680  # emitted on token 4 (patch 1)

    for tid in tokens[4:]:
        utt.push_text_token(tid)
    finish_spans = utt.finish_text()
    assert len(finish_spans) >= 1
    summary = utt.summary()
    assert summary.finish_text_calls == 1
    assert summary.tail_samples_48k >= 7680  # includes 4-frame vocoder lookahead flush
    with pytest.raises(RuntimeError):
        utt.finish_text()


def test_short_replies_below_initial_lookahead_drain_once_with_tagged_padding() -> None:
    backend = DotsFixtureBackend(sample_rate=48_000, vocoder_lookahead_frames=2)
    clock = TimelineClock()

    for reply in ("Yes.", "No."):
        tokens = backend.tokenizer.encode(reply, add_special_tokens=False)
        assert len(tokens) < 3  # Strictly below initial_lookahead=3
        utt = DotsIncrementalUtterance(
            backend,
            clock,
            run_id="r_short",
            session_id="s1",
            turn_id=f"short_{reply}",
        )
        emitted_during_push: list[AudioSpan] = []
        for tid in tokens:
            emitted_during_push.extend(utt.push_text_token(tid))
        assert emitted_during_push == []

        finish_spans = utt.finish_text(right_pad_to_10ms_frame=True)
        assert len(finish_spans) >= 1
        summary = utt.summary()
        assert summary.finish_text_calls == 1
        assert summary.total_valid_samples_48k > 0
        assert summary.useful_speech_samples_48k > 0
        assert summary.end_presentation_sample is not None
        assert summary.end_presentation_sample % 480 == 0


def test_non_48k_source_rate_conversion_and_timeline_continuity() -> None:
    backend = DotsFixtureBackend(sample_rate=24_000, vocoder_lookahead_frames=2)
    clock = TimelineClock(sample_rate=PRESENTATION_SAMPLE_RATE)
    utt = DotsIncrementalUtterance(
        backend,
        clock,
        run_id="r_resample",
        session_id="s1",
        turn_id="t24k",
    )
    utt.push_text_delta("The price is $12.50 at 3:15 p.m., Dr. Reed, ")
    utt.push_text_delta("and we will meet on Thursday.")
    utt.finish_text()
    summary = utt.summary()

    assert summary.source_sample_rate == 24_000
    assert summary.target_sample_rate == 48_000
    assert summary.total_valid_samples_48k == summary.total_source_samples * 2
    assert summary.prefix_stability_violations == 0
    assert summary.useful_speech_samples_48k > 0

    # Verify strict contiguous non-overlapping half-open intervals across all spans
    spans = utt.emitted_spans
    assert len(spans) >= 2
    for prev, curr in zip(spans, spans[1:]):
        assert prev.end_sample == curr.first_sample


def test_cancel_without_drain_stale_rejection_and_clean_next_utterance() -> None:
    backend = DotsFixtureBackend(sample_rate=48_000, vocoder_lookahead_frames=2)
    clock = TimelineClock()

    result = run_cancel_and_clean_next_trial(
        backend,
        clock,
        run_id="r_cancel",
        session_id="s1",
        cancel_after_tokens=6,
    )

    assert result["finish_text_called_on_cancelled"] == 0
    assert result["finish_text_blocked_after_cancel"] is True
    assert result["post_cancel_token_spans"] == 0
    assert result["stale_callback_accepted_on_cancelled"] is False
    assert result["stale_callback_accepted_during_next"] is False
    assert result["zero_post_cancel_sink_leak"] is True
    assert result["stale_callbacks_rejected_total"] >= 3
    assert result["epoch_strictly_advanced"] is True
    assert result["timeline_contiguous_across_cancel"] is True

    # Native fixture session 0 was aborted without finish_text(); session 1 finished once cleanly.
    assert len(backend.sessions_created) == 2
    assert backend.sessions_created[0].aborted is True
    assert backend.sessions_created[0].finish_text_calls == 0
    assert backend.sessions_created[1].aborted is False
    assert backend.sessions_created[1].finish_text_calls == 1
    assert result["clean_next_utterance"]["outcome"] == "completed"
    assert result["clean_next_utterance"]["useful_speech_samples_48k"] > 0


def test_latent_stats_pickle_safety_rejects_malicious_payload(tmp_path: Path) -> None:
    # 1. Legacy non-zip pickle with os.system payload MUST be rejected statically without execution
    class _Exploit:
        def __reduce__(self):
            import os

            return (os.system, ("echo PWNED",))

    legacy_pt = tmp_path / "legacy_bad.pt"
    legacy_pt.write_bytes(pickle.dumps(_Exploit()))
    with pytest.raises(UnsafeArtifactError, match="non-zip"):
        inspect_latent_stats_pickle_safe(legacy_pt)

    # 2. Zip-wrapped PyTorch archive containing disallowed global (os.system) MUST be rejected
    zip_bad = tmp_path / "zip_bad.pt"
    with zipfile.ZipFile(zip_bad, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps(_Exploit()))
    with pytest.raises(UnsafeArtifactError, match="Disallowed pickle"):
        inspect_latent_stats_pickle_safe(zip_bad)


def test_latent_stats_safe_load_and_weights_only_guard(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    good_pt = tmp_path / "latent_stats.pt"
    torch.save(
        {
            "mean": torch.zeros(128, dtype=torch.float32),
            "var": torch.ones(128, dtype=torch.float32),
        },
        good_pt,
    )
    loaded = load_latent_stats_safe(good_pt, expected_latent_dim=128)
    assert tuple(loaded["mean"].shape) == (128,)
    assert tuple(loaded["var"].shape) == (128,)

    # Reject wrong shape or non-positive variance
    bad_var = tmp_path / "bad_var.pt"
    torch.save({"mean": torch.zeros(128), "var": torch.zeros(128)}, bad_var)
    with pytest.raises(UnsafeArtifactError, match="strictly positive"):
        load_latent_stats_safe(bad_var, expected_latent_dim=128)

    # Verify _enforce_weights_only_torch_load blocks unapproved paths and overrides weights_only=False
    other_pt = tmp_path / "other.pt"
    torch.save({"mean": torch.zeros(128), "var": torch.ones(128)}, other_pt)
    with _enforce_weights_only_torch_load(good_pt):
        # Upstream calling weights_only=False on approved file is safely forced to weights_only=True
        out = torch.load(good_pt, weights_only=False)
        assert set(out.keys()) == {"mean", "var"}
        # Any unapproved file path is blocked
        with pytest.raises(UnsafeArtifactError, match="unexpected torch.load"):
            torch.load(other_pt, weights_only=True)


def test_verify_dots_artifact_dir_detects_missing_config_mismatch_and_bad_hash(
    tmp_path: Path,
) -> None:
    # Empty dir fails cleanly
    empty_report = verify_dots_artifact_dir(tmp_path / "missing")
    assert not empty_report.ok
    assert len(empty_report.missing_files) > 0

    # Build a minimal synthetic directory with bad config & fake safetensors
    art = tmp_path / "art"
    art.mkdir()
    bad_cfg = json.loads(json.dumps(DOTS_EXPECTED_CONFIG))
    bad_cfg["streaming"]["initial_lookahead"] = 99
    (art / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    (art / "llm_config.json").write_text("{}", encoding="utf-8")
    for tok_file in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt"):
        (art / tok_file).write_text("{}", encoding="utf-8")

    # Write minimal valid safetensors headers
    st_header = json.dumps({"w": {"dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]}}).encode()
    st_bytes = struct.pack("<Q", len(st_header)) + st_header + (b"\x00" * 8)
    for st_name in ("model.safetensors", "vocoder.safetensors", "speaker_encoder.safetensors"):
        (art / st_name).write_bytes(st_bytes)

    torch = pytest.importorskip("torch")
    torch.save({"mean": torch.zeros(128), "var": torch.ones(128)}, art / "latent_stats.pt")

    rep = verify_dots_artifact_dir(art, verify_hashes=True)
    assert not rep.ok
    assert any("initial_lookahead" in err for err in rep.config_errors)
    assert "config.json" in rep.hash_mismatches


def test_native_source_pin_rejects_wrong_checkout_before_import(tmp_path: Path) -> None:
    from v3.speech.dots import verify_runtime_source

    package = tmp_path / "dots_tts"
    package.mkdir()
    (package / "__init__.py").write_text("raise AssertionError('must not import')\n")
    with pytest.raises(UnsafeArtifactError, match="Expected dots_tts"):
        verify_runtime_source(tmp_path)


def test_superseded_cancel_cannot_reset_new_turn_and_eof_rejects_late_pcm() -> None:
    backend = DotsFixtureBackend()
    clock = TimelineClock()
    old, current = [
        DotsIncrementalUtterance(backend, clock, run_id="r", session_id="s", turn_id=turn)
        for turn in ("old", "current")
    ]
    assert old.push_text_token(1) == []
    with pytest.raises(RuntimeError, match="superseded"):
        old.finish_text()
    with pytest.raises(RuntimeError, match="superseded"):
        old.cancel()
    assert clock.active_epoch == current.epoch
    assert not backend.sessions_created[0].aborted
    for token in backend.tokenizer.encode("This is the current answer."):
        current.push_text_token(token)
    current.finish_text()
    end = clock.next_sample
    assert not current.inject_late_callback(np.ones(480))
    with pytest.raises(RuntimeError, match="completed"):
        current.cancel()
    assert clock.next_sample == end
    assert clock.active_epoch == current.epoch
