"""End-to-end synthetic CPU tests for counterfactual fork runner, shifted-boundary runner, and CLI."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from v3.eval.schema import read_jsonl, validate_trace_events
from v3.flashhead.probe import encoder_args
from v3.forks import cli as forks_cli
from v3.forks.constants import (
    OVERLAP,
    SAMPLE_RATE_48K,
    TICK,
    WINDOW,
    assert_safe_output_dir,
)
from v3.forks.runner import (
    run_counterfactual_trial,
    run_shifted_boundary_trial,
)
from v3.motion.acoustic import write_wav_48k_mono


def _make_synthetic_b_pcm(num_frames: int = 307) -> np.ndarray:
    """Synthetic 48 kHz mono speech-like waveform with distinct Line 1 and Line 2 frequencies."""
    n = num_frames * TICK
    t = np.arange(n, dtype=np.float64) / float(SAMPLE_RATE_48K)
    # Line 1 (frames 15..125): 220 Hz + 540 Hz
    line1 = 0.25 * np.sin(2.0 * np.pi * 220.0 * t) + 0.12 * np.sin(2.0 * np.pi * 540.0 * t)
    # Line 2 (frames 145..280): 370 Hz + 880 Hz (clearly distinct from Line 1)
    line2 = 0.28 * np.sin(2.0 * np.pi * 370.0 * t) + 0.14 * np.cos(2.0 * np.pi * 880.0 * t)
    pcm = np.zeros(n, dtype=np.float64)
    pcm[15 * TICK : 125 * TICK] = line1[15 * TICK : 125 * TICK]
    pcm[145 * TICK : 280 * TICK] = line2[145 * TICK : 280 * TICK]
    # Add a sharp acoustic marker right at original frame 252 (for shifted-boundary timeline test).
    pcm[252 * TICK : 253 * TICK] = 0.85 * np.sin(
        2.0 * np.pi * 1200.0 * np.arange(TICK) / float(SAMPLE_RATE_48K)
    )
    q = np.clip(np.rint(pcm * 32768.0), -32768, 32767).astype(np.int16)
    return (q.astype(np.float32) / 32768.0).copy()


class _FakeVAEModel:
    def __init__(self) -> None:
        self.training = False
        self._feat_map: list[object] = [None]
        self._enc_feat_map: list[object] = [None]
        self._conv_idx = [0]
        self._enc_conv_idx = [0]

    def clear_cache(self) -> None:
        self._feat_map = [None]
        self._enc_feat_map = [None]
        self._conv_idx = [0]
        self._enc_conv_idx = [0]


class _FakeVAE:
    def __init__(self) -> None:
        self.model = _FakeVAEModel()


class _FakeModule:
    def __init__(self) -> None:
        self.training = False


class StatefulFakeFlashHeadPipeline:
    """Deterministic CPU double mimicking FlashHead Pro's stateful generation loop."""

    def __init__(self, *, inject_seam_spike: bool = False) -> None:
        self.device = "cpu"
        self.param_dtype = torch.bfloat16
        self.model = _FakeModule()
        self.audio_encoder = _FakeModule()
        self.vae = _FakeVAE()
        self.inject_seam_spike = inject_seam_spike
        self.generate_calls = 0

    def prepare_params(
        self,
        cond_image_path_or_dir: str,
        target_size: tuple[int, int],
        frame_num: int,
        motion_frames_num: int,
        sampling_steps: int,
        seed: int | None = None,
        shift: float = 5.0,
        color_correction_strength: float = 0.0,
        use_face_crop: bool = False,
    ) -> None:
        assert not use_face_crop
        self.person_name = Path(cond_image_path_or_dir).stem
        self.frame_num = frame_num
        self.motion_frames_num = motion_frames_num
        self.color_correction_strength = color_correction_strength
        self.target_h, self.target_w = target_size
        self.lat_h, self.lat_w = self.target_h // 8, self.target_w // 8
        self.generator = torch.Generator(device="cpu").manual_seed(int(seed or 0))
        self.timesteps = [torch.tensor([float(t)]) for t in (1000, 750, 500, 250, 0)]
        # Deterministic conditioning latents derived from portrait path.
        init_gen = torch.Generator(device="cpu").manual_seed(17)
        self.ref_img_latent = torch.randn(16, 9, self.lat_h, self.lat_w, generator=init_gen).to(
            self.param_dtype
        )
        self.original_color_reference = torch.zeros(
            1, 3, 1, self.target_h, self.target_w, dtype=self.param_dtype
        )
        self.latent_motion_frames = self.ref_img_latent[:, :1].clone()
        self.generate_calls = 0

    def preprocess_audio(self, speech_array: np.ndarray, sr: int = 16000, fps: int = 25) -> torch.Tensor:
        assert sr == 16000 and fps == 25
        arr = np.asarray(speech_array, dtype=np.float32)
        # Mimic wav2vec2 do_normalize=True over the full 8s window + frame energy features.
        std = float(np.std(arr)) + 1e-6
        normed = (arr - float(np.mean(arr))) / std
        frames = normed.reshape(200, 640)
        rms = np.sqrt(np.mean(frames * frames, axis=1, keepdims=True)).astype(np.float32)
        mean_abs = np.mean(np.abs(frames), axis=1, keepdims=True).astype(np.float32)
        # Build (200, 12, 768) tensor cleanly without huge work.
        feat = torch.zeros((200, 12, 768), dtype=torch.float32)
        feat[:, :, 0] = torch.from_numpy(rms)
        feat[:, :, 1] = torch.from_numpy(mean_abs)
        # Global window energy leaks across all frames just like wav2vec2 self-attention.
        feat[:, :, 2] = float(np.mean(np.abs(arr)))
        return feat

    def generate(self, audio_embedding: torch.Tensor) -> torch.Tensor:
        assert audio_embedding.shape == (1, WINDOW, 5, 12, 768)
        self.generate_calls += 1
        # Consume generator exactly like FlashHeadPipeline (initial noise + 4 denoise steps).
        noise = torch.randn(
            (3, WINDOW, self.target_h, self.target_w),
            dtype=torch.float32,
            generator=self.generator,
        )
        for _ in range(4):
            _ = torch.randn(
                (1, 2, self.lat_h, self.lat_w),
                dtype=torch.float32,
                generator=self.generator,
            )

        # Audio drives per-frame energy (channel 0) plus bidirectional group mean (channel 1).
        local_energy = audio_embedding[0, :, 2, 0, 0]  # (33,)
        group_future_leak = audio_embedding[0, :, 2, 0, 2].mean()  # scalar across group
        motion_bias = self.latent_motion_frames.float().mean()

        out = torch.zeros((3, WINDOW, self.target_h, self.target_w), dtype=torch.float32)
        # Channel 0: speech-driven mouth/energy + small bidirectional teacher leakage + motion carry.
        out[0] = (
            0.35 * torch.tanh(local_energy[:, None, None])
            + 0.12 * torch.tanh(group_future_leak)
            + 0.08 * torch.tanh(motion_bias)
        )
        # Channel 1: pure noise + motion state (simulates gaze/posture stochasticity).
        out[1] = 0.25 * torch.tanh(noise[1]) + 0.10 * torch.tanh(motion_bias)
        # Channel 2: optional group-seam spike right at position OVERLAP (in_group_index == 0).
        out[2] = 0.15 * torch.tanh(local_energy[:, None, None]) + 0.10 * torch.tanh(noise[2])
        if self.inject_seam_spike:
            # Seam spike at first fresh frame of every group (index OVERLAP = 5).
            out[2, OVERLAP, :, :] = 0.95

        out = out.clamp(-1.0, 1.0)
        # Update latent_motion_frames from the last OVERLAP=5 frames (mimicking WanVAE encode).
        tail_summary = out[:, -OVERLAP:].mean(dim=(2, 3))  # (3, 5)
        new_motion = torch.zeros(
            (16, 2, self.lat_h, self.lat_w), dtype=self.param_dtype
        )
        new_motion[0, 0] = tail_summary[:, :2].mean().to(self.param_dtype)
        new_motion[0, 1] = tail_summary[:, 2:].mean().to(self.param_dtype)
        self.latent_motion_frames = new_motion
        self.vae.model.clear_cache()
        return out


def _fake_encoder(
    mp4_path: Path,
    audio_wav_path: Path,
    frames_rgb: np.ndarray,
    mux_pcm_48k: np.ndarray,
    size: int,
) -> dict[str, Any]:
    """Synthetic CPU test encoder: writes real 48 kHz WAV & validates encoder_args without invoking ffmpeg."""
    wav_meta = write_wav_48k_mono(audio_wav_path, mux_pcm_48k, sample_rate_hz=SAMPLE_RATE_48K)
    cmd = encoder_args(mp4_path, audio_wav_path, int(frames_rgb.shape[0]), size)
    assert "-r" in cmd and cmd[cmd.index("-r") + 1] == "25"
    assert "-ar" in cmd and cmd[cmd.index("-ar") + 1] == "48000"
    # Write a tiny placeholder file for path/hash plumbing in synthetic unit tests only.
    payload = hashlib.sha256(np.ascontiguousarray(frames_rgb).tobytes()).hexdigest().encode("ascii")
    mp4_path.write_bytes(payload)
    return {
        "mp4_path": str(mp4_path),
        "mp4_sha256": hashlib.sha256(payload).hexdigest(),
        "mp4_size_bytes": len(payload),
        "audio_wav_path": str(audio_wav_path),
        "audio_wav_sha256": wav_meta.sha256,
        "audio_wav_samples_48k": wav_meta.num_samples,
        "frame_count": int(frames_rgb.shape[0]),
        "fps": 25,
        "raster_size": size,
        "encoder_command": cmd,
    }


def test_counterfactual_trial_full_crossed_matrix_replay_and_validation(tmp_path: Path):
    pcm = _make_synthetic_b_pcm(307)
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(b"synthetic-portrait-fixture")
    b_wav = tmp_path / "b_master.wav"
    b_meta = write_wav_48k_mono(b_wav, pcm)
    out_dir = tmp_path / "cf_out"

    pipe = StatefulFakeFlashHeadPipeline()
    # Use small raster (512 is validated by plan; use 512 with tiny fake frames? No, 512x512 uint8
    # for 84 frames is fine, or test 512 directly since 28*512*512*3 = 22 MB in memory is fast!).
    result = run_counterfactual_trial(
        pipe,
        pcm,
        portrait_path=portrait,
        portrait_sha256=hashlib.sha256(portrait.read_bytes()).hexdigest(),
        b_master_path=b_wav,
        b_master_sha256=b_meta.sha256,
        out_dir=out_dir,
        seeds=(77,),
        branch_group=2,
        post_groups=1,
        cutoff_offset_samples=(10 * TICK + 17,),  # sub-frame non-multiple-of-3 cutoff!
        donor_start_48k=191 * TICK,
        size=512,
        max_total_chunks=32,
        evidence_mode="synthetic",
        encoder_fn=_fake_encoder,
    )

    assert (out_dir / "experiment.json").is_file()
    assert result["provenance"]["synthetic_or_measured"] == "synthetic"
    assert result["plan"]["total_planned_chunks"] == 9  # 2 prefix + 7 x 1 post
    assert result["plan"]["estimated"]["evidence_status"] == "estimated"
    assert result["measured_summary"]["evidence_status"] == "synthetic"

    cutoff_rep = result["seeds"][0]["cutoffs"][0]
    assert cutoff_rep["cutoff_subframe_samples_48k"] == 17

    # 1. Identical replay (run LAST after 5 intervening arms!) must be BIT-EXACT.
    replay = cutoff_rep["identical_replay_check"]
    assert replay["intervening_branches_executed"] == 5
    assert replay["rgb_bit_exact"] is True
    assert replay["max_abs_rgb_diff"] == 0
    assert replay["final_latent_motion_frames_hash_equal"] is True
    assert replay["final_generator_state_hash_equal"] is True

    # 2. All crossed speech and noise interventions produce distinct outputs.
    pw = cutoff_rep["pairwise_post_branch_rgb_diffs"]
    for key in (
        "speech_stop_under_matched_noise",
        "speech_different_suffix_under_matched_noise",
        "pure_noise_under_continue",
        "speech_stop_under_alt_noise",
        "speech_different_suffix_under_alt_noise",
        "pure_noise_under_stop",
        "pure_noise_under_different_suffix",
    ):
        assert pw[key]["overall"]["max_abs_rgb"] > 0
        # Causality zones are explicitly separated.
        assert "pre_permitted_lead" in pw[key]["by_causality_zone"]
        assert "straddling_cutoff" in pw[key]["by_causality_zone"]
        assert "post_cutoff" in pw[key]["by_causality_zone"]

    # Post-cutoff speech stop divergence must exceed pre-cutoff teacher leakage in our fake model.
    stop_zones = pw["speech_stop_under_matched_noise"]["by_causality_zone"]
    assert (
        stop_zones["post_cutoff"]["mean_of_mean_abs_rgb"]
        > stop_zones["pre_permitted_lead"]["mean_of_mean_abs_rgb"]
    )

    # 3. Every branch exported valid 25 Hz events.jsonl and finite run.json with state checks.
    assert len(cutoff_rep["branches"]) == 7
    for branch_id, b_info in cutoff_rep["branches"].items():
        events_path = Path(b_info["events_jsonl"])
        run_json = json.loads(Path(b_info["run_json"]).read_text(encoding="utf-8"))
        assert run_json["validation"]["events_validated"] is True
        assert run_json["validation"]["event_count"] == 84  # 56 prefix + 28 post
        assert run_json["branch_point"]["restore_checks"]["config_matched"] is True
        assert run_json["branch_point"]["restore_checks"]["vae_cache_clean"] is True
        assert run_json["resampling_leakage"]["estimated"]["evidence_status"] == "estimated"
        assert run_json["resampling_leakage"]["measured"]["evidence_status"] == "measured"
        check = validate_trace_events(read_jsonl(events_path), video_cadence_samples=TICK)
        assert check.ok, f"Invalid events.jsonl for {branch_id}: {check.issues}"

    # 4. Matched-speech alt-noise arm shares identical audio hash but distinct generator hash.
    cont_m_run = json.loads(
        Path(cutoff_rep["branches"]["continue__matched"]["run_json"]).read_text(encoding="utf-8")
    )
    cont_a_run = json.loads(
        Path(cutoff_rep["branches"]["continue__alt_noise"]["run_json"]).read_text(encoding="utf-8")
    )
    assert (
        cont_m_run["audio_intervention"]["effective_audio_16k_sha256"]
        == cont_a_run["audio_intervention"]["effective_audio_16k_sha256"]
    )
    assert (
        cont_m_run["branch_point"]["restore_checks"]["restored_latent_motion_frames_sha256"]
        == cont_a_run["branch_point"]["restore_checks"]["restored_latent_motion_frames_sha256"]
    )
    assert (
        cont_m_run["branch_point"]["restore_checks"]["restored_generator_state_sha256"]
        != cont_a_run["branch_point"]["restore_checks"]["restored_generator_state_sha256"]
    )


def test_counterfactual_chunk_bound_enforced(tmp_path: Path):
    pcm = _make_synthetic_b_pcm(307)
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(b"synthetic")
    b_wav = tmp_path / "b.wav"
    b_meta = write_wav_48k_mono(b_wav, pcm)
    pipe = StatefulFakeFlashHeadPipeline()

    with pytest.raises(ValueError, match="max_total_chunks"):
        run_counterfactual_trial(
            pipe,
            pcm,
            portrait_path=portrait,
            portrait_sha256=hashlib.sha256(portrait.read_bytes()).hexdigest(),
            b_master_path=b_wav,
            b_master_sha256=b_meta.sha256,
            out_dir=tmp_path / "over_bound",
            seeds=(42, 77),
            branch_group=2,
            post_groups=2,
            cutoff_offset_samples=(6 * TICK, 14 * TICK),
            max_total_chunks=10,
            evidence_mode="synthetic",
            encoder_fn=_fake_encoder,
        )
    assert pipe.generate_calls == 0


def test_shifted_boundary_trial_honors_history_trims_reindexes_and_separates_seams(
    tmp_path: Path,
):
    pcm = _make_synthetic_b_pcm(307)
    portrait = tmp_path / "portrait.png"
    portrait.write_bytes(b"synthetic-portrait-fixture")
    b_wav = tmp_path / "b_master.wav"
    b_meta = write_wav_48k_mono(b_wav, pcm)
    out_dir = tmp_path / "shifted_out"

    pipe = StatefulFakeFlashHeadPipeline(inject_seam_spike=True)
    summary = run_shifted_boundary_trial(
        pipe,
        pcm,
        portrait_path=portrait,
        portrait_sha256=hashlib.sha256(portrait.read_bytes()).hexdigest(),
        b_master_path=b_wav,
        b_master_sha256=b_meta.sha256,
        out_dir=out_dir,
        seeds=(77,),
        offsets=(0, 7, 14),
        end_frame=266,  # 10 groups for ALL three offsets (0, 7, 14): 30 chunks total!
        focus_range=(252, 254),
        size=512,
        max_total_chunks=32,
        evidence_mode="synthetic",
        encoder_fn=_fake_encoder,
    )

    assert (out_dir / "shifted_summary.json").is_file()
    assert summary["plan"]["total_planned_chunks"] == 30
    assert summary["plan"]["honors_accumulated_history_from_frame_0"] is True
    seed_rep = summary["seeds"][0]
    assert seed_rep["reference_offset"] == 0

    # All three offsets must share the exact same unshifted muxed audio WAV SHA-256 and 266 valid events!
    wav_hashes = set()
    for pad in (0, 7, 14):
        info = seed_rep["offsets"][str(pad)]
        wav_hashes.add(info["mux_audio_wav_sha256"])
        events_path = Path(info["events_jsonl"])
        parsed = read_jsonl(events_path)
        assert len(parsed) == 266
        assert parsed[0]["frame_id"] == 0 and parsed[0]["first_sample"] == 0
        assert parsed[-1]["frame_id"] == 265 and parsed[-1]["end_sample"] == 266 * TICK
        check = validate_trace_events(parsed, video_cadence_samples=TICK)
        assert check.ok, f"Invalid shifted events.jsonl for pad={pad}: {check.issues}"

        run_json = json.loads(Path(info["run_json"]).read_text(encoding="utf-8"))
        # Honored sequential history from shifted group 0 through group 9 (10 full groups).
        assert len(run_json["timing_and_memory"]["measured"]["shifted_chunks"]) == 10
        assert run_json["timing_and_memory"]["measured"]["shifted_chunks"][0]["shifted_first"] == 0

        # Check seam-vs-interior step ratio cleanly detects the injected seam spike!
        td = info["temporal_step_diagnostics"]
        assert td["mean_seam_step_rgb"] > td["mean_interior_step_rgb"]
        # Check where the seam lands around 252: for pad=0 at 252, pad=7 at 245, pad=14 at 238.
        seam_frames = {row["orig_frame"] for row in td["all_seam_transitions"]}
        expected_seam = 252 - pad
        assert expected_seam in seam_frames
        if pad > 0:
            assert 252 not in seam_frames
            # Meanwhile, the timeline-locked acoustic impulse at original frame 252 still
            # creates a non-seam jump right at 251->252 across shifted offsets!
            focus_map = {row["orig_frame"]: row for row in td["focus_margin_transitions"]}
            assert focus_map[252]["is_group_boundary"] is False
            assert focus_map[252]["mean_abs_rgb_step"] > focus_map[250]["mean_abs_rgb_step"]

    assert len(wav_hashes) == 1
    assert "pad_07_vs_pad_00" in seed_rep["aligned_comparisons_vs_reference"]
    assert "pad_14_vs_pad_00" in seed_rep["aligned_comparisons_vs_reference"]


def test_cli_defaults_b_only_lock_and_safe_output_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    parser = forks_cli.build_parser()

    # Verify bounded small-probe defaults.
    cf_args = parser.parse_args(["counterfactual", "--plan-only"])
    assert cf_args.seeds == [77]
    assert cf_args.branch_group == 2
    assert cf_args.post_groups == 1
    assert cf_args.cutoff_offset_frames == [10]
    assert cf_args.max_total_chunks == 32
    assert not hasattr(cf_args, "take")
    assert not hasattr(cf_args, "portrait")

    sh_args = parser.parse_args(["shifted", "--plan-only"])
    assert sh_args.seeds == [77]
    assert sh_args.offsets == [0, 14]
    assert sh_args.end_frame == 280
    assert (sh_args.focus_start, sh_args.focus_end) == (252, 254)
    assert sh_args.max_total_chunks == 40

    # Safe output directory guard blocks tracked source/test paths.
    repo_v3 = Path(__file__).resolve().parents[2]
    for bad in (repo_v3 / "forks" / "oops", repo_v3 / "tests" / "forks" / "oops", repo_v3 / "flashhead" / "oops"):
        with pytest.raises(ValueError, match="Refusing to write"):
            assert_safe_output_dir(bad)
    assert assert_safe_output_dir(tmp_path / "ok") == (tmp_path / "ok").resolve()

    # Plan-only CPU smoke test via mocked verified inputs (zero private files or GPU needed).
    pcm = _make_synthetic_b_pcm(307)
    fake_portrait = tmp_path / "approved.png"
    fake_portrait.write_bytes(b"approved-synthetic")
    fake_b = tmp_path / "b_master.wav"
    b_meta = write_wav_48k_mono(fake_b, pcm)
    verified = forks_cli.verify_b_and_portrait_assets(
        portrait_path=fake_portrait,
        b_master_path=fake_b,
        expected_portrait_sha256=hashlib.sha256(fake_portrait.read_bytes()).hexdigest(),
        expected_b_sha256=b_meta.sha256,
    )
    monkeypatch.setattr(forks_cli, "verify_b_and_portrait_assets", lambda: verified)

    rc_cf = forks_cli.main(["counterfactual", "--plan-only", "--out-dir", str(tmp_path / "p1")])
    assert rc_cf == 0
    cf_payload = json.loads(capsys.readouterr().out)
    assert cf_payload["plan"]["total_planned_chunks"] == 9
    assert cf_payload["plan"]["voice"] == "b"

    rc_sh = forks_cli.main(["shifted", "--plan-only", "--out-dir", str(tmp_path / "p2")])
    assert rc_sh == 0
    sh_payload = json.loads(capsys.readouterr().out)
    assert sh_payload["plan"]["total_planned_chunks"] == 21
    assert sh_payload["plan"]["voice"] == "b"
