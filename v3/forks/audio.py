"""Sample-accurate 48 kHz causal interventions, 16 kHz resampling leakage accounting, and shifted-boundary timelines."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np
from scipy.signal import resample_poly

from .constants import (
    DECIMATION_FACTOR,
    FPS,
    FRESH,
    HISTORY,
    HISTORY_PREFIX_16K,
    OVERLAP,
    PERMITTED_LEAD_FRAMES_25HZ,
    PERMITTED_LEAD_MS,
    PERMITTED_LEAD_SAMPLES_48K,
    RESAMPLE_POLY_DOWN,
    RESAMPLE_POLY_HALF_LEN_16K,
    RESAMPLE_POLY_HALF_LEN_48K,
    RESAMPLE_POLY_TAPS_48K,
    RESAMPLE_POLY_UP,
    SAMPLE_RATE_16K,
    SAMPLE_RATE_48K,
    STEP,
    TICK,
    TICK_16K,
    WINDOW,
    sha256_array,
)

SpeechCondition = Literal["continue", "controlled_stop", "different_suffix"]
CausalityZone = Literal[
    "pre_branch",
    "pre_permitted_lead",
    "within_permitted_lead",
    "straddling_cutoff",
    "post_cutoff",
]

VALID_SPEECH_CONDITIONS: frozenset[str] = frozenset(
    {"continue", "controlled_stop", "different_suffix"}
)


@dataclass(frozen=True)
class SourceInterval48k:
    """Half-open 48 kHz target interval mapped to its exact source range in B master or silence."""

    target_start_48k: int
    target_end_48k: int
    kind: str
    source_name: str
    source_start_48k: int | None
    source_end_48k: int | None
    taper_applied: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ResamplingLeakageReport:
    """Explicitly separates analytical (estimated) filter/model leakage bounds from measured array diffs."""

    estimated: dict[str, Any]
    measured: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"estimated": dict(self.estimated), "measured": dict(self.measured)}


@dataclass(frozen=True)
class BranchAudioSpec:
    """Specification for one branch's 48 kHz causal audio intervention."""

    speech_condition: SpeechCondition
    branch_group: int
    post_groups: int
    cutoff_sample_48k: int
    donor_start_48k: int | None = None
    stop_fade_samples_48k: int = 240
    splice_fade_samples_48k: int = 240

    @property
    def branch_frame(self) -> int:
        return self.branch_group * FRESH

    @property
    def end_frame(self) -> int:
        return (self.branch_group + self.post_groups) * FRESH

    def effective_end_frame(self, total_b_frames: int) -> int:
        return min(self.end_frame, int(total_b_frames))

    @property
    def branch_sample_48k(self) -> int:
        return self.branch_frame * TICK

    @property
    def end_sample_48k(self) -> int:
        return self.end_frame * TICK

    @property
    def cutoff_offset_samples_48k(self) -> int:
        return self.cutoff_sample_48k - self.branch_sample_48k

    def to_dict(self) -> dict[str, Any]:
        return {
            "speech_condition": self.speech_condition,
            "branch_group": self.branch_group,
            "branch_frame": self.branch_frame,
            "post_groups": self.post_groups,
            "end_frame": self.end_frame,
            "branch_sample_48k": self.branch_sample_48k,
            "end_sample_48k": self.end_sample_48k,
            "cutoff_sample_48k": self.cutoff_sample_48k,
            "cutoff_offset_samples_48k": self.cutoff_offset_samples_48k,
            "cutoff_frame": self.cutoff_sample_48k // TICK,
            "cutoff_subframe_samples_48k": self.cutoff_sample_48k % TICK,
            "cutoff_time_s": self.cutoff_sample_48k / float(SAMPLE_RATE_48K),
            "donor_start_48k": self.donor_start_48k,
            "stop_fade_samples_48k": self.stop_fade_samples_48k,
            "splice_fade_samples_48k": self.splice_fade_samples_48k,
        }


@dataclass(frozen=True)
class PreparedBranchAudio:
    """Verified, immutable 48 kHz and 16 kHz branch audio streams with full provenance."""

    spec: BranchAudioSpec
    pcm_48k: np.ndarray  # full timeline float32 read-only
    mux_pcm_48k: np.ndarray  # unpadded slice covering [0, min(len, end_sample_48k))
    padded_mux_samples_48k: int
    effective_audio_16k: np.ndarray  # frozen pre-branch history + post-branch resampled
    padded_audio_16k: np.ndarray  # left-padded by HISTORY - STEP, right-padded to STEP multiple
    source_intervals_48k: tuple[SourceInterval48k, ...]
    leakage: ResamplingLeakageReport
    post_group_windows: tuple[dict[str, Any], ...]
    pcm_48k_sha256: str
    mux_pcm_48k_sha256: str
    effective_audio_16k_sha256: str
    donor_range_48k: tuple[int, int] | None
    donor_rms: float | None


@dataclass(frozen=True)
class ShiftedAudioPlan:
    """Deterministic leading-padding schedule and exact trim/reindex mapping for shifted-boundary tests."""

    lead_pad_frames: int
    lead_pad_samples_48k: int
    lead_pad_samples_16k: int
    end_frame: int
    total_b_frames: int
    shifted_target_end_frame: int
    num_groups: int
    generated_shifted_frames: int
    trimmed_leading_frames: int
    trimmed_trailing_frames: int
    focus_range: tuple[int, int]
    shifted_pcm_48k: np.ndarray  # read-only float32
    mux_pcm_48k: np.ndarray  # exact untrimmed B master slice for [0, end_frame)
    padded_mux_samples_48k: int
    shifted_audio_16k: np.ndarray  # read-only float32
    padded_audio_16k: np.ndarray  # read-only float32
    shift_invariance: dict[str, Any]
    boundary_map: dict[str, Any]
    shifted_pcm_48k_sha256: str
    mux_pcm_48k_sha256: str
    shifted_audio_16k_sha256: str


def validate_pcm_48k(pcm: np.ndarray) -> np.ndarray:
    arr = np.asarray(pcm, dtype=np.float32)
    if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
        raise ValueError("Expect finite 1D mono 48 kHz PCM")
    out = arr.copy()
    out.setflags(write=False)
    return out


def resample_48k_to_16k(pcm_48k: np.ndarray) -> np.ndarray:
    """Exact 3:1 offline decimation matching v3.flashhead.probe.audio_windows."""
    arr = validate_pcm_48k(pcm_48k)
    res = resample_poly(arr, RESAMPLE_POLY_UP, RESAMPLE_POLY_DOWN).astype(np.float32, copy=False)
    out = np.ascontiguousarray(res, dtype=np.float32)
    out.setflags(write=False)
    return out


def pad_audio_16k_for_windows(audio_16k: np.ndarray) -> np.ndarray:
    """Exact 8-second history left-pad and 28-frame STEP right-pad matching v3.flashhead.probe."""
    arr = np.asarray(audio_16k, dtype=np.float32)
    if arr.ndim != 1 or not arr.size or not np.isfinite(arr).all():
        raise ValueError("Expect finite 1D 16 kHz audio")
    padded = np.pad(arr, (HISTORY_PREFIX_16K, (-len(arr)) % STEP))
    padded = np.ascontiguousarray(padded, dtype=np.float32)
    padded.setflags(write=False)
    return padded


def build_group_window_16k(padded_audio_16k: np.ndarray, group_index: int) -> np.ndarray:
    """Return the exact 128,000-sample (8 s) 16 kHz window for group_index."""
    if group_index < 0:
        raise ValueError(f"group_index must be >= 0, got {group_index}")
    start = group_index * STEP
    end = start + HISTORY
    if end > len(padded_audio_16k):
        raise ValueError(
            f"Group {group_index} window [{start}, {end}) exceeds padded_audio_16k length {len(padded_audio_16k)}"
        )
    window = np.ascontiguousarray(padded_audio_16k[start:end], dtype=np.float32)
    window.setflags(write=False)
    return window


def extract_branch_history_16k(
    audio_16k: np.ndarray,
    padded_audio_16k: np.ndarray,
    branch_group: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract frozen pre-branch 16 kHz prefix [0, branch_sample_16k) and 110,080-sample history buffer."""
    if branch_group < 0:
        raise ValueError(f"branch_group must be >= 0, got {branch_group}")
    branch_sample_16k = branch_group * STEP
    if branch_sample_16k > len(audio_16k):
        raise ValueError(
            f"branch_group {branch_group} ({branch_sample_16k} samples @ 16 kHz) "
            f"exceeds audio length {len(audio_16k)}"
        )
    prefix_16k = np.ascontiguousarray(audio_16k[:branch_sample_16k], dtype=np.float32)
    prefix_16k.setflags(write=False)

    # In padded_audio_16k, group g's window is [g*STEP, g*STEP + HISTORY).
    # Its first HISTORY_PREFIX_16K = HISTORY - STEP samples are the frozen pre-branch history
    # covering timeline frames [g*FRESH - 172, g*FRESH).
    hist_start = branch_sample_16k
    hist_end = branch_sample_16k + HISTORY_PREFIX_16K
    history_16k = np.ascontiguousarray(padded_audio_16k[hist_start:hist_end], dtype=np.float32)
    history_16k.setflags(write=False)
    return prefix_16k, history_16k


def classify_frame_causality(
    frame_index: int,
    *,
    branch_frame: int,
    cutoff_sample_48k: int,
    permitted_lead_samples_48k: int = PERMITTED_LEAD_SAMPLES_48K,
) -> CausalityZone:
    """Classify a 25 Hz frame [f*1920, (f+1)*1920) relative to branch point and causal 48 kHz cutoff."""
    if frame_index < branch_frame:
        return "pre_branch"
    f_start = frame_index * TICK
    f_end = (frame_index + 1) * TICK
    if f_start >= cutoff_sample_48k:
        return "post_cutoff"
    if f_start <= cutoff_sample_48k < f_end:
        return "straddling_cutoff"
    lead_start = cutoff_sample_48k - permitted_lead_samples_48k
    if f_end <= lead_start:
        return "pre_permitted_lead"
    return "within_permitted_lead"


def _first_diff_index(a: np.ndarray, b: np.ndarray) -> int | None:
    n = min(len(a), len(b))
    diff = np.flatnonzero(a[:n] != b[:n])
    if diff.size:
        return int(diff[0])
    if len(a) != len(b):
        return n
    return None


def _raised_cosine_fade_out(length: int) -> np.ndarray:
    """Strictly causal fade weights in (0, 1) starting at sample 0 and reaching ~0 at length-1."""
    idx = np.arange(1, length + 1, dtype=np.float64)
    return (0.5 * (1.0 + np.cos(math.pi * idx / float(length + 1)))).astype(np.float32)


def _estimated_leakage_bounds(
    *,
    branch_sample_48k: int,
    cutoff_sample_48k: int,
) -> dict[str, Any]:
    cutoff_16k_floor = cutoff_sample_48k // DECIMATION_FACTOR
    cutoff_16k_ceil = (cutoff_sample_48k + DECIMATION_FACTOR - 1) // DECIMATION_FACTOR
    earliest_16k = max(0, cutoff_16k_ceil - RESAMPLE_POLY_HALF_LEN_16K)
    pre_cutoff_16k = max(0, cutoff_16k_floor - earliest_16k)
    branch_sample_16k = branch_sample_48k // DECIMATION_FACTOR
    would_cross_branch = earliest_16k < branch_sample_16k
    return {
        "evidence_status": "estimated",
        "resample_poly_up": RESAMPLE_POLY_UP,
        "resample_poly_down": RESAMPLE_POLY_DOWN,
        "fir_num_taps_48k": RESAMPLE_POLY_TAPS_48K,
        "fir_half_len_48k": RESAMPLE_POLY_HALF_LEN_48K,
        "fir_half_len_16k": RESAMPLE_POLY_HALF_LEN_16K,
        "fir_half_len_ms": RESAMPLE_POLY_HALF_LEN_16K / 16.0,
        "cutoff_sample_48k": cutoff_sample_48k,
        "cutoff_mod3_remainder": cutoff_sample_48k % DECIMATION_FACTOR,
        "cutoff_sample_16k_floor": cutoff_16k_floor,
        "cutoff_sample_16k_ceil": cutoff_16k_ceil,
        "theoretical_earliest_affected_16k": earliest_16k,
        "theoretical_earliest_affected_48k": earliest_16k * DECIMATION_FACTOR,
        "theoretical_pre_cutoff_leakage_samples_16k": pre_cutoff_16k,
        "theoretical_pre_cutoff_leakage_48k_equiv": pre_cutoff_16k * DECIMATION_FACTOR,
        "theoretical_pre_cutoff_leakage_ms": pre_cutoff_16k / 16.0,
        "theoretical_unfrozen_crosses_branch_boundary": would_cross_branch,
        "permitted_live_lead_ms": PERMITTED_LEAD_MS,
        "permitted_live_lead_samples_48k": PERMITTED_LEAD_SAMPLES_48K,
        "permitted_live_lead_frames_25hz": PERMITTED_LEAD_FRAMES_25HZ,
        "permitted_earliest_causal_sample_48k": max(
            0, cutoff_sample_48k - PERMITTED_LEAD_SAMPLES_48K
        ),
        "model_future_channels_estimated": {
            "wav2vec2_window_frames": HISTORY // TICK_16K,
            "wav2vec2_window_s": HISTORY / float(SAMPLE_RATE_16K),
            "wav2vec2_do_normalize": True,
            "wav2vec2_bidirectional_self_attention": True,
            "embed_context_taps_frames": [-2, 2],
            "embed_context_half_window_ms": 80.0,
            "dit_group_frames": WINDOW,
            "dit_overlap_frames": OVERLAP,
            "dit_fresh_frames": FRESH,
            "dit_group_duration_ms": WINDOW * 1000.0 / FPS,
            "note": (
                "Analytical receptive-field bounds only; actual visual pre-cutoff divergence "
                "must be measured on rendered frames and compared against identical_replay noise."
            ),
        },
    }


def build_branch_audio(
    b_pcm_48k: np.ndarray,
    *,
    baseline_audio_16k: np.ndarray,
    snapshot_prefix_audio_16k: np.ndarray,
    snapshot_audio_history_16k: np.ndarray,
    spec: BranchAudioSpec,
) -> PreparedBranchAudio:
    """Build a strictly causal 48 kHz branch waveform, freeze pre-branch 16 kHz history, and account for leakage."""
    if spec.speech_condition not in VALID_SPEECH_CONDITIONS:
        raise ValueError(f"Unsupported speech_condition: {spec.speech_condition!r}")
    if spec.branch_group < 0 or spec.post_groups <= 0:
        raise ValueError("Require branch_group >= 0 and post_groups >= 1")
    if spec.stop_fade_samples_48k < 0 or spec.splice_fade_samples_48k < 0:
        raise ValueError("Fade durations must be non-negative integers")

    base_48k = validate_pcm_48k(b_pcm_48k)
    n_48k = len(base_48k)
    branch_s48 = spec.branch_sample_48k
    end_s48 = spec.end_sample_48k
    cutoff_s48 = spec.cutoff_sample_48k
    branch_s16 = spec.branch_group * STEP

    if branch_s48 >= n_48k:
        raise ValueError(
            f"branch_sample_48k ({branch_s48}) must be < B master length ({n_48k})"
        )
    if not (branch_s48 <= cutoff_s48 < min(end_s48, n_48k)):
        raise ValueError(
            f"cutoff_sample_48k ({cutoff_s48}) must fall inside rendered post-branch range "
            f"[{branch_s48}, {min(end_s48, n_48k)})"
        )
    if len(snapshot_prefix_audio_16k) != branch_s16:
        raise ValueError(
            f"snapshot_prefix_audio_16k length {len(snapshot_prefix_audio_16k)} != {branch_s16}"
        )
    if len(snapshot_audio_history_16k) != HISTORY_PREFIX_16K:
        raise ValueError(
            f"snapshot_audio_history_16k length {len(snapshot_audio_history_16k)} != {HISTORY_PREFIX_16K}"
        )

    branch_48k = base_48k.copy()
    intervals: list[SourceInterval48k] = [
        SourceInterval48k(
            target_start_48k=0,
            target_end_48k=cutoff_s48,
            kind="speech_prefix_unchanged",
            source_name="b_master",
            source_start_48k=0,
            source_end_48k=cutoff_s48,
            taper_applied=None,
        )
    ]
    donor_range: tuple[int, int] | None = None
    donor_rms: float | None = None

    if spec.speech_condition == "continue":
        intervals.append(
            SourceInterval48k(
                target_start_48k=cutoff_s48,
                target_end_48k=n_48k,
                kind="speech_continue_unchanged",
                source_name="b_master",
                source_start_48k=cutoff_s48,
                source_end_48k=n_48k,
                taper_applied=None,
            )
        )
    elif spec.speech_condition == "controlled_stop":
        fade_len = min(spec.stop_fade_samples_48k, n_48k - cutoff_s48)
        fade_end = cutoff_s48 + fade_len
        if fade_len > 0:
            weights = _raised_cosine_fade_out(fade_len)
            branch_48k[cutoff_s48:fade_end] = base_48k[cutoff_s48:fade_end] * weights
            intervals.append(
                SourceInterval48k(
                    target_start_48k=cutoff_s48,
                    target_end_48k=fade_end,
                    kind="controlled_stop_taper",
                    source_name="b_master",
                    source_start_48k=cutoff_s48,
                    source_end_48k=fade_end,
                    taper_applied=f"post_cutoff_raised_cosine_{fade_len}_samples",
                )
            )
        branch_48k[fade_end:] = 0.0
        intervals.append(
            SourceInterval48k(
                target_start_48k=fade_end,
                target_end_48k=n_48k,
                kind="synthetic_silence",
                source_name="controlled_stop_zero",
                source_start_48k=None,
                source_end_48k=None,
                taper_applied=None,
            )
        )
    elif spec.speech_condition == "different_suffix":
        if spec.donor_start_48k is None:
            raise ValueError("different_suffix requires an explicit donor_start_48k in B master")
        donor_start = int(spec.donor_start_48k)
        # Need enough donor samples to cover the entire rendered post-cutoff region plus FIR margin.
        min_needed = max(0, min(end_s48, n_48k) - cutoff_s48) + RESAMPLE_POLY_HALF_LEN_48K
        if donor_start < 0 or donor_start + min_needed > n_48k:
            raise ValueError(
                f"donor_start_48k={donor_start} lacks {min_needed} samples inside B master (len={n_48k})"
            )
        replace_len = min(n_48k - cutoff_s48, n_48k - donor_start)
        donor_end = donor_start + replace_len
        rendered_target_end = min(end_s48, n_48k)
        rendered_donor_end = donor_start + (rendered_target_end - cutoff_s48)
        # Reject overlapping donor slice on the rendered interval so intervention is genuinely distinct.
        if not (rendered_donor_end <= cutoff_s48 or donor_start >= rendered_target_end):
            raise ValueError(
                f"Donor range [{donor_start}, {rendered_donor_end}) overlaps target suffix "
                f"[{cutoff_s48}, {rendered_target_end}); choose a disjoint region of B master."
            )
        donor_slice = base_48k[donor_start:donor_end]
        target_rendered_len = rendered_target_end - cutoff_s48
        if np.array_equal(
            donor_slice[:target_rendered_len], base_48k[cutoff_s48:rendered_target_end]
        ):
            raise ValueError("different_suffix donor audio is identical to the original suffix")

        donor_range = (donor_start, donor_end)
        donor_rms = float(
            math.sqrt(float(np.mean(np.square(donor_slice[:target_rendered_len], dtype=np.float64))))
        )

        xfade_len = min(spec.splice_fade_samples_48k, replace_len)
        xfade_end = cutoff_s48 + xfade_len
        if xfade_len > 0:
            w_out = _raised_cosine_fade_out(xfade_len)
            w_in = (1.0 - w_out).astype(np.float32)
            branch_48k[cutoff_s48:xfade_end] = (
                base_48k[cutoff_s48:xfade_end] * w_out + donor_slice[:xfade_len] * w_in
            )
            intervals.append(
                SourceInterval48k(
                    target_start_48k=cutoff_s48,
                    target_end_48k=xfade_end,
                    kind="different_suffix_crossfade",
                    source_name="b_master",
                    source_start_48k=donor_start,
                    source_end_48k=donor_start + xfade_len,
                    taper_applied=f"post_cutoff_raised_cosine_xfade_{xfade_len}_samples",
                )
            )
        branch_48k[xfade_end : cutoff_s48 + replace_len] = donor_slice[xfade_len:replace_len]
        intervals.append(
            SourceInterval48k(
                target_start_48k=xfade_end,
                target_end_48k=cutoff_s48 + replace_len,
                kind="speech_different_suffix",
                source_name="b_master",
                source_start_48k=donor_start + xfade_len,
                source_end_48k=donor_end,
                taper_applied=None,
            )
        )
        if cutoff_s48 + replace_len < n_48k:
            branch_48k[cutoff_s48 + replace_len :] = 0.0
            intervals.append(
                SourceInterval48k(
                    target_start_48k=cutoff_s48 + replace_len,
                    target_end_48k=n_48k,
                    kind="eof_padding",
                    source_name="tail_zero_pad_after_donor_eof",
                    source_start_48k=None,
                    source_end_48k=None,
                    taper_applied=None,
                )
            )

    # Strict 48 kHz causal invariant: ZERO change before cutoff_sample_48k.
    if not np.array_equal(branch_48k[:cutoff_s48], base_48k[:cutoff_s48]):
        raise RuntimeError("Causal violation: 48 kHz samples before cutoff_sample_48k changed")

    branch_48k.setflags(write=False)

    # Offline resample matching v3/flashhead/probe.py, then enforce frozen pre-branch 16 kHz history.
    unfrozen_16k = resample_48k_to_16k(branch_48k)
    pre_branch_unfrozen_diff = unfrozen_16k[:branch_s16] - snapshot_prefix_audio_16k
    pre_branch_unfrozen_diff_count = int(np.count_nonzero(pre_branch_unfrozen_diff))
    pre_branch_unfrozen_max_abs = (
        float(np.max(np.abs(pre_branch_unfrozen_diff))) if pre_branch_unfrozen_diff_count else 0.0
    )

    effective_16k_mut = unfrozen_16k.copy()
    effective_16k_mut[:branch_s16] = snapshot_prefix_audio_16k
    effective_16k_mut.setflags(write=False)

    padded_16k = pad_audio_16k_for_windows(effective_16k_mut)
    # Verify frozen 110,080-sample snapshot history matches padded_16k bit-for-bit!
    actual_history = padded_16k[branch_s16 : branch_s16 + HISTORY_PREFIX_16K]
    if not np.array_equal(actual_history, snapshot_audio_history_16k):
        raise RuntimeError(
            "Pre-branch 16 kHz audio history failed bit-exact snapshot match"
        )

    # Measured diff accounting against unmodified B baseline.
    pcm_first_diff = _first_diff_index(branch_48k, base_48k)
    if spec.speech_condition == "continue" and pcm_first_diff is not None:
        raise RuntimeError(f"continue branch altered 48 kHz PCM at sample {pcm_first_diff}")
    if pcm_first_diff is not None and pcm_first_diff < cutoff_s48:
        raise RuntimeError(
            f"Causal violation: first 48 kHz diff at {pcm_first_diff} < cutoff {cutoff_s48}"
        )

    unfrozen_16k_first_diff = _first_diff_index(unfrozen_16k, baseline_audio_16k)
    effective_16k_first_diff = _first_diff_index(effective_16k_mut, baseline_audio_16k)
    cutoff_16k_floor = cutoff_s48 // DECIMATION_FACTOR

    if effective_16k_first_diff is not None and effective_16k_first_diff < cutoff_16k_floor:
        pre_cutoff_slice = (
            effective_16k_mut[effective_16k_first_diff:cutoff_16k_floor]
            - baseline_audio_16k[effective_16k_first_diff:cutoff_16k_floor]
        )
        measured_pre_cutoff_16k = cutoff_16k_floor - effective_16k_first_diff
        measured_pre_cutoff_max_abs = float(np.max(np.abs(pre_cutoff_slice)))
    else:
        measured_pre_cutoff_16k = 0
        measured_pre_cutoff_max_abs = 0.0

    # Hash every post-branch group's exact 128,000-sample 16 kHz window.
    post_windows_meta: list[dict[str, Any]] = []
    for offset_g in range(spec.post_groups):
        g = spec.branch_group + offset_g
        win = build_group_window_16k(padded_16k, g)
        base_padded = pad_audio_16k_for_windows(baseline_audio_16k)
        base_win = build_group_window_16k(base_padded, g)
        win_diff_idx = _first_diff_index(win, base_win)
        # Window sample k maps to timeline 16 kHz sample (g*FRESH - 172)*640 + k.
        win_timeline_start_16k = (g * FRESH - (HISTORY_PREFIX_16K // TICK_16K)) * TICK_16K
        post_windows_meta.append(
            {
                "group_index": g,
                "first_frame": g * FRESH,
                "end_frame": (g + 1) * FRESH,
                "window_samples_16k": HISTORY,
                "window_timeline_start_16k": win_timeline_start_16k,
                "window_timeline_end_16k": win_timeline_start_16k + HISTORY,
                "window_sha256": sha256_array(win),
                "matches_baseline_window": win_diff_idx is None,
                "first_diff_in_window_16k": win_diff_idx,
                "first_diff_timeline_16k": (
                    win_timeline_start_16k + win_diff_idx if win_diff_idx is not None else None
                ),
            }
        )

    estimated = _estimated_leakage_bounds(
        branch_sample_48k=branch_s48, cutoff_sample_48k=cutoff_s48
    )
    measured = {
        "evidence_status": "measured",
        "pcm_48k_pre_cutoff_exact_match": True,
        "pcm_48k_pre_cutoff_sha256": sha256_array(branch_48k[:cutoff_s48]),
        "pcm_48k_first_diff_sample": pcm_first_diff,
        "unfrozen_16k_first_diff_sample": unfrozen_16k_first_diff,
        "effective_16k_first_diff_sample": effective_16k_first_diff,
        "measured_pre_cutoff_leakage_samples_16k": measured_pre_cutoff_16k,
        "measured_pre_cutoff_leakage_48k_equiv": measured_pre_cutoff_16k * DECIMATION_FACTOR,
        "measured_pre_cutoff_leakage_ms": measured_pre_cutoff_16k / 16.0,
        "measured_pre_cutoff_max_abs_diff_16k": measured_pre_cutoff_max_abs,
        "within_theoretical_fir_bound": (
            measured_pre_cutoff_16k <= estimated["theoretical_pre_cutoff_leakage_samples_16k"]
        ),
        "pre_branch_history_exact_match": True,
        "pre_branch_history_sha256": sha256_array(actual_history),
        "pre_branch_unfrozen_diff_samples_16k": pre_branch_unfrozen_diff_count,
        "pre_branch_unfrozen_max_abs_diff_16k": pre_branch_unfrozen_max_abs,
    }

    # Exact mux audio slice for [0, effective_end_frame): keep unpadded to match v3/flashhead/probe.py,
    # explicitly accounting for any EOF padding if effective_end_frame * TICK > len(branch_48k).
    total_b_frames = math.ceil(n_48k / TICK)
    eff_end_s48 = spec.effective_end_frame(total_b_frames) * TICK
    mux_end = min(n_48k, eff_end_s48)
    mux_pcm = np.ascontiguousarray(branch_48k[:mux_end], dtype=np.float32)
    mux_pcm.setflags(write=False)
    padded_mux_samples = max(0, eff_end_s48 - mux_end)

    return PreparedBranchAudio(
        spec=spec,
        pcm_48k=branch_48k,
        mux_pcm_48k=mux_pcm,
        padded_mux_samples_48k=padded_mux_samples,
        effective_audio_16k=effective_16k_mut,
        padded_audio_16k=padded_16k,
        source_intervals_48k=tuple(intervals),
        leakage=ResamplingLeakageReport(estimated=estimated, measured=measured),
        post_group_windows=tuple(post_windows_meta),
        pcm_48k_sha256=sha256_array(branch_48k),
        mux_pcm_48k_sha256=sha256_array(mux_pcm),
        effective_audio_16k_sha256=sha256_array(effective_16k_mut),
        donor_range_48k=donor_range,
        donor_rms=donor_rms,
    )


def build_shifted_audio(
    b_pcm_48k: np.ndarray,
    *,
    lead_pad_frames: int,
    end_frame: int,
    focus_range: tuple[int, int] = (252, 254),
) -> ShiftedAudioPlan:
    """Prepend deterministic leading 48 kHz silence (lead_pad_frames * 1920) and build exact trim/reindex map."""
    if type(lead_pad_frames) is not int or lead_pad_frames < 0:
        raise ValueError(f"lead_pad_frames must be a non-negative integer, got {lead_pad_frames!r}")

    base_48k = validate_pcm_48k(b_pcm_48k)
    total_b_frames = math.ceil(len(base_48k) / TICK)
    if type(end_frame) is not int or not (1 <= end_frame <= total_b_frames):
        raise ValueError(f"end_frame must be in [1, {total_b_frames}], got {end_frame}")

    focus_start, focus_end = focus_range
    if not (0 <= focus_start < focus_end <= end_frame):
        raise ValueError(
            f"focus_range [{focus_start}, {focus_end}) must lie inside [0, {end_frame})"
        )

    lead_pad_48k = lead_pad_frames * TICK
    lead_pad_16k = lead_pad_frames * TICK_16K

    if lead_pad_48k > 0:
        shifted_48k = np.concatenate(
            [np.zeros(lead_pad_48k, dtype=np.float32), base_48k]
        ).astype(np.float32, copy=False)
    else:
        shifted_48k = base_48k.copy()
    shifted_48k.setflags(write=False)

    base_16k = resample_48k_to_16k(base_48k)
    shifted_16k = resample_48k_to_16k(shifted_48k)
    padded_16k = pad_audio_16k_for_windows(shifted_16k)

    # Verify exact 3:1 shift invariance of resample_poly after the leading silence.
    aligned_tail_16k = shifted_16k[lead_pad_16k : lead_pad_16k + len(base_16k)]
    tail_exact_match = bool(np.array_equal(aligned_tail_16k, base_16k))
    tail_max_abs_diff = (
        0.0 if tail_exact_match else float(np.max(np.abs(aligned_tail_16k - base_16k)))
    )
    lead_region_16k = shifted_16k[:lead_pad_16k]
    lead_nonzero = int(np.count_nonzero(lead_region_16k))
    lead_max_abs = float(np.max(np.abs(lead_region_16k))) if lead_nonzero else 0.0

    shifted_target_end = lead_pad_frames + end_frame
    num_groups = math.ceil(shifted_target_end / FRESH)
    generated_shifted_frames = num_groups * FRESH
    trimmed_trailing = generated_shifted_frames - shifted_target_end

    # Seam map in original B frame coordinates.
    seam_orig_frames = [
        g * FRESH - lead_pad_frames
        for g in range(num_groups)
        if 0 <= (g * FRESH - lead_pad_frames) < end_frame
    ]

    margin_start = max(0, focus_start - 4)
    margin_end = min(end_frame, focus_end + 4)
    focus_positions = []
    for orig_f in range(margin_start, margin_end):
        sf = orig_f + lead_pad_frames
        in_group = sf % FRESH
        focus_positions.append(
            {
                "orig_frame": orig_f,
                "orig_sample_start_48k": orig_f * TICK,
                "orig_sample_end_48k": (orig_f + 1) * TICK,
                "in_focus": focus_start <= orig_f < focus_end,
                "shifted_frame": sf,
                "shifted_group_index": sf // FRESH,
                "in_group_index": in_group,
                "is_group_boundary": in_group == 0,
                "frames_since_prev_seam": in_group,
                "frames_to_next_seam": FRESH - in_group,
            }
        )

    mux_end = min(len(base_48k), end_frame * TICK)
    mux_pcm = np.ascontiguousarray(base_48k[:mux_end], dtype=np.float32)
    mux_pcm.setflags(write=False)
    padded_mux_samples = max(0, end_frame * TICK - mux_end)

    return ShiftedAudioPlan(
        lead_pad_frames=lead_pad_frames,
        lead_pad_samples_48k=lead_pad_48k,
        lead_pad_samples_16k=lead_pad_16k,
        end_frame=end_frame,
        total_b_frames=total_b_frames,
        shifted_target_end_frame=shifted_target_end,
        num_groups=num_groups,
        generated_shifted_frames=generated_shifted_frames,
        trimmed_leading_frames=lead_pad_frames,
        trimmed_trailing_frames=trimmed_trailing,
        focus_range=(focus_start, focus_end),
        shifted_pcm_48k=shifted_48k,
        mux_pcm_48k=mux_pcm,
        padded_mux_samples_48k=padded_mux_samples,
        shifted_audio_16k=shifted_16k,
        padded_audio_16k=padded_16k,
        shift_invariance={
            "evidence_status": "measured",
            "aligned_16k_exact_match": tail_exact_match,
            "aligned_16k_max_abs_diff": tail_max_abs_diff,
            "lead_pad_16k_nonzero_samples": lead_nonzero,
            "lead_pad_16k_max_abs": lead_max_abs,
        },
        boundary_map={
            "seam_orig_frames": seam_orig_frames,
            "focus_range": [focus_start, focus_end],
            "focus_margin_positions": focus_positions,
        },
        shifted_pcm_48k_sha256=sha256_array(shifted_48k),
        mux_pcm_48k_sha256=sha256_array(mux_pcm),
        shifted_audio_16k_sha256=sha256_array(shifted_16k),
    )
