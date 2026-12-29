"""Strict fail-closed converter from v3.ocular 25 Hz JSONL to v3.eye_surface external JSONL."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence

from .contracts import (
    BRIDGE_SCHEMA_VERSION,
    CONTRACT_COMMIT_REF,
    EYE_SURFACE_DEFAULT_VERGENCE_DEG,
    EYE_SURFACE_MAX_SCHEMA_VERGENCE_DEG,
    EYE_SURFACE_RUNTIME_MAX_PITCH_DEG,
    EYE_SURFACE_RUNTIME_MAX_VERGENCE_DEG,
    EYE_SURFACE_RUNTIME_MAX_YAW_DEG,
    OCULAR_CADENCE_HZ_25,
    OCULAR_SAMPLE_RATE_HZ,
    OCULAR_TICK_48K_25HZ,
    TRACKING_LOSS_RELAX_GUARD_MS,
    BridgeConfig,
    BridgeReport,
    ConversionContractError,
    ExternalGazeRecord,
    EyeBridgeError,
    FrameAlignmentError,
    OcclusionPolicy,
    OcularRecord,
    TrackSchemaError,
    UngroundedTrackError,
)

BRIDGE_LIMITATIONS: tuple[str, ...] = (
    "v3.eye_surface GazeControlFrame at e755b40 has no eyelid closure, blink-phase, or stall-recovery fields; "
    "v3.ocular eyelid corrections (including false-stall reopening and directed sustained closures) are not transferred.",
    "v3.ocular and v3.eye_surface share head-local axes (+X camera-right/subject-left, +Y up, +Z toward camera) "
    "but have different 3D origins (eyeball midpoint vs rigid skull template); the bridge emits angles only "
    "(fixation_target_head_m=null, fixation_target_cam_m=null) to avoid ~1.47 deg pitch bias at 0.85 m.",
    "v3.ocular inverts gaze with an uncalibrated canonical eyeball (R=12 mm, setback=4 mm), whereas v3.eye_surface "
    "optimizes character-specific eyeball centers (~9.2 mm setback); a constant angular offset may remain unless "
    "both modules share a neutral reference calibration.",
    "v3.ocular only detects eyelid pupil occlusion and landmark loss, not foreign-object occluders (hands, hair, glasses). "
    "Under pupil_occluded policy, ocular lid occlusion maps to image_left/right_occluded=True (hard passthrough), "
    "while unoccluded eyes emit null so v3.eye_surface still runs its gamut occluder check.",
    "v3.ocular computes exact 3D binocular fixation (slight oblique left/right pitch asymmetry) and Ry(yaw)@Rx(pitch) "
    "eyeball rotation, whereas v3.eye_surface uses symmetric yaw +/- vergence/2 with shared pitch and Listing's law "
    "zero-torsion rotation; v3.ocular max vergence (0.140 rad = 8.021 deg) slightly exceeds v3.eye_surface's 8.0 deg runtime clip.",
    "v3.eye_surface --mode external defaults to --external-fallback analytic_blend, which blends external gaze with "
    "analytic gaze whenever confidence < 0.999; pass --external-fallback passthrough_below_threshold to avoid analytic blending.",
)


def _reject_nonfinite_json(token: str) -> Any:
    raise TrackSchemaError(f"Non-finite JSON constant rejected: {token}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_ocular_jsonl(path: Path) -> list[OcularRecord]:
    """Read and strictly validate a native 25 Hz v3.ocular JSONL file."""
    p = Path(path)
    if not p.is_file():
        raise TrackSchemaError(f"Input ocular JSONL not found: {p}")

    records: list[OcularRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped, parse_constant=_reject_nonfinite_json)
            except TrackSchemaError:
                raise
            except json.JSONDecodeError as exc:
                raise TrackSchemaError(f"line {line_no}: malformed JSON: {exc}") from exc
            records.append(OcularRecord.from_wire_dict(parsed, line_number=line_no))

    if not records:
        raise TrackSchemaError(f"Input ocular JSONL contains zero records: {p}")
    return records


def is_explicit_fixation_directive(rec: OcularRecord) -> bool:
    """Detect the unique v3.ocular controller state produced by an explicit 3D fixation directive.

    In v3/ocular/controller.py (e755b40), ``_update_gaze`` returns ``(accepted=False, held=False)``
    with ``gaze_phase in (FIXATION, SACCADE)`` and ``gaze_control_confidence == 1.0`` exclusively
    when an active directive supplies ``fixation_point_head_m``. Sustained-closure and one-shot
    blink directives without a fixation override enter ``OCCLUDED_HOLD`` (``held=True``).
    """
    return (
        rec.active_directive_id is not None
        and not rec.gaze_observation_accepted
        and not rec.gaze_held_through_occlusion
        and rec.gaze_phase in ("fixation", "saccade")
        and rec.gaze_control_confidence >= 0.999
    )


def _validate_accepted_observation(rec: OcularRecord) -> float:
    """Verify an accepted gaze observation actually has unoccluded, positive-confidence raw data."""
    if rec.gaze_phase in ("occluded_hold", "tracking_loss"):
        raise ConversionContractError(
            f"frame {rec.frame_index} (line {rec.line_number}): gaze_observation_accepted=True "
            f"contradicts gaze_phase={rec.gaze_phase!r}"
        )
    left_ok = (
        not rec.raw_left_iris_occluded
        and rec.raw_left_gaze_yaw_rad is not None
        and rec.raw_left_gaze_pitch_rad is not None
        and rec.left_open_iris_confidence > 0.0
    )
    right_ok = (
        not rec.raw_right_iris_occluded
        and rec.raw_right_gaze_yaw_rad is not None
        and rec.raw_right_gaze_pitch_rad is not None
        and rec.right_open_iris_confidence > 0.0
    )
    if not (left_ok or right_ok):
        raise ConversionContractError(
            f"frame {rec.frame_index} (line {rec.line_number}): gaze_observation_accepted=True "
            "without any unoccluded, positive-confidence raw iris gaze estimate"
        )
    measured_open_conf = max(
        rec.left_open_iris_confidence if left_ok else 0.0,
        rec.right_open_iris_confidence if right_ok else 0.0,
    )
    return min(rec.gaze_control_confidence, measured_open_conf)


def _validate_and_convert_angles(
    rec: OcularRecord,
    cfg: BridgeConfig,
) -> tuple[float, float, float]:
    """Validate binocular head-local kinematics and convert radians -> degrees (no sign flips)."""
    if rec.fixation_point_head_m[2] <= 0.05:
        raise ConversionContractError(
            f"frame {rec.frame_index}: fixation_point_head_m.z ({rec.fixation_point_head_m[2]}) "
            "must be > 0.05 m in front of head"
        )
    if rec.left_gaze_vec_head[2] <= 0.0 or rec.right_gaze_vec_head[2] <= 0.0:
        raise ConversionContractError(
            f"frame {rec.frame_index}: eye gaze vector points backward (z <= 0)"
        )
    realized_verg_rad = max(0.0, rec.right_gaze_yaw_rad - rec.left_gaze_yaw_rad)
    if abs(rec.vergence_rad - realized_verg_rad) > 0.05:
        raise ConversionContractError(
            f"frame {rec.frame_index}: vergence_rad ({rec.vergence_rad:.5f}) disagrees with "
            f"right_gaze_yaw_rad - left_gaze_yaw_rad ({realized_verg_rad:.5f})"
        )

    yaw_deg = 0.0 + math.degrees(rec.version_yaw_rad)
    pitch_deg = 0.0 + math.degrees(rec.version_pitch_rad)
    vergence_deg = 0.0 + math.degrees(rec.vergence_rad)

    if not (math.isfinite(yaw_deg) and math.isfinite(pitch_deg) and math.isfinite(vergence_deg)):
        raise ConversionContractError(f"frame {rec.frame_index}: non-finite converted gaze angles")
    if vergence_deg < 0.0 or vergence_deg > EYE_SURFACE_MAX_SCHEMA_VERGENCE_DEG:
        raise ConversionContractError(
            f"frame {rec.frame_index}: converted vergence_deg ({vergence_deg:.4f}) outside "
            f"v3.eye_surface schema range [0.0, {EYE_SURFACE_MAX_SCHEMA_VERGENCE_DEG}]"
        )
    if abs(yaw_deg) > cfg.max_abs_yaw_deg:
        raise ConversionContractError(
            f"frame {rec.frame_index}: converted yaw_deg ({yaw_deg:.4f}) exceeds "
            f"max_abs_yaw_deg ({cfg.max_abs_yaw_deg})"
        )
    if abs(pitch_deg) > cfg.max_abs_pitch_deg:
        raise ConversionContractError(
            f"frame {rec.frame_index}: converted pitch_deg ({pitch_deg:.4f}) exceeds "
            f"max_abs_pitch_deg ({cfg.max_abs_pitch_deg})"
        )
    return yaw_deg, pitch_deg, vergence_deg


def _map_per_eye_occlusion(
    rec: OcularRecord,
    policy: OcclusionPolicy,
) -> tuple[bool | None, bool | None]:
    """Map v3.ocular anatomical eyes to v3.eye_surface image-side occlusion flags.

    Anatomical-to-image correspondence verified at e755b40:
      - ocular anatomical right eye (MP 33/133/468, -X) -> image_left_occluded
      - ocular anatomical left  eye (MP 362/263/473, +X) -> image_right_occluded

    Returns ``True`` to force passthrough on that eye, or ``None`` to defer to
    ``v3.eye_surface``'s own eyelid spline and foreign-object gamut occluder detector.
    Never returns ``False`` because ``v3.ocular`` does not detect foreign objects.
    """
    right_eye_lost = (
        rec.raw_right_aperture_norm is None or rec.right_lid_edge_confidence <= 0.0
    )
    left_eye_lost = (
        rec.raw_left_aperture_norm is None or rec.left_lid_edge_confidence <= 0.0
    )

    if policy == OcclusionPolicy.PUPIL_OCCLUDED:
        image_left_occ: bool | None = (
            True if (rec.raw_right_iris_occluded or right_eye_lost) else None
        )
        image_right_occ: bool | None = (
            True if (rec.raw_left_iris_occluded or left_eye_lost) else None
        )
    elif policy == OcclusionPolicy.LOST_ONLY:
        image_left_occ = True if right_eye_lost else None
        image_right_occ = True if left_eye_lost else None
    else:  # pragma: no cover - defensive guard
        raise ConversionContractError(f"Unsupported occlusion policy: {policy!r}")

    return image_left_occ, image_right_occ


def _validate_stream_alignment(
    records: Sequence[OcularRecord],
    cfg: BridgeConfig,
) -> tuple[list[OcularRecord], list[OcularRecord]]:
    """Validate sequence monotonicity, metadata consistency, and exact 25 Hz frame alignment."""
    if not records:
        raise TrackSchemaError("Cannot convert an empty ocular record sequence")

    prev_seq: int | None = None
    prev_mono: int | None = None
    ok_records: list[OcularRecord] = []
    stale_records: list[OcularRecord] = []

    for rec in records:
        if prev_seq is not None and rec.sequence <= prev_seq:
            raise FrameAlignmentError(
                f"line {rec.line_number}: sequence must strictly increase ({rec.sequence} <= {prev_seq})"
            )
        if prev_mono is not None and rec.monotonic_ns < prev_mono:
            raise FrameAlignmentError(
                f"line {rec.line_number}: monotonic_ns regressed ({rec.monotonic_ns} < {prev_mono})"
            )
        prev_seq = rec.sequence
        prev_mono = rec.monotonic_ns

        if rec.outcome == "ok":
            ok_records.append(rec)
        elif rec.outcome == "rejected_stale_epoch":
            stale_records.append(rec)
        else:  # pragma: no cover - already validated in OcularRecord.from_wire_dict
            raise TrackSchemaError(f"line {rec.line_number}: unsupported outcome {rec.outcome!r}")

    if not ok_records:
        raise FrameAlignmentError(
            f"Track has zero outcome=='ok' frames ({len(stale_records)} rejected_stale_epoch records)"
        )

    first = ok_records[0]
    if (
        cfg.expected_character_revision is not None
        and first.character_revision != cfg.expected_character_revision
    ):
        raise FrameAlignmentError(
            f"character_revision mismatch: track has {first.character_revision!r}, "
            f"expected {cfg.expected_character_revision!r}"
        )

    prev_epoch = first.epoch
    n_ok = len(ok_records)
    for expected_idx, rec in enumerate(ok_records):
        if rec.run != first.run:
            raise FrameAlignmentError(
                f"frame {rec.frame_index}: mixed run identifiers ({rec.run!r} != {first.run!r})"
            )
        if rec.session != first.session:
            raise FrameAlignmentError(
                f"frame {rec.frame_index}: mixed session identifiers ({rec.session!r} != {first.session!r})"
            )
        if rec.character_revision != first.character_revision:
            raise FrameAlignmentError(
                f"frame {rec.frame_index}: mixed character_revision "
                f"({rec.character_revision!r} != {first.character_revision!r})"
            )
        if rec.trace_kind != first.trace_kind:
            raise FrameAlignmentError(
                f"frame {rec.frame_index}: mixed trace_kind ({rec.trace_kind!r} != {first.trace_kind!r})"
            )
        if rec.epoch < prev_epoch:
            raise FrameAlignmentError(
                f"frame {rec.frame_index}: epoch regressed among ok samples ({rec.epoch} < {prev_epoch})"
            )
        prev_epoch = rec.epoch

        # Exact contiguous 0..N-1 alignment required because v3.eye_surface silently falls back
        # to analytic gaze for any omitted frame_index in --mode external.
        if rec.frame_index != expected_idx:
            raise FrameAlignmentError(
                f"line {rec.line_number}: expected contiguous frame_index {expected_idx}, "
                f"got {rec.frame_index} (gaps, duplicates, or non-zero start are rejected)"
            )

        exp_first = expected_idx * OCULAR_TICK_48K_25HZ
        exp_end = (expected_idx + 1) * OCULAR_TICK_48K_25HZ
        if rec.first_sample_48k != exp_first or rec.end_sample_48k != exp_end:
            raise FrameAlignmentError(
                f"frame {expected_idx}: 48 kHz sample interval [{rec.first_sample_48k}, "
                f"{rec.end_sample_48k}) does not match 25 Hz frame interval [{exp_first}, {exp_end})"
            )

        is_last = expected_idx == n_ok - 1
        if not is_last and rec.valid_samples_48k != OCULAR_TICK_48K_25HZ:
            raise FrameAlignmentError(
                f"frame {expected_idx}: non-final frame has truncated valid_samples_48k="
                f"{rec.valid_samples_48k} (expected {OCULAR_TICK_48K_25HZ})"
            )

    if cfg.expected_frames is not None and n_ok != cfg.expected_frames:
        raise FrameAlignmentError(
            f"Track has {n_ok} accepted 25 Hz frames, expected {cfg.expected_frames}"
        )

    if cfg.expected_padded_samples_48k is not None:
        expected_last_valid = OCULAR_TICK_48K_25HZ - cfg.expected_padded_samples_48k
        actual_last_valid = ok_records[-1].valid_samples_48k
        if actual_last_valid != expected_last_valid:
            raise FrameAlignmentError(
                f"Final frame valid_samples_48k={actual_last_valid} does not match "
                f"expected padded_samples={cfg.expected_padded_samples_48k} "
                f"(expected valid_samples_48k={expected_last_valid})"
            )

    return ok_records, stale_records


def _build_report(
    *,
    status: str,
    error_code: str | None,
    error_message: str | None,
    input_path: Path | None,
    input_sha256: str | None,
    output_path: Path | None,
    output_sha256: str | None,
    cfg: BridgeConfig,
    ok_records: Sequence[OcularRecord],
    stale_records: Sequence[OcularRecord],
    out_records: Sequence[ExternalGazeRecord],
    counts: dict[str, int],
    exceed_yaw_clip: int,
    exceed_pitch_clip: int,
    exceed_verg_clip: int,
) -> BridgeReport:
    first = ok_records[0] if ok_records else None
    source_meta: dict[str, Any] = {
        "run": None if first is None else first.run,
        "session": None if first is None else first.session,
        "character_revision": None if first is None else first.character_revision,
        "basis_revision": None if first is None else first.basis_revision,
        "source_basis_revision": None if first is None else first.source_basis_revision,
        "trace_kind": None if first is None else first.trace_kind,
        "cadence_hz": OCULAR_CADENCE_HZ_25,
        "sample_rate_hz": OCULAR_SAMPLE_RATE_HZ,
        "tick_48k": OCULAR_TICK_48K_25HZ,
        "total_valid_samples_48k": sum(r.valid_samples_48k for r in ok_records),
    }

    in_ctrl_confs = [r.gaze_control_confidence for r in ok_records]
    in_open_confs = [r.open_iris_confidence for r in ok_records]
    active_out = [r for r in out_records if r.enable_correction and r.yaw_deg is not None]
    out_confs = [r.confidence for r in active_out]

    confidence_stats: dict[str, float | None] = {
        "input_gaze_control_confidence_min": min(in_ctrl_confs) if in_ctrl_confs else None,
        "input_gaze_control_confidence_max": max(in_ctrl_confs) if in_ctrl_confs else None,
        "input_open_iris_confidence_min": min(in_open_confs) if in_open_confs else None,
        "input_open_iris_confidence_max": max(in_open_confs) if in_open_confs else None,
        "emitted_active_confidence_min": min(out_confs) if out_confs else None,
        "emitted_active_confidence_max": max(out_confs) if out_confs else None,
    }

    yaws = [r.yaw_deg for r in active_out if r.yaw_deg is not None]
    pitches = [r.pitch_deg for r in active_out if r.pitch_deg is not None]
    vergs = [r.vergence_deg for r in active_out]
    angle_bounds_stats: dict[str, Any] = {
        "yaw_deg_min": min(yaws) if yaws else None,
        "yaw_deg_max": max(yaws) if yaws else None,
        "pitch_deg_min": min(pitches) if pitches else None,
        "pitch_deg_max": max(pitches) if pitches else None,
        "vergence_deg_min": min(vergs) if vergs else None,
        "vergence_deg_max": max(vergs) if vergs else None,
        "frames_exceeding_eye_surface_yaw_clip_32deg": exceed_yaw_clip,
        "frames_exceeding_eye_surface_pitch_clip_24deg": exceed_pitch_clip,
        "frames_exceeding_eye_surface_vergence_clip_8deg": exceed_verg_clip,
    }

    dropped_controls = {
        "ocular_stall_corrected_frames": sum(1 for r in ok_records if r.stall_corrected),
        "ocular_directed_sustained_closure_frames": sum(
            1 for r in ok_records if r.directed_sustained_closure
        ),
        "ocular_expressive_closure_frames": sum(
            1 for r in ok_records if r.closure_classification == "observed_expressive"
        ),
        "ocular_rejected_stale_epoch_records": len(stale_records),
    }

    return BridgeReport(
        schema_version=BRIDGE_SCHEMA_VERSION,
        contract_commit_ref=CONTRACT_COMMIT_REF,
        status=status,
        error_code=error_code,
        error_message=error_message,
        input_path=None if input_path is None else str(input_path),
        input_sha256=input_sha256,
        output_path=None if output_path is None else str(output_path),
        output_sha256=output_sha256,
        config=cfg.to_dict(),
        source_metadata=source_meta,
        counts=counts,
        confidence_stats=confidence_stats,
        angle_bounds_stats=angle_bounds_stats,
        dropped_controls=dropped_controls,
        limitations=list(BRIDGE_LIMITATIONS),
    )


def convert_ocular_records(
    records: Sequence[OcularRecord],
    config: BridgeConfig | None = None,
    *,
    input_path: Path | None = None,
    input_sha256: str | None = None,
) -> tuple[list[ExternalGazeRecord], BridgeReport]:
    """Convert validated native 25 Hz ``OcularRecord`` entries to ``ExternalGazeRecord`` entries.

    Fails closed by raising an ``EyeBridgeError`` subclass whenever alignment, kinematic,
    grounding, or output contract gates fail. Never fabricates neutral gaze for uninitialized
    or all-rejected tracks.
    """
    cfg = config or BridgeConfig()
    cfg.validate()

    ok_records, stale_records = _validate_stream_alignment(records, cfg)

    out_records: list[ExternalGazeRecord] = []
    grounded = False
    last_anchor_sample_48k: int | None = None
    last_anchor_conf: float = 0.0
    tracking_loss_run_ms: float = 0.0

    accepted_obs_frames = 0
    directive_gaze_frames = 0
    held_gaze_frames = 0
    ungrounded_passthrough_frames = 0
    tracking_loss_passthrough_frames = 0
    expired_hold_passthrough_frames = 0
    low_confidence_passthrough_frames = 0
    image_left_occluded_frames = 0
    image_right_occluded_frames = 0
    both_eyes_occluded_frames = 0
    emitted_active_frames = 0
    emitted_renderable_frames = 0
    discontinuity_resets = 0

    exceed_yaw_clip = 0
    exceed_pitch_clip = 0
    exceed_verg_clip = 0

    frame_dt_ms = 1000.0 / float(OCULAR_CADENCE_HZ_25)

    for rec in ok_records:
        if rec.discontinuity:
            grounded = False
            last_anchor_sample_48k = None
            last_anchor_conf = 0.0
            tracking_loss_run_ms = 0.0
            discontinuity_resets += 1

        img_l_occ, img_r_occ = _map_per_eye_occlusion(rec, cfg.occlusion_policy)
        if img_l_occ is True:
            image_left_occluded_frames += 1
        if img_r_occ is True:
            image_right_occluded_frames += 1
        if img_l_occ is True and img_r_occ is True:
            both_eyes_occluded_frames += 1

        is_tracking_loss = (
            rec.gaze_phase == "tracking_loss"
            or rec.lid_phase == "tracking_loss_hold"
            or rec.tracking_confidence <= 0.0
        )
        is_fix_dir = is_explicit_fixation_directive(rec)

        def _make_passthrough() -> ExternalGazeRecord:
            rec_out = ExternalGazeRecord(
                frame_index=rec.frame_index,
                yaw_deg=None,
                pitch_deg=None,
                vergence_deg=EYE_SURFACE_DEFAULT_VERGENCE_DEG,
                confidence=0.0,
                fixation_target_head_m=None,
                fixation_target_cam_m=None,
                image_left_occluded=img_l_occ,
                image_right_occluded=img_r_occ,
                enable_correction=False,
            )
            rec_out.validate()
            return rec_out

        def _make_active(conf: float) -> ExternalGazeRecord:
            nonlocal exceed_yaw_clip, exceed_pitch_clip, exceed_verg_clip
            nonlocal emitted_active_frames, emitted_renderable_frames
            yaw_deg, pitch_deg, vergence_deg = _validate_and_convert_angles(rec, cfg)
            if abs(yaw_deg) > EYE_SURFACE_RUNTIME_MAX_YAW_DEG:
                exceed_yaw_clip += 1
            if abs(pitch_deg) > EYE_SURFACE_RUNTIME_MAX_PITCH_DEG:
                exceed_pitch_clip += 1
            if vergence_deg > EYE_SURFACE_RUNTIME_MAX_VERGENCE_DEG:
                exceed_verg_clip += 1
            rec_out = ExternalGazeRecord(
                frame_index=rec.frame_index,
                yaw_deg=yaw_deg,
                pitch_deg=pitch_deg,
                vergence_deg=vergence_deg,
                confidence=conf,
                fixation_target_head_m=None,
                fixation_target_cam_m=None,
                image_left_occluded=img_l_occ,
                image_right_occluded=img_r_occ,
                enable_correction=True,
            )
            rec_out.validate()
            emitted_active_frames += 1
            if not (img_l_occ is True and img_r_occ is True):
                emitted_renderable_frames += 1
            return rec_out

        if is_tracking_loss:
            tracking_loss_run_ms += frame_dt_ms
            if tracking_loss_run_ms >= TRACKING_LOSS_RELAX_GUARD_MS:
                grounded = False
                last_anchor_sample_48k = None
                last_anchor_conf = 0.0
            tracking_loss_passthrough_frames += 1
            out_records.append(_make_passthrough())
            continue

        tracking_loss_run_ms = 0.0

        if is_fix_dir:
            grounded = True
            last_anchor_sample_48k = rec.center_sample_48k
            emitted_conf = rec.gaze_control_confidence
            last_anchor_conf = emitted_conf
            directive_gaze_frames += 1
            out_records.append(_make_active(emitted_conf))
            continue

        if rec.gaze_observation_accepted:
            emitted_conf = _validate_accepted_observation(rec)
            grounded = True
            last_anchor_sample_48k = rec.center_sample_48k
            last_anchor_conf = emitted_conf
            accepted_obs_frames += 1
            if emitted_conf < cfg.min_frame_confidence:
                low_confidence_passthrough_frames += 1
                out_records.append(_make_passthrough())
            else:
                out_records.append(_make_active(emitted_conf))
            continue

        # Neither explicit fixation directive nor accepted iris observation
        if not grounded:
            ungrounded_passthrough_frames += 1
            out_records.append(_make_passthrough())
            continue

        if not rec.gaze_held_through_occlusion:
            raise ConversionContractError(
                f"frame {rec.frame_index} (line {rec.line_number}): unaccepted non-directive frame "
                f"has gaze_held_through_occlusion=False (gaze_phase={rec.gaze_phase!r})"
            )

        assert last_anchor_sample_48k is not None
        hold_age_ms = (rec.center_sample_48k - last_anchor_sample_48k) / 48.0
        if hold_age_ms < 0.0:
            raise FrameAlignmentError(
                f"frame {rec.frame_index}: negative hold age ({hold_age_ms} ms)"
            )
        if hold_age_ms > cfg.max_hold_ms:
            expired_hold_passthrough_frames += 1
            out_records.append(_make_passthrough())
            continue

        decayed_conf = last_anchor_conf * math.exp(
            -cfg.hold_decay_rate_s * (hold_age_ms / 1000.0)
        )
        emitted_conf = min(rec.gaze_control_confidence, decayed_conf)
        if emitted_conf < cfg.min_frame_confidence:
            low_confidence_passthrough_frames += 1
            out_records.append(_make_passthrough())
            continue

        held_gaze_frames += 1
        out_records.append(_make_active(emitted_conf))

    n_ok = len(ok_records)
    counts = {
        "input_records_total": len(records),
        "input_ok_frames": n_ok,
        "input_rejected_stale_epoch_records": len(stale_records),
        "input_gaze_accepted_frames": accepted_obs_frames,
        "input_fixation_directive_frames": directive_gaze_frames,
        "input_occluded_iris_frames": sum(
            1 for r in ok_records if r.raw_left_iris_occluded or r.raw_right_iris_occluded
        ),
        "input_smeared_iris_frames": sum(
            1 for r in ok_records if r.raw_left_iris_smeared or r.raw_right_iris_smeared
        ),
        "discontinuity_resets": discontinuity_resets,
        "emitted_frames_total": len(out_records),
        "emitted_active_frames": emitted_active_frames,
        "emitted_renderable_frames": emitted_renderable_frames,
        "emitted_held_gaze_frames": held_gaze_frames,
        "emitted_passthrough_frames": len(out_records) - emitted_active_frames,
        "passthrough_ungrounded_frames": ungrounded_passthrough_frames,
        "passthrough_tracking_loss_frames": tracking_loss_passthrough_frames,
        "passthrough_expired_hold_frames": expired_hold_passthrough_frames,
        "passthrough_low_confidence_frames": low_confidence_passthrough_frames,
        "image_left_occluded_frames": image_left_occluded_frames,
        "image_right_occluded_frames": image_right_occluded_frames,
        "both_eyes_occluded_frames": both_eyes_occluded_frames,
    }

    # Track-level fail-closed grounding gates
    anchor_frames = accepted_obs_frames + (
        directive_gaze_frames if cfg.allow_directive_only else 0
    )
    anchor_fraction = anchor_frames / float(n_ok)

    if anchor_frames == 0:
        in_cmin = min(r.gaze_control_confidence for r in ok_records)
        in_cmax = max(r.gaze_control_confidence for r in ok_records)
        if accepted_obs_frames == 0 and directive_gaze_frames > 0 and not cfg.allow_directive_only:
            raise UngroundedTrackError(
                f"Rejected directive-only ocular track ({directive_gaze_frames} fixation directive "
                f"frames, 0 accepted iris observations; allow_directive_only=False)"
            )
        raise UngroundedTrackError(
            f"Rejected all-rejected/ungrounded ocular track: 0/{n_ok} accepted gaze observations "
            f"and 0 explicit fixation directives (occluded={counts['input_occluded_iris_frames']}, "
            f"smeared={counts['input_smeared_iris_frames']}). Note: ocular gaze_control_confidence "
            f"was [{in_cmin:.3f}, {in_cmax:.3f}] from uninitialized neutral-gaze decay and cannot "
            "ground an external gaze override."
        )

    if anchor_frames < cfg.min_accepted_gaze_frames:
        raise UngroundedTrackError(
            f"Rejected under-grounded ocular track: {anchor_frames}/{n_ok} grounded anchor frames "
            f"< min_accepted_gaze_frames ({cfg.min_accepted_gaze_frames})"
        )

    if anchor_fraction < cfg.min_accepted_gaze_fraction:
        raise UngroundedTrackError(
            f"Rejected under-grounded ocular track: grounded anchor fraction "
            f"{anchor_fraction:.4f} ({anchor_frames}/{n_ok}) < min_accepted_gaze_fraction "
            f"({cfg.min_accepted_gaze_fraction:.4f})"
        )

    if emitted_renderable_frames == 0:
        raise UngroundedTrackError(
            f"Rejected ocular track yielding 0 renderable external gaze frames out of {n_ok} "
            f"(active={emitted_active_frames}, both_eyes_occluded={both_eyes_occluded_frames}, "
            f"low_confidence_passthrough={low_confidence_passthrough_frames})"
        )

    report = _build_report(
        status="ok",
        error_code=None,
        error_message=None,
        input_path=input_path,
        input_sha256=input_sha256,
        output_path=None,
        output_sha256=None,
        cfg=cfg,
        ok_records=ok_records,
        stale_records=stale_records,
        out_records=out_records,
        counts=counts,
        exceed_yaw_clip=exceed_yaw_clip,
        exceed_pitch_clip=exceed_pitch_clip,
        exceed_verg_clip=exceed_verg_clip,
    )
    return out_records, report


def write_external_gaze_jsonl(
    records: Sequence[ExternalGazeRecord],
    output_path: Path,
) -> str:
    """Atomically write validated v3.eye_surface GazeControlFrame JSONL (no NaN/Inf)."""
    out_p = Path(output_path)
    if out_p.suffix.lower() != ".jsonl":
        raise ConversionContractError(
            f"Output path must end with '.jsonl' for v3.eye_surface.gaze.load_gaze_track "
            f"JSONL parsing (got {out_p.name!r})"
        )
    out_p.parent.mkdir(parents=True, exist_ok=True)

    # Validate every record and check uniqueness before touching the filesystem
    seen_frames: set[int] = set()
    lines: list[str] = []
    for rec in records:
        wire = rec.to_wire_dict()
        fidx = rec.frame_index
        if fidx in seen_frames:
            raise ConversionContractError(f"Duplicate frame_index {fidx} in output gaze track")
        seen_frames.add(fidx)
        lines.append(json.dumps(wire, sort_keys=False, allow_nan=False))

    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{out_p.name}.",
        suffix=".tmp",
        dir=str(out_p.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            for line in lines:
                fh.write(line + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, out_p)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return sha256_file(out_p)


def _write_json_atomic(payload: dict[str, Any], path: Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{p.name}.",
        suffix=".tmp",
        dir=str(p.parent),
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, p)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def load_run_json_alignment(run_json_path: Path) -> tuple[int, int | None]:
    """Read expected (frames, padded_samples_48k) from a FlashHead run.json for strict alignment."""
    p = Path(run_json_path)
    if not p.is_file():
        raise FrameAlignmentError(f"run.json not found: {p}")
    try:
        info = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite_json)
    except (json.JSONDecodeError, TrackSchemaError) as exc:
        raise FrameAlignmentError(f"Failed to parse run.json {p}: {exc}") from exc
    if not isinstance(info, dict):
        raise FrameAlignmentError(f"run.json must be a JSON object: {p}")

    fps = info.get("fps")
    if fps is not None:
        if isinstance(fps, bool) or not isinstance(fps, int) or fps != OCULAR_CADENCE_HZ_25:
            raise FrameAlignmentError(
                f"run.json fps={fps!r} is incompatible with native 25 Hz bridge"
            )
    frames = info.get("frames")
    if isinstance(frames, bool) or not isinstance(frames, int) or frames < 1:
        raise FrameAlignmentError(f"run.json missing valid positive integer 'frames': {frames!r}")

    padded_raw = info.get("padded_samples")
    padded: int | None = None
    if padded_raw is not None:
        if isinstance(padded_raw, bool) or not isinstance(padded_raw, int) or padded_raw < 0:
            raise FrameAlignmentError(
                f"run.json 'padded_samples' must be a non-negative integer, got {padded_raw!r}"
            )
        padded = padded_raw
    return frames, padded


def convert_file(
    input_path: Path,
    output_path: Path | None,
    *,
    report_path: Path | None = None,
    config: BridgeConfig | None = None,
    run_json_path: Path | None = None,
    check_only: bool = False,
) -> BridgeReport:
    """Parse, validate, convert, and atomically write a v3.eye_surface external gaze track.

    On any ``EyeBridgeError``:
      - ``output_path`` is NEVER created or overwritten (strict fail-closed).
      - If ``report_path`` is specified, a structured ``status="rejected"`` diagnostic report
        is written before re-raising the exception.
    """
    cfg = config or BridgeConfig()
    in_p = Path(input_path)
    out_p = None if (check_only or output_path is None) else Path(output_path)
    in_sha = sha256_file(in_p) if in_p.is_file() else None

    records: list[OcularRecord] = []
    ok_records: list[OcularRecord] = []
    stale_records: list[OcularRecord] = []

    try:
        if out_p is not None and out_p.suffix.lower() != ".jsonl":
            raise ConversionContractError(
                f"Output path must end with '.jsonl' for v3.eye_surface.gaze.load_gaze_track "
                f"JSONL parsing (got {out_p.name!r})"
            )
        if run_json_path is not None:
            run_frames, run_padded = load_run_json_alignment(run_json_path)
            if cfg.expected_frames is not None and cfg.expected_frames != run_frames:
                raise FrameAlignmentError(
                    f"expected_frames ({cfg.expected_frames}) disagrees with run.json frames ({run_frames})"
                )
            cfg = BridgeConfig(
                min_accepted_gaze_frames=cfg.min_accepted_gaze_frames,
                min_accepted_gaze_fraction=cfg.min_accepted_gaze_fraction,
                min_frame_confidence=cfg.min_frame_confidence,
                max_hold_ms=cfg.max_hold_ms,
                hold_decay_rate_s=cfg.hold_decay_rate_s,
                max_abs_yaw_deg=cfg.max_abs_yaw_deg,
                max_abs_pitch_deg=cfg.max_abs_pitch_deg,
                occlusion_policy=cfg.occlusion_policy,
                allow_directive_only=cfg.allow_directive_only,
                expected_frames=run_frames,
                expected_character_revision=cfg.expected_character_revision,
                expected_padded_samples_48k=(
                    run_padded
                    if cfg.expected_padded_samples_48k is None
                    else cfg.expected_padded_samples_48k
                ),
            )
        cfg.validate()
        records = parse_ocular_jsonl(in_p)
        ok_records = [r for r in records if r.outcome == "ok"]
        stale_records = [r for r in records if r.outcome == "rejected_stale_epoch"]
        out_records, report = convert_ocular_records(
            records,
            config=cfg,
            input_path=in_p,
            input_sha256=in_sha,
        )
        out_sha: str | None = None
        if out_p is not None:
            out_sha = write_external_gaze_jsonl(out_records, out_p)

        final_report = BridgeReport(
            schema_version=report.schema_version,
            contract_commit_ref=report.contract_commit_ref,
            status="ok",
            error_code=None,
            error_message=None,
            input_path=str(in_p),
            input_sha256=in_sha,
            output_path=None if out_p is None else str(out_p),
            output_sha256=out_sha,
            config=report.config,
            source_metadata=report.source_metadata,
            counts=report.counts,
            confidence_stats=report.confidence_stats,
            angle_bounds_stats=report.angle_bounds_stats,
            dropped_controls=report.dropped_controls,
            limitations=report.limitations,
        )
        if report_path is not None:
            _write_json_atomic(final_report.to_dict(), Path(report_path))
        return final_report

    except EyeBridgeError as exc:
        if report_path is not None:
            in_accepted = sum(1 for r in ok_records if r.gaze_observation_accepted)
            in_fix_dir = sum(1 for r in ok_records if is_explicit_fixation_directive(r))
            fail_counts = {
                "input_records_total": len(records),
                "input_ok_frames": len(ok_records),
                "input_rejected_stale_epoch_records": len(stale_records),
                "input_gaze_accepted_frames": in_accepted,
                "input_fixation_directive_frames": in_fix_dir,
                "input_occluded_iris_frames": sum(
                    1
                    for r in ok_records
                    if r.raw_left_iris_occluded or r.raw_right_iris_occluded
                ),
                "input_smeared_iris_frames": sum(
                    1
                    for r in ok_records
                    if r.raw_left_iris_smeared or r.raw_right_iris_smeared
                ),
                "emitted_frames_total": 0,
                "emitted_active_frames": 0,
                "emitted_renderable_frames": 0,
            }
            fail_report = _build_report(
                status="rejected",
                error_code=exc.error_code,
                error_message=str(exc),
                input_path=in_p,
                input_sha256=in_sha,
                output_path=None,
                output_sha256=None,
                cfg=cfg,
                ok_records=ok_records,
                stale_records=stale_records,
                out_records=(),
                counts=fail_counts,
                exceed_yaw_clip=0,
                exceed_pitch_clip=0,
                exceed_verg_clip=0,
            )
            _write_json_atomic(fail_report.to_dict(), Path(report_path))
        raise
