"""Strict native ocular_25hz.jsonl loader, alignment validator, and trace-driven stall detector."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .contracts import (
    AlignmentError,
    EXPECTED_OCULAR_CADENCE_HZ,
    EXPECTED_OCULAR_SCHEMA_VERSION,
    HeadPoseDeg,
    NATIVE_TICK_48K,
    OcularFrameRecord,
    PRESENTATION_RATE_HZ,
    RecoveryConfig,
    STATUS_PROTECTED_DIRECTED,
    STATUS_PROTECTED_EXPRESSIVE,
    STATUS_RETAINED_UNAFFECTED,
    STATUS_RETAINED_UNFLAGGED_BLINK,
    StallSpanSpec,
    StallTargetFrame,
    TraceSchemaError,
    require_exact_int,
    require_finite,
)


def _reject_nonfinite(token: str) -> Any:
    raise TraceSchemaError(f"Non-finite JSON constant rejected: {token}")


def _opt_finite(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return require_finite(value, name)


def _require_unit(value: Any, name: str) -> float:
    v = require_finite(value, name)
    if v < 0.0 or v > 1.0:
        raise TraceSchemaError(f"{name} must be within [0.0, 1.0], got {v}")
    return v


def _opt_unit(value: Any, name: str) -> float | None:
    if value is None:
        return None
    return _require_unit(value, name)


def _require_bool(value: Any, name: str) -> bool:
    if not isinstance(value, bool):
        raise TraceSchemaError(f"{name} must be a bool, got {type(value).__name__}")
    return value


def _require_str(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TraceSchemaError(f"{name} must be a non-empty string")
    return value


def _require_mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TraceSchemaError(f"{name} must be a JSON object")
    return value


def _parse_record(obj: Any, line_number: int) -> OcularFrameRecord:
    d = _require_mapping(obj, f"line {line_number}")
    schema_v = require_exact_int(d.get("schema_version"), f"line {line_number}: schema_version")
    if schema_v != EXPECTED_OCULAR_SCHEMA_VERSION:
        raise TraceSchemaError(
            f"line {line_number}: unsupported schema_version={schema_v}, "
            f"expected {EXPECTED_OCULAR_SCHEMA_VERSION}"
        )

    cadence_hz = require_exact_int(d.get("cadence_hz"), f"line {line_number}: cadence_hz")
    if cadence_hz != EXPECTED_OCULAR_CADENCE_HZ:
        raise TraceSchemaError(
            f"line {line_number}: expected native cadence_hz={EXPECTED_OCULAR_CADENCE_HZ} "
            f"(got {cadence_hz}); resampled 30 Hz tracks are rejected"
        )
    if d.get("resample") is not None:
        raise TraceSchemaError(
            f"line {line_number}: resample must be null for native 25 Hz ocular trace"
        )
    sample_rate_hz = require_exact_int(
        d.get("sample_rate_hz"), f"line {line_number}: sample_rate_hz"
    )
    if sample_rate_hz != PRESENTATION_RATE_HZ:
        raise TraceSchemaError(
            f"line {line_number}: expected sample_rate_hz={PRESENTATION_RATE_HZ}, got {sample_rate_hz}"
        )

    outcome = _require_str(d.get("outcome"), f"line {line_number}: outcome")
    if outcome not in ("ok", "rejected_stale_epoch"):
        raise TraceSchemaError(f"line {line_number}: unsupported outcome {outcome!r}")

    frame_index = require_exact_int(
        d.get("frame_index"), f"line {line_number}: frame_index", non_negative=True
    )
    sequence = require_exact_int(
        d.get("sequence"), f"line {line_number}: sequence", non_negative=True
    )
    epoch = require_exact_int(d.get("epoch"), f"line {line_number}: epoch", non_negative=True)
    monotonic_ns = require_exact_int(
        d.get("monotonic_ns"), f"line {line_number}: monotonic_ns", non_negative=True
    )
    first_sample = require_exact_int(
        d.get("first_sample_48k"), f"line {line_number}: first_sample_48k", non_negative=True
    )
    end_sample = require_exact_int(
        d.get("end_sample_48k"), f"line {line_number}: end_sample_48k", non_negative=True
    )
    valid_samples = require_exact_int(
        d.get("valid_samples_48k"), f"line {line_number}: valid_samples_48k", non_negative=True
    )
    if end_sample <= first_sample or valid_samples > (end_sample - first_sample):
        raise TraceSchemaError(
            f"line {line_number}: invalid sample interval [{first_sample}, {end_sample}) "
            f"with valid_samples_48k={valid_samples}"
        )

    hp_raw = d.get("head_pose_v3")
    head_pose: HeadPoseDeg | None = None
    if hp_raw is not None:
        hpm = _require_mapping(hp_raw, f"line {line_number}: head_pose_v3")
        head_pose = HeadPoseDeg(
            yaw_deg=require_finite(hpm.get("yaw_deg"), f"line {line_number}: head_pose_v3.yaw_deg"),
            pitch_deg=require_finite(
                hpm.get("pitch_deg"), f"line {line_number}: head_pose_v3.pitch_deg"
            ),
            roll_deg=require_finite(
                hpm.get("roll_deg"), f"line {line_number}: head_pose_v3.roll_deg"
            ),
        )

    raw = _require_mapping(d.get("raw"), f"line {line_number}: raw")
    cor = _require_mapping(d.get("corrected"), f"line {line_number}: corrected")
    conf = _require_mapping(d.get("confidence"), f"line {line_number}: confidence")

    cor_l = _require_unit(cor.get("left_lid_closure"), f"line {line_number}: corrected.left_lid_closure")
    cor_r = _require_unit(cor.get("right_lid_closure"), f"line {line_number}: corrected.right_lid_closure")
    raw_l = _opt_unit(raw.get("left_lid_closure"), f"line {line_number}: raw.left_lid_closure")
    raw_r = _opt_unit(raw.get("right_lid_closure"), f"line {line_number}: raw.right_lid_closure")
    raw_m = _opt_unit(raw.get("mean_lid_closure"), f"line {line_number}: raw.mean_lid_closure")
    if raw_m is None and raw_l is not None and raw_r is not None:
        raw_m = 0.5 * (raw_l + raw_r)

    active_dir = d.get("active_directive_id")
    if active_dir is not None and not isinstance(active_dir, str):
        raise TraceSchemaError(f"line {line_number}: active_directive_id must be string or null")

    return OcularFrameRecord(
        line_number=line_number,
        frame_index=frame_index,
        sequence=sequence,
        epoch=epoch,
        monotonic_ns=monotonic_ns,
        first_sample_48k=first_sample,
        end_sample_48k=end_sample,
        valid_samples_48k=valid_samples,
        group_index=require_exact_int(
            d.get("group_index", 0), f"line {line_number}: group_index", non_negative=True
        ),
        group_frame_offset=require_exact_int(
            d.get("group_frame_offset", 0),
            f"line {line_number}: group_frame_offset",
            non_negative=True,
        ),
        is_group_boundary=_require_bool(
            d.get("is_group_boundary", False), f"line {line_number}: is_group_boundary"
        ),
        discontinuity=_require_bool(
            d.get("discontinuity", False), f"line {line_number}: discontinuity"
        ),
        outcome=outcome,
        run=_require_str(d.get("run"), f"line {line_number}: run"),
        session=_require_str(d.get("session"), f"line {line_number}: session"),
        character_revision=_require_str(
            d.get("character_revision"), f"line {line_number}: character_revision"
        ),
        trace_kind=_require_str(d.get("trace_kind"), f"line {line_number}: trace_kind"),
        head_pose=head_pose,
        raw_left_closure=raw_l,
        raw_right_closure=raw_r,
        raw_mean_closure=raw_m,
        raw_left_aperture_norm=_opt_finite(
            raw.get("left_aperture_norm"), f"line {line_number}: raw.left_aperture_norm"
        ),
        raw_right_aperture_norm=_opt_finite(
            raw.get("right_aperture_norm"), f"line {line_number}: raw.right_aperture_norm"
        ),
        raw_mean_aperture_norm=_opt_finite(
            raw.get("mean_aperture_norm"), f"line {line_number}: raw.mean_aperture_norm"
        ),
        raw_observed_lid_phase=_require_str(
            raw.get("observed_lid_phase"), f"line {line_number}: raw.observed_lid_phase"
        ),
        raw_expressive_closure_score=_require_unit(
            raw.get("expressive_closure_score", 0.0),
            f"line {line_number}: raw.expressive_closure_score",
        ),
        raw_left_iris_occluded=_require_bool(
            raw.get("left_iris_occluded"), f"line {line_number}: raw.left_iris_occluded"
        ),
        raw_right_iris_occluded=_require_bool(
            raw.get("right_iris_occluded"), f"line {line_number}: raw.right_iris_occluded"
        ),
        raw_left_iris_smeared=_require_bool(
            raw.get("left_iris_smeared"), f"line {line_number}: raw.left_iris_smeared"
        ),
        raw_right_iris_smeared=_require_bool(
            raw.get("right_iris_smeared"), f"line {line_number}: raw.right_iris_smeared"
        ),
        raw_version_yaw_rad=_opt_finite(
            raw.get("version_yaw_rad"), f"line {line_number}: raw.version_yaw_rad"
        ),
        raw_version_pitch_rad=_opt_finite(
            raw.get("version_pitch_rad"), f"line {line_number}: raw.version_pitch_rad"
        ),
        cor_left_closure=cor_l,
        cor_right_closure=cor_r,
        cor_mean_closure=0.5 * (cor_l + cor_r),
        cor_left_closure_vel_s=require_finite(
            cor.get("left_lid_closure_vel_s", 0.0),
            f"line {line_number}: corrected.left_lid_closure_vel_s",
        ),
        cor_right_closure_vel_s=require_finite(
            cor.get("right_lid_closure_vel_s", 0.0),
            f"line {line_number}: corrected.right_lid_closure_vel_s",
        ),
        cor_lid_phase=_require_str(
            cor.get("lid_phase"), f"line {line_number}: corrected.lid_phase"
        ),
        cor_closure_classification=_require_str(
            cor.get("closure_classification"),
            f"line {line_number}: corrected.closure_classification",
        ),
        cor_closed_dwell_ms=require_finite(
            cor.get("closed_dwell_ms", 0.0),
            f"line {line_number}: corrected.closed_dwell_ms",
        ),
        cor_stall_corrected=_require_bool(
            cor.get("stall_corrected"), f"line {line_number}: corrected.stall_corrected"
        ),
        cor_version_yaw_rad=require_finite(
            cor.get("version_yaw_rad"), f"line {line_number}: corrected.version_yaw_rad"
        ),
        cor_version_pitch_rad=require_finite(
            cor.get("version_pitch_rad"), f"line {line_number}: corrected.version_pitch_rad"
        ),
        cor_vergence_rad=require_finite(
            cor.get("vergence_rad"), f"line {line_number}: corrected.vergence_rad"
        ),
        cor_gaze_phase=_require_str(
            cor.get("gaze_phase"), f"line {line_number}: corrected.gaze_phase"
        ),
        cor_gaze_held_through_occlusion=_require_bool(
            cor.get("gaze_held_through_occlusion", False),
            f"line {line_number}: corrected.gaze_held_through_occlusion",
        ),
        tracking_confidence=_require_unit(
            conf.get("tracking_confidence"), f"line {line_number}: confidence.tracking_confidence"
        ),
        left_lid_edge_confidence=_require_unit(
            conf.get("left_lid_edge_confidence"),
            f"line {line_number}: confidence.left_lid_edge_confidence",
        ),
        right_lid_edge_confidence=_require_unit(
            conf.get("right_lid_edge_confidence"),
            f"line {line_number}: confidence.right_lid_edge_confidence",
        ),
        lid_edge_confidence=_require_unit(
            conf.get("lid_edge_confidence"), f"line {line_number}: confidence.lid_edge_confidence"
        ),
        left_open_iris_confidence=_require_unit(
            conf.get("left_open_iris_confidence"),
            f"line {line_number}: confidence.left_open_iris_confidence",
        ),
        right_open_iris_confidence=_require_unit(
            conf.get("right_open_iris_confidence"),
            f"line {line_number}: confidence.right_open_iris_confidence",
        ),
        open_iris_confidence=_require_unit(
            conf.get("open_iris_confidence"),
            f"line {line_number}: confidence.open_iris_confidence",
        ),
        iris_texture_flicker=require_finite(
            conf.get("iris_texture_flicker", 0.0),
            f"line {line_number}: confidence.iris_texture_flicker",
        ),
        binocular_disconjugacy_rad=require_finite(
            conf.get("binocular_disconjugacy_rad", 0.0),
            f"line {line_number}: confidence.binocular_disconjugacy_rad",
        ),
        gaze_observation_accepted=_require_bool(
            conf.get("gaze_observation_accepted"),
            f"line {line_number}: confidence.gaze_observation_accepted",
        ),
        lid_control_confidence=_require_unit(
            conf.get("lid_control_confidence"),
            f"line {line_number}: confidence.lid_control_confidence",
        ),
        gaze_control_confidence=_require_unit(
            conf.get("gaze_control_confidence"),
            f"line {line_number}: confidence.gaze_control_confidence",
        ),
        active_directive_id=active_dir,
        directed_sustained_closure=_require_bool(
            d.get("directed_sustained_closure", False),
            f"line {line_number}: directed_sustained_closure",
        ),
    )


@dataclass(frozen=True)
class LoadedOcularTrace:
    """Validated native 25 Hz ocular trace with stale-epoch records separated."""

    path: Path
    ok_records: tuple[OcularFrameRecord, ...]
    stale_epoch_count: int
    run: str
    session: str
    character_revision: str
    trace_kind: str

    @property
    def frame_count(self) -> int:
        return len(self.ok_records)


def load_ocular_trace(path: Path) -> LoadedOcularTrace:
    """Load and strictly validate a native 25 Hz ocular_25hz.jsonl file."""
    p = Path(path)
    if not p.is_file():
        raise TraceSchemaError(f"Ocular trace not found: {p}")

    raw_records: list[OcularFrameRecord] = []
    with p.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped, parse_constant=_reject_nonfinite)
            except TraceSchemaError:
                raise
            except json.JSONDecodeError as exc:
                raise TraceSchemaError(f"line {line_no}: malformed JSON: {exc}") from exc
            raw_records.append(_parse_record(obj, line_no))

    if not raw_records:
        raise TraceSchemaError(f"Ocular trace contains zero records: {p}")

    ok_records: list[OcularFrameRecord] = []
    stale_count = 0
    prev_seq: int | None = None
    prev_mono: int | None = None
    for rec in raw_records:
        if prev_seq is not None and rec.sequence <= prev_seq:
            raise AlignmentError(
                f"line {rec.line_number}: sequence must strictly increase ({rec.sequence} <= {prev_seq})"
            )
        if prev_mono is not None and rec.monotonic_ns < prev_mono:
            raise AlignmentError(
                f"line {rec.line_number}: monotonic_ns regressed ({rec.monotonic_ns} < {prev_mono})"
            )
        prev_seq = rec.sequence
        prev_mono = rec.monotonic_ns
        if rec.outcome == "ok":
            ok_records.append(rec)
        else:
            stale_count += 1

    if not ok_records:
        raise AlignmentError(
            f"Ocular trace has zero outcome=='ok' frames ({stale_count} stale-epoch records)"
        )

    first = ok_records[0]
    prev_epoch = first.epoch
    n_ok = len(ok_records)
    for expected_idx, rec in enumerate(ok_records):
        if rec.run != first.run:
            raise AlignmentError(
                f"frame {rec.frame_index}: mixed run identifiers ({rec.run!r} != {first.run!r})"
            )
        if rec.session != first.session:
            raise AlignmentError(
                f"frame {rec.frame_index}: mixed session identifiers ({rec.session!r} != {first.session!r})"
            )
        if rec.character_revision != first.character_revision:
            raise AlignmentError(
                f"frame {rec.frame_index}: mixed character_revision "
                f"({rec.character_revision!r} != {first.character_revision!r})"
            )
        if rec.trace_kind != first.trace_kind:
            raise AlignmentError(
                f"frame {rec.frame_index}: mixed trace_kind ({rec.trace_kind!r} != {first.trace_kind!r})"
            )
        if rec.epoch < prev_epoch:
            raise AlignmentError(
                f"frame {rec.frame_index}: epoch regressed ({rec.epoch} < {prev_epoch})"
            )
        prev_epoch = rec.epoch

        if rec.frame_index != expected_idx:
            raise AlignmentError(
                f"line {rec.line_number}: expected contiguous frame_index {expected_idx}, "
                f"got {rec.frame_index}"
            )
        exp_first = expected_idx * NATIVE_TICK_48K
        exp_end = (expected_idx + 1) * NATIVE_TICK_48K
        if rec.first_sample_48k != exp_first or rec.end_sample_48k != exp_end:
            raise AlignmentError(
                f"frame {expected_idx}: 48 kHz interval [{rec.first_sample_48k}, {rec.end_sample_48k}) "
                f"does not match native 25 Hz [{exp_first}, {exp_end})"
            )
        if expected_idx < n_ok - 1 and rec.valid_samples_48k != NATIVE_TICK_48K:
            raise AlignmentError(
                f"frame {expected_idx}: non-final frame valid_samples_48k={rec.valid_samples_48k} "
                f"!= {NATIVE_TICK_48K}"
            )

    return LoadedOcularTrace(
        path=p,
        ok_records=tuple(ok_records),
        stale_epoch_count=stale_count,
        run=first.run,
        session=first.session,
        character_revision=first.character_revision,
        trace_kind=first.trace_kind,
    )


def validate_run_json_alignment(
    trace: LoadedOcularTrace,
    run_json_path: Path,
    *,
    video_width: int | None = None,
    video_height: int | None = None,
) -> dict[str, Any]:
    """Cross-validate native ocular trace against a FlashHead Pro run.json manifest."""
    p = Path(run_json_path)
    if not p.is_file():
        raise AlignmentError(f"run.json not found: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"), parse_constant=_reject_nonfinite)
    except (json.JSONDecodeError, TraceSchemaError) as exc:
        raise AlignmentError(f"Malformed run.json {p}: {exc}") from exc
    if not isinstance(data, Mapping):
        raise AlignmentError(f"run.json must be a JSON object: {p}")

    if "run" in data and str(data["run"]) != trace.run:
        raise AlignmentError(
            f"run.json run={data['run']!r} disagrees with ocular trace run={trace.run!r}"
        )
    if "fps" in data:
        fps_val = require_exact_int(data["fps"], "run.json fps")
        if fps_val != EXPECTED_OCULAR_CADENCE_HZ:
            raise AlignmentError(
                f"run.json fps={fps_val} disagrees with native ocular cadence {EXPECTED_OCULAR_CADENCE_HZ}"
            )
    if "frames" in data:
        frames_val = require_exact_int(data["frames"], "run.json frames", non_negative=True)
        if frames_val != trace.frame_count:
            raise AlignmentError(
                f"run.json frames={frames_val} disagrees with ocular trace count={trace.frame_count}"
            )
    if "padded_samples" in data:
        padded = require_exact_int(data["padded_samples"], "run.json padded_samples", non_negative=True)
        expected_last_valid = NATIVE_TICK_48K - padded
        actual_last_valid = trace.ok_records[-1].valid_samples_48k
        if actual_last_valid != expected_last_valid:
            raise AlignmentError(
                f"Final frame valid_samples_48k={actual_last_valid} disagrees with "
                f"run.json padded_samples={padded} (expected {expected_last_valid})"
            )
    if "raster_size" in data and video_width is not None and video_height is not None:
        rsize = require_exact_int(data["raster_size"], "run.json raster_size", non_negative=True)
        if video_width != rsize or video_height != rsize:
            raise AlignmentError(
                f"Video dimensions {video_width}x{video_height} disagree with "
                f"run.json raster_size={rsize}"
            )
    return dict(data)


def validate_video_trace_alignment(
    trace: LoadedOcularTrace,
    *,
    video_frame_count: int,
    fps_num: int,
    fps_den: int,
    video_width: int,
    video_height: int,
    run_json_path: Path | None = None,
) -> dict[str, Any]:
    """Fail-closed alignment verification between video stream, ocular trace, and optional run.json."""
    if fps_den <= 0 or fps_num != EXPECTED_OCULAR_CADENCE_HZ * fps_den:
        raise AlignmentError(
            f"Video frame rate {fps_num}/{fps_den} does not match native ocular cadence "
            f"{EXPECTED_OCULAR_CADENCE_HZ}/1 Hz"
        )
    if video_frame_count != trace.frame_count:
        raise AlignmentError(
            f"Video decoded {video_frame_count} frames, but ocular trace has {trace.frame_count} ok frames"
        )
    run_meta: dict[str, Any] | None = None
    if run_json_path is not None:
        run_meta = validate_run_json_alignment(
            trace,
            run_json_path,
            video_width=video_width,
            video_height=video_height,
        )
    return {
        "aligned_ok": True,
        "frame_count": trace.frame_count,
        "fps_rational": f"{fps_num}/{fps_den}",
        "cadence_hz": EXPECTED_OCULAR_CADENCE_HZ,
        "sample_rate_hz": PRESENTATION_RATE_HZ,
        "native_tick_48k": NATIVE_TICK_48K,
        "run": trace.run,
        "session": trace.session,
        "character_revision": trace.character_revision,
        "trace_kind": trace.trace_kind,
        "stale_epoch_records_filtered": trace.stale_epoch_count,
        "run_json_validated": run_meta is not None,
    }


def is_directed_closure_frame(rec: OcularFrameRecord) -> bool:
    """True if this frame carries an explicit directed sustained closure that MUST be protected."""
    return (
        rec.directed_sustained_closure
        or rec.cor_closure_classification == "directed_sustained"
    )


def is_expressive_closure_frame(rec: OcularFrameRecord, cfg: RecoveryConfig) -> bool:
    """True if this frame carries an expressive closure that MUST be protected."""
    return (
        rec.cor_closure_classification == "observed_expressive"
        or rec.cor_lid_phase == "sustained_expressive"
        or rec.raw_expressive_closure_score >= cfg.expressive_protect_threshold
    )


def classify_non_stall_frame(rec: OcularFrameRecord, cfg: RecoveryConfig) -> str:
    """Assign exact protection/retention status to any frame not selected for stall recovery."""
    if is_directed_closure_frame(rec):
        return STATUS_PROTECTED_DIRECTED
    if is_expressive_closure_frame(rec, cfg):
        return STATUS_PROTECTED_EXPRESSIVE
    if (
        rec.cor_closure_classification == "spontaneous_blink"
        or rec.cor_lid_phase in ("closing", "closed", "reopening")
        or (rec.raw_mean_closure is not None and rec.raw_mean_closure >= 0.35)
    ):
        return STATUS_RETAINED_UNFLAGGED_BLINK
    return STATUS_RETAINED_UNAFFECTED


def _is_core_stall_candidate(rec: OcularFrameRecord, cfg: RecoveryConfig) -> bool:
    if is_directed_closure_frame(rec) or is_expressive_closure_frame(rec, cfg):
        return False
    if not rec.cor_stall_corrected:
        return False
    if rec.cor_closure_classification != "false_stall":
        return False
    if rec.raw_mean_closure is None:
        return False
    return (rec.raw_mean_closure - rec.cor_mean_closure) >= cfg.min_reopen_delta


def is_protected_or_new_blink_frame(rec: OcularFrameRecord, cfg: RecoveryConfig) -> bool:
    """True if frame belongs to a protected closure, stall, or new blink onset that must not be settled."""
    return (
        rec.cor_stall_corrected
        or is_directed_closure_frame(rec)
        or is_expressive_closure_frame(rec, cfg)
        or rec.cor_lid_phase != "open"
        or rec.cor_closure_classification != "none"
        or rec.raw_observed_lid_phase in ("closing", "closed")
        or rec.raw_mean_closure is None
    )


def _forward_reopening_drop(
    records: Sequence[OcularFrameRecord],
    fi: int,
    cfg: RecoveryConfig,
    *,
    horizon: int = 2,
) -> float:
    """Return max further closure decrease over the next ``horizon`` unprotected open frames."""
    cur_cl = records[fi].raw_mean_closure
    if cur_cl is None:
        return 0.0
    min_future = cur_cl
    n = len(records)
    for m in range(fi + 1, min(n, fi + 1 + horizon)):
        rm = records[m]
        if is_protected_or_new_blink_frame(rm, cfg):
            break
        assert rm.raw_mean_closure is not None
        # Stop lookahead immediately if lids begin closing again (new blink onset)
        if rm.raw_mean_closure > cur_cl + cfg.settle_reclose_abort_delta:
            break
        if rm.raw_mean_closure < min_future:
            min_future = rm.raw_mean_closure
    return max(0.0, float(cur_cl - min_future))


def is_stably_reopened_frame(
    records: Sequence[OcularFrameRecord],
    fi: int,
    cfg: RecoveryConfig,
) -> bool:
    """True when frame ``fi`` is a stable, naturally reopened frame after a blink/stall."""
    if fi < 0 or fi >= len(records):
        return False
    rec = records[fi]
    if is_protected_or_new_blink_frame(rec, cfg):
        return False
    assert rec.raw_mean_closure is not None
    if (
        rec.raw_observed_lid_phase != "open"
        or rec.raw_left_iris_occluded
        or rec.raw_right_iris_occluded
        or rec.raw_mean_closure > cfg.open_closure_max
    ):
        return False

    future_drop = _forward_reopening_drop(records, fi, cfg, horizon=2)
    if future_drop > cfg.settle_stable_closure_vel_max:
        return False

    both_smeared = rec.raw_left_iris_smeared and rec.raw_right_iris_smeared
    clean_open = (
        not rec.raw_left_iris_smeared
        and not rec.raw_right_iris_smeared
        and rec.gaze_observation_accepted
    )
    if rec.raw_mean_closure <= cfg.settle_stable_closure_max:
        return (not both_smeared) or rec.raw_mean_closure <= 0.03
    # Slightly hooded/relaxed open resting state that has fully plateaued cleanly
    return clean_open and future_drop <= 0.015


def _find_nearest_clean_open(
    records: Sequence[OcularFrameRecord],
    start_idx: int,
    step: int,
    max_search: int,
    cfg: RecoveryConfig,
    *,
    stop_on_blink: bool = False,
) -> int | None:
    idx = start_idx
    steps = 0
    while 0 <= idx < len(records) and steps < max_search:
        r = records[idx]
        if stop_on_blink and (
            is_directed_closure_frame(r)
            or is_expressive_closure_frame(r, cfg)
            or r.raw_observed_lid_phase in ("closing", "closed")
            or r.cor_closure_classification not in ("none", "false_stall")
        ):
            break
        if (
            not r.cor_stall_corrected
            and not is_directed_closure_frame(r)
            and not is_expressive_closure_frame(r, cfg)
            and r.raw_mean_closure is not None
            and r.raw_mean_closure <= cfg.open_closure_max
            and not r.raw_left_iris_occluded
            and not r.raw_right_iris_occluded
            and not r.raw_left_iris_smeared
            and not r.raw_right_iris_smeared
            and r.gaze_observation_accepted
        ):
            return idx
        idx += step
        steps += 1
    return None


def detect_stall_spans(
    records: Sequence[OcularFrameRecord],
    cfg: RecoveryConfig,
) -> tuple[list[StallSpanSpec], dict[int, str]]:
    """Detect contiguous false-stall spans purely from native ocular trace semantics.

    Returns ``(stall_spans, non_stall_status_by_frame)``. Never uses hardcoded frame indices,
    and strictly protects directed closures, expressive closures, and unflagged blinks.
    """
    core_flags = [_is_core_stall_candidate(rec, cfg) for rec in records]
    raw_spans: list[tuple[int, int]] = []
    idx = 0
    n = len(records)
    while idx < n:
        if not core_flags[idx]:
            idx += 1
            continue
        start = idx
        while idx + 1 < n and core_flags[idx + 1]:
            idx += 1
        raw_spans.append((start, idx))
        idx += 1

    stall_spans: list[StallSpanSpec] = []
    claimed_indices: set[int] = set()
    for stall_id, (core_start, core_end) in enumerate(raw_spans):
        frame_specs: list[StallTargetFrame] = []
        for fi in range(core_start, core_end + 1):
            rec = records[fi]
            assert rec.raw_mean_closure is not None
            gaze_grounded = (
                rec.gaze_control_confidence > 0.0 and rec.cor_gaze_phase != "tracking_loss"
            )
            frame_specs.append(
                StallTargetFrame(
                    frame_index=fi,
                    role="stall_core",
                    target_closure=rec.cor_mean_closure,
                    target_left_closure=rec.cor_left_closure,
                    target_right_closure=rec.cor_right_closure,
                    raw_closure=rec.raw_mean_closure,
                    target_lid_phase=rec.cor_lid_phase,
                    target_gaze_yaw_deg=math.degrees(rec.cor_version_yaw_rad),
                    target_gaze_pitch_deg=math.degrees(rec.cor_version_pitch_rad),
                    gaze_grounded=gaze_grounded,
                )
            )
            claimed_indices.add(fi)

        eff_end = core_end
        settle_indices: list[int] = []
        if cfg.settle_post_stall_reopening and cfg.max_post_stall_settle_frames > 0:
            prev_raw = records[core_end].raw_mean_closure
            assert prev_raw is not None
            min_raw_seen = prev_raw

            if cfg.adaptive_post_stall_settle:
                for offset in range(1, cfg.max_post_stall_settle_frames + 1):
                    fi = core_end + offset
                    if fi >= n or core_flags[fi] or fi in claimed_indices:
                        break
                    rec = records[fi]
                    if is_protected_or_new_blink_frame(rec, cfg):
                        break
                    assert rec.raw_mean_closure is not None
                    cur_raw = rec.raw_mean_closure

                    # Hard new-blink / re-closure guard: abort immediately if lids start closing
                    if (
                        cur_raw > prev_raw + cfg.settle_reclose_abort_delta
                        or cur_raw > min_raw_seen + cfg.settle_reclose_abort_delta
                    ):
                        break

                    # Allow crossing a tiny 1-frame micro-plateau (0 < delta <= abort_delta) ONLY
                    # when the very next frame is unprotected and clearly resumes the same reopening
                    if cur_raw > prev_raw:
                        if fi + 1 >= n or core_flags[fi + 1] or fi + 1 in claimed_indices:
                            break
                        next_rec = records[fi + 1]
                        if is_protected_or_new_blink_frame(next_rec, cfg):
                            break
                        assert next_rec.raw_mean_closure is not None
                        if next_rec.raw_mean_closure >= min_raw_seen - cfg.settle_plateau_lookahead_drop:
                            break

                    # Stop BEFORE the first stable naturally reopened frame
                    if is_stably_reopened_frame(records, fi, cfg):
                        break

                    settle_indices.append(fi)
                    claimed_indices.add(fi)
                    eff_end = fi
                    prev_raw = cur_raw
                    if cur_raw < min_raw_seen:
                        min_raw_seen = cur_raw
            else:
                # Legacy baseline v1 fixed reopening settle (reproducible via --legacy-post-stall-settle / --baseline-v1)
                for offset in range(1, cfg.max_post_stall_settle_frames + 1):
                    fi = core_end + offset
                    if fi >= n or core_flags[fi] or fi in claimed_indices:
                        break
                    rec = records[fi]
                    if (
                        rec.cor_stall_corrected
                        or is_directed_closure_frame(rec)
                        or is_expressive_closure_frame(rec, cfg)
                    ):
                        break
                    if (
                        rec.cor_lid_phase != "open"
                        or rec.cor_closure_classification != "none"
                        or rec.raw_observed_lid_phase != "reopening"
                    ):
                        break
                    if (
                        rec.raw_mean_closure is None
                        or rec.raw_mean_closure < cfg.post_stall_settle_min_raw_closure
                        or rec.raw_mean_closure >= prev_raw
                    ):
                        break
                    settle_indices.append(fi)
                    claimed_indices.add(fi)
                    eff_end = fi
                    prev_raw = rec.raw_mean_closure

        # Identify first stable naturally reopened return frame after eff_end
        ret_idx: int | None = None
        if eff_end + 1 < n:
            ret_rec = records[eff_end + 1]
            if (
                not is_protected_or_new_blink_frame(ret_rec, cfg)
                and not ret_rec.raw_left_iris_occluded
                and not ret_rec.raw_right_iris_occluded
            ):
                ret_idx = eff_end + 1

        if cfg.adaptive_post_stall_settle:
            if ret_idx is not None and is_stably_reopened_frame(records, ret_idx, cfg):
                post_open: int | None = ret_idx
            else:
                # Search forward for first stable reopened frame without jumping across a new blink
                post_open = None
                for probe in range(eff_end + 1, min(n, eff_end + 1 + 12)):
                    if is_protected_or_new_blink_frame(records[probe], cfg):
                        break
                    if is_stably_reopened_frame(records, probe, cfg):
                        post_open = probe
                        break
                if post_open is None:
                    post_open = _find_nearest_clean_open(
                        records, eff_end + 1, +1, 12, cfg, stop_on_blink=True
                    )
        else:
            post_open = _find_nearest_clean_open(records, eff_end + 1, +1, 12, cfg)

        # Build post_stall_settle target specs smoothly approaching the return frame without overshooting
        if settle_indices:
            start_cl = records[core_end].cor_mean_closure
            if (
                cfg.adaptive_post_stall_settle
                and ret_idx is not None
                and records[ret_idx].raw_mean_closure is not None
            ):
                end_cl = min(float(records[ret_idx].raw_mean_closure), cfg.open_closure_max)
            else:
                end_cl = min(start_cl, 0.04)

            n_set = len(settle_indices)
            prev_tgt = start_cl
            for k_set, fi in enumerate(settle_indices, start=1):
                rec = records[fi]
                assert rec.raw_mean_closure is not None
                if cfg.adaptive_post_stall_settle:
                    frac = float(k_set) / float(n_set + 1)
                    tgt_cl = start_cl + frac * (end_cl - start_cl)
                else:
                    tgt_cl = min(prev_tgt, 0.04)
                gaze_grounded = (
                    rec.gaze_control_confidence > 0.0 and rec.cor_gaze_phase != "tracking_loss"
                )
                frame_specs.append(
                    StallTargetFrame(
                        frame_index=fi,
                        role="post_stall_settle",
                        target_closure=tgt_cl,
                        target_left_closure=tgt_cl,
                        target_right_closure=tgt_cl,
                        raw_closure=rec.raw_mean_closure,
                        target_lid_phase="open",
                        target_gaze_yaw_deg=math.degrees(rec.cor_version_yaw_rad),
                        target_gaze_pitch_deg=math.degrees(rec.cor_version_pitch_rad),
                        gaze_grounded=gaze_grounded,
                    )
                )
                prev_tgt = tgt_cl

        pre_open = _find_nearest_clean_open(records, core_start - 1, -1, 20, cfg)
        stall_spans.append(
            StallSpanSpec(
                stall_id=stall_id,
                core_start=core_start,
                core_end=core_end,
                effective_start=core_start,
                effective_end=eff_end,
                frames=tuple(frame_specs),
                pre_blink_open_frame=pre_open,
                post_stall_open_frame=post_open,
                exit_return_frame=(
                    (ret_idx if ret_idx is not None else post_open)
                    if cfg.adaptive_post_stall_settle
                    else post_open
                ),
            )
        )

    non_stall_status: dict[int, str] = {}
    for rec in records:
        if rec.frame_index not in claimed_indices:
            non_stall_status[rec.frame_index] = classify_non_stall_frame(rec, cfg)

    return stall_spans, non_stall_status


def longest_near_closed_run_ms(
    closures: Sequence[float | None],
    *,
    threshold: float = 0.65,
    cadence_hz: int = EXPECTED_OCULAR_CADENCE_HZ,
) -> float:
    """Compute longest contiguous run (ms) with bilateral closure >= threshold."""
    best = 0
    cur = 0
    for c in closures:
        if c is not None and c >= threshold:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best) * (1000.0 / float(cadence_hz))
