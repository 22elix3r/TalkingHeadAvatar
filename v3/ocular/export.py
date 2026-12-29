"""Pro take metadata loading, R0-validated TraceEvent export, and summary diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from v3.eval.schema import (
    TraceEvent,
    validate_trace_events,
    write_jsonl as write_trace_jsonl,
)

from .contracts import (
    ClosureClassification,
    ControllerConfig,
    DEFAULT_CHARACTER_REVISION,
    DEFAULT_PRO_GROUP_FRAMES,
    GazePhase,
    LidPhase,
    NATIVE_FPS_25,
    NATIVE_TICK_48K,
    OCULAR_BASIS_REVISION,
    OCULAR_SCHEMA_VERSION,
    ObserverConfig,
    OcularContractError,
    OcularDirective,
    OcularObservation,
    OcularSample,
    PRESENTATION_RATE_HZ,
    RENDER_TICK_48K,
    write_ocular_jsonl,
)
from .controller import OcularController
from .observer import LandmarkDetector, observe_video_frames
from .resampler import resample_track_25_to_30


@dataclass(frozen=True)
class ProTakeMetadata:
    """Metadata discovered from a FlashHead Pro take directory (run.json + events.jsonl)."""

    video_path: Path
    run: str
    session: str
    character_revision: str
    source_basis_revision: str
    fps: int
    expected_frames: int | None
    padded_samples_48k: int
    group_frames: int
    chunk_starts: tuple[int, ...]
    voice: str | None = None
    seed: int | None = None
    audio_sha256: str | None = None


def load_pro_take_metadata(
    take_dir: Path | None = None,
    *,
    video_path: Path | None = None,
    run_json_path: Path | None = None,
    events_jsonl_path: Path | None = None,
    default_fps: int = NATIVE_FPS_25,
    default_group_frames: int = DEFAULT_PRO_GROUP_FRAMES,
) -> ProTakeMetadata:
    """Resolve FlashHead Pro take video and metadata without modifying the take directory."""
    if take_dir is not None:
        take_dir = Path(take_dir)
        video_path = video_path or (take_dir / "take.mp4")
        if run_json_path is None and (take_dir / "run.json").is_file():
            run_json_path = take_dir / "run.json"
        if events_jsonl_path is None and (take_dir / "events.jsonl").is_file():
            events_jsonl_path = take_dir / "events.jsonl"
    if video_path is None:
        raise OcularContractError("Either take_dir or video_path must be provided")

    run_id = f"ocular-{video_path.stem}"
    session = "flashhead-pro-ocular"
    char_rev = DEFAULT_CHARACTER_REVISION
    src_basis = "unknown-video-source"
    fps = default_fps
    expected_frames: int | None = None
    padded_samples = 0
    chunk_starts: list[int] = []
    voice: str | None = None
    seed: int | None = None
    audio_sha: str | None = None

    if run_json_path is not None and Path(run_json_path).is_file():
        info = json.loads(Path(run_json_path).read_text(encoding="utf-8"))
        run_id = str(info.get("run", run_id))
        fps = int(info.get("fps", fps))
        if info.get("frames") is not None:
            expected_frames = int(info["frames"])
        padded_samples = int(info.get("padded_samples", 0))
        voice = info.get("voice")
        seed = None if info.get("seed") is None else int(info["seed"])
        audio_sha = info.get("audio_sha256")
        chunks = info.get("chunks") or []
        chunk_starts = [int(c["first"]) for c in chunks if "first" in c]
        if info.get("model") and info.get("src"):
            src_basis = f"flashhead-pro-{str(info['src'])[:12]}"

    if events_jsonl_path is not None and Path(events_jsonl_path).is_file():
        with Path(events_jsonl_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                first_ev = json.loads(stripped)
                session = str(first_ev.get("session", session))
                char_rev = str(first_ev.get("character_revision", char_rev))
                src_basis = str(first_ev.get("basis_revision", src_basis))
                break

    return ProTakeMetadata(
        video_path=Path(video_path),
        run=run_id,
        session=session,
        character_revision=char_rev,
        source_basis_revision=src_basis,
        fps=fps,
        expected_frames=expected_frames,
        padded_samples_48k=padded_samples,
        group_frames=default_group_frames,
        chunk_starts=tuple(sorted(set(chunk_starts))),
        voice=voice,
        seed=seed,
        audio_sha256=audio_sha,
    )


def load_directives_json(
    path: Path,
) -> tuple[list[OcularDirective], list[tuple[int, int]]]:
    """Load directives and optional speech-cancellation schedule from a JSON file.

    Accepted formats:
      - A JSON list of ``OcularDirective`` dicts.
      - A JSON object ``{"directives": [...], "cancellations": [{"cutoff_sample_48k": ..., "new_epoch": ...}]}``.
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    directives_raw: Sequence[Mapping[str, Any]]
    cancels_raw: Sequence[Mapping[str, Any]] = ()
    if isinstance(raw, list):
        directives_raw = raw
    elif isinstance(raw, Mapping):
        directives_raw = raw.get("directives", ())
        cancels_raw = raw.get("cancellations", ())
    else:
        raise OcularContractError("Directives JSON must be a list or an object with 'directives'")

    directives = [OcularDirective.from_dict(d) for d in directives_raw]
    cancellations = [
        (int(c["cutoff_sample_48k"]), int(c["new_epoch"])) for c in cancels_raw
    ]
    return directives, cancellations


def ocular_samples_to_r0_events(samples: Sequence[OcularSample]) -> list[TraceEvent]:
    """Convert ``OcularSample`` records into R0-validated canonical ``TraceEvent`` pose events."""
    events: list[TraceEvent] = []
    seq = 0
    last_mono = 0
    for s in samples:
        mono = max(last_mono, s.monotonic_ns)
        # Emit an explicit cancel.commit marker on epoch advance so R0 schema enforces fencing
        if s.epoch_transition and s.outcome == "ok":
            events.append(
                TraceEvent(
                    run=s.run,
                    session=s.session,
                    turn=s.turn,
                    epoch=s.epoch,
                    sequence=seq,
                    event="cancel.commit",
                    clock_id="ocular_48k",
                    monotonic_ns=mono,
                    trace_kind=s.trace_kind,
                    outcome="cancelled",
                    metadata={
                        "cutoff_sample_48k": s.first_sample_48k,
                        "cadence_hz": s.cadence_hz,
                    },
                )
            )
            seq += 1

        if s.discontinuity and s.outcome == "ok":
            events.append(
                TraceEvent(
                    run=s.run,
                    session=s.session,
                    turn=s.turn,
                    epoch=s.epoch,
                    sequence=seq,
                    event="discontinuity",
                    clock_id="ocular_48k",
                    monotonic_ns=mono,
                    trace_kind=s.trace_kind,
                    outcome="discontinuity",
                    first_sample=s.first_sample_48k,
                    end_sample=s.end_sample_48k,
                    sample_rate=s.sample_rate_hz,
                    valid_samples=0,
                    kind="discontinuity",
                )
            )
            seq += 1

        src_start = s.resample.source_sample_start_48k if s.resample is not None else None
        src_end = s.resample.source_sample_end_48k if s.resample is not None else None
        src_rate = s.resample.source_rate_hz if s.resample is not None else None

        events.append(
            TraceEvent(
                run=s.run,
                session=s.session,
                turn=s.turn,
                epoch=s.epoch,
                sequence=seq,
                event="pose.ocular",
                clock_id="ocular_48k",
                monotonic_ns=mono,
                trace_kind=s.trace_kind,
                outcome=s.outcome,
                first_sample=s.first_sample_48k,
                end_sample=s.end_sample_48k,
                sample_rate=s.sample_rate_hz,
                valid_samples=s.valid_samples_48k,
                kind="pose",
                source_sample_start=src_start,
                source_sample_end=src_end,
                source_rate_hz=src_rate,
                media_pts=s.first_sample_48k,
                frame_id=s.frame_index,
                character_revision=s.character_revision,
                basis_revision=s.basis_revision,
                metadata={
                    "cadence_hz": s.cadence_hz,
                    "group_index": s.group_index,
                    "is_group_boundary": s.is_group_boundary,
                    "lid_phase": s.corrected.lid_phase.value,
                    "closure_classification": s.corrected.closure_classification.value,
                    "gaze_phase": s.corrected.gaze_phase.value,
                    "left_lid_closure": round(s.corrected.left_lid_closure, 5),
                    "right_lid_closure": round(s.corrected.right_lid_closure, 5),
                    "version_yaw_deg": round(math.degrees(s.corrected.version_yaw_rad), 4),
                    "version_pitch_deg": round(math.degrees(s.corrected.version_pitch_rad), 4),
                    "vergence_deg": round(math.degrees(s.corrected.vergence_rad), 4),
                    "open_iris_confidence": round(s.confidence.open_iris_confidence, 4),
                    "occluded_iris_confidence": round(s.confidence.occluded_iris_confidence, 4),
                    "lid_edge_confidence": round(s.confidence.lid_edge_confidence, 4),
                    "gaze_observation_accepted": s.confidence.gaze_observation_accepted,
                    "stall_corrected": s.corrected.stall_corrected,
                },
            )
        )
        seq += 1
        last_mono = mono
    return events


def _longest_run_ms(flags: Sequence[bool], step_ms: float) -> float:
    best = 0
    cur = 0
    for f in flags:
        if f:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best * step_ms


def build_ocular_summary(
    samples_25hz: Sequence[OcularSample],
    samples_30hz: Sequence[OcularSample],
    *,
    landmarker_path: str | None = None,
    landmarker_sha256: str | None = None,
    source_video: str | None = None,
    r0_validation_25hz_ok: bool = True,
    r0_validation_30hz_ok: bool = True,
    near_closed_aperture_norm: float = 0.045,
    near_closed_closure: float = 0.65,
) -> dict[str, Any]:
    """Compute raw-vs-corrected diagnostic summary suitable for parent verification."""
    ok_25 = [s for s in samples_25hz if s.outcome == "ok"]
    rejected_25 = [s for s in samples_25hz if s.outcome == "rejected_stale_epoch"]
    step_25_ms = 1000.0 / NATIVE_FPS_25

    raw_near_flags = [
        (
            (s.raw.mean_aperture_norm is not None and s.raw.mean_aperture_norm < near_closed_aperture_norm)
            or (s.raw.mean_lid_closure is not None and s.raw.mean_lid_closure >= near_closed_closure)
        )
        for s in ok_25
    ]
    corr_near_flags = [
        0.5 * (s.corrected.left_lid_closure + s.corrected.right_lid_closure) >= near_closed_closure
        for s in ok_25
    ]
    corr_spont_flags = [
        corr_near_flags[i]
        and ok_25[i].corrected.closure_classification
        in (ClosureClassification.SPONTANEOUS_BLINK, ClosureClassification.FALSE_STALL)
        for i in range(len(ok_25))
    ]
    corr_expr_flags = [
        corr_near_flags[i]
        and ok_25[i].corrected.closure_classification
        in (ClosureClassification.OBSERVED_EXPRESSIVE, ClosureClassification.DIRECTED_SUSTAINED)
        for i in range(len(ok_25))
    ]

    # Count distinct stall events (transitions into STALL_RECOVERY)
    stall_events = 0
    for i, s in enumerate(ok_25):
        if s.corrected.lid_phase == LidPhase.STALL_RECOVERY and (
            i == 0 or ok_25[i - 1].corrected.lid_phase != LidPhase.STALL_RECOVERY
        ):
            stall_events += 1

    # Count distinct saccades
    saccade_count = 0
    for i, s in enumerate(ok_25):
        if s.corrected.saccade_active and (i == 0 or not ok_25[i - 1].corrected.saccade_active):
            saccade_count += 1

    # Measure maximum fixation drift while occluded (without an active saccade)
    max_occ_drift_deg = 0.0
    occ_anchor: tuple[float, float] | None = None
    for s in ok_25:
        if s.corrected.gaze_phase == GazePhase.OCCLUDED_HOLD and not s.corrected.saccade_active:
            cur = (s.corrected.version_yaw_rad, s.corrected.version_pitch_rad)
            if occ_anchor is None:
                occ_anchor = cur
            else:
                drift = math.degrees(
                    math.hypot(cur[0] - occ_anchor[0], cur[1] - occ_anchor[1])
                )
                if drift > max_occ_drift_deg:
                    max_occ_drift_deg = drift
        else:
            occ_anchor = None

    peak_gaze_vel_deg_s = max(
        (
            math.degrees(
                math.hypot(
                    s.corrected.version_yaw_vel_rad_s, s.corrected.version_pitch_vel_rad_s
                )
            )
            for s in ok_25
        ),
        default=0.0,
    )
    vergences_deg = [math.degrees(s.corrected.vergence_rad) for s in ok_25]
    gaze_ctrl_confs = [s.confidence.gaze_control_confidence for s in ok_25]
    max_disconj_deg = max(
        (math.degrees(s.confidence.binocular_disconjugacy_rad) for s in ok_25),
        default=0.0,
    )
    total_valid_48k = sum(s.valid_samples_48k for s in ok_25)

    group_boundary_anomalies = sum(
        1
        for s in ok_25
        if s.is_group_boundary
        and (
            s.raw.left_iris_smeared
            or s.raw.right_iris_smeared
            or s.confidence.iris_texture_flicker > 2.0
            or not s.confidence.gaze_observation_accepted
        )
    )

    first_ok = ok_25[0] if ok_25 else (samples_25hz[0] if samples_25hz else None)

    return {
        "schema_version": OCULAR_SCHEMA_VERSION,
        "basis_revision": OCULAR_BASIS_REVISION,
        "character_revision": first_ok.character_revision if first_ok else DEFAULT_CHARACTER_REVISION,
        "source_basis_revision": first_ok.source_basis_revision if first_ok else "unknown",
        "trace_kind": first_ok.trace_kind if first_ok else "synthetic",
        "run": first_ok.run if first_ok else "empty",
        "session": first_ok.session if first_ok else "empty",
        "source_video": source_video,
        "landmarker_path": landmarker_path,
        "landmarker_sha256": landmarker_sha256,
        "clock": {
            "presentation_rate_hz": PRESENTATION_RATE_HZ,
            "native_fps": NATIVE_FPS_25,
            "native_tick_48k": NATIVE_TICK_48K,
            "render_fps": 30,
            "render_tick_48k": RENDER_TICK_48K,
            "total_valid_samples_48k": total_valid_48k,
            "duration_s": round(total_valid_48k / float(PRESENTATION_RATE_HZ), 6),
        },
        "counts": {
            "frames_25hz_total": len(samples_25hz),
            "frames_25hz_accepted": len(ok_25),
            "frames_25hz_rejected_stale_epoch": len(rejected_25),
            "frames_30hz": len(samples_30hz),
            "epoch_transitions": sum(1 for s in ok_25 if s.epoch_transition),
            "tracking_loss_frames_25hz": sum(
                1 for s in ok_25 if s.corrected.lid_phase == LidPhase.TRACKING_LOSS_HOLD
            ),
        },
        "eyelids_raw_vs_corrected": {
            "raw_near_closed_frames_25hz": sum(raw_near_flags),
            "corrected_near_closed_frames_25hz": sum(corr_near_flags),
            "raw_longest_near_closed_run_ms": round(_longest_run_ms(raw_near_flags, step_25_ms), 2),
            "corrected_longest_spontaneous_near_closed_run_ms": round(
                _longest_run_ms(corr_spont_flags, step_25_ms), 2
            ),
            "corrected_longest_expressive_or_directed_run_ms": round(
                _longest_run_ms(corr_expr_flags, step_25_ms), 2
            ),
            "false_stall_events": stall_events,
            "stall_corrected_frames_25hz": sum(1 for s in ok_25 if s.corrected.stall_corrected),
            "expressive_closure_frames_25hz": sum(
                1
                for s in ok_25
                if s.corrected.closure_classification == ClosureClassification.OBSERVED_EXPRESSIVE
            ),
            "directed_sustained_closure_frames_25hz": sum(
                1 for s in ok_25 if s.directed_sustained_closure
            ),
        },
        "gaze_and_iris": {
            "occluded_iris_frames_25hz": sum(
                1 for s in ok_25 if (s.raw.left_iris_occluded or s.raw.right_iris_occluded)
            ),
            "smeared_iris_frames_25hz": sum(
                1 for s in ok_25 if (s.raw.left_iris_smeared or s.raw.right_iris_smeared)
            ),
            "gaze_observations_accepted_25hz": sum(
                1 for s in ok_25 if s.confidence.gaze_observation_accepted
            ),
            "gaze_observations_rejected_25hz": sum(
                1 for s in ok_25 if not s.confidence.gaze_observation_accepted
            ),
            "uninitialized_gaze_frames_25hz": sum(
                1
                for s in ok_25
                if (
                    not s.confidence.gaze_observation_accepted
                    and s.confidence.gaze_control_confidence == 0.0
                )
            ),
            "mean_gaze_control_confidence": (
                round(sum(gaze_ctrl_confs) / len(gaze_ctrl_confs), 4)
                if gaze_ctrl_confs
                else 0.0
            ),
            "max_binocular_disconjugacy_deg": round(max_disconj_deg, 4),
            "group_boundary_anomalies_25hz": group_boundary_anomalies,
            "saccade_count": saccade_count,
            "peak_corrected_gaze_vel_deg_s": round(peak_gaze_vel_deg_s, 3),
            "max_gaze_drift_during_occlusion_deg": round(max_occ_drift_deg, 4),
            "vergence_min_deg": round(min(vergences_deg), 4) if vergences_deg else None,
            "vergence_max_deg": round(max(vergences_deg), 4) if vergences_deg else None,
        },
        "r0_validation": {
            "events_25hz_ok": r0_validation_25hz_ok,
            "events_30hz_ok": r0_validation_30hz_ok,
        },
        "limitations": [
            "Outputs typed ocular control tracks only; performs no pixel synthesis or 3D rendering.",
            "Head-local gaze inversion assumes spherical eyeball geometry and canonical inter-canthus scale.",
            "Unsupervised causal binocular calibration corrects gaze-invariant symmetric lateral (vergence) and antisymmetric vertical origin biases under a nominal conversational distance prior; absolute common vertical/horizontal gaze zeroing requires explicit neutral-target calibration.",
            "Offline take export does not prove live end-to-end latency, browser playout, or visual quality.",
        ],
    }


def export_ocular_bundle(
    observations: Sequence[OcularObservation],
    out_dir: Path,
    *,
    run: str = "ocular-export",
    session: str = "ocular-session",
    character_revision: str = DEFAULT_CHARACTER_REVISION,
    source_basis_revision: str = "unknown-source",
    trace_kind: str = "synthetic",
    controller_config: ControllerConfig | None = None,
    directives: Sequence[OcularDirective] = (),
    cancellations: Sequence[tuple[int, int]] = (),
    source_video: str | None = None,
    landmarker_path: str | None = None,
    landmarker_sha256: str | None = None,
    total_valid_samples_48k: int | None = None,
) -> dict[str, Any]:
    """Run the streaming binocular controller, resample 25->30 Hz, validate R0 events, and write outputs."""
    cfg = controller_config or ControllerConfig()
    controller = OcularController(
        config=cfg,
        run=run,
        session=session,
        character_revision=character_revision,
        source_basis_revision=source_basis_revision,
        trace_kind=trace_kind,
        cadence_hz=NATIVE_FPS_25,
    )
    samples_25 = controller.process_sequence(
        observations,
        directives=directives,
        cancellations=cancellations,
    )
    samples_30 = resample_track_25_to_30(
        samples_25,
        geometry=cfg.geometry,
        upper_lid_gaze_pitch_gain=cfg.upper_lid_gaze_pitch_gain,
        total_valid_samples_48k=total_valid_samples_48k,
    )

    events_25 = ocular_samples_to_r0_events(samples_25)
    events_30 = ocular_samples_to_r0_events(samples_30)

    val_25 = validate_trace_events(
        events_25,
        expected_character_revision=character_revision,
        expected_basis_revision=OCULAR_BASIS_REVISION,
        video_cadence_samples=NATIVE_TICK_48K,
    )
    if not val_25.ok:
        raise OcularContractError(f"25 Hz R0 trace validation failed: {val_25.issues[:3]}")

    val_30 = validate_trace_events(
        events_30,
        expected_character_revision=character_revision,
        expected_basis_revision=OCULAR_BASIS_REVISION,
        video_cadence_samples=RENDER_TICK_48K,
    )
    if not val_30.ok:
        raise OcularContractError(f"30 Hz R0 trace validation failed: {val_30.issues[:3]}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    write_ocular_jsonl(samples_25, out_path / "ocular_25hz.jsonl")
    write_ocular_jsonl(samples_30, out_path / "ocular_30hz.jsonl")
    write_trace_jsonl(events_25, out_path / "events_25hz.jsonl")
    write_trace_jsonl(events_30, out_path / "events_30hz.jsonl")

    summary = build_ocular_summary(
        samples_25,
        samples_30,
        landmarker_path=landmarker_path,
        landmarker_sha256=landmarker_sha256,
        source_video=source_video,
        r0_validation_25hz_ok=val_25.ok,
        r0_validation_30hz_ok=val_30.ok,
        near_closed_closure=cfg.near_closed_closure,
    )
    (out_path / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def export_pro_take(
    meta: ProTakeMetadata,
    detector: LandmarkDetector,
    out_dir: Path,
    *,
    observer_config: ObserverConfig | None = None,
    controller_config: ControllerConfig | None = None,
    directives: Sequence[OcularDirective] = (),
    cancellations: Sequence[tuple[int, int]] = (),
    trace_kind: str = "measured",
    landmarker_path: str | None = None,
) -> dict[str, Any]:
    """Extract raw landmarks on CPU from an existing Pro take and export corrected 25/30 Hz tracks."""
    observations = observe_video_frames(
        meta.video_path,
        detector,
        fps=meta.fps,
        group_frames=meta.group_frames,
        padded_samples_48k=meta.padded_samples_48k,
        config=observer_config,
        chunk_starts=set(meta.chunk_starts) if meta.chunk_starts else None,
    )
    if meta.expected_frames is not None and len(observations) != meta.expected_frames:
        raise OcularContractError(
            f"Decoded {len(observations)} frames from {meta.video_path}, expected {meta.expected_frames}"
        )
    tick = PRESENTATION_RATE_HZ // meta.fps
    total_valid = len(observations) * tick - meta.padded_samples_48k
    return export_ocular_bundle(
        observations,
        out_dir,
        run=meta.run,
        session=meta.session,
        character_revision=meta.character_revision,
        source_basis_revision=meta.source_basis_revision,
        trace_kind=trace_kind,
        controller_config=controller_config,
        directives=directives,
        cancellations=cancellations,
        source_video=str(meta.video_path),
        landmarker_path=landmarker_path,
        landmarker_sha256=detector.model_sha256,
        total_valid_samples_48k=total_valid,
    )
