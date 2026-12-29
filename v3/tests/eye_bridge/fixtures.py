"""Self-contained e755b40 v3.ocular 25 Hz JSONL wire fixture builder for CPU tests.

Builds exact e755b40 ``OcularSample`` JSONL dicts (matching every top-level and nested key)
without importing ``v3.ocular`` internals, keeping eye_bridge tests isolated while other
workers edit producer/consumer modules concurrently.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Sequence

from v3.eye_bridge.contracts import (
    OCULAR_BASIS_REVISION,
    OCULAR_CADENCE_HZ_25,
    OCULAR_SAMPLE_RATE_HZ,
    OCULAR_SCHEMA_VERSION,
    OCULAR_TICK_48K_25HZ,
)

DEFAULT_IPD_M: float = 0.0640
DEFAULT_FIXATION_DIST_M: float = 0.85
DEFAULT_VERGENCE_RAD: float = 2.0 * math.atan((0.5 * DEFAULT_IPD_M) / DEFAULT_FIXATION_DIST_M)


def ocular_gaze_unit_vec(yaw_rad: float, pitch_rad: float) -> tuple[float, float, float]:
    cp = math.cos(pitch_rad)
    return (cp * math.sin(yaw_rad), -math.sin(pitch_rad), cp * math.cos(yaw_rad))


def _rot_6d(yaw_rad: float, pitch_rad: float) -> list[float]:
    cy, sy = math.cos(yaw_rad), math.sin(yaw_rad)
    cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
    return [cy, sy * sp, sy * cp, 0.0, cp, -sp]


def _unit_vec_to_angles(vx: float, vy: float, vz: float) -> tuple[float, float]:
    n = math.sqrt(vx * vx + vy * vy + vz * vz)
    ux, uy, uz = vx / n, vy / n, vz / n
    yaw = math.atan2(ux, uz)
    pitch = math.atan2(-uy, math.hypot(ux, uz))
    return yaw, pitch


def solve_ocular_binocular(
    version_yaw_rad: float,
    version_pitch_rad: float,
    vergence_rad: float,
    *,
    ipd_m: float = DEFAULT_IPD_M,
) -> dict[str, Any]:
    """Exact replica of e755b40 v3.ocular.geometry.solve_binocular_from_version_vergence."""
    vg = max(0.008, min(0.140, vergence_rad))
    dist_m = (0.5 * ipd_m) / math.tan(0.5 * vg)
    cx, cy, cz = ocular_gaze_unit_vec(version_yaw_rad, version_pitch_rad)
    fx, fy, fz = dist_m * cx, dist_m * cy, dist_m * cz

    half_ipd = 0.5 * ipd_m
    # Anatomical left sits at +ipd/2; anatomical right sits at -ipd/2
    lx, ly, lz = fx - half_ipd, fy, fz
    rx, ry, rz = fx + half_ipd, fy, fz
    ln = math.sqrt(lx * lx + ly * ly + lz * lz)
    rn = math.sqrt(rx * rx + ry * ry + rz * rz)
    ul = [lx / ln, ly / ln, lz / ln]
    ur = [rx / rn, ry / rn, rz / rn]

    l_yaw, l_pitch = _unit_vec_to_angles(*ul)
    r_yaw, r_pitch = _unit_vec_to_angles(*ur)
    realized_vg = max(0.0, r_yaw - l_yaw)
    return {
        "version_yaw_rad": version_yaw_rad,
        "version_pitch_rad": version_pitch_rad,
        "vergence_rad": realized_vg,
        "fixation_distance_m": dist_m,
        "fixation_point_head_m": [fx, fy, fz],
        "left_gaze_yaw_rad": l_yaw,
        "left_gaze_pitch_rad": l_pitch,
        "right_gaze_yaw_rad": r_yaw,
        "right_gaze_pitch_rad": r_pitch,
        "left_gaze_vec_head": ul,
        "right_gaze_vec_head": ur,
        "left_eye_rot_6d": _rot_6d(l_yaw, l_pitch),
        "right_eye_rot_6d": _rot_6d(r_yaw, r_pitch),
    }


def make_ocular_sample_dict(
    frame_index: int,
    *,
    sequence: int | None = None,
    yaw_deg: float = 0.0,
    pitch_deg: float = 0.0,
    vergence_deg: float | None = None,
    raw_yaw_deg: float | None = None,
    raw_pitch_deg: float | None = None,
    gaze_observation_accepted: bool = True,
    gaze_held_through_occlusion: bool = False,
    gaze_phase: str = "fixation",
    lid_phase: str = "open",
    closure_classification: str = "none",
    stall_corrected: bool = False,
    saccade_active: bool = False,
    left_lid_closure: float = 0.02,
    right_lid_closure: float = 0.02,
    left_iris_occluded: bool = False,
    right_iris_occluded: bool = False,
    left_iris_smeared: bool = False,
    right_iris_smeared: bool = False,
    left_open_iris_conf: float = 0.92,
    right_open_iris_conf: float = 0.92,
    left_lid_edge_conf: float = 1.0,
    right_lid_edge_conf: float = 1.0,
    tracking_confidence: float = 1.0,
    gaze_control_confidence: float | None = None,
    lid_control_confidence: float = 1.0,
    detected: bool = True,
    epoch: int = 0,
    epoch_transition: bool = False,
    outcome: str = "ok",
    discontinuity: bool = False,
    active_directive_id: str | None = None,
    directed_sustained_closure: bool = False,
    valid_samples_48k: int = OCULAR_TICK_48K_25HZ,
    cadence_hz: int = OCULAR_CADENCE_HZ_25,
    resample: dict[str, Any] | None = None,
    character_revision: str = "banana01-gemini-v1",
    run: str = "synth-ocular-run",
    session: str = "synth-ocular-session",
    trace_kind: str = "synthetic",
) -> dict[str, Any]:
    """Build one complete e755b40 OcularSample wire dict."""
    seq = frame_index if sequence is None else sequence
    first_s = frame_index * OCULAR_TICK_48K_25HZ
    end_s = (frame_index + 1) * OCULAR_TICK_48K_25HZ
    center_s = (first_s + end_s) // 2
    mono_ns = (seq * OCULAR_TICK_48K_25HZ * 1_000_000_000) // OCULAR_SAMPLE_RATE_HZ

    vg_rad = DEFAULT_VERGENCE_RAD if vergence_deg is None else math.radians(vergence_deg)
    sol = solve_ocular_binocular(math.radians(yaw_deg), math.radians(pitch_deg), vg_rad)

    if not detected:
        tracking_confidence = 0.0
        left_lid_edge_conf = 0.0
        right_lid_edge_conf = 0.0
        left_open_iris_conf = 0.0
        right_open_iris_conf = 0.0
        left_iris_occluded = True
        right_iris_occluded = True
        gaze_observation_accepted = False
        gaze_held_through_occlusion = True
        gaze_phase = "tracking_loss"
        lid_phase = "tracking_loss_hold"

    ry_deg = yaw_deg if raw_yaw_deg is None else raw_yaw_deg
    rp_deg = pitch_deg if raw_pitch_deg is None else raw_pitch_deg
    raw_l_yaw = None if left_iris_occluded else math.radians(ry_deg - 0.5 * math.degrees(vg_rad))
    raw_l_pitch = None if left_iris_occluded else math.radians(rp_deg)
    raw_r_yaw = None if right_iris_occluded else math.radians(ry_deg + 0.5 * math.degrees(vg_rad))
    raw_r_pitch = None if right_iris_occluded else math.radians(rp_deg)

    raw_vy = None if (raw_l_yaw is None or raw_r_yaw is None) else 0.5 * (raw_l_yaw + raw_r_yaw)
    raw_vp = None if (raw_l_pitch is None or raw_r_pitch is None) else 0.5 * (raw_l_pitch + raw_r_pitch)
    raw_vg = None if (raw_l_yaw is None or raw_r_yaw is None) else (raw_r_yaw - raw_l_yaw)

    l_open = 0.0 if (left_iris_occluded or left_iris_smeared) else left_open_iris_conf
    r_open = 0.0 if (right_iris_occluded or right_iris_smeared) else right_open_iris_conf
    l_occ_conf = 0.0 if not detected else (1.0 if left_iris_occluded else 0.0)
    r_occ_conf = 0.0 if not detected else (1.0 if right_iris_occluded else 0.0)

    if gaze_control_confidence is None:
        if gaze_observation_accepted:
            gaze_ctrl_c = max(l_open, r_open)
        else:
            gaze_ctrl_c = 0.88
    else:
        gaze_ctrl_c = gaze_control_confidence

    l_ap = None if (not detected or left_lid_edge_conf <= 0.0) else max(0.010, 0.105 - 0.090 * left_lid_closure)
    r_ap = None if (not detected or right_lid_edge_conf <= 0.0) else max(0.010, 0.105 - 0.090 * right_lid_closure)
    m_ap = None if (l_ap is None or r_ap is None) else 0.5 * (l_ap + r_ap)
    raw_l_cl = None if (not detected or left_lid_edge_conf <= 0.0) else left_lid_closure
    raw_r_cl = None if (not detected or right_lid_edge_conf <= 0.0) else right_lid_closure
    raw_m_cl = None if (raw_l_cl is None or raw_r_cl is None) else 0.5 * (raw_l_cl + raw_r_cl)

    return {
        "schema_version": OCULAR_SCHEMA_VERSION,
        "run": run,
        "session": session,
        "turn": "0",
        "epoch": epoch,
        "sequence": seq,
        "frame_index": frame_index,
        "cadence_hz": cadence_hz,
        "sample_rate_hz": OCULAR_SAMPLE_RATE_HZ,
        "first_sample_48k": first_s,
        "end_sample_48k": end_s,
        "center_sample_48k": center_s,
        "valid_samples_48k": valid_samples_48k,
        "group_index": frame_index // 28,
        "group_frame_offset": frame_index % 28,
        "is_group_boundary": frame_index > 0 and (frame_index % 28 == 0),
        "character_revision": character_revision,
        "basis_revision": OCULAR_BASIS_REVISION,
        "source_basis_revision": "flashhead-pro-synth",
        "trace_kind": trace_kind,
        "outcome": outcome,
        "discontinuity": discontinuity,
        "monotonic_ns": mono_ns,
        "head_pose_v3": None if not detected else {"yaw_deg": 0.0, "pitch_deg": 0.0, "roll_deg": 0.0},
        "confidence": {
            "tracking_confidence": tracking_confidence,
            "left_lid_edge_confidence": left_lid_edge_conf,
            "right_lid_edge_confidence": right_lid_edge_conf,
            "lid_edge_confidence": 0.5 * (left_lid_edge_conf + right_lid_edge_conf),
            "left_open_iris_confidence": l_open,
            "right_open_iris_confidence": r_open,
            "open_iris_confidence": 0.5 * (l_open + r_open),
            "left_occluded_iris_confidence": l_occ_conf,
            "right_occluded_iris_confidence": r_occ_conf,
            "occluded_iris_confidence": 0.5 * (l_occ_conf + r_occ_conf),
            "iris_texture_flicker": 0.0,
            "binocular_disconjugacy_rad": 0.0,
            "gaze_observation_accepted": gaze_observation_accepted,
            "lid_control_confidence": lid_control_confidence,
            "gaze_control_confidence": gaze_ctrl_c,
        },
        "raw": {
            "left_lid_closure": raw_l_cl,
            "right_lid_closure": raw_r_cl,
            "mean_lid_closure": raw_m_cl,
            "left_aperture_norm": l_ap,
            "right_aperture_norm": r_ap,
            "mean_aperture_norm": m_ap,
            "left_pupil_visible_fraction": 0.0 if left_iris_occluded else 1.0,
            "right_pupil_visible_fraction": 0.0 if right_iris_occluded else 1.0,
            "left_iris_occluded": left_iris_occluded,
            "right_iris_occluded": right_iris_occluded,
            "left_iris_smeared": left_iris_smeared,
            "right_iris_smeared": right_iris_smeared,
            "observed_lid_phase": "tracking_loss_hold" if not detected else (
                "closed" if max(left_lid_closure, right_lid_closure) >= 0.65 else "open"
            ),
            "expressive_closure_score": 0.0,
            "left_gaze_yaw_rad": raw_l_yaw,
            "left_gaze_pitch_rad": raw_l_pitch,
            "right_gaze_yaw_rad": raw_r_yaw,
            "right_gaze_pitch_rad": raw_r_pitch,
            "version_yaw_rad": raw_vy,
            "version_pitch_rad": raw_vp,
            "vergence_rad": raw_vg,
        },
        "corrected": {
            "left_lid_closure": left_lid_closure,
            "right_lid_closure": right_lid_closure,
            "left_lid_closure_vel_s": 0.0,
            "right_lid_closure_vel_s": 0.0,
            "left_upper_lid_gaze_coupled": left_lid_closure,
            "right_upper_lid_gaze_coupled": right_lid_closure,
            "lid_phase": lid_phase,
            "closure_classification": closure_classification,
            "closed_dwell_ms": 0.0,
            "stall_corrected": stall_corrected,
            "version_yaw_rad": sol["version_yaw_rad"],
            "version_pitch_rad": sol["version_pitch_rad"],
            "vergence_rad": sol["vergence_rad"],
            "version_yaw_vel_rad_s": 0.0,
            "version_pitch_vel_rad_s": 0.0,
            "vergence_vel_rad_s": 0.0,
            "left_gaze_yaw_rad": sol["left_gaze_yaw_rad"],
            "left_gaze_pitch_rad": sol["left_gaze_pitch_rad"],
            "right_gaze_yaw_rad": sol["right_gaze_yaw_rad"],
            "right_gaze_pitch_rad": sol["right_gaze_pitch_rad"],
            "left_gaze_vec_head": sol["left_gaze_vec_head"],
            "right_gaze_vec_head": sol["right_gaze_vec_head"],
            "fixation_point_head_m": sol["fixation_point_head_m"],
            "fixation_distance_m": sol["fixation_distance_m"],
            "left_eye_rot_6d": sol["left_eye_rot_6d"],
            "right_eye_rot_6d": sol["right_eye_rot_6d"],
            "gaze_phase": gaze_phase,
            "saccade_active": saccade_active,
            "gaze_held_through_occlusion": gaze_held_through_occlusion,
        },
        "active_directive_id": active_directive_id,
        "directed_sustained_closure": directed_sustained_closure,
        "epoch_transition": epoch_transition,
        "resample": resample,
    }


def write_jsonl_dicts(items: Sequence[dict[str, Any]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for item in items:
            fh.write(json.dumps(item, sort_keys=True, allow_nan=False) + "\n")
    return path
