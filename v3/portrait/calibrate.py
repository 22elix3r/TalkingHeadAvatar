"""Deterministic pose bench and regularized least-squares control calibration for V3 R1."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

import cv2
import numpy as np
import torch

from .contracts import (
    ALL_CONTROL_NAMES,
    CalibrationPack,
    ControlState,
    EVIDENCE_FIXTURE_ANALYTIC,
    EVIDENCE_FIXTURE_REAL_WEIGHTS,
    OBSERVATION_CHANNELS,
    ORAL_OBS_INDICES,
    PoseBounds,
    UPPER_OBS_INDICES,
    compute_basis_revision,
    load_manifest,
    pose_bounds_from_manifest,
    run_preflight,
)
from .liveportrait_model import load_liveportrait_human_bundle
from .render import (
    AnalyticFixtureRenderer,
    CharacterSourcePack,
    LivePortraitRenderer,
    ROIAnchors,
    build_synthetic_fixture_pack,
)


class AnatomicalObserver(Protocol):
    kind: str

    def observe(self, frame_512: np.ndarray, ref_512: np.ndarray) -> np.ndarray:
        """Return 16-channel anatomical displacement vector relative to `ref_512`."""
        ...


class DenseFlowRegionObserver:
    """InsightFace-free optical-flow + ROI intensity observer over a 512x512 face crop."""

    kind = "dense_optical_flow_roi"

    def __init__(self, anchors: ROIAnchors | None = None) -> None:
        self.anchors = anchors or ROIAnchors()

    @staticmethod
    def _gray(img: np.ndarray) -> np.ndarray:
        return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _roi_mean(arr: np.ndarray, cx: float, cy: float, rx: int, ry: int) -> float:
        h, w = arr.shape[:2]
        x0 = max(0, int(round(cx)) - rx)
        x1 = min(w, int(round(cx)) + rx + 1)
        y0 = max(0, int(round(cy)) - ry)
        y1 = min(h, int(round(cy)) + ry + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0
        return float(np.mean(arr[y0:y1, x0:x1]))

    @staticmethod
    def _dark_centroid_shift(
        img_g: np.ndarray, ref_g: np.ndarray, cx: float, cy: float, rx: int, ry: int
    ) -> tuple[float, float]:
        h, w = img_g.shape[:2]
        x0, x1 = max(0, int(round(cx)) - rx), min(w, int(round(cx)) + rx + 1)
        y0, y1 = max(0, int(round(cy)) - ry), min(h, int(round(cy)) + ry + 1)
        if x1 <= x0 or y1 <= y0:
            return 0.0, 0.0
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

        def centroid(patch: np.ndarray) -> tuple[float, float]:
            p = patch.astype(np.float32)
            # Invert brightness so dark pupils / dark oral cavities get highest weight
            inv = np.clip(float(np.percentile(p, 75)) - p, 0.0, 255.0) ** 2
            s = float(inv.sum())
            if s < 1e-3:
                return float(cx), float(cy)
            return float((inv * xx).sum() / s), float((inv * yy).sum() / s)

        ix, iy = centroid(img_g[y0:y1, x0:x1])
        rx_c, ry_c = centroid(ref_g[y0:y1, x0:x1])
        return ix - rx_c, iy - ry_c

    def observe(self, frame_512: np.ndarray, ref_512: np.ndarray) -> np.ndarray:
        ref_g = self._gray(ref_512)
        frm_g = self._gray(frame_512)
        flow = cv2.calcOpticalFlowFarneback(
            ref_g,
            frm_g,
            None,
            pyr_scale=0.5,
            levels=3,
            winsize=15,
            iterations=3,
            poly_n=5,
            poly_sigma=1.1,
            flags=0,
        )
        fx = flow[:, :, 0]
        fy = flow[:, :, 1]
        a = self.anchors

        # Eyelid apertures: lower lid moving down (+fy) minus upper lid moving down (+fy) => opening positive
        l_up = self._roi_mean(fy, a.left_eye[0], a.left_eye[1] - 10, 18, 7)
        l_lo = self._roi_mean(fy, a.left_eye[0], a.left_eye[1] + 10, 18, 7)
        r_up = self._roi_mean(fy, a.right_eye[0], a.right_eye[1] - 10, 18, 7)
        r_lo = self._roi_mean(fy, a.right_eye[0], a.right_eye[1] + 10, 18, 7)
        l_eye_ap = (l_lo - l_up)
        r_eye_ap = (r_lo - r_up)

        # Pupil shifts combine optical flow and dark-iris centroid shift
        lp_dx, lp_dy = self._dark_centroid_shift(frm_g, ref_g, a.left_eye[0], a.left_eye[1], 18, 12)
        rp_dx, rp_dy = self._dark_centroid_shift(frm_g, ref_g, a.right_eye[0], a.right_eye[1], 18, 12)
        l_pup_x = 0.5 * self._roi_mean(fx, a.left_eye[0], a.left_eye[1], 14, 10) + 0.5 * lp_dx
        l_pup_y = 0.5 * self._roi_mean(fy, a.left_eye[0], a.left_eye[1], 14, 10) + 0.5 * lp_dy
        r_pup_x = 0.5 * self._roi_mean(fx, a.right_eye[0], a.right_eye[1], 14, 10) + 0.5 * rp_dx
        r_pup_y = 0.5 * self._roi_mean(fy, a.right_eye[0], a.right_eye[1], 14, 10) + 0.5 * rp_dy

        # Brows: upward motion (-fy) is positive lift; inward knit is positive brow_inner_x
        l_brow_y = -self._roi_mean(fy, a.left_brow[0], a.left_brow[1], 28, 12)
        r_brow_y = -self._roi_mean(fy, a.right_brow[0], a.right_brow[1], 28, 12)
        l_brow_in = self._roi_mean(fx, a.left_brow[0] + 22, a.left_brow[1], 14, 10)
        r_brow_in = -self._roi_mean(fx, a.right_brow[0] - 22, a.right_brow[1], 14, 10)
        brow_inner_x = 0.5 * (l_brow_in + r_brow_in)

        # Mouth inner gap: lower lip (+fy) - upper lip (+fy) + darkness increase inside center mouth
        m_up_y = self._roi_mean(fy, a.mouth_center[0], a.mouth_center[1] - 9, 26, 8)
        m_lo_y = self._roi_mean(fy, a.mouth_center[0], a.mouth_center[1] + 10, 26, 10)
        cavity_ref = self._roi_mean(ref_g.astype(np.float32), a.mouth_center[0], a.mouth_center[1] + 1, 22, 8)
        cavity_frm = self._roi_mean(frm_g.astype(np.float32), a.mouth_center[0], a.mouth_center[1] + 1, 22, 8)
        dark_gain = (cavity_ref - cavity_frm) / 18.0
        mouth_inner_gap = (m_lo_y - m_up_y) + 0.65 * dark_gain

        # Mouth corners: horizontal spread and vertical lift
        mc_lx = self._roi_mean(fx, a.mouth_left[0], a.mouth_left[1], 16, 14)
        mc_rx = self._roi_mean(fx, a.mouth_right[0], a.mouth_right[1], 16, 14)
        mc_ly = self._roi_mean(fy, a.mouth_left[0], a.mouth_left[1], 16, 14)
        mc_ry = self._roi_mean(fy, a.mouth_right[0], a.mouth_right[1], 16, 14)
        mouth_corner_spread = 0.5 * (mc_rx - mc_lx)
        mouth_corner_lift = -0.5 * (mc_ly + mc_ry)

        # Mouth roundness: inward corner narrowing + vertical lip thickening
        lip_protrude = -0.5 * (m_up_y - m_lo_y)
        mouth_roundness = -mouth_corner_spread + 0.35 * abs(lip_protrude)

        # Lower-lip labiodental retract: lower lip pulls UP (-fy) toward upper lip without big mouth spread
        lower_lip_retract = -m_lo_y - 0.25 * abs(m_up_y)

        # Chin drop (+fy) and bilateral cheek lift (-fy)
        chin_drop = self._roi_mean(fy, a.chin[0], a.chin[1], 28, 16)
        cheek_lift = -0.5 * (
            self._roi_mean(fy, a.left_cheek[0], a.left_cheek[1], 24, 18)
            + self._roi_mean(fy, a.right_cheek[0], a.right_cheek[1], 24, 18)
        )

        return np.array(
            [
                l_eye_ap,
                r_eye_ap,
                l_pup_x,
                l_pup_y,
                r_pup_x,
                r_pup_y,
                l_brow_y,
                r_brow_y,
                brow_inner_x,
                mouth_inner_gap,
                mouth_corner_spread,
                mouth_corner_lift,
                mouth_roundness,
                lower_lip_retract,
                chin_drop,
                cheek_lift,
            ],
            dtype=np.float32,
        )


class AnalyticFixtureObserver:
    """Exact anatomical observer bound to AnalyticFixtureRenderer for fast offline CPU unit tests."""

    kind = "analytic_fixture_observer"

    def __init__(self, renderer: AnalyticFixtureRenderer) -> None:
        self.renderer = renderer

    def observe(self, frame_512: np.ndarray, ref_512: np.ndarray) -> np.ndarray:
        return self.renderer.observe_last_anatomical_state()


# ---------------------------------------------------------------------------
# Control specification: target anatomical vectors and opposite-region leakage masks
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ControlFitSpec:
    name: str
    target_obs: dict[str, float]
    target_weights: dict[str, float]
    leak_indices: tuple[int, ...]
    default_bounds: tuple[float, float]


_OBS_IDX = {name: i for i, name in enumerate(OBSERVATION_CHANNELS)}

CONTROL_SPECS: tuple[ControlFitSpec, ...] = (
    ControlFitSpec(
        name="jaw",
        target_obs={"mouth_inner_gap": 18.0, "chin_drop": 10.0, "mouth_roundness": 0.0, "lower_lip_retract": 0.0},
        target_weights={"mouth_inner_gap": 1.4, "chin_drop": 1.0, "mouth_roundness": 0.5, "lower_lip_retract": 0.6},
        leak_indices=UPPER_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="seal",
        target_obs={"mouth_inner_gap": -8.0, "chin_drop": -2.5, "mouth_corner_lift": 0.0, "lower_lip_retract": 0.0},
        target_weights={"mouth_inner_gap": 1.6, "chin_drop": 0.7, "mouth_corner_lift": 0.8, "lower_lip_retract": 0.5},
        leak_indices=UPPER_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="spread",
        target_obs={"mouth_corner_spread": 11.0, "mouth_corner_lift": 3.5, "mouth_roundness": -4.0},
        target_weights={"mouth_corner_spread": 1.5, "mouth_corner_lift": 0.7, "mouth_roundness": 0.6},
        leak_indices=UPPER_OBS_INDICES,
        default_bounds=(-0.6, 1.0),
    ),
    ControlFitSpec(
        name="round",
        target_obs={"mouth_roundness": 12.0, "mouth_corner_spread": -9.0, "mouth_inner_gap": 4.0},
        target_weights={"mouth_roundness": 1.5, "mouth_corner_spread": 1.2, "mouth_inner_gap": 0.5},
        leak_indices=UPPER_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="labiodental",
        target_obs={"lower_lip_retract": 9.0, "mouth_inner_gap": -3.0, "mouth_corner_spread": 0.0, "mouth_roundness": 0.0},
        target_weights={"lower_lip_retract": 1.8, "mouth_inner_gap": 0.7, "mouth_corner_spread": 0.6, "mouth_roundness": 0.6},
        leak_indices=UPPER_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="cheek",
        target_obs={"cheek_lift": 9.0, "mouth_corner_lift": 4.0, "mouth_inner_gap": 0.0},
        target_weights={"cheek_lift": 1.4, "mouth_corner_lift": 0.9, "mouth_inner_gap": 1.2},
        leak_indices=tuple(i for i in UPPER_OBS_INDICES if i not in (0, 1)),
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="blink_l",
        target_obs={"left_eye_aperture": -11.5, "right_eye_aperture": 0.0},
        target_weights={"left_eye_aperture": 1.8, "right_eye_aperture": 1.0},
        leak_indices=ORAL_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="blink_r",
        target_obs={"right_eye_aperture": -11.5, "left_eye_aperture": 0.0},
        target_weights={"right_eye_aperture": 1.8, "left_eye_aperture": 1.0},
        leak_indices=ORAL_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="squint",
        target_obs={"left_eye_aperture": -4.0, "right_eye_aperture": -4.0, "cheek_lift": 3.5},
        target_weights={"left_eye_aperture": 1.1, "right_eye_aperture": 1.1, "cheek_lift": 0.7},
        leak_indices=(9, 10, 12, 13, 14),
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="brow_raise",
        target_obs={"left_brow_y": 8.0, "right_brow_y": 8.0, "brow_inner_x": 0.0},
        target_weights={"left_brow_y": 1.4, "right_brow_y": 1.4, "brow_inner_x": 0.7},
        leak_indices=ORAL_OBS_INDICES,
        default_bounds=(-0.5, 1.0),
    ),
    ControlFitSpec(
        name="brow_furrow",
        target_obs={"left_brow_y": -5.0, "right_brow_y": -5.0, "brow_inner_x": 6.5},
        target_weights={"left_brow_y": 1.1, "right_brow_y": 1.1, "brow_inner_x": 1.6},
        leak_indices=ORAL_OBS_INDICES,
        default_bounds=(0.0, 1.0),
    ),
    ControlFitSpec(
        name="gaze_x",
        target_obs={"left_pupil_x": 8.0, "right_pupil_x": 8.0, "left_pupil_y": 0.0, "right_pupil_y": 0.0},
        target_weights={"left_pupil_x": 1.4, "right_pupil_x": 1.4, "left_pupil_y": 0.8, "right_pupil_y": 0.8},
        leak_indices=ORAL_OBS_INDICES,
        default_bounds=(-0.85, 0.85),
    ),
    ControlFitSpec(
        name="gaze_y",
        target_obs={"left_pupil_y": 4.5, "right_pupil_y": 4.5, "left_pupil_x": 0.0, "right_pupil_x": 0.0},
        target_weights={"left_pupil_y": 1.4, "right_pupil_y": 1.4, "left_pupil_x": 0.8, "right_pupil_x": 0.8},
        leak_indices=ORAL_OBS_INDICES,
        default_bounds=(-0.85, 0.85),
    ),
)


def probe_latent_jacobian(
    renderer: LivePortraitRenderer | AnalyticFixtureRenderer,
    observer: AnatomicalObserver,
    *,
    probe_eps: float = 0.025,
    probe_indices: Sequence[int] | None = None,
    include_retarget_tangents: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probe local latent controls with central finite differences (+eps, -eps).

    Returns (probe_directions [K, 63], jacobian [16, K], neutral_rgb_512).
    """
    if renderer.cache is None:
        raise RuntimeError("prepare_source() must be called before probing.")
    assert renderer.cache.extract_feature_calls == 1, "Source appearance features must be extracted once and cached."

    neutral_reg = renderer.render_delta_exp(np.zeros((21, 3), dtype=np.float32), use_stitching=False)
    ref_512 = neutral_reg.rgb_512

    indices = list(range(63)) if probe_indices is None else [int(i) for i in probe_indices]
    dirs: list[np.ndarray] = []
    for idx in indices:
        e = np.zeros(63, dtype=np.float32)
        e[idx] = 1.0
        dirs.append(e)

    if include_retarget_tangents:
        for tang in (renderer.retarget_eye_tangent(), renderer.retarget_lip_tangent()):
            nrm = float(np.linalg.norm(tang))
            if nrm > 1e-6:
                dirs.append((tang / nrm).astype(np.float32))

    probe_dirs = np.stack(dirs, axis=0)  # (K, 63)
    num_obs = len(OBSERVATION_CHANNELS)
    jac = np.zeros((num_obs, len(dirs)), dtype=np.float32)

    for k, dvec in enumerate(dirs):
        d_pos = (probe_eps * dvec).reshape(21, 3)
        d_neg = (-probe_eps * dvec).reshape(21, 3)
        reg_pos = renderer.render_delta_exp(d_pos, use_stitching=False)
        y_pos = observer.observe(reg_pos.rgb_512, ref_512)
        reg_neg = renderer.render_delta_exp(d_neg, use_stitching=False)
        y_neg = observer.observe(reg_neg.rgb_512, ref_512)
        jac[:, k] = (y_pos - y_neg) / (2.0 * probe_eps)

    assert renderer.cache.extract_feature_calls == 1, "Probing must reuse cached source features."
    return probe_dirs, jac, ref_512


def solve_regularized_control_basis(
    probe_dirs: np.ndarray,
    jacobian: np.ndarray,
    *,
    lambda_leak: float = 8.0,
    lambda_reg: float = 1e-2,
    max_latent_norm: float = 0.085,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    """Fit 13 semantic control directions via regularized least squares with leakage penalty.

    Returns (control_basis [13, 63], predicted_response [16, 13], leakage_summary).
    """
    num_obs, k_dim = jacobian.shape
    num_ctrl = len(CONTROL_SPECS)
    basis = np.zeros((num_ctrl, 63), dtype=np.float32)
    response = np.zeros((num_obs, num_ctrl), dtype=np.float32)
    leakage_summary: dict[str, float] = {}

    eye_k = np.eye(k_dim, dtype=np.float64)
    J = jacobian.astype(np.float64)

    for c_idx, spec in enumerate(CONTROL_SPECS):
        t_vec = np.zeros(num_obs, dtype=np.float64)
        w_t = np.zeros(num_obs, dtype=np.float64)
        for obs_name, val in spec.target_obs.items():
            idx = _OBS_IDX[obs_name]
            t_vec[idx] = float(val)
            w_t[idx] = float(spec.target_weights.get(obs_name, 1.0))

        w_l = np.zeros(num_obs, dtype=np.float64)
        for li in spec.leak_indices:
            w_l[li] = 1.0

        # Normal equations: (J^T (W_t^2 + lambda_leak * W_l^2) J + lambda_reg * I) a = J^T W_t^2 t
        w_total_sq = (w_t * w_t) + lambda_leak * (w_l * w_l)
        lhs = (J.T * w_total_sq) @ J + lambda_reg * eye_k
        rhs = (J.T * (w_t * w_t)) @ t_vec
        a_sol = np.linalg.solve(lhs, rhs)
        w_63 = a_sol @ probe_dirs.astype(np.float64)

        # Bound latent L2 norm to stay inside safe linear manifold of the portrait decoder
        norm_63 = float(np.linalg.norm(w_63))
        if norm_63 > max_latent_norm and norm_63 > 1e-8:
            scale = max_latent_norm / norm_63
            a_sol = a_sol * scale
            w_63 = w_63 * scale

        pred_y = J @ a_sol
        basis[c_idx] = w_63.astype(np.float32)
        response[:, c_idx] = pred_y.astype(np.float32)

        t_energy = float(np.linalg.norm(pred_y[w_t > 0]))
        l_energy = float(np.linalg.norm(pred_y[w_l > 0])) if np.any(w_l > 0) else 0.0
        leakage_summary[spec.name] = round(l_energy / (t_energy + 1e-6), 4)

    return basis, response, leakage_summary


def verify_phonemes_across_yaw(
    renderer: LivePortraitRenderer | AnalyticFixtureRenderer,
    observer: AnatomicalObserver,
    calibration: CalibrationPack,
    *,
    yaw_angles_deg: Sequence[float] = (-12.0, 0.0, 12.0),
) -> dict[str, Any]:
    """Verify distinct /m/ (seal), /a/ (open), /u/ (round), and /f/ (labiodental) at center & yaw limits."""
    phonemes: dict[str, dict[str, float]] = {
        "m_seal": {"seal": 1.0},
        "a_open": {"jaw": 0.9},
        "u_round": {"round": 0.95, "jaw": 0.25},
        "f_labiodental": {"labiodental": 0.95},
    }
    report: dict[str, Any] = {"yaw_angles_deg": list(yaw_angles_deg), "per_yaw": {}, "all_yaws_distinct": True}

    for yaw in yaw_angles_deg:
        neutral_state = ControlState(
            yaw_deg=float(yaw),
            pitch_deg=0.0,
            roll_deg=0.0,
            controls={},
            character_revision=calibration.character_revision,
            basis_revision=calibration.basis_revision,
        )
        neu_reg = renderer.render_state(neutral_state, calibration, use_stitching=False)
        obs_by_ph: dict[str, np.ndarray] = {}
        oral_vecs: dict[str, np.ndarray] = {}

        for pname, ctrl in phonemes.items():
            st = ControlState(
                yaw_deg=float(yaw),
                pitch_deg=0.0,
                roll_deg=0.0,
                controls=ctrl,
                character_revision=calibration.character_revision,
                basis_revision=calibration.basis_revision,
            )
            reg = renderer.render_state(st, calibration, use_stitching=False)
            obs = observer.observe(reg.rgb_512, neu_reg.rgb_512)
            obs_by_ph[pname] = obs
            oral_vecs[pname] = obs[list(ORAL_OBS_INDICES)]

        # Pairwise L2 distances in oral anatomical space
        pnames = list(phonemes.keys())
        pairwise: dict[str, float] = {}
        min_pair = float("inf")
        for i in range(len(pnames)):
            for j in range(i + 1, len(pnames)):
                d = float(np.linalg.norm(oral_vecs[pnames[i]] - oral_vecs[pnames[j]]))
                pairwise[f"{pnames[i]}_vs_{pnames[j]}"] = round(d, 4)
                min_pair = min(min_pair, d)

        # Key anatomical ordering checks
        gap_m = float(obs_by_ph["m_seal"][_OBS_IDX["mouth_inner_gap"]])
        gap_a = float(obs_by_ph["a_open"][_OBS_IDX["mouth_inner_gap"]])
        spread_u = float(obs_by_ph["u_round"][_OBS_IDX["mouth_corner_spread"]])
        round_u = float(obs_by_ph["u_round"][_OBS_IDX["mouth_roundness"]])
        retract_f = float(obs_by_ph["f_labiodental"][_OBS_IDX["lower_lip_retract"]])

        distinct = bool(min_pair > 1e-2)
        if not distinct:
            report["all_yaws_distinct"] = False

        report["per_yaw"][f"{yaw:+.1f}"] = {
            "min_pairwise_oral_l2": round(min_pair, 4),
            "pairwise_oral_l2": pairwise,
            "mouth_inner_gap_m": round(gap_m, 4),
            "mouth_inner_gap_a": round(gap_a, 4),
            "mouth_corner_spread_u": round(spread_u, 4),
            "mouth_roundness_u": round(round_u, 4),
            "lower_lip_retract_f": round(retract_f, 4),
            "distinct": distinct,
        }

    return report


def calibrate_portrait(
    renderer: LivePortraitRenderer | AnalyticFixtureRenderer,
    source_pack: CharacterSourcePack,
    *,
    observer: AnatomicalObserver | None = None,
    pose_bounds: PoseBounds | None = None,
    probe_eps: float = 0.025,
    lambda_leak: float = 8.0,
    lambda_reg: float = 1e-2,
    max_latent_norm: float = 0.085,
    probe_indices: Sequence[int] | None = None,
    directed_basis: dict[str, list[float]] | None = None,
) -> CalibrationPack:
    """Run full finite-difference pose bench + regularized control calibration for one portrait."""
    if renderer.cache is None or renderer.cache.character_revision != source_pack.character_revision:
        renderer.prepare_source(source_pack.source_crop_512, source_pack.character_revision)

    obs: AnatomicalObserver
    if observer is not None:
        obs = observer
    elif isinstance(renderer, AnalyticFixtureRenderer):
        obs = AnalyticFixtureObserver(renderer)
    else:
        obs = DenseFlowRegionObserver(source_pack.roi_anchors)

    pb = pose_bounds or renderer.pose_bounds
    probe_dirs, jac, ref_512 = probe_latent_jacobian(
        renderer,
        obs,
        probe_eps=probe_eps,
        probe_indices=probe_indices,
        include_retarget_tangents=True,
    )
    basis, response, pred_leakage = solve_regularized_control_basis(
        probe_dirs,
        jac,
        lambda_leak=lambda_leak,
        lambda_reg=lambda_reg,
        max_latent_norm=max_latent_norm,
    )

    if directed_basis:
        if not isinstance(renderer, LivePortraitRenderer):
            raise ValueError("Directed controls require a real LivePortrait renderer")
        for name, values in directed_basis.items():
            vector = np.asarray(values, dtype=np.float32)
            if vector.shape != (63,) or not np.isfinite(vector).all() or not 0 < np.linalg.norm(vector) <= max_latent_norm:
                raise ValueError(f"Invalid directed control: {name}")
            basis[list(ALL_CONTROL_NAMES).index(name)] = vector
            # The old fitted direction's predicted leakage no longer applies.
            pred_leakage.pop(name, None)

    # Measure ACTUAL rendered nonlinear cross-region leakage for each fitted unit control!
    measured_leakage: dict[str, float] = {}
    for c_idx, spec in enumerate(CONTROL_SPECS):
        reg_unit = renderer.render_delta_exp(basis[c_idx].reshape(21, 3), use_stitching=False)
        obs_unit = obs.observe(reg_unit.rgb_512, ref_512)
        t_idx = [_OBS_IDX[k] for k in spec.target_obs.keys()]
        l_idx = list(spec.leak_indices)
        t_norm = float(np.linalg.norm(obs_unit[t_idx]))
        l_norm = float(np.linalg.norm(obs_unit[l_idx])) if l_idx else 0.0
        measured_leakage[spec.name] = round(l_norm / (t_norm + 1e-6), 4)

    # Set per-control safe bounds, narrowing any control with elevated measured leakage
    ctrl_bounds: dict[str, list[float]] = {}
    for spec in CONTROL_SPECS:
        lo, hi = spec.default_bounds
        leak_ratio = max(pred_leakage.get(spec.name, 0.0), measured_leakage.get(spec.name, 0.0))
        if leak_ratio > 0.65:
            shrink = max(0.55, 0.65 / leak_ratio)
            lo, hi = lo * shrink, hi * shrink
        ctrl_bounds[spec.name] = [round(float(lo), 4), round(float(hi), 4)]
    leakage = measured_leakage

    pose_bounds_deg = {
        "yaw": [pb.yaw_min, pb.yaw_max],
        "pitch": [pb.pitch_min, pb.pitch_max],
        "roll": [pb.roll_min, pb.roll_max],
    }

    basis_list = basis.tolist()
    basis_rev = compute_basis_revision(
        character_revision=source_pack.character_revision,
        control_names=list(ALL_CONTROL_NAMES),
        control_basis=basis_list,
        control_bounds=ctrl_bounds,
        pose_bounds_deg=pose_bounds_deg,
    )

    # Full 63-dim Jacobian matrix projected onto coordinate columns (store probed J as-is)
    pack = CalibrationPack(
        schema_version=1,
        character_id=source_pack.character_id,
        character_revision=source_pack.character_revision,
        basis_revision=basis_rev,
        evidence_class=renderer.evidence_class,
        observer_kind=obs.kind,
        control_names=list(ALL_CONTROL_NAMES),
        observation_names=list(OBSERVATION_CHANNELS),
        latent_dim=63,
        probe_eps=float(probe_eps),
        lambda_leak=float(lambda_leak),
        lambda_reg=float(lambda_reg),
        jacobian=np.round(jac, 5).tolist(),
        control_basis=np.round(basis, 7).tolist(),
        control_response=np.round(response, 5).tolist(),
        control_bounds=ctrl_bounds,
        pose_bounds_deg=pose_bounds_deg,
        leakage_summary=leakage,
        phoneme_pose_checks={},
    )
    # Recompute exact basis_revision after rounding basis to match saved JSON identically
    pack.basis_revision = compute_basis_revision(
        character_revision=pack.character_revision,
        control_names=pack.control_names,
        control_basis=pack.control_basis,
        control_bounds=pack.control_bounds,
        pose_bounds_deg=pack.pose_bounds_deg,
    )
    pack.phoneme_pose_checks = verify_phonemes_across_yaw(
        renderer,
        obs,
        pack,
        yaw_angles_deg=(pb.yaw_min, 0.0, pb.yaw_max),
    )
    return pack


def _main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Calibrate V3 R1 portrait controls via finite-difference probing.")
    parser.add_argument("--manifest", type=Path, default=Path("v3/character/manifest.json"))
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, default=Path("v3/artifacts/r1/calibration.json"))
    parser.add_argument("--allow-synthetic-fixture", action="store_true")
    parser.add_argument("--analytic-only", action="store_true", help="Use offline AnalyticFixtureRenderer.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probe-eps", type=float, default=0.025)
    parser.add_argument("--lambda-leak", type=float, default=8.0)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    manifest = load_manifest(args.manifest if args.manifest.is_absolute() else repo_root / args.manifest)
    pf = run_preflight(manifest, repo_root, verify_weight_hashes=True)
    if not pf.ok_for_qualifying_run and not args.allow_synthetic_fixture:
        print(pf.format_failure())
        return 2

    t0 = time.perf_counter()
    pose_bounds = pose_bounds_from_manifest(manifest)
    if pf.portrait_vetted and not args.analytic_only:
        from .render import load_vetted_character_pack

        src_pack = load_vetted_character_pack(manifest, repo_root)
    else:
        ev = EVIDENCE_FIXTURE_REAL_WEIGHTS if (pf.weights_verified and not args.analytic_only) else EVIDENCE_FIXTURE_ANALYTIC
        src_pack = build_synthetic_fixture_pack(evidence_class=ev)

    if pf.weights_verified and not args.analytic_only:
        bundle = load_liveportrait_human_bundle(manifest, repo_root, device=args.device)
        renderer: LivePortraitRenderer | AnalyticFixtureRenderer = LivePortraitRenderer(
            bundle, pose_bounds=pose_bounds, evidence_class=src_pack.evidence_class
        )
        observer: AnatomicalObserver = DenseFlowRegionObserver(src_pack.roi_anchors)
        max_norm = 0.085
    else:
        renderer = AnalyticFixtureRenderer(pose_bounds=pose_bounds)
        observer = AnalyticFixtureObserver(renderer)
        max_norm = 1.5

    cal = calibrate_portrait(
        renderer,
        src_pack,
        observer=observer,
        pose_bounds=pose_bounds,
        probe_eps=args.probe_eps,
        lambda_leak=args.lambda_leak,
        max_latent_norm=max_norm,
        directed_basis=manifest.get("directed_basis") if pf.ok_for_qualifying_run and not args.analytic_only else None,
    )
    out_path = args.out if args.out.is_absolute() else repo_root / args.out
    cal.save(out_path)
    elapsed_s = time.perf_counter() - t0
    print(
        json.dumps(
            {
                "calibration_out": str(out_path),
                "evidence_class": cal.evidence_class,
                "observer_kind": cal.observer_kind,
                "character_revision": cal.character_revision,
                "basis_revision": cal.basis_revision,
                "elapsed_s": round(elapsed_s, 3),
                "leakage_summary": cal.leakage_summary,
                "all_yaws_distinct": cal.phoneme_pose_checks.get("all_yaws_distinct"),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
