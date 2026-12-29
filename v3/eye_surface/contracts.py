"""Typed contracts, pinned asset metadata, landmark topology, and schemas for V3 3D eye surface correction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from v3 import REPO_ROOT

SCHEMA_VERSION: int = 1
CHARACTER_ID: str = "v3_original_adult_01"
CHARACTER_REVISION: str = "banana01-gemini-v1"

DEFAULT_CHARACTER_MANIFEST_PATH: Path = REPO_ROOT / "v3/character/manifest.json"
DEFAULT_NEUTRAL_PORTRAIT_PATH: Path = REPO_ROOT / "v3/.local/r1/banana01/master-720.png"
EXPECTED_NEUTRAL_PORTRAIT_SHA256: str = (
    "f8439a5ad4d1db38f0e5a1363b2ee350152cf57dfda0202aba628ba3f8ced25c"
)

DEFAULT_LANDMARKER_PATH: Path = (
    REPO_ROOT / "v3/.local/r1/portrait-tools/face_landmarker.task"
)
EXPECTED_LANDMARKER_SHA256: str = (
    "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"
)

SAMPLE_RATE_HZ: int = 48_000
EYE_SIDES: tuple[str, str] = ("image_left", "image_right")

# Canonical machine-readable diagnostic & protection reason codes
REASON_PASSIVE_BASELINE: str = "passive_baseline"
REASON_RETAINED_CLEAN: str = "retained_clean_frame"
REASON_PASSTHROUGH_CONTROL_DISABLED: str = "passthrough_control_disabled"
REASON_PASSTHROUGH_UNTRUSTED_GEOMETRY: str = "passthrough_untrusted_geometry"
REASON_PASSTHROUGH_EXTERNAL_OCCLUDED: str = "passthrough_external_occluded"
REASON_PASSTHROUGH_UNTRUSTED_LID: str = "passthrough_untrusted_lid"
REASON_PASSTHROUGH_CLOSED: str = "passthrough_closed"
REASON_PASSTHROUGH_NARROWING_LID: str = "passthrough_narrowing_lid"
REASON_PASSTHROUGH_LOW_GAZE_CONFIDENCE: str = "passthrough_low_gaze_confidence"
REASON_PASSTHROUGH_LOW_POSE_CONFIDENCE: str = "passthrough_low_pose_confidence"
REASON_PASSTHROUGH_OCCLUDED: str = "passthrough_occluded"
REASON_PASSTHROUGH_EMPTY_ROI: str = "passthrough_empty_roi"
REASON_PASSTHROUGH_NO_GLOBE_HIT: str = "passthrough_no_globe_hit"
REASON_PASSTHROUGH_ZERO_RESIDUAL: str = "passthrough_zero_residual"
REASON_PASSTHROUGH_MIXED: str = "passthrough_mixed"

REASON_DEFECT_IRIS_BLUR: str = "defect_iris_blur"
REASON_DEFECT_CONTRAST_LOSS: str = "defect_iris_contrast_loss"
REASON_DEFECT_APPEARANCE_DIVERGENCE: str = "defect_appearance_divergence"
REASON_DEFECT_GAZE_INSTABILITY: str = "defect_gaze_instability"
REASON_TEMPORAL_HYSTERESIS_HOLD: str = "temporal_hysteresis_hold"
REASON_TEMPORAL_BILATERAL_COUPLE: str = "temporal_bilateral_couple"

STATUS_APPLIED: str = "applied"
STATUS_ATTENUATED_NEAR_CLOSED: str = "attenuated_near_closed"
STATUS_REPAIRED_SELECTIVE: str = "repaired_selective"
STATUS_REPAIRED_SELECTIVE_TRANSITION: str = "repaired_selective_transition"


class EyeSurfaceError(RuntimeError):
    """Base error for the experimental 3D eye surface subsystem."""


class AssetVerificationError(EyeSurfaceError):
    """Raised when a pinned local portrait or MediaPipe asset is missing or fails SHA-256."""


class CalibrationError(EyeSurfaceError):
    """Raised when neutral or open-eye calibration cannot establish trustworthy 3D geometry."""


class ControlSchemaError(EyeSurfaceError):
    """Raised when an external gaze/confidence track violates the control schema."""


@dataclass(frozen=True)
class EyeTopology:
    """Explicit MediaPipe 478-landmark topology for one eye.

    Both ``upper_lid`` and ``lower_lid`` are ordered strictly left-to-right in
    image coordinates (``leftmost_canthus`` -> ``rightmost_canthus``).
    """

    side: str
    anatomical_side: str
    mediapipe_label: str
    outer_canthus: int
    inner_canthus: int
    leftmost_canthus: int
    rightmost_canthus: int
    upper_lid: tuple[int, ...]
    lower_lid: tuple[int, ...]
    iris_center: int
    iris_contour: tuple[int, int, int, int]
    aperture_mid_upper: int
    aperture_mid_lower: int
    blink_blendshape_name: str


EYE_TOPOLOGIES: dict[str, EyeTopology] = {
    "image_left": EyeTopology(
        side="image_left",
        anatomical_side="right",
        mediapipe_label="RIGHT_EYE",
        outer_canthus=33,
        inner_canthus=133,
        leftmost_canthus=33,
        rightmost_canthus=133,
        upper_lid=(33, 246, 161, 160, 159, 158, 157, 173, 133),
        lower_lid=(33, 7, 163, 144, 145, 153, 154, 155, 133),
        iris_center=468,
        iris_contour=(469, 470, 471, 472),
        aperture_mid_upper=159,
        aperture_mid_lower=145,
        blink_blendshape_name="eyeBlinkRight",
    ),
    "image_right": EyeTopology(
        side="image_right",
        anatomical_side="left",
        mediapipe_label="LEFT_EYE",
        outer_canthus=263,
        inner_canthus=362,
        leftmost_canthus=362,
        rightmost_canthus=263,
        upper_lid=(362, 398, 384, 385, 386, 387, 388, 466, 263),
        lower_lid=(362, 382, 381, 380, 374, 373, 390, 249, 263),
        iris_center=473,
        iris_contour=(474, 475, 476, 477),
        aperture_mid_upper=386,
        aperture_mid_lower=374,
        blink_blendshape_name="eyeBlinkLeft",
    ),
}

# Rigid upper-face / skull 3D metric template (meters) in head-local coordinates:
# +X = camera-right (subject anatomical left), +Y = up, +Z = forward toward camera.
# Excludes mouth, jaw, chin, brows, and eyelid margins so speech and blinking do not
# perturb the rigid orbital pose.
# Each entry is (landmark_index, (x_m, y_m, z_m), pnp_weight).
RIGID_SKULL_ANCHORS_3D: dict[str, tuple[int, tuple[float, float, float], float]] = {
    "image_left_outer_canthus": (33, (-0.0456, 0.0222, 0.0268), 3.0),
    "image_left_inner_canthus": (133, (-0.0183, 0.0203, 0.0362), 3.0),
    "image_right_inner_canthus": (362, (0.0183, 0.0203, 0.0362), 3.0),
    "image_right_outer_canthus": (263, (0.0456, 0.0222, 0.0268), 3.0),
    "nose_bridge": (168, (0.0, 0.0267, 0.0479), 1.6),
    "nose_dorsum_upper": (6, (0.0, 0.0160, 0.0545), 1.4),
    "nose_dorsum_mid": (197, (0.0, 0.0055, 0.0615), 1.2),
    "nose_dorsum_lower": (5, (0.0, -0.0040, 0.0675), 1.1),
    "nose_tip": (1, (0.0, -0.0122, 0.0721), 1.0),
    "nose_left_alar": (98, (-0.0161, -0.0183, 0.0544), 1.0),
    "nose_right_alar": (327, (0.0161, -0.0183, 0.0544), 1.0),
    "forehead_center": (10, (0.0, 0.0725, 0.0412), 0.7),
    "temple_left": (234, (-0.0719, 0.0020, -0.0090), 0.6),
    "temple_right": (454, (0.0719, 0.0020, -0.0090), 0.6),
}

RIGID_ANCHOR_NAMES: tuple[str, ...] = tuple(RIGID_SKULL_ANCHORS_3D.keys())
RIGID_ANCHOR_INDICES: tuple[int, ...] = tuple(
    v[0] for v in RIGID_SKULL_ANCHORS_3D.values()
)
RIGID_ANCHOR_CANONICAL_XYZ: np.ndarray = np.array(
    [v[1] for v in RIGID_SKULL_ANCHORS_3D.values()], dtype=np.float64
)
RIGID_ANCHOR_WEIGHTS: np.ndarray = np.array(
    [v[2] for v in RIGID_SKULL_ANCHORS_3D.values()], dtype=np.float64
)
CANTHUS_TEMPLATE_POSITIONS: tuple[int, int, int, int] = (0, 1, 2, 3)

# Anatomical adult eye constants (meters / radians) used as priors & regularization targets.
ANATOMICAL_EYEBALL_RADIUS_M: float = 0.0120
ANATOMICAL_IRIS_RADIUS_M: float = 0.00585
ANATOMICAL_IRIS_HALF_ANGLE_RAD: float = float(
    np.arcsin(ANATOMICAL_IRIS_RADIUS_M / ANATOMICAL_EYEBALL_RADIUS_M)
)
ANATOMICAL_CORNEA_CURVATURE_RATIO: float = 12.0 / 7.8  # R_eye / R_cornea ~ 1.538
ANATOMICAL_OUTER_CANTHUS_SPAN_M: float = 0.0912  # 2 * 0.0456 m
ANATOMICAL_EYEBALL_DEPTH_BEHIND_CANTHUS_MID_M: float = 0.0092


def sha256_file(path: Path) -> str:
    """Return lowercase hexadecimal SHA-256 digest for a local file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass(frozen=True)
class CameraIntrinsics:
    """Pinhole camera model in OpenCV pixel coordinates (+u right, +v down)."""

    width: int
    height: int
    focal_px: float
    cx_px: float
    cy_px: float

    @classmethod
    def from_image_size(
        cls,
        width: int,
        height: int,
        *,
        focal_length_factor: float = 1.6,
    ) -> "CameraIntrinsics":
        """Build centered pinhole intrinsics scaled by image height.

        Because FlashHead 512x512 clips center-crop 1280x720 to 720x720 and resize
        uniformly, scaling ``focal_px = focal_length_factor * height`` keeps the
        exact same vertical FOV and optical axis across 1280x720 and 512x512.
        """
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid image dimensions: {width}x{height}")
        if focal_length_factor <= 0.1:
            raise ValueError(f"Invalid focal_length_factor: {focal_length_factor}")
        return cls(
            width=int(width),
            height=int(height),
            focal_px=float(focal_length_factor) * float(height),
            cx_px=0.5 * float(width),
            cy_px=0.5 * float(height),
        )

    @property
    def matrix(self) -> np.ndarray:
        return np.array(
            [
                [self.focal_px, 0.0, self.cx_px],
                [0.0, self.focal_px, self.cy_px],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CameraIntrinsics":
        return cls(
            width=int(data["width"]),
            height=int(data["height"]),
            focal_px=float(data["focal_px"]),
            cx_px=float(data["cx_px"]),
            cy_px=float(data["cy_px"]),
        )


@dataclass(frozen=True)
class HeadPose:
    """Rigid head-to-camera transform in OpenCV camera coordinates.

    Transforms head-local points (+X camera-right/subject-left, +Y up, +Z toward camera)
    into camera coordinates (+X right, +Y down, +Z forward into scene):
        p_cam = r_cam_from_head @ p_head + t_cam_from_head
    """

    r_cam_from_head: np.ndarray  # (3, 3) float64 SO(3)
    t_cam_from_head: np.ndarray  # (3,) float64 meters
    yaw_deg: float  # +camera-right / subject-left
    pitch_deg: float  # +chin-down
    roll_deg: float  # +clockwise in image
    reproj_error_px: float
    canthus_reproj_error_px: float
    mp_rotation_diff_deg: float | None = None

    def head_to_cam(self, pts_head: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_head, dtype=np.float64)
        return pts @ self.r_cam_from_head.T + self.t_cam_from_head

    def cam_to_head(self, pts_cam: np.ndarray) -> np.ndarray:
        pts = np.asarray(pts_cam, dtype=np.float64)
        return (pts - self.t_cam_from_head) @ self.r_cam_from_head

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "roll_deg": float(self.roll_deg),
            "depth_m": float(self.t_cam_from_head[2]),
            "reproj_error_px": float(self.reproj_error_px),
            "canthus_reproj_error_px": float(self.canthus_reproj_error_px),
            "mp_rotation_diff_deg": (
                None
                if self.mp_rotation_diff_deg is None
                else float(self.mp_rotation_diff_deg)
            ),
        }


@dataclass(frozen=True)
class EyeObservation:
    """Tracked 2D eye anatomy and separate lid / iris confidence metrics for one eye."""

    side: str
    canthus_left_xy: np.ndarray  # (2,) float64 leftmost canthus
    canthus_right_xy: np.ndarray  # (2,) float64 rightmost canthus
    upper_lid_xy: np.ndarray  # (9, 2) float64 left->right
    lower_lid_xy: np.ndarray  # (9, 2) float64 left->right
    iris_center_xy: np.ndarray  # (2,) float64
    iris_contour_xy: np.ndarray  # (4, 2) float64
    iris_radius_px: float
    iris_aspect_ratio: float
    eye_width_px: float
    aperture_px: float
    aperture_norm: float  # aperture_px / eye_width_px
    aperture_span_norm: float  # aperture_px / outer_canthus_span_px
    lid_edge_confidence: float
    open_iris_confidence: float
    blendshape_blink: float | None = None


@dataclass(frozen=True)
class FrameObservation:
    """Per-frame MediaPipe observation, rigid pose fit, and fail-closed geometry trust."""

    frame_index: int
    width: int
    height: int
    face_detected: bool
    geometry_trusted: bool
    trust_failure_reasons: tuple[str, ...]
    head_pose: HeadPose | None
    eyes: dict[str, EyeObservation]
    landmarks_2d: np.ndarray | None  # (478, 2) float64
    mp_transform_4x4: np.ndarray | None  # (4, 4) float64
    outer_canthus_span_px: float


@dataclass(frozen=True)
class GazeState:
    """Binocular 3D gaze state in head-local coordinates."""

    yaw_deg: float  # +camera-right / subject-left
    pitch_deg: float  # +down
    vergence_deg: float  # >= 0 symmetric inward convergence
    confidence: float  # [0, 1]
    source: str  # "analytic_fit", "analytic_bridged", "external", "external_blended", "neutral_fallback"
    fixation_target_head_m: tuple[float, float, float] | None = None
    disparity_deg: float = 0.0
    reproj_error_px: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "yaw_deg": float(self.yaw_deg),
            "pitch_deg": float(self.pitch_deg),
            "vergence_deg": float(self.vergence_deg),
            "confidence": float(self.confidence),
            "source": str(self.source),
            "fixation_target_head_m": (
                None
                if self.fixation_target_head_m is None
                else [float(x) for x in self.fixation_target_head_m]
            ),
            "disparity_deg": float(self.disparity_deg),
            "reproj_error_px": float(self.reproj_error_px),
        }


@dataclass(frozen=True)
class GazeControlFrame:
    """External per-frame gaze and confidence control contract.

    Provide either angular coordinates (``yaw_deg``, ``pitch_deg``, optional
    ``vergence_deg``) or a 3D fixation target in head-local or camera space.
    Angles use head-local convention: ``+yaw_deg`` = camera-right (subject left),
    ``+pitch_deg`` = downward gaze, ``vergence_deg >= 0`` = inward convergence.
    """

    frame_index: int
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    vergence_deg: float = 1.5
    confidence: float = 1.0
    fixation_target_head_m: tuple[float, float, float] | None = None
    fixation_target_cam_m: tuple[float, float, float] | None = None
    image_left_occluded: bool | None = None
    image_right_occluded: bool | None = None
    enable_correction: bool = True

    def validate(self) -> None:
        if self.frame_index < 0:
            raise ControlSchemaError(f"frame_index must be >= 0, got {self.frame_index}")
        if not np.isfinite(self.confidence) or not (0.0 <= self.confidence <= 1.0):
            raise ControlSchemaError(
                f"confidence must be finite in [0, 1], got {self.confidence}"
            )
        if not np.isfinite(self.vergence_deg) or not (0.0 <= self.vergence_deg <= 20.0):
            raise ControlSchemaError(
                f"vergence_deg must be in [0, 20], got {self.vergence_deg}"
            )
        has_angles = self.yaw_deg is not None or self.pitch_deg is not None
        if has_angles and (self.yaw_deg is None or self.pitch_deg is None):
            raise ControlSchemaError(
                "Both yaw_deg and pitch_deg must be set when specifying angular gaze."
            )
        if has_angles:
            assert self.yaw_deg is not None and self.pitch_deg is not None
            if not (np.isfinite(self.yaw_deg) and np.isfinite(self.pitch_deg)):
                raise ControlSchemaError("yaw_deg and pitch_deg must be finite.")
        if self.fixation_target_head_m is not None:
            arr = np.asarray(self.fixation_target_head_m, dtype=np.float64)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ControlSchemaError("fixation_target_head_m must be 3 finite floats.")
        if self.fixation_target_cam_m is not None:
            arr = np.asarray(self.fixation_target_cam_m, dtype=np.float64)
            if arr.shape != (3,) or not np.isfinite(arr).all():
                raise ControlSchemaError("fixation_target_cam_m must be 3 finite floats.")

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "GazeControlFrame":
        if "frame_index" not in data:
            raise ControlSchemaError("GazeControlFrame missing required 'frame_index'.")
        target_h = data.get("fixation_target_head_m")
        target_c = data.get("fixation_target_cam_m")
        frame = cls(
            frame_index=int(data["frame_index"]),
            yaw_deg=None if data.get("yaw_deg") is None else float(data["yaw_deg"]),
            pitch_deg=(
                None if data.get("pitch_deg") is None else float(data["pitch_deg"])
            ),
            vergence_deg=float(data.get("vergence_deg", 1.5)),
            confidence=float(data.get("confidence", 1.0)),
            fixation_target_head_m=(
                None
                if target_h is None
                else (float(target_h[0]), float(target_h[1]), float(target_h[2]))
            ),
            fixation_target_cam_m=(
                None
                if target_c is None
                else (float(target_c[0]), float(target_c[1]), float(target_c[2]))
            ),
            image_left_occluded=(
                None
                if data.get("image_left_occluded") is None
                else bool(data["image_left_occluded"])
            ),
            image_right_occluded=(
                None
                if data.get("image_right_occluded") is None
                else bool(data["image_right_occluded"])
            ),
            enable_correction=bool(data.get("enable_correction", True)),
        )
        frame.validate()
        return frame

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LightLobe:
    """Directional catchlight / illumination lobe in camera coordinates (+X right, +Y down, +Z into scene)."""

    direction_cam: np.ndarray  # (3,) unit vector pointing FROM surface TOWARD light source
    color_linear: np.ndarray  # (3,) linear RGB tint
    shininess: float  # specular exponent (e.g. 160..420)
    strength: float  # peak linear intensity multiplier

    def to_dict(self) -> dict[str, Any]:
        return {
            "direction_cam": [float(x) for x in self.direction_cam],
            "color_linear": [float(x) for x in self.color_linear],
            "shininess": float(self.shininess),
            "strength": float(self.strength),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LightLobe":
        d = np.asarray(data["direction_cam"], dtype=np.float64)
        norm = float(np.linalg.norm(d))
        if norm <= 1e-8:
            raise CalibrationError("LightLobe direction_cam cannot be zero.")
        return cls(
            direction_cam=d / norm,
            color_linear=np.asarray(data["color_linear"], dtype=np.float64),
            shininess=float(data["shininess"]),
            strength=float(data["strength"]),
        )


@dataclass(frozen=True)
class LightingCalibration:
    """Calibrated camera-relative diffuse lighting, lid shadow, and corneal catchlights."""

    diffuse_direction_cam: np.ndarray  # (3,) unit vector toward key diffuse light
    ambient_weight: float
    diffuse_weight: float
    upper_lid_shadow_strength: float
    upper_lid_shadow_decay_px: float
    corner_ao_strength: float
    catchlights: tuple[LightLobe, ...]
    clip_photometric_gain_rgb: np.ndarray  # (3,) linear RGB multiplier anchored to clip open sclera
    catchlights_detected: bool = True
    clip_glint_peak_linear: dict[str, float] | None = None
    clip_glint_max_luma_linear: dict[str, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "diffuse_direction_cam": [float(x) for x in self.diffuse_direction_cam],
            "ambient_weight": float(self.ambient_weight),
            "diffuse_weight": float(self.diffuse_weight),
            "upper_lid_shadow_strength": float(self.upper_lid_shadow_strength),
            "upper_lid_shadow_decay_px": float(self.upper_lid_shadow_decay_px),
            "corner_ao_strength": float(self.corner_ao_strength),
            "catchlights": [c.to_dict() for c in self.catchlights],
            "clip_photometric_gain_rgb": [
                float(x) for x in self.clip_photometric_gain_rgb
            ],
            "catchlights_detected": bool(self.catchlights_detected),
        }
        if self.clip_glint_peak_linear is not None:
            payload["clip_glint_peak_linear"] = {
                str(k): float(v) for k, v in self.clip_glint_peak_linear.items()
            }
        if self.clip_glint_max_luma_linear is not None:
            payload["clip_glint_max_luma_linear"] = {
                str(k): float(v) for k, v in self.clip_glint_max_luma_linear.items()
            }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LightingCalibration":
        d = np.asarray(data["diffuse_direction_cam"], dtype=np.float64)
        d = d / max(1e-8, float(np.linalg.norm(d)))
        catchlights = tuple(LightLobe.from_dict(c) for c in data["catchlights"])
        raw_peak = data.get("clip_glint_peak_linear")
        raw_max_luma = data.get("clip_glint_max_luma_linear")
        return cls(
            diffuse_direction_cam=d,
            ambient_weight=float(data["ambient_weight"]),
            diffuse_weight=float(data["diffuse_weight"]),
            upper_lid_shadow_strength=float(data["upper_lid_shadow_strength"]),
            upper_lid_shadow_decay_px=float(data["upper_lid_shadow_decay_px"]),
            corner_ao_strength=float(data["corner_ao_strength"]),
            catchlights=catchlights,
            clip_photometric_gain_rgb=np.asarray(
                data["clip_photometric_gain_rgb"], dtype=np.float64
            ),
            catchlights_detected=bool(
                data.get("catchlights_detected", len(catchlights) > 0)
            ),
            clip_glint_peak_linear=(
                None
                if raw_peak is None
                else {str(k): float(v) for k, v in raw_peak.items()}
            ),
            clip_glint_max_luma_linear=(
                None
                if raw_max_luma is None
                else {str(k): float(v) for k, v in raw_max_luma.items()}
            ),
        )


@dataclass(frozen=True)
class EyeSurfaceModel:
    """Calibrated 3D geometry and canonical spherical polar linear-RGB appearance for one eye."""

    side: str
    center_head_m: np.ndarray  # (3,) float64 eyeball rotation center in head-local meters
    eyeball_radius_m: float
    iris_half_angle_rad: float
    cornea_curvature_ratio: float
    max_theta_rad: float
    albedo_polar_linear: np.ndarray  # (n_theta, n_phi, 3) float32 linear RGB
    coverage_polar: np.ndarray  # (n_theta, n_phi) float32 [0, 1] observed confidence
    sclera_color_linear: np.ndarray  # (3,) float64 median diffuse sclera linear RGB
    iris_color_linear: np.ndarray  # (3,) float64 median diffuse iris linear RGB
    eye_gamut_min_linear: np.ndarray  # (3,) float64 lower bound of valid eye colors
    eye_gamut_max_linear: np.ndarray  # (3,) float64 upper bound of valid eye colors
    neutral_gaze_yaw_deg: float
    neutral_gaze_pitch_deg: float


@dataclass(frozen=True)
class BinocularCalibration:
    """Complete versioned 3D binocular calibration bundle (JSON + pickle-free NPZ)."""

    schema_version: int
    character_id: str
    character_revision: str
    focal_length_factor: float
    neutral_portrait_path: str | None
    neutral_portrait_sha256: str | None
    landmarker_sha256: str | None
    rigid_template_3d: np.ndarray  # (14, 3) float64 character-specific skull rig
    eyes: dict[str, EyeSurfaceModel]
    lighting: LightingCalibration
    calibration_metrics: dict[str, Any] = field(default_factory=dict)

    def save(self, base_path: Path) -> tuple[Path, Path]:
        """Persist calibration to ``<stem>.json`` and ``<stem>.npz`` without pickle."""
        base = Path(base_path)
        json_path = base.with_suffix(".json")
        npz_path = base.with_suffix(".npz")
        json_path.parent.mkdir(parents=True, exist_ok=True)

        eye_meta: dict[str, Any] = {}
        arrays: dict[str, np.ndarray] = {
            "rigid_template_3d": np.asarray(self.rigid_template_3d, dtype=np.float64)
        }
        for side in EYE_SIDES:
            em = self.eyes[side]
            eye_meta[side] = {
                "side": em.side,
                "center_head_m": [float(x) for x in em.center_head_m],
                "eyeball_radius_m": float(em.eyeball_radius_m),
                "iris_half_angle_rad": float(em.iris_half_angle_rad),
                "cornea_curvature_ratio": float(em.cornea_curvature_ratio),
                "max_theta_rad": float(em.max_theta_rad),
                "sclera_color_linear": [float(x) for x in em.sclera_color_linear],
                "iris_color_linear": [float(x) for x in em.iris_color_linear],
                "eye_gamut_min_linear": [float(x) for x in em.eye_gamut_min_linear],
                "eye_gamut_max_linear": [float(x) for x in em.eye_gamut_max_linear],
                "neutral_gaze_yaw_deg": float(em.neutral_gaze_yaw_deg),
                "neutral_gaze_pitch_deg": float(em.neutral_gaze_pitch_deg),
                "albedo_shape": list(em.albedo_polar_linear.shape),
            }
            arrays[f"{side}_albedo_polar_linear"] = np.asarray(
                em.albedo_polar_linear, dtype=np.float32
            )
            arrays[f"{side}_coverage_polar"] = np.asarray(
                em.coverage_polar, dtype=np.float32
            )

        np.savez_compressed(npz_path, **arrays)
        npz_sha256 = sha256_file(npz_path)
        payload = {
            "schema_version": int(self.schema_version),
            "character_id": self.character_id,
            "character_revision": self.character_revision,
            "focal_length_factor": float(self.focal_length_factor),
            "neutral_portrait_path": self.neutral_portrait_path,
            "neutral_portrait_sha256": self.neutral_portrait_sha256,
            "landmarker_sha256": self.landmarker_sha256,
            "npz_filename": npz_path.name,
            "npz_sha256": npz_sha256,
            "eyes": eye_meta,
            "lighting": self.lighting.to_dict(),
            "calibration_metrics": self.calibration_metrics,
        }
        json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        return json_path, npz_path

    @classmethod
    def load(cls, json_path: Path) -> "BinocularCalibration":
        """Load calibration bundle with strict SHA-256 verification and ``allow_pickle=False``."""
        jpath = Path(json_path)
        if not jpath.is_file():
            raise CalibrationError(f"Calibration JSON not found: {jpath}")
        payload = json.loads(jpath.read_text(encoding="utf-8"))
        if int(payload.get("schema_version", -1)) != SCHEMA_VERSION:
            raise CalibrationError(
                f"Unsupported calibration schema_version: {payload.get('schema_version')}"
            )
        npz_path = jpath.parent / str(payload["npz_filename"])
        if not npz_path.is_file():
            raise CalibrationError(f"Calibration NPZ not found: {npz_path}")
        actual_sha = sha256_file(npz_path)
        if actual_sha != payload.get("npz_sha256"):
            raise CalibrationError(
                f"Calibration NPZ SHA-256 mismatch: expected {payload.get('npz_sha256')}, got {actual_sha}"
            )

        with np.load(npz_path, allow_pickle=False) as data:
            rigid_template_3d = np.asarray(data["rigid_template_3d"], dtype=np.float64)
            if rigid_template_3d.shape != (len(RIGID_ANCHOR_INDICES), 3):
                raise CalibrationError(
                    f"Unexpected rigid_template_3d shape: {rigid_template_3d.shape}"
                )
            eyes: dict[str, EyeSurfaceModel] = {}
            for side in EYE_SIDES:
                meta = payload["eyes"][side]
                albedo = np.asarray(
                    data[f"{side}_albedo_polar_linear"], dtype=np.float32
                )
                coverage = np.asarray(data[f"{side}_coverage_polar"], dtype=np.float32)
                if albedo.ndim != 3 or albedo.shape[2] != 3:
                    raise CalibrationError(
                        f"Unexpected albedo shape for {side}: {albedo.shape}"
                    )
                if coverage.shape != albedo.shape[:2]:
                    raise CalibrationError(
                        f"Coverage shape {coverage.shape} != albedo shape {albedo.shape[:2]}"
                    )
                eyes[side] = EyeSurfaceModel(
                    side=side,
                    center_head_m=np.asarray(meta["center_head_m"], dtype=np.float64),
                    eyeball_radius_m=float(meta["eyeball_radius_m"]),
                    iris_half_angle_rad=float(meta["iris_half_angle_rad"]),
                    cornea_curvature_ratio=float(meta["cornea_curvature_ratio"]),
                    max_theta_rad=float(meta["max_theta_rad"]),
                    albedo_polar_linear=albedo,
                    coverage_polar=coverage,
                    sclera_color_linear=np.asarray(
                        meta["sclera_color_linear"], dtype=np.float64
                    ),
                    iris_color_linear=np.asarray(
                        meta["iris_color_linear"], dtype=np.float64
                    ),
                    eye_gamut_min_linear=np.asarray(
                        meta["eye_gamut_min_linear"], dtype=np.float64
                    ),
                    eye_gamut_max_linear=np.asarray(
                        meta["eye_gamut_max_linear"], dtype=np.float64
                    ),
                    neutral_gaze_yaw_deg=float(meta["neutral_gaze_yaw_deg"]),
                    neutral_gaze_pitch_deg=float(meta["neutral_gaze_pitch_deg"]),
                )

        return cls(
            schema_version=int(payload["schema_version"]),
            character_id=str(payload["character_id"]),
            character_revision=str(payload["character_revision"]),
            focal_length_factor=float(payload["focal_length_factor"]),
            neutral_portrait_path=payload.get("neutral_portrait_path"),
            neutral_portrait_sha256=payload.get("neutral_portrait_sha256"),
            landmarker_sha256=payload.get("landmarker_sha256"),
            rigid_template_3d=rigid_template_3d,
            eyes=eyes,
            lighting=LightingCalibration.from_dict(payload["lighting"]),
            calibration_metrics=dict(payload.get("calibration_metrics", {})),
        )


@dataclass(frozen=True)
class CorrectionConfig:
    """Configuration for 3D binocular calibration, gaze solving, rendering, and safety gates."""

    # Driving mode:
    # - "analytic": MediaPipe joint fit + blink-safe stabilization (full aperture 3D render)
    # - "selective": retains good frames bit-for-bit before encoding; applies narrow residual
    #   repair strictly over measured open-eye defects with hysteresis onset/exit, narrowing-lid
    #   and occlusion/confidence protection, and calibrated source glints
    # - "external": explicit per-frame gaze & confidence track
    # - "passive": unchanged pixel baseline with full tracking & diagnostics
    mode: str = "analytic"
    focal_length_factor: float = 1.6

    # Asset safety verification
    verify_asset_hashes: bool = True

    # Fail-closed geometry trust gates
    max_canthus_reproj_span_ratio: float = 0.055
    max_pnp_reproj_span_ratio: float = 0.085
    max_mp_rotation_diff_deg: float = 16.0
    max_abs_head_yaw_deg: float = 45.0
    max_abs_head_pitch_deg: float = 35.0
    max_abs_head_roll_deg: float = 30.0
    min_camera_depth_m: float = 0.15
    max_camera_depth_m: float = 5.0
    min_eye_width_px: float = 10.0

    # Calibration parameters
    polar_n_theta: int = 96
    polar_n_phi: int = 180
    polar_max_theta_deg: float = 75.0
    max_calibration_frames: int = 24
    min_calibration_aperture_norm: float = 0.24
    min_calibration_iris_confidence: float = 0.65

    # Joint binocular gaze & temporal stabilization
    max_gaze_yaw_deg: float = 32.0
    max_gaze_pitch_deg: float = 24.0
    min_vergence_deg: float = 0.0
    max_vergence_deg: float = 8.0
    default_vergence_deg: float = 1.5
    min_gaze_trust_confidence: float = 0.45
    smear_aperture_drop_vel_threshold: float = 0.045
    saccade_threshold_deg: float = 2.6
    gaze_ema_alpha: float = 0.55
    causal: bool = False
    external_fallback_policy: str = "analytic_blend"  # or "passthrough_below_threshold"
    min_external_confidence: float = 0.20

    # Rendering, aperture occlusion & genuine occluder protection
    supersample: int = 2
    min_render_aperture_px: float = 2.2
    full_render_aperture_px: float = 5.5
    min_render_aperture_norm: float = 0.085
    full_render_aperture_norm: float = 0.18
    min_lid_edge_confidence: float = 0.45
    lid_inset_px: float = 0.35
    edge_feather_px: float = 1.15
    enable_occlusion_protection: bool = True
    occlusion_gamut_margin: float = 0.22
    max_external_occlusion_fraction: float = 0.55
    enable_photometric_adaptation: bool = True
    photometric_gain_min: float = 0.85
    photometric_gain_max: float = 1.18
    photometric_ema_alpha: float = 0.20
    enable_catchlights: bool = True
    catchlight_strength_scale: float = 1.0
    lid_shadow_scale: float = 1.0

    # Selective defect-only repair, temporal onset/exit, protection & calibrated glints
    selective_onset_threshold: float = 0.46
    selective_exit_threshold: float = 0.24
    selective_full_defect_score: float = 0.72
    selective_single_frame_spike_threshold: float = 0.62
    selective_min_clean_baseline_frames: int = 4
    selective_min_aperture_px: float = 7.5
    selective_full_aperture_px: float = 10.5
    selective_min_aperture_norm: float = 0.215
    selective_full_aperture_norm: float = 0.275
    selective_narrowing_vel_threshold: float = 0.075
    selective_narrowing_aperture_ceiling: float = 0.255
    selective_min_gaze_confidence: float = 0.42
    selective_max_canthus_reproj_span_ratio: float = 0.042
    selective_max_external_occlusion_fraction: float = 0.25
    selective_iris_support_scale: float = 1.15
    selective_iris_feather_scale: float = 1.42
    selective_bleed_max_scale: float = 1.65
    selective_bleed_err_floor_linear: float = 0.055
    selective_residual_max_blend: float = 0.84
    selective_residual_max_pos_delta_linear: float = 0.24
    selective_residual_max_neg_delta_linear: float = 0.45
    selective_glint_max_scale: float = 0.85
    selective_glint_min_aperture_norm: float = 0.22
    selective_glint_full_aperture_norm: float = 0.30
    selective_max_weight_step_up: float = 0.65
    selective_max_weight_step_down: float = 0.55
    selective_severe_onset_score: float = 0.68
    selective_bridge_single_frame_gap: bool = True
    selective_bilateral_coupling: bool = True

    def validate(self) -> None:
        if self.mode not in ("analytic", "selective", "external", "passive"):
            raise ValueError(f"Unsupported mode: {self.mode!r}")
        if self.external_fallback_policy not in (
            "analytic_blend",
            "passthrough_below_threshold",
        ):
            raise ValueError(
                f"Unsupported external_fallback_policy: {self.external_fallback_policy!r}"
            )
        if self.supersample not in (1, 2, 3, 4):
            raise ValueError(f"supersample must be in 1..4, got {self.supersample}")
        if self.focal_length_factor <= 0.1:
            raise ValueError("focal_length_factor must be > 0.1")
        if not (0.0 < self.selective_exit_threshold <= self.selective_onset_threshold <= 1.0):
            raise ValueError(
                "Must satisfy 0 < selective_exit_threshold <= selective_onset_threshold <= 1"
            )
        if self.selective_full_defect_score < self.selective_onset_threshold:
            raise ValueError(
                "selective_full_defect_score must be >= selective_onset_threshold"
            )
        if not (0.0 < self.selective_residual_max_blend <= 1.0):
            raise ValueError("selective_residual_max_blend must be in (0, 1]")


def frame_sample_interval_for_fps(
    frame_index: int,
    fps_num: int,
    fps_den: int,
    sample_rate_hz: int = SAMPLE_RATE_HZ,
) -> tuple[int, int]:
    """Return half-open [first_sample, end_sample) at ``sample_rate_hz`` for rational FPS."""
    if frame_index < 0 or fps_num <= 0 or fps_den <= 0:
        raise ValueError(
            f"Invalid interval arguments: frame={frame_index}, fps={fps_num}/{fps_den}"
        )
    first = (frame_index * sample_rate_hz * fps_den) // fps_num
    end = ((frame_index + 1) * sample_rate_hz * fps_den) // fps_num
    return int(first), int(end)


def to_jsonable(obj: Any) -> Any:
    """Recursively convert numpy arrays/scalars and dataclasses to JSON-safe Python values."""
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    return obj


def write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(to_jsonable(payload), indent=2) + "\n", encoding="utf-8"
    )
