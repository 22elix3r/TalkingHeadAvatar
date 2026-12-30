"""Shared 76-D causal control contract and deterministic legacy renderer adapters.

Unified V3.5 Stage-2 control contract across MS-UV3DGS-Dyadic (Challenger A),
MSSR-Avatar (Challenger B), and legacy controls (FLEX-1 A0, UIKA, LivePortrait).

Exact 76-D Partition Layout (float32, zero silent padding/truncation):
  [ 0:50] flame_exp             (50-D) FLAME expression coefficients (leading 50 PCs)
  [50:53] jaw_pose              ( 3-D) (jaw_open_rad, jaw_lateral_rad, jaw_protrude_norm)
  [53:59] head_neck_pose        ( 6-D) (head_yaw, head_pitch, head_roll, neck_yaw, neck_pitch, neck_roll) deg
  [59:65] shoulder_collar       ( 6-D) (shoulder_yaw, shoulder_roll, lean_x, lean_z, collar_lift, breath_phase)
  [65:69] binocular_gaze        ( 4-D) (left_yaw, left_pitch, right_yaw, right_pitch) deg
  [69:71] eyelids               ( 2-D) (left_lid_close, right_lid_close) in [0, 1]
  [71:74] oral_interior         ( 3-D) (tongue_tip_elev, tongue_protrude, oral_seal_contact)
  [74:76] affect_expressiveness ( 2-D) (spread_affect, expressiveness_gain)
  Total = 50 + 3 + 6 + 6 + 4 + 2 + 3 + 2 = 76 floats.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

SCHEMA_VERSION = 1
SAMPLE_RATE_HZ = 48_000
VIDEO_FPS = 30
SAMPLES_PER_FRAME = SAMPLE_RATE_HZ // VIDEO_FPS  # 1,600 exact integer samples/tick @ 30 Hz

# Exact 76-D partition slices
SLICE_FLAME_EXP = slice(0, 50)
SLICE_JAW_POSE = slice(50, 53)
SLICE_HEAD_NECK_POSE = slice(53, 59)
SLICE_SHOULDER_COLLAR = slice(59, 65)
SLICE_BINOCULAR_GAZE = slice(65, 69)
SLICE_EYELIDS = slice(69, 71)
SLICE_ORAL_INTERIOR = slice(71, 74)
SLICE_AFFECT_EXPRESSIVENESS = slice(74, 76)
CONTROL_DIM_76D = 76

# Semantic indices inside the 50-D FLAME expression partition (versioned basis contract)
EXP_IDX_JAW_DROP_AUX = 0
EXP_IDX_LIP_SPREAD_PHONETIC = 1  # Channel A cancellable phonetic /i/ spread
EXP_IDX_LIP_ROUND_U = 2  # /u/ lip protrusion & rounding
EXP_IDX_LIP_FUNNEL = 3
EXP_IDX_LABIODENTAL_FV = 4  # /f v/ lower-lip tuck under upper incisors
EXP_IDX_BILABIAL_PRESS = 5  # /p b m/ lip compression
EXP_IDX_SMILE_LEFT = 6  # Zygomaticus major left
EXP_IDX_SMILE_RIGHT = 7  # Zygomaticus major right
EXP_IDX_CHEEK_SQUINT_LEFT = 8  # AU6 orbicularis oculi Duchenne left
EXP_IDX_CHEEK_SQUINT_RIGHT = 9  # AU6 orbicularis oculi Duchenne right
EXP_IDX_BROW_INNER_UP = 10  # AU1
EXP_IDX_BROW_OUTER_UP_LEFT = 11  # AU2L
EXP_IDX_BROW_OUTER_UP_RIGHT = 12  # AU2R
EXP_IDX_BROW_FURROW_LEFT = 13  # AU4L
EXP_IDX_BROW_FURROW_RIGHT = 14  # AU4R
EXP_IDX_UPPER_LIP_RAISE = 15  # AU10 teeth exposure on smile/open
EXP_IDX_LOWER_LIP_DEPRESS = 16  # AU16 lower teeth exposure on wide /a/
EXP_IDX_CHIN_MENTALIS = 17  # AU17 chin dimple on rounded/sealed
EXP_IDX_NOSE_SCRUNCH = 18  # AU9
EXP_IDX_MOUTH_CORNER_ASYM = 19  # Wry listening / ironic asymmetry

DEFAULT_BASIS_REVISION = "v35-ctrl76-flame50-rev1"
IDENTITY_ROT_6D: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)


class ControlContractError(ValueError):
    """Raised when a 76-D control frame or sequence violates shape, clock, or revision invariants."""


@dataclass(frozen=True)
class ControlBounds76D:
    """Unlocked V3.5 kinematic & anatomical bounds (explicitly supporting ±14° roll)."""

    head_yaw_deg: tuple[float, float] = (-20.0, 20.0)
    head_pitch_deg: tuple[float, float] = (-12.0, 12.0)
    head_roll_deg: tuple[float, float] = (-14.0, 14.0)
    neck_yaw_deg: tuple[float, float] = (-10.0, 10.0)
    neck_pitch_deg: tuple[float, float] = (-8.0, 8.0)
    neck_roll_deg: tuple[float, float] = (-8.0, 8.0)
    gaze_yaw_deg: tuple[float, float] = (-25.0, 25.0)
    gaze_pitch_deg: tuple[float, float] = (-18.0, 18.0)
    jaw_open_rad: tuple[float, float] = (0.0, 0.55)
    eyelids: tuple[float, float] = (0.0, 1.0)
    oral_seal_contact: tuple[float, float] = (0.0, 1.0)


DEFAULT_BOUNDS_76D = ControlBounds76D()


def _check_vec(name: str, arr: Sequence[float] | np.ndarray, expected_len: int) -> np.ndarray:
    vec = np.asarray(arr, dtype=np.float32)
    if vec.ndim != 1 or vec.shape[0] != expected_len:
        raise ControlContractError(
            f"Field {name!r} expected shape ({expected_len},), got {vec.shape} "
            "(silent padding/truncation is strictly forbidden)."
        )
    if not np.all(np.isfinite(vec)):
        raise ControlContractError(f"Field {name!r} contains non-finite values.")
    return vec.copy()


@dataclass(frozen=True)
class ControlFrame76D:
    """Single 30 Hz (1,600-sample @ 48 kHz) versioned 76-D causal control packet."""

    frame_id: int
    pts_48k: int
    character_revision: str
    basis_revision: str = DEFAULT_BASIS_REVISION
    schema_version: int = SCHEMA_VERSION
    session_id: str = "oracle-stage2"
    turn_id: int = 0
    epoch: int = 1
    beat_tag: str = "C0"
    speaking_active: bool = False
    interrupt_cut: bool = False

    flame_exp: np.ndarray = field(default_factory=lambda: np.zeros(50, dtype=np.float32))
    jaw_pose: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    head_neck_pose: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    shoulder_collar: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float32))
    binocular_gaze: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    eyelids: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    oral_interior: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float32))
    affect_expressiveness: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 1.0], dtype=np.float32)
    )

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION:
            raise ControlContractError(
                f"Unsupported schema_version {self.schema_version!r} != {SCHEMA_VERSION}"
            )
        if not isinstance(self.frame_id, int) or self.frame_id < 0:
            raise ControlContractError(f"frame_id must be int >= 0, got {self.frame_id!r}")
        if not isinstance(self.pts_48k, int) or self.pts_48k < 0:
            raise ControlContractError(f"pts_48k must be int >= 0, got {self.pts_48k!r}")
        if self.pts_48k % SAMPLES_PER_FRAME != 0:
            raise ControlContractError(
                f"pts_48k={self.pts_48k} is not an exact integer multiple of "
                f"{SAMPLES_PER_FRAME} samples/frame @ 48 kHz."
            )
        if not self.character_revision:
            raise ControlContractError("character_revision must be non-empty.")
        if not self.basis_revision:
            raise ControlContractError("basis_revision must be non-empty.")
        if self.epoch < 1:
            raise ControlContractError(f"epoch must be >= 1, got {self.epoch}")

        fe = _check_vec("flame_exp", self.flame_exp, 50)
        jp = _check_vec("jaw_pose", self.jaw_pose, 3)
        hn = _check_vec("head_neck_pose", self.head_neck_pose, 6)
        sc = _check_vec("shoulder_collar", self.shoulder_collar, 6)
        bg = _check_vec("binocular_gaze", self.binocular_gaze, 4)
        el = _check_vec("eyelids", self.eyelids, 2)
        oi = _check_vec("oral_interior", self.oral_interior, 3)
        ae = _check_vec("affect_expressiveness", self.affect_expressiveness, 2)

        b = DEFAULT_BOUNDS_76D
        if not (b.head_yaw_deg[0] <= float(hn[0]) <= b.head_yaw_deg[1]):
            raise ControlContractError(f"head_yaw_deg={float(hn[0])} out of bounds {b.head_yaw_deg}")
        if not (b.head_pitch_deg[0] <= float(hn[1]) <= b.head_pitch_deg[1]):
            raise ControlContractError(
                f"head_pitch_deg={float(hn[1])} out of bounds {b.head_pitch_deg}"
            )
        if not (b.head_roll_deg[0] <= float(hn[2]) <= b.head_roll_deg[1]):
            raise ControlContractError(
                f"head_roll_deg={float(hn[2])} out of bounds {b.head_roll_deg}"
            )
        if not (b.eyelids[0] <= float(el[0]) <= b.eyelids[1] and b.eyelids[0] <= float(el[1]) <= b.eyelids[1]):
            raise ControlContractError(f"eyelids={el.tolist()} out of bounds {b.eyelids}")
        if not (b.oral_seal_contact[0] <= float(oi[2]) <= b.oral_seal_contact[1]):
            raise ControlContractError(
                f"oral_seal_contact={float(oi[2])} out of bounds {b.oral_seal_contact}"
            )

        object.__setattr__(self, "flame_exp", fe)
        object.__setattr__(self, "jaw_pose", jp)
        object.__setattr__(self, "head_neck_pose", hn)
        object.__setattr__(self, "shoulder_collar", sc)
        object.__setattr__(self, "binocular_gaze", bg)
        object.__setattr__(self, "eyelids", el)
        object.__setattr__(self, "oral_interior", oi)
        object.__setattr__(self, "affect_expressiveness", ae)

    @property
    def source_sample_start(self) -> int:
        return self.pts_48k

    @property
    def source_sample_end(self) -> int:
        return self.pts_48k + SAMPLES_PER_FRAME

    def to_vector_76d(self) -> np.ndarray:
        vec = np.concatenate(
            [
                self.flame_exp,
                self.jaw_pose,
                self.head_neck_pose,
                self.shoulder_collar,
                self.binocular_gaze,
                self.eyelids,
                self.oral_interior,
                self.affect_expressiveness,
            ],
            axis=0,
        ).astype(np.float32)
        if vec.shape != (CONTROL_DIM_76D,):
            raise ControlContractError(f"Internal 76-D packing mismatch: {vec.shape}")
        return vec

    @classmethod
    def from_vector_76d(
        cls,
        vector_76d: Sequence[float] | np.ndarray,
        *,
        frame_id: int,
        pts_48k: int,
        character_revision: str,
        basis_revision: str = DEFAULT_BASIS_REVISION,
        session_id: str = "oracle-stage2",
        turn_id: int = 0,
        epoch: int = 1,
        beat_tag: str = "C0",
        speaking_active: bool = False,
        interrupt_cut: bool = False,
    ) -> "ControlFrame76D":
        vec = _check_vec("vector_76d", vector_76d, CONTROL_DIM_76D)
        return cls(
            frame_id=frame_id,
            pts_48k=pts_48k,
            character_revision=character_revision,
            basis_revision=basis_revision,
            session_id=session_id,
            turn_id=turn_id,
            epoch=epoch,
            beat_tag=beat_tag,
            speaking_active=speaking_active,
            interrupt_cut=interrupt_cut,
            flame_exp=vec[SLICE_FLAME_EXP],
            jaw_pose=vec[SLICE_JAW_POSE],
            head_neck_pose=vec[SLICE_HEAD_NECK_POSE],
            shoulder_collar=vec[SLICE_SHOULDER_COLLAR],
            binocular_gaze=vec[SLICE_BINOCULAR_GAZE],
            eyelids=vec[SLICE_EYELIDS],
            oral_interior=vec[SLICE_ORAL_INTERIOR],
            affect_expressiveness=vec[SLICE_AFFECT_EXPRESSIVENESS],
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "basis_revision": self.basis_revision,
            "character_revision": self.character_revision,
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "epoch": self.epoch,
            "frame_id": self.frame_id,
            "pts_48k": self.pts_48k,
            "source_sample_start": self.source_sample_start,
            "source_sample_end": self.source_sample_end,
            "rate_hz": SAMPLE_RATE_HZ,
            "fps": VIDEO_FPS,
            "beat_tag": self.beat_tag,
            "speaking_active": self.speaking_active,
            "interrupt_cut": self.interrupt_cut,
            "control_dim": CONTROL_DIM_76D,
            "flame_exp": [round(float(x), 6) for x in self.flame_exp],
            "jaw_pose": [round(float(x), 6) for x in self.jaw_pose],
            "head_neck_pose": [round(float(x), 6) for x in self.head_neck_pose],
            "shoulder_collar": [round(float(x), 6) for x in self.shoulder_collar],
            "binocular_gaze": [round(float(x), 6) for x in self.binocular_gaze],
            "eyelids": [round(float(x), 6) for x in self.eyelids],
            "oral_interior": [round(float(x), 6) for x in self.oral_interior],
            "affect_expressiveness": [round(float(x), 6) for x in self.affect_expressiveness],
        }

    def to_json_line(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=False, separators=(",", ":"))

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ControlFrame76D":
        if int(raw.get("control_dim", CONTROL_DIM_76D)) != CONTROL_DIM_76D:
            raise ControlContractError(
                f"Expected control_dim={CONTROL_DIM_76D}, got {raw.get('control_dim')!r}"
            )
        return cls(
            schema_version=int(raw["schema_version"]),
            basis_revision=str(raw["basis_revision"]),
            character_revision=str(raw["character_revision"]),
            session_id=str(raw.get("session_id", "oracle-stage2")),
            turn_id=int(raw.get("turn_id", 0)),
            epoch=int(raw["epoch"]),
            frame_id=int(raw["frame_id"]),
            pts_48k=int(raw["pts_48k"]),
            beat_tag=str(raw.get("beat_tag", "C0")),
            speaking_active=bool(raw.get("speaking_active", False)),
            interrupt_cut=bool(raw.get("interrupt_cut", False)),
            flame_exp=np.asarray(raw["flame_exp"], dtype=np.float32),
            jaw_pose=np.asarray(raw["jaw_pose"], dtype=np.float32),
            head_neck_pose=np.asarray(raw["head_neck_pose"], dtype=np.float32),
            shoulder_collar=np.asarray(raw["shoulder_collar"], dtype=np.float32),
            binocular_gaze=np.asarray(raw["binocular_gaze"], dtype=np.float32),
            eyelids=np.asarray(raw["eyelids"], dtype=np.float32),
            oral_interior=np.asarray(raw["oral_interior"], dtype=np.float32),
            affect_expressiveness=np.asarray(raw["affect_expressiveness"], dtype=np.float32),
        )


@dataclass(frozen=True)
class ControlSequence76D:
    """Validated monotonic 30 Hz sequence of 76-D causal control frames."""

    frames: tuple[ControlFrame76D, ...]

    def __post_init__(self) -> None:
        if not self.frames:
            raise ControlContractError("ControlSequence76D cannot be empty.")
        ref_basis = self.frames[0].basis_revision
        ref_char = self.frames[0].character_revision
        prev_epoch = self.frames[0].epoch
        for idx, frame in enumerate(self.frames):
            if frame.frame_id != idx:
                raise ControlContractError(
                    f"Non-contiguous frame_id at index {idx}: got {frame.frame_id}"
                )
            expected_pts = idx * SAMPLES_PER_FRAME
            if frame.pts_48k != expected_pts:
                raise ControlContractError(
                    f"Non-monotonic pts_48k at frame {idx}: got {frame.pts_48k}, expected {expected_pts}"
                )
            if frame.basis_revision != ref_basis:
                raise ControlContractError(
                    f"basis_revision mismatch at frame {idx}: {frame.basis_revision!r} != {ref_basis!r}"
                )
            if frame.character_revision != ref_char:
                raise ControlContractError(
                    f"character_revision mismatch at frame {idx}: "
                    f"{frame.character_revision!r} != {ref_char!r}"
                )
            if frame.epoch < prev_epoch:
                raise ControlContractError(
                    f"Regressing epoch at frame {idx}: {frame.epoch} < {prev_epoch}"
                )
            prev_epoch = frame.epoch

    @property
    def basis_revision(self) -> str:
        return self.frames[0].basis_revision

    @property
    def character_revision(self) -> str:
        return self.frames[0].character_revision

    @property
    def total_samples_48k(self) -> int:
        return len(self.frames) * SAMPLES_PER_FRAME

    @property
    def duration_seconds(self) -> float:
        return len(self.frames) / float(VIDEO_FPS)

    def to_matrix(self) -> np.ndarray:
        return np.stack([f.to_vector_76d() for f in self.frames], axis=0)

    def compute_causal_velocities(self) -> np.ndarray:
        """Strictly causal finite-difference velocity dq/dt at 30 Hz (zero future lookahead)."""
        mat = self.to_matrix().astype(np.float64)
        vel = np.zeros_like(mat)
        if len(mat) > 1:
            vel[1:] = (mat[1:] - mat[:-1]) * float(VIDEO_FPS)
        return vel.astype(np.float32)

    def to_jsonl_bytes(self) -> bytes:
        lines = [f.to_json_line() for f in self.frames]
        return ("\n".join(lines) + "\n").encode("utf-8")

    def sha256(self) -> str:
        return hashlib.sha256(self.to_jsonl_bytes()).hexdigest()

    def save_jsonl(self, path: Path) -> str:
        path.parent.mkdir(parents=True, exist_ok=True)
        raw = self.to_jsonl_bytes()
        path.write_bytes(raw)
        return hashlib.sha256(raw).hexdigest()

    @classmethod
    def load_jsonl(cls, path: Path) -> "ControlSequence76D":
        lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        frames = tuple(ControlFrame76D.from_dict(json.loads(ln)) for ln in lines)
        return cls(frames=frames)


# ---------------------------------------------------------------------------
# Pure-NumPy Rotation Helpers (Zero torch/GPU dependency)
# ---------------------------------------------------------------------------


def _euler_xyz_to_matrix(rx_rad: float, ry_rad: float, rz_rad: float) -> np.ndarray:
    cx, sx = math.cos(rx_rad), math.sin(rx_rad)
    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=np.float64)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return (rz @ ry @ rx).astype(np.float32)


def _matrix_to_rotation_6d(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    return np.concatenate([arr[0, :], arr[1, :]], axis=0).astype(np.float32)


def _yaw_pitch_roll_deg_to_axis_angle(
    yaw_deg: float, pitch_deg: float, roll_deg: float
) -> np.ndarray:
    """Matches v3/uika/geometry.py:yaw_pitch_roll_deg_to_axis_angle (+yaw=cam-right, +pitch=chin-down, +roll=CW)."""
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    roll = -math.radians(float(roll_deg))

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float64)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float64)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    R = ry @ rx @ rz
    tr = float(np.trace(R))
    angle = math.acos(float(np.clip((tr - 1.0) * 0.5, -1.0, 1.0)))
    if angle < 1e-6:
        return np.zeros(3, dtype=np.float32)
    axis = np.array(
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]], dtype=np.float64
    ) / (2.0 * math.sin(angle))
    return (axis * angle).astype(np.float32)


# ---------------------------------------------------------------------------
# Deterministic Adapters: 76-D -> Legacy FLEX-1 (135-D), UIKA, LivePortrait
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Flex1LegacyControl:
    """Deterministic 135-D FLEX-1 control packet adapted from ControlFrame76D."""

    vector_135: np.ndarray  # (135,) float32 matching v3/flex1/controls.py exact slices
    exp_100: np.ndarray
    left_eye_6d: np.ndarray
    right_eye_6d: np.ndarray
    eyelids: np.ndarray
    neck_6d: np.ndarray
    jaw_6d: np.ndarray
    head_rot_6d: np.ndarray
    head_trans: np.ndarray
    camera_yaw_deg: float
    camera_pitch_deg: float
    camera_roll_deg: float
    explicit_flame_50_to_100_projection: bool = True
    basis_revision: str = DEFAULT_BASIS_REVISION
    character_revision: str = ""
    frame_id: int = 0
    pts_48k: int = 0


def adapt_76d_to_flex1(
    frame: ControlFrame76D,
    *,
    apply_head_pose_in_camera: bool = True,
) -> Flex1LegacyControl:
    """Deterministically map a 76-D control frame to FLEX-1's exact 135-D layout.

    Explicitly embeds the 50 leading FLAME expression PCs into FLAME-100's leading 50 slots
    (higher-order PCs 50..99 explicitly zeroed and flagged; never silent truncation), maps
    binocular gaze + eyelids + jaw + neck to 6D rotations, and applies single-application pose
    routing (either camera orbit or global head_rot_6d — never double-applied!).
    """
    exp_100 = np.zeros(100, dtype=np.float32)
    exp_100[:50] = frame.flame_exp

    # Bilabial seal overrides jaw opening in the adapted legacy control
    seal = float(np.clip(frame.oral_interior[2], 0.0, 1.0))
    jaw_open = float(frame.jaw_pose[0]) * (1.0 - seal)
    jaw_lat = float(frame.jaw_pose[1]) * (1.0 - seal)
    jaw_6d = _matrix_to_rotation_6d(_euler_xyz_to_matrix(jaw_open, jaw_lat, 0.0))

    # Binocular gaze -> independent left/right 6D eye rotations
    l_yaw, l_pitch, r_yaw, r_pitch = [float(x) for x in frame.binocular_gaze]
    left_eye_6d = _matrix_to_rotation_6d(
        _euler_xyz_to_matrix(math.radians(l_pitch), math.radians(l_yaw), 0.0)
    )
    right_eye_6d = _matrix_to_rotation_6d(
        _euler_xyz_to_matrix(math.radians(r_pitch), math.radians(r_yaw), 0.0)
    )

    eyelids = np.clip(frame.eyelids, 0.0, 1.0).astype(np.float32)

    h_yaw, h_pitch, h_roll, n_yaw, n_pitch, n_roll = [float(x) for x in frame.head_neck_pose]
    neck_6d = _matrix_to_rotation_6d(
        _euler_xyz_to_matrix(math.radians(n_pitch), math.radians(n_yaw), -math.radians(n_roll))
    )

    if apply_head_pose_in_camera:
        # Single-application invariant: head pose routed to calibrated camera, head_rot_6d = I
        head_rot_6d = IDENTITY_ROT_6D.copy()
        cam_yaw, cam_pitch, cam_roll = h_yaw, h_pitch, h_roll
    else:
        head_rot_6d = _matrix_to_rotation_6d(
            _euler_xyz_to_matrix(math.radians(h_pitch), math.radians(h_yaw), -math.radians(h_roll))
        )
        cam_yaw, cam_pitch, cam_roll = 0.0, 0.0, 0.0

    # Torso lean maps to subtle bounded meters translation
    head_trans = np.array(
        [
            float(np.clip(frame.shoulder_collar[2] * 0.02, -0.04, 0.04)),
            float(np.clip(frame.shoulder_collar[4] * 0.01, -0.02, 0.02)),
            float(np.clip(frame.shoulder_collar[3] * 0.02, -0.04, 0.04)),
        ],
        dtype=np.float32,
    )

    vec_135 = np.concatenate(
        [
            exp_100,
            left_eye_6d,
            right_eye_6d,
            eyelids,
            neck_6d,
            jaw_6d,
            head_rot_6d,
            head_trans,
        ],
        axis=0,
    ).astype(np.float32)
    if vec_135.shape != (135,):
        raise ControlContractError(f"FLEX-1 adapter produced shape {vec_135.shape} != (135,)")

    return Flex1LegacyControl(
        vector_135=vec_135,
        exp_100=exp_100,
        left_eye_6d=left_eye_6d,
        right_eye_6d=right_eye_6d,
        eyelids=eyelids,
        neck_6d=neck_6d,
        jaw_6d=jaw_6d,
        head_rot_6d=head_rot_6d,
        head_trans=head_trans,
        camera_yaw_deg=cam_yaw,
        camera_pitch_deg=cam_pitch,
        camera_roll_deg=cam_roll,
        explicit_flame_50_to_100_projection=True,
        basis_revision=frame.basis_revision,
        character_revision=frame.character_revision,
        frame_id=frame.frame_id,
        pts_48k=frame.pts_48k,
    )


@dataclass(frozen=True)
class UikaLegacyControl:
    """Deterministic UIKA FLAME 2023 control packet adapted from ControlFrame76D."""

    expr: np.ndarray  # (100,) float32
    jaw_pose: np.ndarray  # (3,) axis-angle radians
    neck_pose: np.ndarray  # (3,) axis-angle radians
    eyes_pose: np.ndarray  # (6,) left(3) + right(3) axis-angle radians
    global_pose: np.ndarray  # (3,) head axis-angle radians
    eyelids: np.ndarray  # (2,) auxiliary blink hint
    explicit_flame_50_to_100_projection: bool = True
    basis_revision: str = DEFAULT_BASIS_REVISION
    character_revision: str = ""
    frame_id: int = 0
    pts_48k: int = 0


def adapt_76d_to_uika(frame: ControlFrame76D) -> UikaLegacyControl:
    """Deterministically map ControlFrame76D to UIKA's FLAME 2023 axis-angle inputs."""
    expr = np.zeros(100, dtype=np.float32)
    expr[:50] = frame.flame_exp

    seal = float(np.clip(frame.oral_interior[2], 0.0, 1.0))
    jaw_pose = np.array(
        [
            float(frame.jaw_pose[0]) * (1.0 - seal),
            float(frame.jaw_pose[1]) * (1.0 - seal),
            0.0,
        ],
        dtype=np.float32,
    )

    h_yaw, h_pitch, h_roll, n_yaw, n_pitch, n_roll = [float(x) for x in frame.head_neck_pose]
    global_pose = _yaw_pitch_roll_deg_to_axis_angle(h_yaw, h_pitch, h_roll)
    neck_pose = _yaw_pitch_roll_deg_to_axis_angle(n_yaw, n_pitch, n_roll)

    l_yaw, l_pitch, r_yaw, r_pitch = [float(x) for x in frame.binocular_gaze]
    l_eye = _yaw_pitch_roll_deg_to_axis_angle(l_yaw, l_pitch, 0.0)
    r_eye = _yaw_pitch_roll_deg_to_axis_angle(r_yaw, r_pitch, 0.0)
    eyes_pose = np.concatenate([l_eye, r_eye], axis=0).astype(np.float32)

    return UikaLegacyControl(
        expr=expr,
        jaw_pose=jaw_pose,
        neck_pose=neck_pose,
        eyes_pose=eyes_pose,
        global_pose=global_pose,
        eyelids=frame.eyelids.copy(),
        explicit_flame_50_to_100_projection=True,
        basis_revision=frame.basis_revision,
        character_revision=frame.character_revision,
        frame_id=frame.frame_id,
        pts_48k=frame.pts_48k,
    )


def adapt_76d_to_liveportrait(
    frame: ControlFrame76D,
    *,
    clamp_legacy_roll_5deg: bool = False,
) -> dict[str, Any]:
    """Deterministically map ControlFrame76D to v3/portrait/contracts.py ControlState fields."""
    fe = frame.flame_exp
    seal = float(np.clip(frame.oral_interior[2], 0.0, 1.0))
    jaw_norm = float(np.clip(frame.jaw_pose[0] / 0.45, 0.0, 1.0)) * (1.0 - seal)
    spread_phonetic = float(fe[EXP_IDX_LIP_SPREAD_PHONETIC])
    spread_affect = float(frame.affect_expressiveness[0])
    # Combine decoupled affect + phonetic spread for legacy 1-axis LivePortrait, bounded to [0, 1]
    spread_eff = float(np.clip(max(spread_phonetic, spread_affect) * (1.0 - 0.85 * seal), 0.0, 1.0))
    cheek = float(
        np.clip(
            0.5 * (float(fe[EXP_IDX_CHEEK_SQUINT_LEFT]) + float(fe[EXP_IDX_CHEEK_SQUINT_RIGHT])),
            0.0,
            1.0,
        )
    )
    brow_raise = float(
        np.clip(
            max(
                float(fe[EXP_IDX_BROW_INNER_UP]),
                0.5 * (float(fe[EXP_IDX_BROW_OUTER_UP_LEFT]) + float(fe[EXP_IDX_BROW_OUTER_UP_RIGHT])),
            ),
            0.0,
            1.0,
        )
    )
    brow_furrow = float(
        np.clip(
            0.5 * (float(fe[EXP_IDX_BROW_FURROW_LEFT]) + float(fe[EXP_IDX_BROW_FURROW_RIGHT])),
            0.0,
            1.0,
        )
    )
    gaze_x = float(np.clip(0.5 * (frame.binocular_gaze[0] + frame.binocular_gaze[2]) / 20.0, -1.0, 1.0))
    gaze_y = float(np.clip(0.5 * (frame.binocular_gaze[1] + frame.binocular_gaze[3]) / 15.0, -1.0, 1.0))

    h_yaw, h_pitch, h_roll = [float(x) for x in frame.head_neck_pose[:3]]
    if clamp_legacy_roll_5deg:
        h_roll = float(np.clip(h_roll, -5.0, 5.0))

    return {
        "yaw_deg": h_yaw,
        "pitch_deg": h_pitch,
        "roll_deg": h_roll,
        "controls": {
            "jaw": jaw_norm,
            "seal": seal,
            "spread": spread_eff,
            "round": float(np.clip(fe[EXP_IDX_LIP_ROUND_U], 0.0, 1.0)),
            "labiodental": float(np.clip(fe[EXP_IDX_LABIODENTAL_FV], 0.0, 1.0)),
            "cheek": cheek,
            "blink_l": float(frame.eyelids[0]),
            "blink_r": float(frame.eyelids[1]),
            "squint": cheek,
            "brow_raise": brow_raise,
            "brow_furrow": brow_furrow,
            "gaze_x": gaze_x,
            "gaze_y": gaze_y,
        },
        "breath_phase_rad": float(frame.shoulder_collar[5] * 2.0 * math.pi),
        "character_revision": frame.character_revision,
        "basis_revision": frame.basis_revision,
        "epoch": frame.epoch,
        "turn": frame.turn_id,
        "frame_id": frame.frame_id,
        "pts_48k": frame.pts_48k,
    }
