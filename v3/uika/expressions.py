"""FLAME 2023 landmark-grounded expression fitting for the V3 UIKA 5x5 grid and turn clip.

Fits bounded, interpretable FLAME expression (`expr` [100]) and jaw (`jaw_pose` [3])
vectors directly against FLAME 2023's exact 3D landmark basis without borrowing any
external performance clip or padding incompatible LivePortrait coefficients.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch

from .geometry import FlameSkinningEngine

# Standard FLAME 2023 70-landmark layout (17 contour + 51 inner iBUG-68 + 2 eyes):
#   0..16: jaw contour
#   17..21: right brow (-X), 22..26: left brow (+X)
#   27..35: nose bridge & nostrils (30 = nose tip)
#   36..41: right eye (-X): 37,38 upper lid; 40,41 lower lid; 36,39 corners
#   42..47: left eye (+X): 43,44 upper lid; 46,47 lower lid; 42,45 corners
#   48..59: outer lips (48 right corner -X, 54 left corner +X, 51 upper mid, 57 lower mid)
#   60..67: inner lips (61,62,63 upper inner; 65,66,67 lower inner; 60,64 inner corners)
#   68..69: right/left iris/eye centers
RIGHT_EYE_UPPER = (37, 38)
RIGHT_EYE_LOWER = (41, 40)
LEFT_EYE_UPPER = (43, 44)
LEFT_EYE_LOWER = (47, 46)
RIGHT_EYE_ALL = (36, 37, 38, 39, 40, 41)
LEFT_EYE_ALL = (42, 43, 44, 45, 46, 47)
BROWS_ALL = tuple(range(17, 27))
NOSE_ALL = tuple(range(27, 36))
OUTER_MOUTH_UPPER = (49, 50, 51, 52, 53)
OUTER_MOUTH_LOWER = (55, 56, 57, 58, 59)
INNER_MOUTH_UPPER = (61, 62, 63)
INNER_MOUTH_LOWER = (67, 66, 65)
MOUTH_CORNERS_RIGHT = (48, 60)
MOUTH_CORNERS_LEFT = (54, 64)
MOUTH_ALL = tuple(range(48, 68))
JAW_CONTOUR_ALL = tuple(range(0, 17))
CHIN_INDEX = 8
NOSE_TIP_INDEX = 30


@dataclass(frozen=True)
class FlameExpressionPreset:
    """Bounded FLAME 2023 expression & articulation parameters for one semantic preset."""

    name: str
    expr: list[float]       # [100]
    jaw_pose: list[float]   # [3] axis-angle radians
    neck_pose: list[float]  # [3] axis-angle radians
    eyes_pose: list[float]  # [6] axis-angle radians
    diagnostics: dict[str, float]

    def to_tensors(self, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
        return {
            "expr": torch.tensor(self.expr, dtype=torch.float32, device=device),
            "jaw_pose": torch.tensor(self.jaw_pose, dtype=torch.float32, device=device),
            "neck_pose": torch.tensor(self.neck_pose, dtype=torch.float32, device=device),
            "eyes_pose": torch.tensor(self.eyes_pose, dtype=torch.float32, device=device),
        }

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def verify_flame_landmark_ordering(neutral_lmk: torch.Tensor) -> dict[str, float]:
    """Verify the 70 FLAME landmarks follow the expected iBUG-68 + 2-eyes anatomical layout."""
    if neutral_lmk.shape != (70, 3):
        raise ValueError(f"Expected neutral_lmk shape (70, 3), got {tuple(neutral_lmk.shape)}")
    lmk = neutral_lmk.detach().cpu()

    right_eye_x = float(lmk[list(RIGHT_EYE_ALL), 0].mean().item())
    left_eye_x = float(lmk[list(LEFT_EYE_ALL), 0].mean().item())
    eyes_y = float(lmk[list(RIGHT_EYE_ALL + LEFT_EYE_ALL), 1].mean().item())
    nose_y = float(lmk[NOSE_TIP_INDEX, 1].item())
    mouth_y = float(lmk[list(MOUTH_ALL), 1].mean().item())
    chin_y = float(lmk[CHIN_INDEX, 1].item())
    mouth_r_x = float(lmk[48, 0].item())
    mouth_l_x = float(lmk[54, 0].item())

    if not (right_eye_x < 0.0 < left_eye_x):
        raise ValueError(
            f"Unexpected eye X ordering: right_eye_x={right_eye_x:.4f}, left_eye_x={left_eye_x:.4f}"
        )
    if not (eyes_y > nose_y > mouth_y > chin_y):
        raise ValueError(
            f"Unexpected vertical ordering: eyes_y={eyes_y:.4f}, nose_y={nose_y:.4f}, "
            f"mouth_y={mouth_y:.4f}, chin_y={chin_y:.4f}"
        )
    if not (mouth_r_x < 0.0 < mouth_l_x):
        raise ValueError(
            f"Unexpected mouth corner X ordering: right={mouth_r_x:.4f}, left={mouth_l_x:.4f}"
        )

    right_gap = float(
        (lmk[list(RIGHT_EYE_UPPER), 1] - lmk[list(RIGHT_EYE_LOWER), 1]).mean().item()
    )
    left_gap = float(
        (lmk[list(LEFT_EYE_UPPER), 1] - lmk[list(LEFT_EYE_LOWER), 1]).mean().item()
    )
    mouth_width = mouth_l_x - mouth_r_x
    mouth_inner_gap = float(
        (lmk[list(INNER_MOUTH_UPPER), 1] - lmk[list(INNER_MOUTH_LOWER), 1]).mean().item()
    )
    return {
        "right_eye_aperture_m": right_gap,
        "left_eye_aperture_m": left_gap,
        "mouth_width_m": mouth_width,
        "mouth_inner_gap_m": mouth_inner_gap,
        "nose_z_m": float(lmk[NOSE_TIP_INDEX, 2].item()),
    }


def compute_landmark_expression_jacobian(engine: FlameSkinningEngine) -> torch.Tensor:
    """Compute exact analytic Jacobian J [70, 3, expr_dim] of 3D landmarks w.r.t. expr."""
    if engine.faces is None:
        raise ValueError("FlameSkinningEngine requires template faces to compute landmark Jacobian")
    expr_dirs = engine.shapedirs[:, :, engine.n_shape_params :].detach().cpu().float()  # [5023, 3, E]
    faces = engine.faces.detach().cpu().long()
    lmk_f_idx = engine.full_lmk_faces_idx[0].detach().cpu().long()  # [70]
    lmk_bary = engine.full_lmk_bary_coords[0].detach().cpu().float()  # [70, 3]

    tri_v_idx = faces[lmk_f_idx]  # [70, 3]
    tri_dirs = expr_dirs[tri_v_idx]  # [70, 3, 3, E] (lmk, corner, xyz, expr)
    jac = torch.einsum("lf,lfce->lce", lmk_bary, tri_dirs)  # [70, 3, E]
    return jac


def _solve_weighted_ridge(
    J: np.ndarray,
    target_delta: np.ndarray,
    weights: np.ndarray,
    *,
    ridge_lambda: float = 1e-4,
    max_abs_coeff: float = 3.0,
) -> np.ndarray:
    """Solve min_e ||sqrt(w) * (J e - target_delta)||^2 + lambda ||e||^2 with box clamp."""
    L, C, E = J.shape
    A = J.reshape(L * C, E)
    b = target_delta.reshape(L * C)
    w = weights.reshape(L * C)
    sw = np.sqrt(np.maximum(w, 0.0))
    Aw = A * sw[:, None]
    bw = b * sw
    lhs = Aw.T @ Aw + float(ridge_lambda) * np.eye(E, dtype=np.float64)
    rhs = Aw.T @ bw
    e = np.linalg.solve(lhs, rhs)
    return np.clip(e, -float(max_abs_coeff), float(max_abs_coeff)).astype(np.float32)


def _measure_landmark_diagnostics(
    neutral_lmk: torch.Tensor,
    posed_lmk: torch.Tensor,
) -> dict[str, float]:
    n = neutral_lmk.detach().cpu()
    p = posed_lmk.detach().cpu()

    def _eye_gap(arr: torch.Tensor) -> float:
        rg = (arr[list(RIGHT_EYE_UPPER), 1] - arr[list(RIGHT_EYE_LOWER), 1]).mean()
        lg = (arr[list(LEFT_EYE_UPPER), 1] - arr[list(LEFT_EYE_LOWER), 1]).mean()
        return float(0.5 * (rg + lg))

    def _inner_mouth_gap(arr: torch.Tensor) -> float:
        return float((arr[list(INNER_MOUTH_UPPER), 1] - arr[list(INNER_MOUTH_LOWER), 1]).mean())

    def _mouth_width(arr: torch.Tensor) -> float:
        return float(arr[54, 0] - arr[48, 0])

    def _lip_z(arr: torch.Tensor) -> float:
        return float(arr[[51, 57, 62, 66], 2].mean())

    n_eye = max(_eye_gap(n), 1e-6)
    p_eye = _eye_gap(p)
    n_width = max(_mouth_width(n), 1e-6)
    p_width = _mouth_width(p)

    eye_disp_mm = float((p[list(RIGHT_EYE_ALL + LEFT_EYE_ALL)] - n[list(RIGHT_EYE_ALL + LEFT_EYE_ALL)]).norm(dim=-1).mean() * 1000.0)
    mouth_disp_mm = float((p[list(MOUTH_ALL)] - n[list(MOUTH_ALL)]).norm(dim=-1).mean() * 1000.0)

    return {
        "eye_aperture_ratio": float(p_eye / n_eye),
        "eye_aperture_mm": float(p_eye * 1000.0),
        "inner_mouth_gap_mm": float(_inner_mouth_gap(p) * 1000.0),
        "inner_mouth_gap_delta_mm": float((_inner_mouth_gap(p) - _inner_mouth_gap(n)) * 1000.0),
        "mouth_width_ratio": float(p_width / n_width),
        "lip_protrusion_delta_mm": float((_lip_z(p) - _lip_z(n)) * 1000.0),
        "eye_mean_disp_mm": eye_disp_mm,
        "mouth_mean_disp_mm": mouth_disp_mm,
    }


def build_grid_expression_presets(
    engine: FlameSkinningEngine,
    *,
    ridge_lambda: float = 1e-6,
    max_abs_coeff: float = 3.0,
) -> dict[str, FlameExpressionPreset]:
    """Fit FLAME 2023 presets for {neutral, blink, seal, open, round} from the exact 3D basis."""
    device = engine.v_template.device
    zeros_shape = torch.zeros((1, engine.n_shape_params), dtype=torch.float32, device=device)
    zeros_expr = torch.zeros((1, engine.n_expr_params), dtype=torch.float32, device=device)
    zeros_3 = torch.zeros((1, 3), dtype=torch.float32, device=device)
    zeros_6 = torch.zeros((1, 6), dtype=torch.float32, device=device)

    neutral_lmk = engine.compute_mesh_and_landmarks(
        shape=zeros_shape,
        expr=zeros_expr,
        rotation=zeros_3,
        neck=zeros_3,
        jaw=zeros_3,
        eyes=zeros_6,
        translation=zeros_3,
    )["landmarks"][0].detach().cpu()

    base_stats = verify_flame_landmark_ordering(neutral_lmk)
    J = compute_landmark_expression_jacobian(engine).numpy().astype(np.float64)

    presets: dict[str, FlameExpressionPreset] = {}

    def _finalize(
        name: str,
        expr_np: np.ndarray,
        jaw_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
        neck_vec: tuple[float, float, float] = (0.0, 0.0, 0.0),
        eyes_vec: tuple[float, float, float, float, float, float] = (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
        ),
    ) -> FlameExpressionPreset:
        expr_t = torch.from_numpy(expr_np).float().to(device).unsqueeze(0)
        jaw_t = torch.tensor(jaw_vec, dtype=torch.float32, device=device).unsqueeze(0)
        neck_t = torch.tensor(neck_vec, dtype=torch.float32, device=device).unsqueeze(0)
        eyes_t = torch.tensor(eyes_vec, dtype=torch.float32, device=device).unsqueeze(0)
        posed_lmk = engine.compute_mesh_and_landmarks(
            shape=zeros_shape,
            expr=expr_t,
            rotation=zeros_3,
            neck=neck_t,
            jaw=jaw_t,
            eyes=eyes_t,
            translation=zeros_3,
        )["landmarks"][0].detach().cpu()
        diag = _measure_landmark_diagnostics(neutral_lmk, posed_lmk)
        diag["expr_l2_norm"] = float(np.linalg.norm(expr_np))
        diag["expr_max_abs"] = float(np.max(np.abs(expr_np)))
        diag["jaw_x_rad"] = float(jaw_vec[0])
        return FlameExpressionPreset(
            name=name,
            expr=[float(x) for x in expr_np.tolist()],
            jaw_pose=[float(x) for x in jaw_vec],
            neck_pose=[float(x) for x in neck_vec],
            eyes_pose=[float(x) for x in eyes_vec],
            diagnostics=diag,
        )

    # 1. Neutral
    presets["neutral"] = _finalize("neutral", np.zeros(engine.n_expr_params, dtype=np.float32))

    # 2. Blink: bring upper eyelids cleanly down onto lower eyelids, zero leakage into mouth/nose.
    target = np.zeros((70, 3), dtype=np.float64)
    weights = np.zeros((70, 3), dtype=np.float64)
    for u_idx, l_idx in zip(RIGHT_EYE_UPPER, RIGHT_EYE_LOWER):
        dy = float(neutral_lmk[l_idx, 1] - neutral_lmk[u_idx, 1])
        target[u_idx, 1] = dy * 1.15
        weights[u_idx, 1] = 80.0
        target[l_idx, 1] = -dy * 0.15
        weights[l_idx, 1] = 20.0
    for u_idx, l_idx in zip(LEFT_EYE_UPPER, LEFT_EYE_LOWER):
        dy = float(neutral_lmk[l_idx, 1] - neutral_lmk[u_idx, 1])
        target[u_idx, 1] = dy * 1.15
        weights[u_idx, 1] = 80.0
        target[l_idx, 1] = -dy * 0.15
        weights[l_idx, 1] = 20.0
    for idx in MOUTH_ALL + NOSE_ALL + JAW_CONTOUR_ALL:
        weights[idx, :] = 12.0
    for idx in BROWS_ALL:
        weights[idx, :] = 2.0
    blink_expr = _solve_weighted_ridge(
        J, target, weights, ridge_lambda=ridge_lambda, max_abs_coeff=max_abs_coeff
    )
    presets["blink"] = _finalize("blink", blink_expr)

    # 3. Seal: firm bilabial closure (/m/, /p/, /b/) with relaxed eyes and no grin leakage.
    target = np.zeros((70, 3), dtype=np.float64)
    weights = np.zeros((70, 3), dtype=np.float64)
    lip_mid_y = float(
        0.5
        * (
            neutral_lmk[list(INNER_MOUTH_UPPER), 1].mean()
            + neutral_lmk[list(INNER_MOUTH_LOWER), 1].mean()
        )
    )
    for u_idx in INNER_MOUTH_UPPER:
        target[u_idx, 1] = (lip_mid_y - float(neutral_lmk[u_idx, 1])) - 0.0025
        target[u_idx, 2] = -0.0020
        weights[u_idx, 1] = 70.0
        weights[u_idx, 2] = 15.0
    for l_idx in INNER_MOUTH_LOWER:
        target[l_idx, 1] = (lip_mid_y - float(neutral_lmk[l_idx, 1])) + 0.0025
        target[l_idx, 2] = -0.0020
        weights[l_idx, 1] = 70.0
        weights[l_idx, 2] = 15.0
    for u_idx in (50, 51, 52):
        target[u_idx, 1] = -0.0020
        weights[u_idx, 1] = 25.0
    for l_idx in (56, 57, 58):
        target[l_idx, 1] = +0.0025
        weights[l_idx, 1] = 25.0
    for idx in MOUTH_CORNERS_RIGHT + MOUTH_CORNERS_LEFT:
        weights[idx, :] = 15.0
    for idx in RIGHT_EYE_ALL + LEFT_EYE_ALL + BROWS_ALL + NOSE_ALL:
        weights[idx, :] = 18.0
    seal_expr = _solve_weighted_ridge(
        J, target, weights, ridge_lambda=ridge_lambda * 2.0, max_abs_coeff=max_abs_coeff
    )
    presets["seal"] = _finalize("seal", seal_expr)

    # 4. Open (/a/): clear mandibular drop + relaxed lip separation exposing oral interior/teeth.
    jaw_open_rad = 0.24
    jaw_only_lmk = engine.compute_mesh_and_landmarks(
        shape=zeros_shape,
        expr=zeros_expr,
        rotation=zeros_3,
        neck=zeros_3,
        jaw=torch.tensor([[jaw_open_rad, 0.0, 0.0]], dtype=torch.float32, device=device),
        eyes=zeros_6,
        translation=zeros_3,
    )["landmarks"][0].detach().cpu()

    target = np.zeros((70, 3), dtype=np.float64)
    weights = np.zeros((70, 3), dtype=np.float64)
    # Gently lift upper lip slightly and open lower inner lip beyond pure jaw drop for clean /a/.
    for u_idx in INNER_MOUTH_UPPER:
        target[u_idx, 1] = +0.0025
        weights[u_idx, 1] = 35.0
    for l_idx in INNER_MOUTH_LOWER:
        target[l_idx, 1] = -0.0030
        weights[l_idx, 1] = 35.0
    for idx in (50, 51, 52):
        target[idx, 1] = +0.0020
        weights[idx, 1] = 20.0
    for idx in MOUTH_CORNERS_RIGHT + MOUTH_CORNERS_LEFT:
        target[idx, 0] = 0.0
        weights[idx, 0] = 10.0
    for idx in RIGHT_EYE_ALL + LEFT_EYE_ALL + BROWS_ALL + NOSE_ALL:
        # Cancel any subtle eye/nose shift relative to neutral
        target[idx, :] = (neutral_lmk[idx] - jaw_only_lmk[idx]).numpy()
        weights[idx, :] = 20.0
    open_expr = _solve_weighted_ridge(
        J, target, weights, ridge_lambda=ridge_lambda * 3.0, max_abs_coeff=max_abs_coeff
    )
    presets["open"] = _finalize("open", open_expr, jaw_vec=(jaw_open_rad, 0.0, 0.0))

    # 5. Round (/u/ "oo"): narrow mouth corners inward, protrude lips forward (+Z), slight jaw drop.
    jaw_round_rad = 0.11
    mouth_w = base_stats["mouth_width_m"]
    target = np.zeros((70, 3), dtype=np.float64)
    weights = np.zeros((70, 3), dtype=np.float64)
    corner_inward = mouth_w * 0.16
    for idx in MOUTH_CORNERS_RIGHT:
        target[idx, 0] = +corner_inward  # right corner (-X) moves toward 0 (+X)
        target[idx, 2] = +0.003
        weights[idx, 0] = 80.0
        weights[idx, 2] = 20.0
    for idx in MOUTH_CORNERS_LEFT:
        target[idx, 0] = -corner_inward  # left corner (+X) moves toward 0 (-X)
        target[idx, 2] = +0.003
        weights[idx, 0] = 80.0
        weights[idx, 2] = 20.0
    for idx in OUTER_MOUTH_UPPER + OUTER_MOUTH_LOWER:
        target[idx, 2] = +0.0075
        weights[idx, 2] = 45.0
    for idx in INNER_MOUTH_UPPER:
        target[idx, 1] = +0.0010
        target[idx, 2] = +0.0065
        weights[idx, 1] = 20.0
        weights[idx, 2] = 35.0
    for idx in INNER_MOUTH_LOWER:
        target[idx, 1] = -0.0020
        target[idx, 2] = +0.0065
        weights[idx, 1] = 20.0
        weights[idx, 2] = 35.0
    for idx in RIGHT_EYE_ALL + LEFT_EYE_ALL + BROWS_ALL + NOSE_ALL:
        weights[idx, :] = 18.0
    round_expr = _solve_weighted_ridge(
        J, target, weights, ridge_lambda=ridge_lambda * 2.0, max_abs_coeff=max_abs_coeff
    )
    presets["round"] = _finalize("round", round_expr, jaw_vec=(jaw_round_rad, 0.0, 0.0))

    return presets
