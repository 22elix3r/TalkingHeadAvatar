"""FLAME LBS skinning, covariance-corrected Gaussian pose, inverse-camera diagnosis, and RGBA math.

All functions in this module are pure PyTorch/NumPy and run identically on CPU and CUDA
with zero pickle, pytorch3d, or diff_gaussian_rasterization import requirements.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Mapping

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

PoseMode = Literal[
    "original_pose",
    "covariance_corrected_pose",
    "covariance_corrected_lbs",
    "inverse_camera",
]


@dataclass
class CanonicalGaussians:
    """Cached canonical 3D Gaussian head attributes from UIKA gs_decoder."""

    xyz: torch.Tensor       # [N, 3] float32 canonical rest positions (v_cano + offset)
    opacity: torch.Tensor   # [N, 1] float32 in [0, 1]
    rotation: torch.Tensor  # [N, 4] float32 unit quaternions (w, x, y, z)
    scaling: torch.Tensor   # [N, 3] float32 positive scales
    shs: torch.Tensor       # [N, 3] or [N, 1, 3] float32 RGB in [0, 1]
    offset: torch.Tensor    # [N, 3] float32 decoded offset from v_cano
    betas: torch.Tensor     # [300] float32 canonical shape vector (zeros when cano_shape=True)

    def to(self, device: torch.device | str) -> "CanonicalGaussians":
        return CanonicalGaussians(
            xyz=self.xyz.to(device),
            opacity=self.opacity.to(device),
            rotation=self.rotation.to(device),
            scaling=self.scaling.to(device),
            shs=self.shs.to(device),
            offset=self.offset.to(device),
            betas=self.betas.to(device),
        )

    def cpu(self) -> "CanonicalGaussians":
        return self.to("cpu")

    def state_dict_tensors(self) -> dict[str, torch.Tensor]:
        return {
            "xyz": self.xyz.detach().cpu().float().contiguous(),
            "opacity": self.opacity.detach().cpu().float().contiguous(),
            "rotation": self.rotation.detach().cpu().float().contiguous(),
            "scaling": self.scaling.detach().cpu().float().contiguous(),
            "shs": self.shs.detach().cpu().float().contiguous(),
            "offset": self.offset.detach().cpu().float().contiguous(),
            "betas": self.betas.detach().cpu().float().contiguous(),
        }

    @classmethod
    def from_tensors(cls, tensors: Mapping[str, torch.Tensor]) -> "CanonicalGaussians":
        required = ("xyz", "opacity", "rotation", "scaling", "shs", "offset", "betas")
        missing = [k for k in required if k not in tensors]
        if missing:
            raise ValueError(f"CanonicalGaussians missing keys: {missing}")
        return cls(
            xyz=tensors["xyz"].float(),
            opacity=tensors["opacity"].float(),
            rotation=tensors["rotation"].float(),
            scaling=tensors["scaling"].float(),
            shs=tensors["shs"].float(),
            offset=tensors["offset"].float(),
            betas=tensors["betas"].float(),
        )


def batch_rodrigues(rot_vecs: torch.Tensor, epsilon: float = 1e-8) -> torch.Tensor:
    """Exact match to FLAME lbs.batch_rodrigues (axis-angle [B, 3] -> SO(3) [B, 3, 3])."""
    batch_size = rot_vecs.shape[0]
    device = rot_vecs.device
    dtype = rot_vecs.dtype

    angle = torch.norm(rot_vecs + epsilon, dim=1, keepdim=True)
    rot_dir = rot_vecs / angle

    cos = torch.cos(angle).unsqueeze(1)
    sin = torch.sin(angle).unsqueeze(1)

    rx, ry, rz = torch.split(rot_dir, 1, dim=1)
    zeros = torch.zeros((batch_size, 1), dtype=dtype, device=device)
    K = torch.cat([zeros, -rz, ry, rz, zeros, -rx, -ry, rx, zeros], dim=1).view(
        batch_size, 3, 3
    )
    ident = torch.eye(3, dtype=dtype, device=device).unsqueeze(0)
    return ident + sin * K + (1.0 - cos) * torch.bmm(K, K)


def yaw_pitch_roll_deg_to_axis_angle(
    yaw_deg: float,
    pitch_deg: float = 0.0,
    roll_deg: float = 0.0,
) -> torch.Tensor:
    """Convert right-handed camera-facing head pose degrees to FLAME axis-angle [3].

    FLAME coordinate convention:
      +X: subject left (camera right when camera looks along -Z toward +Z nose)
      +Y: up
      +Z: forward (nose out toward camera)

    Therefore:
      +yaw around +Y turns the nose (+Z) toward +X (subject left / camera right).
      +pitch around +X pitches the nose (+Z) downward toward -Y (chin down).
      +roll around +Z tilts top of head (+Y) toward -X (viewer-left, CCW in image);
      negating roll around +Z makes positive roll clockwise in the image, matching
      v3/character/manifest.json (`roll_positive: clockwise_in_image`).
    """
    yaw = math.radians(float(yaw_deg))
    pitch = math.radians(float(pitch_deg))
    roll = -math.radians(float(roll_deg))

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    ry = torch.tensor(
        [[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float64
    )
    rx = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=torch.float64
    )
    rz = torch.tensor(
        [[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64
    )
    R = ry @ rx @ rz
    return matrix_to_axis_angle(R.float())


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix [..., 3, 3] to axis-angle [..., 3]."""
    q = matrix_to_quaternion_wxyz(R)
    w = q[..., 0].clamp(-1.0, 1.0)
    xyz = q[..., 1:]
    sin_half = torch.linalg.norm(xyz, dim=-1, keepdim=True)
    # Choose shortest arc (w >= 0)
    sign = torch.where(w < 0.0, -1.0, 1.0).unsqueeze(-1)
    w_pos = (w * sign.squeeze(-1)).clamp(-1.0, 1.0)
    xyz_pos = xyz * sign
    half_angle = torch.atan2(sin_half.squeeze(-1), w_pos)
    angle = 2.0 * half_angle
    small = sin_half.squeeze(-1) < 1e-6
    scale = torch.where(
        small,
        2.0 * torch.ones_like(angle),
        angle / sin_half.squeeze(-1).clamp_min(1e-8),
    )
    return xyz_pos * scale.unsqueeze(-1)


def matrix_to_quaternion_wxyz(R: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrix [..., 3, 3] to normalized (w, x, y, z) quaternion."""
    batch_shape = R.shape[:-2]
    m = R.reshape(-1, 3, 3)
    m00, m01, m02 = m[:, 0, 0], m[:, 0, 1], m[:, 0, 2]
    m10, m11, m12 = m[:, 1, 0], m[:, 1, 1], m[:, 1, 2]
    m20, m21, m22 = m[:, 2, 0], m[:, 2, 1], m[:, 2, 2]

    trace = m00 + m11 + m22
    q = torch.empty((m.shape[0], 4), dtype=R.dtype, device=R.device)

    # Numerically stable 4-branch Shepperd conversion.
    c0 = trace > 0.0
    c1 = (~c0) & (m00 >= m11) & (m00 >= m22)
    c2 = (~c0) & (~c1) & (m11 >= m22)
    c3 = (~c0) & (~c1) & (~c2)

    if c0.any():
        s = torch.sqrt((trace[c0] + 1.0).clamp_min(1e-12)) * 2.0
        q[c0, 0] = 0.25 * s
        q[c0, 1] = (m21[c0] - m12[c0]) / s
        q[c0, 2] = (m02[c0] - m20[c0]) / s
        q[c0, 3] = (m10[c0] - m01[c0]) / s
    if c1.any():
        s = torch.sqrt((1.0 + m00[c1] - m11[c1] - m22[c1]).clamp_min(1e-12)) * 2.0
        q[c1, 0] = (m21[c1] - m12[c1]) / s
        q[c1, 1] = 0.25 * s
        q[c1, 2] = (m01[c1] + m10[c1]) / s
        q[c1, 3] = (m02[c1] + m20[c1]) / s
    if c2.any():
        s = torch.sqrt((1.0 + m11[c2] - m00[c2] - m22[c2]).clamp_min(1e-12)) * 2.0
        q[c2, 0] = (m02[c2] - m20[c2]) / s
        q[c2, 1] = (m01[c2] + m10[c2]) / s
        q[c2, 2] = 0.25 * s
        q[c2, 3] = (m12[c2] + m21[c2]) / s
    if c3.any():
        s = torch.sqrt((1.0 + m22[c3] - m00[c3] - m11[c3]).clamp_min(1e-12)) * 2.0
        q[c3, 0] = (m10[c3] - m01[c3]) / s
        q[c3, 1] = (m02[c3] + m20[c3]) / s
        q[c3, 2] = (m12[c3] + m21[c3]) / s
        q[c3, 3] = 0.25 * s

    q = F.normalize(q, dim=-1)
    return q.reshape(*batch_shape, 4)


def quaternion_to_matrix_wxyz(q: torch.Tensor) -> torch.Tensor:
    """Convert (w, x, y, z) quaternion [..., 4] to rotation matrix [..., 3, 3].

    Matches 3DGS / diff-gaussian-rasterization `computeCov3D` convention:
    r = q[0], x = q[1], y = q[2], z = q[3].
    """
    q = F.normalize(q, dim=-1)
    r, x, y, z = q.unbind(dim=-1)
    R = torch.stack(
        [
            1.0 - 2.0 * (y * y + z * z),
            2.0 * (x * y - r * z),
            2.0 * (x * z + r * y),
            2.0 * (x * y + r * z),
            1.0 - 2.0 * (x * x + z * z),
            2.0 * (y * z - r * x),
            2.0 * (x * z - r * y),
            2.0 * (y * z + r * x),
            1.0 - 2.0 * (x * x + y * y),
        ],
        dim=-1,
    )
    return R.reshape(*q.shape[:-1], 3, 3)


def quaternion_multiply_wxyz(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton product q1 * q2 in (w, x, y, z) convention so R(q1*q2) == R(q1) @ R(q2)."""
    w1, x1, y1, z1 = q1.unbind(dim=-1)
    w2, x2, y2, z2 = q2.unbind(dim=-1)
    return torch.stack(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dim=-1,
    )


def rotate_gaussian_quaternions(q_local: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """Left-compose 3D rotation R ([3, 3] or [N, 3, 3]) onto local quaternions [N, 4]."""
    q_rot = matrix_to_quaternion_wxyz(R.to(dtype=q_local.dtype, device=q_local.device))
    if q_rot.ndim == 1:
        q_rot = q_rot.unsqueeze(0).expand_as(q_local)
    return F.normalize(quaternion_multiply_wxyz(q_rot, q_local), dim=-1)


def polar_rotation_from_linear(M: torch.Tensor) -> torch.Tensor:
    """Extract nearest proper SO(3) rotation from 3x3 linear matrix batch [..., 3, 3]."""
    U, _, Vh = torch.linalg.svd(M)
    R = U @ Vh
    det = torch.linalg.det(R)
    # Fix improper reflection if det < 0
    fix = torch.ones_like(det)
    fix = torch.where(det < 0.0, -fix, fix)
    U_adj = U.clone()
    U_adj[..., :, -1] *= fix.unsqueeze(-1)
    return U_adj @ Vh


def compute_gaussian_cov3d(
    scaling: torch.Tensor, rotation_wxyz: torch.Tensor
) -> torch.Tensor:
    """Compute world-space 3D covariance Sigma = R @ diag(s^2) @ R^T, shape [..., 3, 3]."""
    R = quaternion_to_matrix_wxyz(rotation_wxyz)
    RS = R * scaling.unsqueeze(-2)
    return RS @ RS.transpose(-1, -2)


def _transform_mat(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    return torch.cat([F.pad(R, [0, 0, 0, 1]), F.pad(t, [0, 0, 0, 1], value=1.0)], dim=2)


def batch_rigid_transform(
    rot_mats: torch.Tensor,
    joints: torch.Tensor,
    parents: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact match to FLAME lbs.batch_rigid_transform."""
    joints_col = joints.unsqueeze(-1)
    rel_joints = joints_col.clone().contiguous()
    rel_joints[:, 1:] = rel_joints[:, 1:] - joints_col[:, parents[1:]]

    transforms_mat = _transform_mat(
        rot_mats.reshape(-1, 3, 3),
        rel_joints.reshape(-1, 3, 1),
    ).reshape(-1, joints.shape[1], 4, 4)

    chain = [transforms_mat[:, 0]]
    for i in range(1, parents.shape[0]):
        chain.append(torch.matmul(chain[int(parents[i].item())], transforms_mat[:, i]))
    transforms = torch.stack(chain, dim=1)
    posed_joints = transforms[:, :, :3, 3]

    joints_homo = F.pad(joints_col, [0, 0, 0, 1])
    rel_transforms = transforms - F.pad(
        torch.matmul(transforms, joints_homo), [3, 0, 0, 0, 0, 0, 0, 0]
    )
    return posed_joints, rel_transforms


def blend_shapes(betas: torch.Tensor, shape_disps: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bl,mkl->bmk", [betas, shape_disps])


def vertices2joints(J_regressor: torch.Tensor, vertices: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bik,ji->bjk", [vertices, J_regressor])


def vertices2landmarks(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    lmk_faces_idx: torch.Tensor,
    lmk_bary_coords: torch.Tensor,
) -> torch.Tensor:
    batch_size, num_verts = vertices.shape[:2]
    device = vertices.device
    lmk_faces = torch.index_select(faces, 0, lmk_faces_idx.reshape(-1)).reshape(
        batch_size, -1, 3
    )
    lmk_faces = lmk_faces + (
        torch.arange(batch_size, dtype=torch.long, device=device).reshape(-1, 1, 1)
        * num_verts
    )
    lmk_vertices = vertices.reshape(-1, 3)[lmk_faces].reshape(batch_size, -1, 3, 3)
    return torch.einsum("blfi,blf->bli", [lmk_vertices, lmk_bary_coords])


class FlameSkinningEngine(nn.Module):
    """Pickle-free, pytorch3d-free exact FLAME 2023 UV skinning engine.

    Uses the 18 validated FLAME buffers embedded in uika.safetensors (plus optional
    plain-text OBJ faces for 3D landmark evaluation).
    """

    def __init__(
        self,
        flame_buffers: Mapping[str, torch.Tensor],
        *,
        faces: torch.Tensor | None = None,
        n_shape_params: int = 300,
        n_expr_params: int = 100,
    ) -> None:
        super().__init__()
        self.n_shape_params = int(n_shape_params)
        self.n_expr_params = int(n_expr_params)

        def _get(name: str) -> torch.Tensor:
            if name in flame_buffers:
                return flame_buffers[name]
            prefixed = f"renderer.flame_model.{name}"
            if prefixed in flame_buffers:
                return flame_buffers[prefixed]
            raise KeyError(f"Missing FLAME buffer: {name}")

        for buf_name in (
            "v_template",
            "shapedirs",
            "posedirs",
            "J_regressor",
            "parents",
            "lbs_weights",
            "neck_kin_chain",
            "full_lmk_faces_idx",
            "full_lmk_bary_coords",
            "valid_mask_flatten",
            "pix_to_v_idx_flatten",
            "pix_bary_flatten",
            "uv_color_flatten",
            "v_template_pix",
            "lbs_weights_pix",
            "J_regressor_pix",
            "posedirs_pix",
            "shapedirs_pix",
        ):
            self.register_buffer(buf_name, _get(buf_name).detach().clone().contiguous())

        self.joint_num = int(self.J_regressor.shape[0])
        self.vertex_num = int(self.v_template.shape[0])
        if faces is not None:
            self.register_buffer("faces", faces.detach().clone().long().contiguous(), persistent=False)
        else:
            self.faces = None

    def get_cano_verts(self, shape_params: torch.Tensor) -> torch.Tensor:
        batch_size = shape_params.shape[0]
        template = self.v_template_pix.unsqueeze(0).expand(batch_size, -1, -1)
        return template + blend_shapes(
            shape_params.float(),
            self.shapedirs_pix[:, :, : self.n_shape_params],
        )

    def _compute_joint_transforms(
        self,
        shape: torch.Tensor,
        expr: torch.Tensor,
        rotation: torch.Tensor,
        neck: torch.Tensor,
        jaw: torch.Tensor,
        eyes: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size = expr.shape[0]
        betas = torch.cat([shape, expr], dim=1)
        full_pose = torch.cat([rotation, neck, jaw, eyes], dim=1)

        template = self.v_template.unsqueeze(0).expand(batch_size, -1, -1)
        v_shaped = template + blend_shapes(betas, self.shapedirs)
        J_rest = vertices2joints(self.J_regressor, v_shaped)

        rot_mats = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(batch_size, -1, 3, 3)
        J_transformed, A = batch_rigid_transform(rot_mats, J_rest, self.parents)
        return A, J_transformed, J_rest, rot_mats

    def compute_root_rigid_transform(
        self,
        *,
        shape: torch.Tensor,
        expr: torch.Tensor,
        rotation: torch.Tensor,
        translation: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return exact rigid head-to-world transform G_head [V, 4, 4], R_root [V, 3, 3], J0 [V, 3].

        Because FLAME root rotation R_0 acts at root joint J_0 (which depends only on
        shape and expr) and posedirs exclude joint 0, any point p_local produced with
        rotation=0, translation=0 satisfies:
            p_world = R_0 @ (p_local - J_0) + J_0 + translation = G_head @ p_local
        identically for all neck, jaw, eye, and expression parameters.
        """
        v = expr.shape[0]
        shape_v = shape.expand(v, -1) if shape.shape[0] == 1 else shape
        betas = torch.cat([shape_v, expr], dim=1)
        template = self.v_template.unsqueeze(0).expand(v, -1, -1)
        v_shaped = template + blend_shapes(betas, self.shapedirs)
        J0 = vertices2joints(self.J_regressor, v_shaped)[:, 0, :]  # [V, 3]
        R0 = batch_rodrigues(rotation.reshape(-1, 3)).reshape(v, 3, 3)
        t_eff = J0 - torch.einsum("bij,bj->bi", R0, J0) + translation  # [V, 3]

        G_head = torch.eye(4, dtype=expr.dtype, device=expr.device).unsqueeze(0).repeat(v, 1, 1)
        G_head[:, :3, :3] = R0
        G_head[:, :3, 3] = t_eff
        return G_head, R0, J0

    def animate_points(
        self,
        *,
        v_cano: torch.Tensor,
        shape: torch.Tensor,
        expr: torch.Tensor,
        rotation: torch.Tensor,
        neck: torch.Tensor,
        jaw: torch.Tensor,
        eyes: torch.Tensor,
        translation: torch.Tensor,
        return_skinning_matrices: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Exact match to UIKA UVFlameHead.forward()."""
        v = expr.shape[0]
        shape_v = shape.expand(v, -1) if shape.shape[0] == 1 else shape
        A, J_transformed, J_rest, rot_mats = self._compute_joint_transforms(
            shape_v, expr, rotation, neck, jaw, eyes
        )
        v_cano_with_expr = v_cano + blend_shapes(
            expr, self.shapedirs_pix[:, :, self.n_shape_params :]
        )

        W = self.lbs_weights_pix.unsqueeze(0).expand(v, -1, -1)
        T = torch.matmul(W, A.reshape(v, self.joint_num, 16)).reshape(v, -1, 4, 4)

        ones = torch.ones((v, v_cano_with_expr.shape[1], 1), dtype=v_cano.dtype, device=v_cano.device)
        v_homo = torch.matmul(T, torch.cat([v_cano_with_expr, ones], dim=2).unsqueeze(-1))
        verts = v_homo[:, :, :3, 0] + translation[:, None, :]

        out: dict[str, torch.Tensor] = {
            "animated": verts,
            "root_rot_mat": rot_mats[:, 0],
            "root_joint_rest": J_rest[:, 0],
            "joints_transformed": J_transformed + translation[:, None, :],
        }
        if return_skinning_matrices:
            out["skinning_T"] = T
        return out

    def compute_mesh_and_landmarks(
        self,
        *,
        shape: torch.Tensor,
        expr: torch.Tensor,
        rotation: torch.Tensor,
        neck: torch.Tensor,
        jaw: torch.Tensor,
        eyes: torch.Tensor,
        translation: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Evaluate the 5,023-vertex FLAME mesh and 70 3D landmarks."""
        v = expr.shape[0]
        shape_v = shape.expand(v, -1) if shape.shape[0] == 1 else shape
        betas = torch.cat([shape_v, expr], dim=1)
        full_pose = torch.cat([rotation, neck, jaw, eyes], dim=1)
        template = self.v_template.unsqueeze(0).expand(v, -1, -1)
        v_shaped = template + blend_shapes(betas, self.shapedirs)

        J_rest = vertices2joints(self.J_regressor, v_shaped)
        rot_mats = batch_rodrigues(full_pose.reshape(-1, 3)).reshape(v, -1, 3, 3)
        ident = torch.eye(3, dtype=v_shaped.dtype, device=v_shaped.device)
        pose_feature = (rot_mats[:, 1:, :, :] - ident).reshape(v, -1)
        pose_offsets = torch.matmul(pose_feature, self.posedirs).reshape(v, -1, 3)
        v_posed = v_shaped + pose_offsets

        J_transformed, A = batch_rigid_transform(rot_mats, J_rest, self.parents)
        W = self.lbs_weights.unsqueeze(0).expand(v, -1, -1)
        T = torch.matmul(W, A.reshape(v, self.joint_num, 16)).reshape(v, -1, 4, 4)
        ones = torch.ones((v, v_posed.shape[1], 1), dtype=v_posed.dtype, device=v_posed.device)
        verts = torch.matmul(T, torch.cat([v_posed, ones], dim=2).unsqueeze(-1))[:, :, :3, 0]
        verts = verts + translation[:, None, :]

        ret: dict[str, torch.Tensor] = {
            "vertices": verts,
            "joints": J_transformed + translation[:, None, :],
        }
        if self.faces is not None:
            lmk = vertices2landmarks(
                verts,
                self.faces,
                self.full_lmk_faces_idx.repeat(v, 1),
                self.full_lmk_bary_coords.repeat(v, 1, 1),
            )
            ret["landmarks"] = lmk
        return ret

    def prepare_posed_gaussians_and_cameras(
        self,
        *,
        cano_gs: CanonicalGaussians,
        flame_data: Mapping[str, torch.Tensor],
        c2ws: torch.Tensor,
        pose_mode: PoseMode = "original_pose",
    ) -> tuple[list[CanonicalGaussians], torch.Tensor, torch.Tensor]:
        """Prepare per-frame animated Gaussians and effective cameras for a given pose_mode.

        Args:
            cano_gs: Cached canonical Gaussian head.
            flame_data: Dict with `betas` [1, 300], `expr` [V, 100], `rotation` [V, 3],
                `neck_pose` [V, 3], `jaw_pose` [V, 3], `eyes_pose` [V, 6], `translation` [V, 3].
            c2ws: Camera-to-world matrices [V, 4, 4] in OpenCV camera convention (matching UIKA).
            pose_mode:
                - "original_pose": Stock UIKA (centers moved via LBS, rotations unchanged).
                - "covariance_corrected_pose": Same centers, rotations rotated by head root R_0.
                - "covariance_corrected_lbs": Same centers, rotations rotated by per-Gaussian
                  polar-decomposed LBS rotation R_LBS.
                - "inverse_camera": Local head (rotation=0, translation=0), inverse rigid head
                  transform G_head^{-1} applied to camera c2ws.

        Returns:
            (posed_gs_list, effective_c2ws [V, 4, 4], G_head [V, 4, 4]).
        """
        v = flame_data["expr"].shape[0]
        device = cano_gs.xyz.device
        betas = flame_data["betas"].to(device=device, dtype=torch.float32)
        if betas.ndim == 1:
            betas = betas.unsqueeze(0)
        expr = flame_data["expr"].to(device=device, dtype=torch.float32)
        rotation = flame_data["rotation"].to(device=device, dtype=torch.float32)
        neck = flame_data["neck_pose"].to(device=device, dtype=torch.float32)
        jaw = flame_data["jaw_pose"].to(device=device, dtype=torch.float32)
        eyes = flame_data["eyes_pose"].to(device=device, dtype=torch.float32)
        translation = flame_data["translation"].to(device=device, dtype=torch.float32)
        c2ws_dev = c2ws.to(device=device, dtype=torch.float32)

        G_head, R_root, _ = self.compute_root_rigid_transform(
            shape=betas,
            expr=expr,
            rotation=rotation,
            translation=translation,
        )

        v_cano = cano_gs.xyz.unsqueeze(0).expand(v, -1, -1)

        if pose_mode == "inverse_camera":
            zeros_r = torch.zeros_like(rotation)
            zeros_t = torch.zeros_like(translation)
            anim = self.animate_points(
                v_cano=v_cano,
                shape=betas,
                expr=expr,
                rotation=zeros_r,
                neck=neck,
                jaw=jaw,
                eyes=eyes,
                translation=zeros_t,
                return_skinning_matrices=False,
            )
            effective_c2ws = torch.matmul(torch.linalg.inv(G_head), c2ws_dev)
            posed_list: list[CanonicalGaussians] = []
            for i in range(v):
                posed_list.append(
                    CanonicalGaussians(
                        xyz=anim["animated"][i],
                        opacity=cano_gs.opacity,
                        rotation=cano_gs.rotation,
                        scaling=cano_gs.scaling,
                        shs=cano_gs.shs,
                        offset=cano_gs.offset,
                        betas=cano_gs.betas,
                    )
                )
            return posed_list, effective_c2ws, G_head

        need_T = pose_mode == "covariance_corrected_lbs"
        anim = self.animate_points(
            v_cano=v_cano,
            shape=betas,
            expr=expr,
            rotation=rotation,
            neck=neck,
            jaw=jaw,
            eyes=eyes,
            translation=translation,
            return_skinning_matrices=need_T,
        )

        posed_list = []
        for i in range(v):
            if pose_mode == "original_pose":
                rot_i = cano_gs.rotation
            elif pose_mode == "covariance_corrected_pose":
                rot_i = rotate_gaussian_quaternions(cano_gs.rotation, R_root[i])
            elif pose_mode == "covariance_corrected_lbs":
                R_lbs = polar_rotation_from_linear(anim["skinning_T"][i, :, :3, :3])
                rot_i = rotate_gaussian_quaternions(cano_gs.rotation, R_lbs)
            else:
                raise ValueError(f"Unknown pose_mode: {pose_mode!r}")

            posed_list.append(
                CanonicalGaussians(
                    xyz=anim["animated"][i],
                    opacity=cano_gs.opacity,
                    rotation=rot_i,
                    scaling=cano_gs.scaling,
                    shs=cano_gs.shs,
                    offset=cano_gs.offset,
                    betas=cano_gs.betas,
                )
            )
        return posed_list, c2ws_dev, G_head


def project_points_pinhole(
    points_world: torch.Tensor,
    c2w: torch.Tensor,
    intrinsic: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 3D world points [N, 3] through OpenCV camera (c2w [4, 4], intrinsic [4, 4]).

    Returns (xy_px [N, 2], z_cam [N]).
    """
    w2c = torch.linalg.inv(c2w.float())
    pts = points_world.float()
    pts_cam = pts @ w2c[:3, :3].T + w2c[:3, 3]
    z = pts_cam[:, 2].clamp_min(1e-6)
    u = intrinsic[0, 0] * (pts_cam[:, 0] / z) + intrinsic[0, 2]
    v = intrinsic[1, 1] * (pts_cam[:, 1] / z) + intrinsic[1, 2]
    return torch.stack([u, v], dim=-1), pts_cam[:, 2]


def make_frontal_camera(
    *,
    render_size: int = 512,
    distance: float = 0.80,
    focal_px: float = 1295.0,
    look_at: tuple[float, float, float] = (0.0, -0.006, 0.0),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build a consistent frontal OpenCV-convention camera (c2w [4, 4], intrinsic [4, 4]).

    In FLAME world coordinates (+X subject left / camera right, +Y up, +Z toward camera),
    a frontal OpenCV camera sits at (cx, cy, +distance) looking toward -Z with:
      camera +X = world +X (image right = subject left)
      camera +Y = world -Y (image down)
      camera +Z = world -Z (forward into the face)
    """
    tx, ty, tz = look_at
    c2w = torch.tensor(
        [
            [1.0, 0.0, 0.0, tx],
            [0.0, -1.0, 0.0, ty],
            [0.0, 0.0, -1.0, tz + distance],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    intr = torch.eye(4, dtype=torch.float32)
    intr[0, 0] = float(focal_px)
    intr[1, 1] = float(focal_px)
    intr[0, 2] = float(render_size) * 0.5
    intr[1, 2] = float(render_size) * 0.5
    return c2w, intr


def premultiplied_to_straight_rgba(
    comp_rgb_black_bg: np.ndarray,
    comp_alpha: np.ndarray,
    *,
    alpha_eps: float = 1e-3,
) -> np.ndarray:
    """Convert 3DGS black-background premultiplied RGB [H, W, 3] and alpha [H, W] to uint8 straight RGBA.

    3DGS renders C_black = A * C_straight + (1 - A) * 0 = A * C_straight.
    Dividing by A recovers straight-alpha RGB without background haloing or binary mask thresholding.
    """
    rgb = np.asarray(comp_rgb_black_bg, dtype=np.float32)
    alpha = np.asarray(comp_alpha, dtype=np.float32)
    if alpha.ndim == 3 and alpha.shape[-1] == 1:
        alpha = alpha[:, :, 0]
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"Expected rgb shape [H, W, 3], got {rgb.shape}")
    if alpha.shape != rgb.shape[:2]:
        raise ValueError(f"Alpha shape {alpha.shape} does not match RGB {rgb.shape[:2]}")

    alpha_clamped = np.clip(alpha, 0.0, 1.0)
    visible = alpha_clamped >= float(alpha_eps)
    safe_alpha = np.where(visible, alpha_clamped, 1.0)[:, :, None]
    straight_rgb = np.where(visible[:, :, None], rgb / safe_alpha, 0.0)
    straight_rgb = np.clip(straight_rgb, 0.0, 1.0)

    rgba_f = np.concatenate([straight_rgb, alpha_clamped[:, :, None]], axis=-1)
    return np.clip(np.rint(rgba_f * 255.0), 0.0, 255.0).astype(np.uint8)


def check_alpha_compositing_consistency(
    rgb_black_bg: np.ndarray,
    rgb_white_bg: np.ndarray,
    alpha: np.ndarray,
) -> dict[str, float]:
    """Verify 3DGS background compositing equation: C_white - C_black == (1 - A)."""
    a = np.asarray(alpha, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    diff = np.asarray(rgb_white_bg, dtype=np.float32) - np.asarray(rgb_black_bg, dtype=np.float32)
    expected = 1.0 - a
    err = np.abs(diff - expected)
    return {
        "max_abs_err": float(err.max()),
        "mean_abs_err": float(err.mean()),
    }
