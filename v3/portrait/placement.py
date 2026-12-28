"""Place the moving portrait in the shot without moving the room plate."""

from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class SubjectPlacement:
    """Translation in shot pixels, apparent scale and shoulder line tilt."""

    x: float
    y: float
    scale: float
    shoulder_deg: float

    def __post_init__(self):
        if not (
            abs(self.x) <= 90
            and abs(self.y) <= 36
            and 0.94 <= self.scale <= 1.06
            and abs(self.shoulder_deg) <= 5
        ):
            raise ValueError("Placement outside the calibrated 720p shot")


def place_subject(
    shot: torch.Tensor,
    plate: torch.Tensor,
    alpha: torch.Tensor,
    placement: SubjectPlacement,
    xy: tuple[torch.Tensor, torch.Tensor],
    center: tuple[float, float],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reproject premultiplied linear RGB and its coverage together.

    Above the collar the decoded head moves rigidly. Below the neck the
    shoulders follow a shorter arc, with the lower edge pinned vertically.
    """
    x, y = xy
    cx, cy = center
    h, w = shot.shape[-2:]
    chest = ((y - cy - 190) / 155).clamp(0, 1)
    chest = chest.square() * (3 - 2 * chest)
    inv = 1 / placement.scale
    sx = cx + (x - cx - placement.x * (1 - 0.28 * chest)) * inv
    sy = cy + (y - cy - placement.y) * inv
    sy = sy - math.tan(math.radians(placement.shoulder_deg)) * (sx - cx) * chest
    sy = y + (sy - y) * ((h - 1 - y) / 80).clamp(0, 1)
    grid = torch.stack(
        (sx * (2 / (w - 1)) - 1, sy * (2 / (h - 1)) - 1), dim=-1
    ).unsqueeze(0)
    layer = torch.cat((shot - plate * (1 - alpha), alpha), dim=1)
    moved = F.grid_sample(
        layer, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )
    matte = moved[:, 3:4]
    return moved[:, :3] + plate * (1 - matte), matte
