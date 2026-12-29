"""V3 Kirschstein FLEX-1 bounded research trial (Phase A of docs/v3/FLEXAVATAR.md).

This package implements source/checkpoint verification, safe tensor-only loading,
exact 135-D control & single-application pose contracts, auditable pure-PyTorch
FLEX-1 inference with cached identity separation, straight-alpha Gaussian rendering,
bounded latent fitting, and preflight/experiment runners for the approved V3 adult
character.

Note on provenance: this is Tobias Kirschstein et al.'s FLEX-1 (CVPR 2026,
CC BY-NC 4.0) — a separate model from Cheng Peng et al.'s FlexAvatar++ (whose
public inference weights were not verified).
"""

from .contracts import (
    DINOV2_LICENSE,
    DINOV2_REPO_ID,
    DINOV2_REVISION,
    FLEX1_CHECKPOINT_SIZE_BYTES,
    FLEX1_CHECKPOINT_URL,
    FLEX1_MODEL_CONFIG_SIZE_BYTES,
    FLEX1_MODEL_CONFIG_URL,
    FLEX1_REPO_COMMIT,
    FLEX1_REPO_LICENSE,
    FLEX1_REPO_URL,
    Flex1ContractError,
    Flex1Error,
    Flex1PreflightError,
    Flex1PreflightReport,
    Flex1UnsafeAssetError,
    run_flex1_preflight,
)
from .controls import (
    FLEX1_CONTROL_DIM,
    GRID_EXPRESSIONS,
    GRID_YAWS_DEG,
    Flex1Camera,
    Flex1ControlVector,
    PoseApplicationMode,
    grid_cell_relpath,
)

__all__ = [
    "DINOV2_LICENSE",
    "DINOV2_REPO_ID",
    "DINOV2_REVISION",
    "FLEX1_CHECKPOINT_SIZE_BYTES",
    "FLEX1_CHECKPOINT_URL",
    "FLEX1_CONTROL_DIM",
    "FLEX1_MODEL_CONFIG_SIZE_BYTES",
    "FLEX1_MODEL_CONFIG_URL",
    "FLEX1_REPO_COMMIT",
    "FLEX1_REPO_LICENSE",
    "FLEX1_REPO_URL",
    "GRID_EXPRESSIONS",
    "GRID_YAWS_DEG",
    "Flex1Camera",
    "Flex1ContractError",
    "Flex1ControlVector",
    "Flex1Error",
    "Flex1PreflightError",
    "Flex1PreflightReport",
    "Flex1UnsafeAssetError",
    "PoseApplicationMode",
    "grid_cell_relpath",
    "run_flex1_preflight",
]
