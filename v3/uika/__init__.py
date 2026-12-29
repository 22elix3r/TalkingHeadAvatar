"""V3 UIKA rigged 3D Gaussian head trial package.

Implements verified preflight, pickle-free safetensors/FLAME loading,
stock-versus-cached identity splitting, fixed-expression yaw versus inverse
camera diagnosis (original and covariance-corrected pose), and 5x5 grid /
motion rendering for the single approved V3 fictional adult character.
"""

from __future__ import annotations

UIKA_CODE_REPO = "https://github.com/ant-research/UIKA"
UIKA_CODE_COMMIT = "c539f41df842ff21faba49cd60e65e73774e8fbd"
UIKA_HF_REPO = "Yuukki/UIKA"
UIKA_HF_REVISION = "8ee9cb54a4b444845d389046e7c459b8e3ad0f2b"

UIKA_CHECKPOINT_FILENAME = "uika.safetensors"
UIKA_CHECKPOINT_SIZE_BYTES = 4_862_276_736
UIKA_CHECKPOINT_SHA256 = (
    "a1d7f56e0e8073de5699f9ad247c08c88f203c79bff37babdfdc84e7641eb46a"
)

HUMAN_MODELS_TAR_SHA256 = (
    "37c3a43694df81a764481a38a488a725bc481f4f45e8f4e48e34402312034f27"
)
REF_MOTION_TAR_SHA256 = (
    "382f6eed534605a215476e5b4a9ddf77a981c619aacd7285fe00c95f0fd2b70f"
)
FLAME_W_MOUTH_OBJ_SHA256 = (
    "0ee67c4c36ed07625f81ccac6af609c4a038ad0360b37d1f8075e45d1d5a9450"
)

UIKA_DEFAULT_SHAPE_DIM = 300
UIKA_DEFAULT_EXPR_DIM = 100
UIKA_DEFAULT_UV_MAP_SIZE = 384
UIKA_DEFAULT_UV_TOKEN_SIZE = 96
UIKA_EXPECTED_NUM_VERTS = 5023
UIKA_EXPECTED_NUM_JOINTS = 5
UIKA_EXPECTED_VALID_GAUSSIANS = 133_541
UIKA_EXPECTED_NUM_LANDMARKS = 70

GRID_EXPRESSIONS: tuple[str, ...] = ("neutral", "blink", "seal", "open", "round")
GRID_YAWS_DEG: tuple[int, ...] = (-12, -6, 0, 6, 12)
STRESS_YAWS_DEG: tuple[int, ...] = (-20, -12, -6, 0, 6, 12, 20)
